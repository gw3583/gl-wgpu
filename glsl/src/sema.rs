//! Semantic analysis: types, scopes, overloads, constant folding, precision,
//! built-ins per version and stage, and the spec's compile-time errors.

use std::collections::HashMap;
use std::sync::Arc;

use crate::ast::{self, ArraySpec, Interp, StorageQual};
use crate::builtins::{self, BuiltinCtx, BuiltinVar};
use crate::constant::{Sv, Value};
use crate::diag::{err, DResult};
use crate::preprocessor::Preprocessed;
use crate::tir::{self, Global, Local, Param, ParamQual, Storage};
use crate::types::{Field, Precision, Scalar, StructType, Type};
use crate::{CompileOptions, GlType, ShaderVersion, Stage};

pub use crate::tir::TypedUnit;

pub(crate) type Line = u32;

#[derive(Clone, Debug)]
pub(crate) enum Symbol {
    Var {
        var: tir::VarRef,
        ty: Type,
        const_value: Option<Value>,
        /// Read-only for reasons other than `const` (uniforms, inputs).
        readonly: bool,
    },
    Type(Arc<StructType>),
    /// Functions are looked up in `functions` by name.
    Function,
    /// A uniform block name; not usable in expressions.
    Block,
    /// A member of a uniform block declared without an instance name.
    BlockMember { global: u32, index: u32, ty: Type },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PrecKey {
    Float,
    Int,
    Sampler(GlType),
}

#[derive(Default)]
pub(crate) struct Scope {
    pub names: HashMap<String, Symbol>,
    pub precision: HashMap<PrecKey, Precision>,
}

pub(crate) struct FnCtx {
    pub index: u32,
    pub ret: Type,
    pub locals: Vec<Local>,
    pub loop_depth: u32,
    pub switch_depth: u32,
    /// Loop indices of enclosing ESSL 1.00 `for` loops.
    pub loop_indices: Vec<u32>,
}

pub(crate) struct Checker<'a> {
    pub opts: &'a CompileOptions,
    pub unit: TypedUnit,
    pub scopes: Vec<Scope>,
    pub next_struct_id: u32,
    pub fctx: Option<FnCtx>,
    /// Overloads by name, as indices into `unit.functions`.
    pub overloads: HashMap<String, Vec<u32>>,
    pub builtin_globals: HashMap<String, u32>,
    pub block_default_row_major: bool,
    pub block_default_layout: tir::BlockLayout,
    pub warnings: String,
    pub depth: u32,
    pub param_consts: HashMap<u32, Vec<bool>>,
}

pub(crate) fn precision_key(ty: &Type) -> Option<PrecKey> {
    match ty {
        Type::Array(t, _) => precision_key(t),
        Type::Sampler(s) => Some(PrecKey::Sampler(*s)),
        Type::Scalar(Scalar::Float) | Type::Vector(Scalar::Float, _) | Type::Matrix(..) => {
            Some(PrecKey::Float)
        }
        Type::Scalar(Scalar::Int | Scalar::Uint) | Type::Vector(Scalar::Int | Scalar::Uint, _) => {
            Some(PrecKey::Int)
        }
        _ => None,
    }
}

impl<'a> Checker<'a> {
    pub fn new(stage: Stage, pp: &Preprocessed, opts: &'a CompileOptions) -> Self {
        let mut global = Scope::default();
        let es3 = pp.version == ShaderVersion::Es300;
        if stage == Stage::Vertex {
            global.precision.insert(PrecKey::Float, Precision::High);
            global.precision.insert(PrecKey::Int, Precision::High);
        } else {
            global.precision.insert(PrecKey::Int, Precision::Medium);
        }
        global.precision.insert(PrecKey::Sampler(GlType::Sampler2D), Precision::Low);
        global.precision.insert(PrecKey::Sampler(GlType::SamplerCube), Precision::Low);
        global.precision.insert(PrecKey::Sampler(GlType::SamplerExternalOes), Precision::Low);
        let _ = es3;
        Checker {
            opts,
            unit: TypedUnit {
                stage,
                version: pp.version,
                extensions: pp.enabled,
                invariant_all: pp.invariant_all,
                ..TypedUnit::default()
            },
            scopes: vec![global],
            next_struct_id: 0,
            fctx: None,
            overloads: HashMap::new(),
            builtin_globals: HashMap::new(),
            block_default_row_major: false,
            block_default_layout: tir::BlockLayout::Shared,
            warnings: pp.warnings.clone(),
            depth: 0,
            param_consts: HashMap::new(),
        }
    }

    pub fn es3(&self) -> bool {
        self.unit.version == ShaderVersion::Es300
    }

    /// ESSL 1.00 Appendix A restrictions apply (WebGL only).
    pub fn appendix_a(&self) -> bool {
        self.opts.mode == crate::SpecMode::WebGl && !self.es3()
    }

    pub fn is_loop_index(&self, l: u32) -> bool {
        self.fctx.as_ref().is_some_and(|f| f.loop_indices.contains(&l))
    }

    /// Constant expressions, loop indices and expressions composed of both.
    pub fn is_const_index_expr(&self, e: &tir::Expr) -> bool {
        use tir::ExprKind as K;
        match &e.kind {
            K::Const(_) => true,
            K::Var(tir::VarRef::Local(l)) => self.is_loop_index(*l),
            K::Unary(_, a) => self.is_const_index_expr(a),
            K::Binary(_, a, b) | K::Logical(_, a, b) => self.is_const_index_expr(a) && self.is_const_index_expr(b),
            K::Ternary(c, a, b) => {
                self.is_const_index_expr(c) && self.is_const_index_expr(a) && self.is_const_index_expr(b)
            }
            K::Builtin(_, args) | K::Construct(args) => args.iter().all(|a| self.is_const_index_expr(a)),
            K::Swizzle(a, _) | K::Field(a, _) => self.is_const_index_expr(a),
            _ => false,
        }
    }

    fn check_appendix_a_for(
        &self,
        init: &[tir::Stmt],
        cond: Option<&tir::LoopCond>,
        step: Option<&tir::Expr>,
        line: Line,
    ) -> DResult<u32> {
        use tir::ExprKind as K;
        let bad = |what: &str| err(line, format!("invalid for loop {what} (ESSL 1.00 Appendix A)"));
        let l = match init {
            [tir::Stmt::Local(l, Some(e))] if matches!(e.kind, K::Const(_)) => *l,
            _ => return bad("initializer: expected one loop index initialized with a constant expression"),
        };
        let lty = &self.fctx.as_ref().expect("fctx").locals[l as usize].ty;
        if !matches!(lty, Type::Scalar(Scalar::Int | Scalar::Float)) {
            return bad("index type: must be int or float");
        }
        let is_index = |e: &tir::Expr| matches!(e.kind, K::Var(tir::VarRef::Local(x)) if x == l);
        let is_const = |e: &tir::Expr| matches!(e.kind, K::Const(_));
        match cond {
            Some(tir::LoopCond { decl: None, expr }) => match &expr.kind {
                K::Binary(
                    tir::BinOp::Lt | tir::BinOp::Gt | tir::BinOp::Le | tir::BinOp::Ge | tir::BinOp::Eq | tir::BinOp::Ne,
                    a,
                    b,
                ) if is_index(a) && is_const(b) => {}
                _ => return bad("condition: expected 'index relop constant-expression'"),
            },
            _ => return bad("condition: expected 'index relop constant-expression'"),
        }
        match step.map(|e| &e.kind) {
            Some(K::IncDec { expr, .. }) if is_index(expr) => {}
            Some(K::Assign(Some(tir::BinOp::Add | tir::BinOp::Sub), a, b)) if is_index(a) && is_const(b) => {}
            _ => return bad("expression: expected index++, index--, index += constant or index -= constant"),
        }
        Ok(l)
    }

    pub fn stage(&self) -> Stage {
        self.unit.stage
    }

    pub fn builtin_ctx(&self) -> BuiltinCtx {
        BuiltinCtx {
            version: self.unit.version,
            stage: self.unit.stage,
            exts: self.unit.extensions,
        }
    }

    pub fn is_global_scope(&self) -> bool {
        self.scopes.len() == 1
    }

    pub fn lookup(&self, name: &str) -> Option<&Symbol> {
        self.scopes.iter().rev().find_map(|s| s.names.get(name))
    }

    pub fn push_scope(&mut self) {
        self.scopes.push(Scope::default());
    }

    pub fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn default_precision(&self, key: PrecKey) -> Option<Precision> {
        self.scopes.iter().rev().find_map(|s| s.precision.get(&key).copied())
    }

    /// Checks that a declaration of `ty` has a precision, explicit or default.
    pub fn check_precision(&self, ty: &Type, explicit: Option<Precision>, line: Line) -> DResult<()> {
        let key = precision_key(ty);
        if explicit.is_some() {
            if key.is_none() && !matches!(ty, Type::Struct(_)) {
                return err(line, format!("precision qualifier is not allowed for type '{ty}'"));
            }
            if key.is_none() {
                return err(line, "precision qualifier is not allowed for structures");
            }
            return Ok(());
        }
        let Some(key) = key else { return Ok(()) };
        if self.default_precision(key).is_none() {
            return err(line, format!("no precision specified for type '{ty}'"));
        }
        Ok(())
    }

    pub fn check_name(&self, name: &str, line: Line) -> DResult<()> {
        if name.starts_with("gl_") {
            return err(line, format!("'{name}': identifiers starting with 'gl_' are reserved"));
        }
        if name.contains("__") && !self.es3() {
            return err(line, format!("'{name}': identifiers containing '__' are reserved"));
        }
        if self.es3() && name.len() > 1024 {
            return err(line, "identifier is too long");
        }
        Ok(())
    }

    pub fn declare(&mut self, name: &str, sym: Symbol, line: Line) -> DResult<()> {
        self.check_name(name, line)?;
        let scope = self.scopes.last_mut().expect("scope");
        if scope.names.contains_key(name) {
            return err(line, format!("'{name}': redefinition"));
        }
        if self.scopes.len() == 2 && self.fctx.is_some() {
            // Function parameters and the body share a scope; this is the
            // body's scope only when no parameter scope exists.
        }
        self.scopes.last_mut().expect("scope").names.insert(name.to_string(), sym);
        Ok(())
    }

    pub fn add_local(&mut self, name: &str, ty: Type) -> u32 {
        let f = self.fctx.as_mut().expect("in function");
        f.locals.push(Local {
            name: name.to_string(),
            ty,
        });
        (f.locals.len() - 1) as u32
    }

    pub fn add_global(&mut self, g: Global) -> u32 {
        self.unit.globals.push(g);
        (self.unit.globals.len() - 1) as u32
    }

    /// The global for a built-in variable, created on first use.
    pub fn builtin_global(&mut self, name: &str) -> Option<(u32, Type, bool)> {
        let (var, ty, readonly) = builtins::builtin_var(
            name,
            self.unit.version,
            self.unit.stage,
            self.unit.extensions,
            &self.opts.limits,
        )?;
        if let Some(&g) = self.builtin_globals.get(name) {
            return Some((g, ty, readonly));
        }
        let precision = match var {
            BuiltinVar::Position | BuiltinVar::VertexId | BuiltinVar::InstanceId | BuiltinVar::FragDepth => {
                Some(Precision::High)
            }
            BuiltinVar::FrontFacing => None,
            _ => Some(Precision::Medium),
        };
        let g = self.add_global(Global {
            name: name.to_string(),
            ty: ty.clone(),
            storage: Storage::Builtin(var),
            precision,
            interp: None,
            centroid: false,
            invariant: false,
            location: None,
            index: None,
            init: None,
            line: 0,
            used: false,
        });
        self.builtin_globals.insert(name.to_string(), g);
        Some((g, ty, readonly))
    }

    pub fn depth_enter(&mut self, line: Line) -> DResult<()> {
        self.depth += 1;
        if self.depth > 400 {
            return err(line, "expression or statement nesting is too deep");
        }
        Ok(())
    }

    pub fn depth_leave(&mut self) {
        self.depth -= 1;
    }

    // ---- types ----

    pub fn array_size(&mut self, spec: &ArraySpec, line: Line) -> DResult<u32> {
        match spec {
            ArraySpec::Unsized => Ok(0),
            ArraySpec::Sized(e) => {
                let e = self.expr(e)?;
                let v = match (&e.kind, &e.ty) {
                    (tir::ExprKind::Const(v), Type::Scalar(Scalar::Int | Scalar::Uint)) => v.first(),
                    (tir::ExprKind::Const(_), _) | (_, Type::Scalar(Scalar::Int | Scalar::Uint)) => None,
                    _ => None,
                };
                let Some(v) = v else {
                    if !matches!(e.ty, Type::Scalar(Scalar::Int | Scalar::Uint)) {
                        return err(line, "array size must be an integer constant expression");
                    }
                    return err(line, "array size must be a constant integer expression");
                };
                let n = match v {
                    Sv::I(i) => i as i64,
                    Sv::U(u) => u as i64,
                    _ => 0,
                };
                if n <= 0 {
                    return err(line, "array size must be greater than zero");
                }
                if n > 65536 {
                    return err(line, "array size is too large");
                }
                Ok(n as u32)
            }
        }
    }

    pub fn struct_type(&mut self, decl: &ast::StructDecl, nested: bool) -> DResult<Arc<StructType>> {
        if nested && self.es3() {
            return err(decl.line, "embedded structure definitions are not allowed");
        }
        if decl.name.is_none() && self.es3() {
            return err(decl.line, "anonymous structures are not allowed");
        }
        if decl.fields.is_empty() {
            return err(decl.line, "structures must have at least one member");
        }
        let mut fields: Vec<Field> = Vec::new();
        for fd in &decl.fields {
            let q = &fd.quals;
            if q.storage.is_some() || q.invariant || q.interp.is_some() || q.centroid || q.has_layout {
                return err(fd.line, "qualifiers are not allowed on structure members");
            }
            let base = self.type_spec(&fd.ty, true)?;
            if base.is_void() {
                return err(fd.line, "structure members cannot be void");
            }
            self.check_precision(&base, q.precision, fd.line)?;
            for (name, arr, line) in &fd.declarators {
                self.check_name(name, *line)?;
                let ty = self.apply_array(&base, fd.ty.array.as_ref(), arr.as_ref(), *line)?;
                if let Type::Array(_, 0) = ty {
                    return err(*line, "structure members cannot be unsized arrays");
                }
                if fields.iter().any(|f| f.name == *name) {
                    return err(*line, format!("'{name}': duplicate structure member"));
                }
                fields.push(Field {
                    name: name.clone(),
                    ty,
                    precision: q.precision,
                });
            }
        }
        self.next_struct_id += 1;
        let name = decl
            .name
            .clone()
            .unwrap_or_else(|| format!("_anon{}", self.next_struct_id));
        let st = Arc::new(StructType {
            id: self.next_struct_id,
            name: name.clone(),
            fields,
        });
        if decl.name.is_some() {
            self.declare(&name, Symbol::Type(st.clone()), decl.line)?;
        }
        Ok(st)
    }

    pub fn type_spec(&mut self, spec: &ast::TypeSpec, nested: bool) -> DResult<Type> {
        let base = match &spec.name {
            ast::TypeName::Basic(t) => t.clone(),
            ast::TypeName::Struct(s) => Type::Struct(self.struct_type(s, nested)?),
            ast::TypeName::Named(n) => match self.lookup(n) {
                Some(Symbol::Type(s)) => Type::Struct(s.clone()),
                _ => return err(spec.line, format!("'{n}' is not a type")),
            },
        };
        match &spec.array {
            None => Ok(base),
            Some(a) => {
                if !self.es3() {
                    return err(spec.line, "array types are not supported in GLSL ES 1.00");
                }
                let n = self.array_size(a, spec.line)?;
                Ok(Type::Array(Box::new(base), n))
            }
        }
    }

    /// Combines a declarator's array suffix with the type.
    pub fn apply_array(
        &mut self,
        base: &Type,
        spec_array: Option<&ArraySpec>,
        decl_array: Option<&ArraySpec>,
        line: Line,
    ) -> DResult<Type> {
        let _ = spec_array;
        match decl_array {
            None => Ok(base.clone()),
            Some(a) => {
                if base.is_array() {
                    return err(line, "arrays of arrays are not allowed");
                }
                if base.is_void() {
                    return err(line, "arrays of void are not allowed");
                }
                let n = self.array_size(a, line)?;
                Ok(Type::Array(Box::new(base.clone()), n))
            }
        }
    }

    // ---- declarations ----

    pub fn translation_unit(&mut self, tu: &ast::TranslationUnit) -> DResult<()> {
        for d in &tu.decls {
            match d {
                ast::ExternalDecl::Function(f) => self.function_def(f)?,
                ast::ExternalDecl::Decl(d) => {
                    self.declaration(d, true)?;
                }
            }
        }
        self.finish()
    }

    fn finish(&mut self) -> DResult<()> {
        let main = self
            .overloads
            .get("main")
            .and_then(|v| v.iter().copied().find(|f| self.unit.functions[*f as usize].body.is_some()));
        self.unit.main = main;
        let color = self.builtin_globals.get("gl_FragColor").copied();
        let data = self.builtin_globals.get("gl_FragData").copied();
        if let (Some(_), Some(_)) = (color, data) {
            return err(0, "gl_FragColor and gl_FragData cannot both be written");
        }
        let secondary_color = self.builtin_globals.get("gl_SecondaryFragColorEXT").copied();
        let secondary_data = self.builtin_globals.get("gl_SecondaryFragDataEXT").copied();
        if (color.is_some() || secondary_color.is_some()) && (data.is_some() || secondary_data.is_some()) {
            return err(
                0,
                "gl_FragColor or gl_SecondaryFragColorEXT cannot be written with gl_FragData or gl_SecondaryFragDataEXT",
            );
        }
        self.check_recursion()?;
        self.mark_static_use();
        Ok(())
    }

    fn check_recursion(&self) -> DResult<()> {
        let n = self.unit.functions.len();
        let mut calls: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (i, f) in self.unit.functions.iter().enumerate() {
            if let Some(body) = &f.body {
                let mut out = Vec::new();
                for s in body {
                    collect_calls_stmt(s, &mut out);
                }
                calls[i] = out;
            }
        }
        // 0 = unvisited, 1 = on stack, 2 = done.
        let mut state = vec![0u8; n];
        for start in 0..n {
            if state[start] != 0 {
                continue;
            }
            let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
            state[start] = 1;
            while let Some((f, i)) = stack.pop() {
                if i < calls[f].len() {
                    stack.push((f, i + 1));
                    let g = calls[f][i] as usize;
                    if state[g] == 1 {
                        return err(
                            self.unit.functions[g].line,
                            format!("recursive call to '{}'", self.unit.functions[g].name),
                        );
                    }
                    if state[g] == 0 {
                        state[g] = 1;
                        stack.push((g, 0));
                    }
                } else {
                    state[f] = 2;
                }
            }
        }
        Ok(())
    }

    fn mark_static_use(&mut self) {
        for f in &mut self.unit.functions {
            if let Some(body) = &mut f.body {
                prune_constant_ifs(body);
            }
        }
        let Some(main) = self.unit.main else { return };
        let mut seen = vec![false; self.unit.functions.len()];
        let mut work = vec![main];
        let mut used = vec![false; self.unit.globals.len()];
        while let Some(f) = work.pop() {
            if std::mem::replace(&mut seen[f as usize], true) {
                continue;
            }
            if let Some(body) = &self.unit.functions[f as usize].body {
                let mut calls = Vec::new();
                for s in body {
                    collect_calls_stmt(s, &mut calls);
                    visit_vars_stmt(s, &mut |v| {
                        if let tir::VarRef::Global(g) = v {
                            used[g as usize] = true;
                        }
                    });
                }
                work.extend(calls);
            }
        }
        for g in self.unit.init_order.clone() {
            if let Some(init) = &self.unit.globals[g as usize].init {
                visit_vars_expr(init, &mut |v| {
                    if let tir::VarRef::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for (g, u) in self.unit.globals.iter_mut().zip(used) {
            g.used = u;
        }
    }

    pub fn declaration(&mut self, d: &ast::Declaration, global: bool) -> DResult<Vec<tir::Stmt>> {
        match d {
            ast::Declaration::Precision { precision, ty, line } => {
                let t = match &ty.name {
                    ast::TypeName::Basic(t) if ty.array.is_none() => t.clone(),
                    _ => return err(*line, "precision statements apply only to float, int and sampler types"),
                };
                let key = match t {
                    Type::Scalar(Scalar::Float) => PrecKey::Float,
                    Type::Scalar(Scalar::Int) => PrecKey::Int,
                    Type::Sampler(s) => PrecKey::Sampler(s),
                    _ => {
                        return err(
                            *line,
                            "precision statements apply only to float, int and sampler types",
                        )
                    }
                };
                self.scopes.last_mut().expect("scope").precision.insert(key, *precision);
                Ok(Vec::new())
            }
            ast::Declaration::Invariant { names, line } => {
                if !global {
                    return err(*line, "invariant declarations are only allowed at global scope");
                }
                for (n, l) in names {
                    self.invariant_redeclaration(n, *l)?;
                }
                Ok(Vec::new())
            }
            ast::Declaration::DefaultLayout { quals, line } => {
                if !global {
                    return err(*line, "unexpected qualifiers");
                }
                if quals.storage != Some(StorageQual::Uniform)
                    || quals.invariant
                    || quals.interp.is_some()
                    || quals.precision.is_some()
                    || !quals.has_layout
                {
                    return err(*line, "a declaration needs a type and a name");
                }
                for item in &quals.layout {
                    match (item.name.as_str(), item.value) {
                        ("std140", None) => self.block_default_layout = tir::BlockLayout::Std140,
                        ("shared", None) => self.block_default_layout = tir::BlockLayout::Shared,
                        ("packed", None) if self.opts.mode == crate::SpecMode::WebGl => {
                            return err(item.line, "the packed layout qualifier is not supported in WebGL")
                        }
                        ("packed", None) => self.block_default_layout = tir::BlockLayout::Packed,
                        ("row_major", None) => self.block_default_row_major = true,
                        ("column_major", None) => self.block_default_row_major = false,
                        _ => return err(item.line, format!("invalid layout qualifier '{}'", item.name)),
                    }
                }
                Ok(Vec::new())
            }
            ast::Declaration::Prototype(p) => {
                if !global {
                    return err(p.line, "function declarations are only allowed at global scope");
                }
                self.function_proto(p, false)?;
                Ok(Vec::new())
            }
            ast::Declaration::Block {
                quals,
                name,
                fields,
                instance,
                line,
            } => {
                if !global {
                    return err(*line, "interface blocks are only allowed at global scope");
                }
                self.uniform_block(quals, name, fields, instance, *line)?;
                Ok(Vec::new())
            }
            ast::Declaration::Vars { ty, vars, line } => self.var_decls(ty, vars, *line, global),
        }
    }

    fn invariant_redeclaration(&mut self, name: &str, line: Line) -> DResult<()> {
        let es3 = self.es3();
        let stage = self.stage();
        let g = match self.lookup(name) {
            Some(Symbol::Var {
                var: tir::VarRef::Global(g),
                ..
            }) => *g,
            Some(_) => return err(line, format!("'{name}' cannot be declared invariant")),
            None => match self.builtin_global(name) {
                Some((g, _, _)) => g,
                None => return err(line, format!("'{name}': undeclared identifier")),
            },
        };
        let gl = &self.unit.globals[g as usize];
        let ok = match gl.storage {
            Storage::Output => stage == Stage::Vertex || !es3,
            Storage::Input => stage == Stage::Fragment && !es3,
            Storage::Builtin(b) => matches!(
                b,
                BuiltinVar::Position | BuiltinVar::PointSize
            ) || (!es3 && matches!(b, BuiltinVar::FragCoord | BuiltinVar::PointCoord)),
            _ => false,
        };
        if !ok || (stage == Stage::Fragment && gl.storage == Storage::Output) {
            return err(line, format!("'{name}' cannot be declared invariant"));
        }
        self.unit.globals[g as usize].invariant = true;
        Ok(())
    }

    fn uniform_block(
        &mut self,
        quals: &ast::Qualifiers,
        name: &str,
        fields: &[ast::FieldDecl],
        instance: &Option<(String, Option<ArraySpec>)>,
        line: Line,
    ) -> DResult<()> {
        if quals.storage != Some(StorageQual::Uniform) {
            return err(line, "only uniform interface blocks are supported in GLSL ES 3.00");
        }
        if quals.invariant || quals.interp.is_some() || quals.centroid || quals.precision.is_some() {
            return err(line, "invalid qualifiers on uniform block");
        }
        let mut layout = self.block_default_layout;
        let mut row_major = self.block_default_row_major;
        for item in &quals.layout {
            match (item.name.as_str(), item.value) {
                ("std140", None) => layout = tir::BlockLayout::Std140,
                ("shared", None) => layout = tir::BlockLayout::Shared,
                ("packed", None) if self.opts.mode == crate::SpecMode::WebGl => {
                    return err(item.line, "the packed layout qualifier is not supported in WebGL")
                }
                ("packed", None) => layout = tir::BlockLayout::Packed,
                ("row_major", None) => row_major = true,
                ("column_major", None) => row_major = false,
                _ => return err(item.line, format!("invalid layout qualifier '{}'", item.name)),
            }
        }
        self.check_name(name, line)?;
        let mut members: Vec<tir::BlockMember> = Vec::new();
        for fd in fields {
            let q = &fd.quals;
            if q.invariant || q.interp.is_some() || q.centroid {
                return err(fd.line, "invalid qualifiers on uniform block member");
            }
            if let Some(s) = q.storage {
                if s != StorageQual::Uniform {
                    return err(fd.line, "invalid storage qualifier on uniform block member");
                }
            }
            let mut m_row_major = row_major;
            for item in &q.layout {
                match (item.name.as_str(), item.value) {
                    ("row_major", None) => m_row_major = true,
                    ("column_major", None) => m_row_major = false,
                    _ => {
                        return err(
                            item.line,
                            format!("invalid layout qualifier '{}' on block member", item.name),
                        )
                    }
                }
            }
            if matches!(fd.ty.name, ast::TypeName::Struct(_)) {
                return err(fd.line, "structure definitions are not allowed in uniform blocks");
            }
            let base = self.type_spec(&fd.ty, false)?;
            if base.contains_sampler() {
                return err(fd.line, "samplers are not allowed in uniform blocks");
            }
            if base.is_void() {
                return err(fd.line, "uniform block members cannot be void");
            }
            self.check_precision(&base, q.precision, fd.line)?;
            for (n, arr, l) in &fd.declarators {
                self.check_name(n, *l)?;
                let ty = self.apply_array(&base, None, arr.as_ref(), *l)?;
                if let Type::Array(_, 0) = ty {
                    return err(*l, "uniform block members cannot be unsized arrays");
                }
                if members.iter().any(|m| m.name == *n) {
                    return err(*l, format!("'{n}': duplicate uniform block member"));
                }
                members.push(tir::BlockMember {
                    name: n.clone(),
                    ty,
                    precision: q.precision,
                    row_major: m_row_major,
                });
            }
        }
        if members.is_empty() {
            return err(line, "uniform blocks must have at least one member");
        }
        let array_size = match instance {
            Some((_, Some(a))) => {
                let n = self.array_size(a, line)?;
                if n == 0 {
                    return err(line, "uniform block arrays must be sized");
                }
                Some(n)
            }
            _ => None,
        };
        self.next_struct_id += 1;
        let st = Arc::new(StructType {
            id: self.next_struct_id,
            name: name.to_string(),
            fields: members
                .iter()
                .map(|m| Field {
                    name: m.name.clone(),
                    ty: m.ty.clone(),
                    precision: m.precision,
                })
                .collect(),
        });
        let block_ty = match array_size {
            Some(n) => Type::Array(Box::new(Type::Struct(st.clone())), n),
            None => Type::Struct(st.clone()),
        };
        let block_index = self.unit.blocks.len() as u32;
        let g = self.add_global(Global {
            name: instance.as_ref().map_or(name.to_string(), |(n, _)| n.clone()),
            ty: block_ty.clone(),
            storage: Storage::Block(block_index),
            precision: None,
            interp: None,
            centroid: false,
            invariant: false,
            location: None,
            index: None,
            init: None,
            line,
            used: false,
        });
        self.declare(name, Symbol::Block, line)?;
        match instance {
            Some((iname, _)) => {
                self.declare(
                    iname,
                    Symbol::Var {
                        var: tir::VarRef::Global(g),
                        ty: block_ty,
                        const_value: None,
                        readonly: true,
                    },
                    line,
                )?;
            }
            None => {
                for (i, m) in members.iter().enumerate() {
                    self.declare(
                        &m.name,
                        Symbol::BlockMember {
                            global: g,
                            index: i as u32,
                            ty: m.ty.clone(),
                        },
                        line,
                    )?;
                }
            }
        }
        self.unit.blocks.push(tir::UniformBlock {
            name: name.to_string(),
            instance: instance.as_ref().map(|(n, _)| n.clone()),
            array_size,
            members,
            layout,
            global: g,
            line,
        });
        Ok(())
    }

    fn var_decls(
        &mut self,
        fty: &ast::FullType,
        vars: &[ast::VarDecl],
        line: Line,
        global: bool,
    ) -> DResult<Vec<tir::Stmt>> {
        let q = &fty.quals;
        let es3 = self.es3();
        let stage = self.stage();
        let has_struct_def = matches!(fty.spec.name, ast::TypeName::Struct(_));
        let base = self.type_spec(&fty.spec, false)?;
        let mut out = Vec::new();
        if vars.is_empty() {
            if !has_struct_def && !q.is_empty() {
                return err(line, "a declaration needs a name");
            }
            if !has_struct_def {
                if let ast::TypeName::Basic(Type::Void) = fty.spec.name {
                    if !global || !q.is_empty() {
                        return err(line, "a declaration needs a name");
                    }
                    return Ok(out);
                }
                if es3 {
                    return err(line, "a declaration needs a name");
                }
                return Ok(out);
            }
            if q.storage.is_some() || q.invariant || q.interp.is_some() || q.precision.is_some() {
                return err(line, "qualifiers on a structure declaration with no variables");
            }
            return Ok(out);
        }
        if base.is_void() {
            return err(line, "variables cannot be declared void");
        }
        if q.invariant && !global {
            return err(line, "invariant is only allowed at global scope");
        }
        let storage = match q.storage {
            None => Storage::Private,
            Some(StorageQual::Const) => Storage::Const,
            Some(StorageQual::Uniform) => Storage::Uniform,
            Some(StorageQual::Attribute) => {
                if stage != Stage::Vertex {
                    return err(line, "attributes are only allowed in vertex shaders");
                }
                Storage::Input
            }
            Some(StorageQual::Varying) => {
                if stage == Stage::Vertex {
                    Storage::Output
                } else {
                    Storage::Input
                }
            }
            Some(StorageQual::In) => Storage::Input,
            Some(StorageQual::Out) => Storage::Output,
            Some(StorageQual::InOut) => return err(line, "inout is not allowed here"),
        };
        if !global && !matches!(storage, Storage::Private | Storage::Const) {
            return err(line, "storage qualifier is only allowed at global scope");
        }
        if (q.interp.is_some() || q.centroid) && !matches!(storage, Storage::Input | Storage::Output) {
            return err(line, "interpolation qualifiers are only allowed on shader inputs and outputs");
        }
        if q.interp.is_some() || q.centroid {
            if (stage == Stage::Vertex && storage == Storage::Input)
                || (stage == Stage::Fragment && storage == Storage::Output)
            {
                return err(line, "interpolation qualifiers are not allowed here");
            }
        }
        if q.invariant {
            let ok = match storage {
                Storage::Output => stage == Stage::Vertex || !es3,
                Storage::Input => stage == Stage::Fragment && !es3,
                _ => false,
            };
            if !ok || (stage == Stage::Fragment && storage == Storage::Output) {
                return err(line, "invariant is only allowed on shader outputs");
            }
        }
        let mut location = None;
        let mut index = None;
        for item in &q.layout {
            match (item.name.as_str(), item.value) {
                ("location", Some(v)) => {
                    let io_ok = (stage == Stage::Vertex && storage == Storage::Input)
                        || (stage == Stage::Fragment && storage == Storage::Output);
                    if !io_ok {
                        return err(item.line, "layout(location) is only allowed on vertex inputs and fragment outputs");
                    }
                    if v < 0 || v > u32::MAX as i64 {
                        return err(item.line, "invalid location");
                    }
                    location = Some(v as u32);
                }
                ("index", Some(v))
                    if es3 && self.unit.extensions.contains(crate::Extension::ExtBlendFuncExtended) =>
                {
                    if !(stage == Stage::Fragment && storage == Storage::Output) {
                        return err(item.line, "layout(index) is only allowed on fragment outputs");
                    }
                    if !(0..=1).contains(&v) {
                        return err(item.line, "invalid index");
                    }
                    index = Some(v as u32);
                }
                ("std140" | "shared" | "packed" | "row_major" | "column_major", None)
                    if storage == Storage::Uniform =>
                {
                    return err(item.line, "layout qualifier is only allowed on uniform blocks");
                }
                _ => return err(item.line, format!("invalid layout qualifier '{}'", item.name)),
            }
        }
        if q.has_layout && q.layout.is_empty() {
            return err(line, "empty layout qualifier");
        }
        self.check_precision(&base, q.precision, line)?;
        if base.contains_sampler() && storage != Storage::Uniform {
            return err(line, "samplers can only be declared as uniforms or function parameters");
        }
        for v in vars {
            let ty = self.apply_array(&base, fty.spec.array.as_ref(), v.array.as_ref(), v.line)?;
            self.check_io_type(&ty, storage, q.interp, v.line)?;
            if storage == Storage::Input && stage == Stage::Vertex && !es3 && ty.is_array() {
                return err(v.line, "attributes cannot be arrays");
            }
            let init = match &v.init {
                None => {
                    if storage == Storage::Const {
                        return err(v.line, format!("'{}': const variables must be initialized", v.name));
                    }
                    if let Type::Array(_, 0) = ty {
                        return err(v.line, "unsized arrays must be initialized");
                    }
                    None
                }
                Some(e) => {
                    if !matches!(storage, Storage::Private | Storage::Const) {
                        return err(v.line, "only const and unqualified variables can be initialized");
                    }
                    if !es3 && ty.is_array() {
                        return err(v.line, "arrays cannot be initialized in GLSL ES 1.00");
                    }
                    let e = self.expr(e)?;
                    let ty_fixed = match (&ty, &e.ty) {
                        (Type::Array(t, 0), Type::Array(u, n)) if **t == **u => Type::Array(t.clone(), *n),
                        _ => ty.clone(),
                    };
                    if e.ty != ty_fixed {
                        return err(
                            v.line,
                            format!("cannot initialize '{}' of type '{}' with '{}'", v.name, ty, e.ty),
                        );
                    }
                    if storage == Storage::Const && !matches!(e.kind, tir::ExprKind::Const(_)) {
                        return err(v.line, format!("'{}': initializer must be a constant expression", v.name));
                    }
                    if global && !matches!(e.kind, tir::ExprKind::Const(_)) && es3 {
                        return err(v.line, "global initializers must be constant expressions");
                    }
                    Some(e)
                }
            };
            let ty = match (&ty, &init) {
                (Type::Array(_, 0), Some(e)) => e.ty.clone(),
                _ => ty,
            };
            let const_value = match (&storage, &init) {
                (Storage::Const, Some(tir::Expr { kind: tir::ExprKind::Const(v), .. })) => Some(v.clone()),
                _ => None,
            };
            let readonly = matches!(storage, Storage::Uniform)
                || (storage == Storage::Input);
            if global {
                let g = self.add_global(Global {
                    name: v.name.clone(),
                    ty: ty.clone(),
                    storage,
                    precision: q.precision.or_else(|| precision_key(&ty).and_then(|k| self.default_precision(k))),
                    interp: q.interp,
                    centroid: q.centroid,
                    invariant: q.invariant,
                    location,
                    index,
                    init: init.clone(),
                    line: v.line,
                    used: false,
                });
                if storage == Storage::Private && init.is_some() {
                    self.unit.init_order.push(g);
                }
                if self.overloads.contains_key(&v.name) && self.is_global_scope() {
                    return err(v.line, format!("'{}': redefinition", v.name));
                }
                self.declare(
                    &v.name,
                    Symbol::Var {
                        var: tir::VarRef::Global(g),
                        ty,
                        const_value,
                        readonly,
                    },
                    v.line,
                )?;
            } else {
                let l = self.add_local(&v.name, ty.clone());
                self.declare(
                    &v.name,
                    Symbol::Var {
                        var: tir::VarRef::Local(l),
                        ty,
                        const_value: const_value.clone(),
                        readonly: false,
                    },
                    v.line,
                )?;
                if const_value.is_none() {
                    out.push(tir::Stmt::Local(l, init));
                }
            }
        }
        Ok(out)
    }

    fn check_io_type(&self, ty: &Type, storage: Storage, interp: Option<Interp>, line: Line) -> DResult<()> {
        let es3 = self.es3();
        let stage = self.stage();
        match storage {
            Storage::Input | Storage::Output => {}
            _ => return Ok(()),
        }
        let elem = match ty {
            Type::Array(t, _) => (**t).clone(),
            t => t.clone(),
        };
        if elem.contains_bool() {
            return err(line, "shader inputs and outputs cannot be bool");
        }
        if !es3 {
            let ok = matches!(elem, Type::Scalar(Scalar::Float) | Type::Vector(Scalar::Float, _) | Type::Matrix(..));
            if !ok {
                return err(line, format!("type '{ty}' is not allowed for attributes and varyings"));
            }
            return Ok(());
        }
        let vertex_in = stage == Stage::Vertex && storage == Storage::Input;
        let frag_out = stage == Stage::Fragment && storage == Storage::Output;
        if vertex_in {
            if ty.is_array() || ty.is_struct() {
                return err(line, "vertex shader inputs cannot be arrays or structures");
            }
            if !elem.is_numeric_or_bool() {
                return err(line, format!("type '{ty}' is not allowed for vertex inputs"));
            }
            return Ok(());
        }
        if frag_out {
            if elem.is_matrix() || elem.is_struct() || !elem.is_numeric_or_bool() {
                return err(line, format!("type '{ty}' is not allowed for fragment outputs"));
            }
            return Ok(());
        }
        if elem.contains_sampler() {
            return err(line, "samplers are not allowed as varyings");
        }
        if let Type::Struct(s) = &elem {
            for f in &s.fields {
                if f.ty.contains_struct() || f.ty.contains_array() {
                    return err(line, "structures used as varyings cannot contain arrays or structures");
                }
            }
            if ty.is_array() {
                return err(line, "arrays of structures are not allowed as varyings");
            }
        }
        let has_int = match &elem {
            Type::Struct(s) => s.fields.iter().any(|f| {
                let t = match &f.ty {
                    Type::Array(t, _) => (**t).clone(),
                    t => t.clone(),
                };
                t.is_integer()
            }),
            t => t.is_integer(),
        };
        if has_int && interp != Some(Interp::Flat) {
            return err(line, "integer varyings must be flat");
        }
        Ok(())
    }

    // ---- functions ----

    fn param(&mut self, p: &ast::ParamDecl) -> DResult<(Type, ParamQual, bool)> {
        let q = &p.quals;
        if q.invariant || q.interp.is_some() || q.centroid || q.has_layout {
            return err(p.line, "invalid qualifier on function parameter");
        }
        let (qual, is_const) = match q.storage {
            None | Some(StorageQual::In) => (ParamQual::In, false),
            Some(StorageQual::Const) => (ParamQual::In, true),
            Some(StorageQual::Out) => (ParamQual::Out, false),
            Some(StorageQual::InOut) => (ParamQual::InOut, false),
            Some(_) => return err(p.line, "invalid storage qualifier on function parameter"),
        };
        if matches!(p.ty.name, ast::TypeName::Struct(_)) {
            return err(p.line, "structure definitions are not allowed in parameter lists");
        }
        let base = self.type_spec(&p.ty, false)?;
        if base.is_void() {
            return err(p.line, "parameters cannot be void");
        }
        let ty = self.apply_array(&base, p.ty.array.as_ref(), p.array.as_ref(), p.line)?;
        if let Type::Array(_, 0) = ty {
            return err(p.line, "parameters cannot be unsized arrays");
        }
        if ty.contains_sampler() && qual != ParamQual::In {
            return err(p.line, "samplers cannot be out or inout parameters");
        }
        self.check_precision(&base, q.precision, p.line)?;
        Ok((ty, qual, is_const))
    }

    /// Declares (or finds) the function for a prototype. Returns its index
    /// and the resolved parameter info.
    fn function_proto(
        &mut self,
        p: &ast::FunctionProto,
        defining: bool,
    ) -> DResult<(u32, Vec<(Type, ParamQual, bool)>)> {
        let q = &p.ret.quals;
        if q.storage.is_some() || q.invariant || q.interp.is_some() || q.centroid || q.has_layout {
            return err(p.line, "invalid qualifiers on function return type");
        }
        let ret = self.type_spec(&p.ret.spec, false)?;
        if !ret.is_void() {
            self.check_precision(&ret, q.precision, p.line)?;
        } else if q.precision.is_some() {
            return err(p.line, "precision qualifier on void");
        }
        if ret.contains_sampler() {
            return err(p.line, "functions cannot return samplers");
        }
        if ret.contains_array() && !self.es3() {
            return err(p.line, "functions cannot return arrays in GLSL ES 1.00");
        }
        if let Type::Array(_, 0) = ret {
            return err(p.line, "functions cannot return unsized arrays");
        }
        self.check_name(&p.name, p.line)?;
        let ctx = self.builtin_ctx();
        let is_builtin = builtins::is_builtin_function(&p.name, &ctx);
        if is_builtin && self.es3() {
            return err(p.line, format!("'{}': cannot redefine or overload built-in functions", p.name));
        }
        let mut params = Vec::new();
        for pd in &p.params {
            params.push(self.param(pd)?);
        }
        if is_builtin {
            let tys: Vec<Type> = params.iter().map(|p| p.0.clone()).collect();
            if builtins::resolve(&p.name, &tys, &ctx).is_some() {
                return err(p.line, format!("'{}': cannot redefine built-in functions", p.name));
            }
        }
        if p.name == "main" {
            if !params.is_empty() || !ret.is_void() {
                return err(p.line, "main must be 'void main()'");
            }
        }
        match self.scopes[0].names.get(&p.name) {
            Some(Symbol::Function) | None => {}
            Some(_) => return err(p.line, format!("'{}': redefinition", p.name)),
        }
        let existing = self.overloads.get(&p.name).cloned().unwrap_or_default();
        for idx in existing {
            let f = &self.unit.functions[idx as usize];
            let same_params = f.params.len() == params.len()
                && f.params.iter().zip(&params).all(|(a, b)| a.ty == b.0);
            if !same_params {
                continue;
            }
            if f.ret != ret {
                return err(p.line, format!("'{}': overloaded functions must not differ only in return type", p.name));
            }
            let consts = self.param_consts.get(&idx).cloned().unwrap_or_default();
            let same_quals = f.params.iter().zip(&params).all(|(a, b)| a.qual == b.1)
                && consts.iter().zip(&params).all(|(c, b)| *c == b.2);
            if !same_quals {
                return err(p.line, format!("'{}': parameter qualifiers do not match the previous declaration", p.name));
            }
            if defining && f.body.is_some() {
                return err(p.line, format!("'{}': function redefinition", p.name));
            }
            if !defining && !self.es3() {
                return err(p.line, format!("'{}': function already declared", p.name));
            }
            return Ok((idx, params));
        }
        let idx = self.unit.functions.len() as u32;
        self.unit.functions.push(tir::Function {
            name: p.name.clone(),
            params: params
                .iter()
                .map(|(ty, qual, _)| Param {
                    ty: ty.clone(),
                    qual: *qual,
                    local: 0,
                })
                .collect(),
            ret,
            locals: Vec::new(),
            body: None,
            line: p.line,
        });
        self.overloads.entry(p.name.clone()).or_default().push(idx);
        self.param_consts.insert(idx, params.iter().map(|p| p.2).collect());
        self.scopes[0].names.insert(p.name.clone(), Symbol::Function);
        Ok((idx, params))
    }

    fn function_def(&mut self, f: &ast::FunctionDef) -> DResult<()> {
        let (idx, params) = self.function_proto(&f.proto, true)?;
        let ret = self.unit.functions[idx as usize].ret.clone();
        self.fctx = Some(FnCtx {
            index: idx,
            ret,
            locals: Vec::new(),
            loop_depth: 0,
            switch_depth: 0,
            loop_indices: Vec::new(),
        });
        self.push_scope();
        let r = (|| {
            let mut param_locals = Vec::new();
            for (pd, (ty, _qual, is_const)) in f.proto.params.iter().zip(&params) {
                let name = pd.name.clone().unwrap_or_default();
                let l = self.add_local(&name, ty.clone());
                param_locals.push(l);
                if let Some(n) = &pd.name {
                    self.declare(
                        n,
                        Symbol::Var {
                            var: tir::VarRef::Local(l),
                            ty: ty.clone(),
                            const_value: None,
                            readonly: *is_const,
                        },
                        pd.line,
                    )?;
                }
            }
            let nested = !self.es3();
            if nested {
                self.push_scope();
            }
            let mut body = Vec::new();
            for s in &f.body {
                body.extend(self.stmt(s)?);
            }
            if nested {
                self.pop_scope();
            }
            Ok((param_locals, body))
        })();
        self.pop_scope();
        let fctx = self.fctx.take().expect("fctx");
        let (param_locals, body) = r?;
        let func = &mut self.unit.functions[idx as usize];
        for (p, l) in func.params.iter_mut().zip(param_locals) {
            p.local = l;
        }
        func.locals = fctx.locals;
        func.body = Some(body);
        Ok(())
    }

    // ---- statements ----

    fn stmt(&mut self, s: &ast::Stmt) -> DResult<Vec<tir::Stmt>> {
        let line = stmt_line(s);
        self.depth_enter(line)?;
        let r = self.stmt_inner(s);
        self.depth_leave();
        r
    }

    fn scoped_stmt(&mut self, s: &ast::Stmt) -> DResult<Vec<tir::Stmt>> {
        self.push_scope();
        let r = self.stmt(s);
        self.pop_scope();
        r
    }

    fn bool_cond(&mut self, e: &ast::Expr) -> DResult<tir::Expr> {
        let c = self.expr(e)?;
        if c.ty != Type::BOOL {
            return err(e.line, "condition must be a scalar boolean expression");
        }
        Ok(c)
    }

    fn loop_cond(&mut self, c: &ast::Condition) -> DResult<(Vec<tir::Stmt>, tir::LoopCond)> {
        match c {
            ast::Condition::Expr(e) => Ok((Vec::new(), tir::LoopCond { decl: None, expr: self.bool_cond(e)? })),
            ast::Condition::Decl { ty, name, init, line } => {
                if ty.quals.storage.is_some() && ty.quals.storage != Some(StorageQual::Const) {
                    return err(*line, "invalid qualifier in condition");
                }
                let t = self.type_spec(&ty.spec, false)?;
                if t != Type::BOOL {
                    return err(*line, "condition must be a scalar boolean expression");
                }
                let e = self.expr(init)?;
                if e.ty != Type::BOOL {
                    return err(*line, "condition must be a scalar boolean expression");
                }
                let l = self.add_local(name, Type::BOOL);
                self.declare(
                    name,
                    Symbol::Var {
                        var: tir::VarRef::Local(l),
                        ty: Type::BOOL,
                        const_value: None,
                        readonly: false,
                    },
                    *line,
                )?;
                Ok((Vec::new(), tir::LoopCond { decl: Some(l), expr: e }))
            }
        }
    }

    fn stmt_inner(&mut self, s: &ast::Stmt) -> DResult<Vec<tir::Stmt>> {
        use tir::Stmt as S;
        Ok(match s {
            ast::Stmt::Decl(d) => self.declaration(d, false)?,
            ast::Stmt::Expr(e) => vec![S::Expr(self.expr(e)?)],
            ast::Stmt::Empty(_) => Vec::new(),
            ast::Stmt::Block(b, _) => {
                self.push_scope();
                let r = self.stmts(b);
                self.pop_scope();
                vec![S::Block(r?)]
            }
            ast::Stmt::If { cond, then, els, .. } => {
                let c = self.bool_cond(cond)?;
                let t = self.scoped_stmt(then)?;
                let e = match els {
                    Some(e) => self.scoped_stmt(e)?,
                    None => Vec::new(),
                };
                vec![S::If(c, t, e)]
            }
            ast::Stmt::While { line, .. } | ast::Stmt::DoWhile { line, .. } if self.appendix_a() => {
                return err(*line, "while and do-while loops are not allowed (ESSL 1.00 Appendix A)");
            }
            ast::Stmt::While { cond, body, .. } => {
                self.push_scope();
                let r = (|| {
                    let (_, c) = self.loop_cond(cond)?;
                    let b = self.loop_body(body)?;
                    Ok(vec![S::Loop {
                        kind: tir::LoopKind::While,
                        init: Vec::new(),
                        cond: Some(c),
                        step: None,
                        body: b,
                    }])
                })();
                self.pop_scope();
                r?
            }
            ast::Stmt::DoWhile { body, cond, .. } => {
                self.push_scope();
                let b = self.loop_body(body);
                self.pop_scope();
                let b = b?;
                let c = self.bool_cond(cond)?;
                vec![S::Loop {
                    kind: tir::LoopKind::DoWhile,
                    init: Vec::new(),
                    cond: Some(tir::LoopCond { decl: None, expr: c }),
                    step: None,
                    body: b,
                }]
            }
            ast::Stmt::For { init, cond, step, body, line } => {
                self.push_scope();
                let r = (|| {
                    let i = self.stmt(init)?;
                    let c = match cond {
                        Some(c) => Some(self.loop_cond(c)?.1),
                        None => None,
                    };
                    let st = match step {
                        Some(e) => Some(self.expr(e)?),
                        None => None,
                    };
                    let index = if self.appendix_a() {
                        Some(self.check_appendix_a_for(&i, c.as_ref(), st.as_ref(), *line)?)
                    } else {
                        None
                    };
                    if let (Some(l), Some(f)) = (index, self.fctx.as_mut()) {
                        f.loop_indices.push(l);
                    }
                    let b = self.loop_body(body);
                    if let (Some(_), Some(f)) = (index, self.fctx.as_mut()) {
                        f.loop_indices.pop();
                    }
                    let b = b?;
                    Ok(vec![S::Loop {
                        kind: tir::LoopKind::For,
                        init: i,
                        cond: c,
                        step: st,
                        body: b,
                    }])
                })();
                self.pop_scope();
                r?
            }
            ast::Stmt::Switch { expr, body, line } => self.switch(expr, body, *line)?,
            ast::Stmt::Case(_, line) | ast::Stmt::Default(line) => {
                return err(*line, "case labels are only allowed inside switch statements")
            }
            ast::Stmt::Continue(line) => {
                if self.fctx.as_ref().is_none_or(|f| f.loop_depth == 0) {
                    return err(*line, "continue statement outside of a loop");
                }
                vec![S::Continue]
            }
            ast::Stmt::Break(line) => {
                if self.fctx.as_ref().is_none_or(|f| f.loop_depth == 0 && f.switch_depth == 0) {
                    return err(*line, "break statement outside of a loop or switch");
                }
                vec![S::Break]
            }
            ast::Stmt::Discard(line) => {
                if self.stage() != Stage::Fragment {
                    return err(*line, "discard is only allowed in fragment shaders");
                }
                vec![S::Discard]
            }
            ast::Stmt::Return(e, line) => {
                let ret = self.fctx.as_ref().map(|f| f.ret.clone()).unwrap_or(Type::Void);
                match e {
                    None => {
                        if !ret.is_void() {
                            return err(*line, "non-void function must return a value");
                        }
                        vec![S::Return(None)]
                    }
                    Some(e) => {
                        let v = self.expr(e)?;
                        if ret.is_void() {
                            return err(*line, "void function cannot return a value");
                        }
                        if v.ty != ret {
                            return err(
                                *line,
                                format!("return type mismatch: expected '{ret}', got '{}'", v.ty),
                            );
                        }
                        vec![S::Return(Some(v))]
                    }
                }
            }
        })
    }

    fn stmts(&mut self, b: &[ast::Stmt]) -> DResult<Vec<tir::Stmt>> {
        let mut out = Vec::new();
        for s in b {
            out.extend(self.stmt(s)?);
        }
        Ok(out)
    }

    /// Loop bodies share the scope of the loop header.
    fn loop_body(&mut self, body: &ast::Stmt) -> DResult<Vec<tir::Stmt>> {
        if let Some(f) = self.fctx.as_mut() {
            f.loop_depth += 1;
        }
        let r = match body {
            ast::Stmt::Block(b, _) => self.stmts(b),
            s => self.stmt(s),
        };
        if let Some(f) = self.fctx.as_mut() {
            f.loop_depth -= 1;
        }
        r
    }

    fn switch(&mut self, expr: &ast::Expr, body: &[ast::Stmt], line: Line) -> DResult<Vec<tir::Stmt>> {
        let e = self.expr(expr)?;
        if !matches!(e.ty, Type::Scalar(Scalar::Int | Scalar::Uint)) {
            return err(line, "switch expression must be a scalar integer");
        }
        if let Some(f) = self.fctx.as_mut() {
            f.switch_depth += 1;
        }
        self.push_scope();
        let r = (|| {
            let mut cases: Vec<tir::SwitchCase> = Vec::new();
            let mut seen: Vec<Option<i64>> = Vec::new();
            for s in body {
                match s {
                    ast::Stmt::Case(ce, l) => {
                        let c = self.expr(ce)?;
                        let v = match (&c.kind, &c.ty) {
                            (tir::ExprKind::Const(v), t) if *t == e.ty => v.first().map(|s| s.as_i64()),
                            (tir::ExprKind::Const(_), _) => {
                                return err(*l, "case label type does not match the switch expression")
                            }
                            _ => None,
                        };
                        let Some(v) = v else {
                            return err(*l, "case label must be a constant integer expression");
                        };
                        if seen.contains(&Some(v)) {
                            return err(*l, "duplicate case label");
                        }
                        seen.push(Some(v));
                        cases.push(tir::SwitchCase { label: Some(v), body: Vec::new() });
                    }
                    ast::Stmt::Default(l) => {
                        if seen.contains(&None) {
                            return err(*l, "duplicate default label");
                        }
                        seen.push(None);
                        cases.push(tir::SwitchCase { label: None, body: Vec::new() });
                    }
                    s => {
                        let Some(last) = cases.last_mut() else {
                            return err(stmt_line(s), "statement before the first case label in switch");
                        };
                        let _ = last;
                        let st = self.stmt(s)?;
                        cases.last_mut().expect("case").body.extend(st);
                    }
                }
            }
            if let Some(ast::Stmt::Case(_, l) | ast::Stmt::Default(l)) = body.last() {
                return err(*l, "a case label must be followed by a statement");
            }
            Ok(vec![tir::Stmt::Switch(e, cases)])
        })();
        self.pop_scope();
        if let Some(f) = self.fctx.as_mut() {
            f.switch_depth -= 1;
        }
        r
    }
}

pub(crate) fn stmt_line(s: &ast::Stmt) -> Line {
    match s {
        ast::Stmt::Decl(d) => match d {
            ast::Declaration::Vars { line, .. }
            | ast::Declaration::Precision { line, .. }
            | ast::Declaration::Block { line, .. }
            | ast::Declaration::Invariant { line, .. }
            | ast::Declaration::DefaultLayout { line, .. } => *line,
            ast::Declaration::Prototype(p) => p.line,
        },
        ast::Stmt::Expr(e) => e.line,
        ast::Stmt::Empty(l)
        | ast::Stmt::Block(_, l)
        | ast::Stmt::Case(_, l)
        | ast::Stmt::Default(l)
        | ast::Stmt::Continue(l)
        | ast::Stmt::Break(l)
        | ast::Stmt::Return(_, l)
        | ast::Stmt::Discard(l) => *l,
        ast::Stmt::If { line, .. }
        | ast::Stmt::Switch { line, .. }
        | ast::Stmt::While { line, .. }
        | ast::Stmt::DoWhile { line, .. }
        | ast::Stmt::For { line, .. } => *line,
    }
}

pub(crate) fn visit_expr(e: &tir::Expr, f: &mut dyn FnMut(&tir::Expr)) {
    use tir::ExprKind as K;
    f(e);
    match &e.kind {
        K::Const(_) | K::Var(_) => {}
        K::Unary(_, a) | K::Field(a, _) | K::Swizzle(a, _) => visit_expr(a, f),
        K::IncDec { expr, .. } => visit_expr(expr, f),
        K::Binary(_, a, b) | K::Logical(_, a, b) | K::Assign(_, a, b) | K::Comma(a, b) | K::Index(a, b) => {
            visit_expr(a, f);
            visit_expr(b, f);
        }
        K::Ternary(a, b, c) => {
            visit_expr(a, f);
            visit_expr(b, f);
            visit_expr(c, f);
        }
        K::Call(_, args) | K::Builtin(_, args) | K::Construct(args) => {
            for a in args {
                visit_expr(a, f);
            }
        }
    }
}

pub(crate) fn visit_stmt_exprs(s: &tir::Stmt, f: &mut dyn FnMut(&tir::Expr)) {
    use tir::Stmt as S;
    match s {
        S::Expr(e) => visit_expr(e, f),
        S::Local(_, Some(e)) => visit_expr(e, f),
        S::Local(_, None) | S::Break | S::Continue | S::Discard | S::Return(None) => {}
        S::Block(b) => b.iter().for_each(|s| visit_stmt_exprs(s, f)),
        S::If(c, a, b) => {
            visit_expr(c, f);
            a.iter().for_each(|s| visit_stmt_exprs(s, f));
            b.iter().for_each(|s| visit_stmt_exprs(s, f));
        }
        S::Loop { init, cond, step, body, .. } => {
            init.iter().for_each(|s| visit_stmt_exprs(s, f));
            if let Some(c) = cond {
                visit_expr(&c.expr, f);
            }
            if let Some(s) = step {
                visit_expr(s, f);
            }
            body.iter().for_each(|s| visit_stmt_exprs(s, f));
        }
        S::Switch(e, cases) => {
            visit_expr(e, f);
            for c in cases {
                c.body.iter().for_each(|s| visit_stmt_exprs(s, f));
            }
        }
        S::Return(Some(e)) => visit_expr(e, f),
    }
}

fn collect_calls_stmt(s: &tir::Stmt, out: &mut Vec<u32>) {
    visit_stmt_exprs(s, &mut |e| {
        if let tir::ExprKind::Call(f, _) = e.kind {
            out.push(f);
        }
    });
}

fn visit_vars_stmt(s: &tir::Stmt, f: &mut dyn FnMut(tir::VarRef)) {
    visit_stmt_exprs(s, &mut |e| {
        if let tir::ExprKind::Var(v) = e.kind {
            f(v);
        }
    });
}

fn visit_vars_expr(e: &tir::Expr, f: &mut dyn FnMut(tir::VarRef)) {
    visit_expr(e, &mut |e| {
        if let tir::ExprKind::Var(v) = e.kind {
            f(v);
        }
    });
}

pub fn check(
    stage: Stage,
    pp: &Preprocessed,
    tu: &ast::TranslationUnit,
    opts: &CompileOptions,
) -> DResult<(TypedUnit, String)> {
    let mut c = Checker::new(stage, pp, opts);
    c.translation_unit(tu)?;
    Ok((c.unit, c.warnings))
}

/// Replaces `if` statements with constant conditions by the taken branch, so
/// that variables only referenced in dead branches are not active.
fn prune_constant_ifs(stmts: &mut Vec<tir::Stmt>) {
    for s in stmts.iter_mut() {
        match s {
            tir::Stmt::If(c, a, b) => {
                prune_constant_ifs(a);
                prune_constant_ifs(b);
                if let tir::ExprKind::Const(v) = &c.kind {
                    if let Some(k) = v.first() {
                        let taken = if k.as_bool() { std::mem::take(a) } else { std::mem::take(b) };
                        *s = tir::Stmt::Block(taken);
                    }
                }
            }
            tir::Stmt::Block(b) => prune_constant_ifs(b),
            tir::Stmt::Loop { init, body, .. } => {
                prune_constant_ifs(init);
                prune_constant_ifs(body);
            }
            tir::Stmt::Switch(_, cases) => {
                for c in cases {
                    prune_constant_ifs(&mut c.body);
                }
            }
            _ => {}
        }
    }
}
