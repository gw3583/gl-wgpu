//! GLSL ES 1.00 and 3.00 frontend and linker lowering to naga IR.
//!
//! Pipeline: [`preprocessor`] -> [`parser`] -> [`sema`] -> [`passes`] ->
//! [`link`] -> [`lower`]. See `docs/design.md`.

use std::fmt;

mod ast;
mod builtins;
mod constant;
mod diag;
mod layout;
mod options;
mod reflect;
mod sema_expr;
mod tir;
mod types;

pub mod link;
pub mod lower;
pub mod parser;
pub mod passes;
pub mod preprocessor;
pub mod sema;
#[cfg(test)]
mod feature_tests;

pub use options::{
    BuiltinLimits, CompileOptions, Extension, ExtensionSet, LinkLimits, LinkOptions, SpecMode,
    TransformFeedbackMode, TransformFeedbackSpec,
};
pub use reflect::{
    Attribute, BufferBinding, FragmentOutput, IntegerSamplerParams, InternalInputs, DEPTH_SIGN_CONSTANT, GlType, LinkedProgram, PointVariant, ResourceBinding, SamplerDim,
    SamplerInfo, SamplerSlot, ScalarKind, StageMask, TfBuffer, TfVariant, TransformFeedbackVarying, Uniform,
    UniformBlock, UniformBlockMember, UniformStorage,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Fragment,
}

/// The `#version` a shader was compiled as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ShaderVersion {
    Es100,
    Es300,
}

/// Result of a successful `glCompileShader`. Opaque to the API layer apart
/// from the accessors.
#[derive(Clone, Debug)]
pub struct CompiledShader {
    stage: Stage,
    version: ShaderVersion,
    info_log: String,
    unit: sema::TypedUnit,
}

impl CompiledShader {
    pub fn stage(&self) -> Stage {
        self.stage
    }

    pub fn version(&self) -> ShaderVersion {
        self.version
    }

    /// Warnings; empty when there are none.
    pub fn info_log(&self) -> &str {
        &self.info_log
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError {
    pub info_log: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkError {
    pub info_log: String,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.info_log)
    }
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.info_log)
    }
}

impl std::error::Error for CompileError {}
impl std::error::Error for LinkError {}

/// `glCompileShader`.
pub fn compile(
    stage: Stage,
    source: &str,
    opts: &CompileOptions,
) -> Result<CompiledShader, CompileError> {
    let run = || -> Result<CompiledShader, diag::Diag> {
        let pp = preprocessor::preprocess(source, stage, opts)?;
        let tu = parser::parse(&pp.tokens, pp.version, pp.enabled, opts.mode)?;
        let (unit, warnings) = sema::check(stage, &pp, &tu, opts)?;
        let unit = passes::run(unit);
        Ok(CompiledShader {
            stage,
            version: pp.version,
            info_log: warnings,
            unit,
        })
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok(s)) => Ok(s),
        Ok(Err(d)) => Err(CompileError {
            info_log: format!("{d}\n"),
        }),
        Err(_) => Err(CompileError {
            info_log: "ERROR: 0:0: internal compiler error\n".to_string(),
        }),
    }
}

/// `glLinkProgram` for one vertex and one fragment shader.
pub fn link(
    vs: &CompiledShader,
    fs: &CompiledShader,
    opts: &LinkOptions,
) -> Result<LinkedProgram, LinkError> {
    let run = || link::link(&vs.unit, &fs.unit, opts);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok((mut p, warnings))) => {
            p.info_log = warnings;
            Ok(p)
        }
        Ok(Err(e)) => Err(LinkError {
            info_log: format!("ERROR: {e}\n"),
        }),
        Err(_) => Err(LinkError {
            info_log: "ERROR: internal linker error\n".to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_errors_name_lines() {
        let err = compile(Stage::Vertex, "void main() {\n  x = 1;\n}", &CompileOptions::default()).unwrap_err();
        assert!(err.info_log.contains("0:2:"), "{}", err.info_log);
    }

    #[test]
    fn extension_set() {
        let mut set = ExtensionSet::empty();
        set.insert(Extension::ExtFragDepth);
        assert!(set.contains(Extension::ExtFragDepth));
        assert!(!set.contains(Extension::ExtDrawBuffers));
        assert_eq!(
            Extension::from_name("GL_EXT_frag_depth"),
            Some(Extension::ExtFragDepth)
        );
        assert_eq!(ExtensionSet::all().iter().count(), Extension::ALL.len());
    }

    #[test]
    fn gl_type_queries() {
        assert_eq!(GlType::FloatMat3x2.shape(), Some((3, 2)));
        assert_eq!(GlType::FloatVec4.gl_enum(), 0x8B52);
        assert!(GlType::IntSampler2DArray.is_sampler());
        assert!(!GlType::FloatMat2.is_sampler());
    }
}
