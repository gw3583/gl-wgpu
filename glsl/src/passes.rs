//! Typed IR to typed IR transforms between semantic analysis and lowering.
//! Empty in the prototype; WebGL hardening passes would go here.

use crate::tir::TypedUnit;

/// A transform over one shader's typed IR. Passes run in order after
/// semantic analysis and before linking; each must preserve the IR's typing.
pub trait Pass {
    fn name(&self) -> &'static str;
    fn run(&self, unit: TypedUnit) -> TypedUnit;
}

/// The passes run on every compiled shader. Empty: this is the extension
/// point for loop limiting, index clamping and variable initialisation.
pub fn default_passes() -> Vec<Box<dyn Pass>> {
    Vec::new()
}

pub fn run(mut unit: TypedUnit) -> TypedUnit {
    for p in default_passes() {
        unit = p.run(unit);
    }
    unit
}
