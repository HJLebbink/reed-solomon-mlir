//! Stands in for `x86` and `neon` on a target without machine code.

use crate::machine::KernelSet;
use crate::options::IsaSet;

pub(crate) static SETS: [&KernelSet; 0] = [];

pub(crate) fn cpu() -> IsaSet {
    IsaSet::default()
}
