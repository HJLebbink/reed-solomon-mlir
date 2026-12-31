//! The list of kernels of a target without generated machine code, which is empty.

use crate::machine::KernelSet;
use crate::options::IsaSet;

pub(crate) static SETS: [&KernelSet; 0] = [];

pub(crate) fn cpu() -> IsaSet {
    IsaSet::default()
}

/// The tables of machine code of the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    Auto,
}

impl Table {
    pub const ALL: [Table; 0] = [];

    pub fn ready(self) -> bool {
        true
    }
}
