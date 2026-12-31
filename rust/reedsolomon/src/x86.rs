//! The generated kernels of amd64.
//!
//! The sibling files that `cargo xtask lower` wrote hold their machine code. Those files come from the one run of
//! LLVM that wrote the Go assembly, so nothing here builds anything at build time. The modules `machine` and
//! `machine_leo` pick and run the kernels.

use crate::machine::{self, KernelSet};
use crate::options::IsaSet;

pub use crate::machine::MachineKernel as X86Kernel;

// The generated files hold naked functions, whose bodies are machine code. The `unsafe_code` lint of the crate
// rejects such functions, so these modules allow it. The kernels keep the names that they have in the Go package.
#[path = "x86_avx2.rs"]
#[allow(unsafe_code, non_snake_case)]
mod avx2;
#[path = "x86_avx512bw.rs"]
#[allow(unsafe_code, non_snake_case)]
mod avx512bw;
#[path = "x86_gfni256.rs"]
#[allow(unsafe_code, non_snake_case)]
mod gfni256;
#[path = "x86_gfni512.rs"]
#[allow(unsafe_code, non_snake_case)]
mod gfni512;
#[path = "x86_leo.rs"]
#[allow(unsafe_code, non_snake_case)]
mod leo;
#[path = "x86_xor.rs"]
#[allow(unsafe_code, non_snake_case)]
mod xor;

/// The name of the GFNI table on 512-bit vectors.
pub const NAME_GFNI512: &str = "gfni512";

/// The name of the GFNI table on 256-bit vectors.
pub const NAME_GFNI256: &str = "gfni256";

/// The name of the AVX-512BW table.
pub const NAME_AVX512BW: &str = "avx512bw";

/// The name of the AVX2 table.
pub const NAME_AVX2: &str = "avx2";

/// The kernels of the four targets of amd64 in the order of preference, which is the order of [`Table::ALL`].
pub(crate) static SETS: [&KernelSet; 4] =
    [&gfni512::SET, &gfni256::SET, &avx512bw::SET, &avx2::SET];

/// The instruction sets of the CPU whose register state the operating system keeps. `AVX512` stands for AVX-512 F, BW
/// and VL, and for BMI1 and BMI2, which the masked tails run. `detectCPU` of the Go package asks for the same.
pub(crate) fn cpu() -> IsaSet {
    use std::arch::is_x86_feature_detected as has;
    let gfni = has!("gfni");
    let avx512 =
        has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("bmi1") && has!("bmi2");
    IsaSet::from([
        (has!("avx2"), IsaSet::AVX2),
        (gfni, IsaSet::GFNI256),
        (avx512, IsaSet::AVX512),
        (gfni && has!("avx512dq"), IsaSet::GFNI512),
    ])
}

/// The table of machine code that an [`X86Kernel`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// The tables of the running CPU, in the order of preference that [`Table::ready`] reports.
    Auto,
    /// The GFNI table on 512-bit vectors, whatever the running CPU has.
    Gfni512,
    /// The GFNI table on 256-bit vectors, whatever the running CPU has.
    Gfni256,
    /// The AVX-512BW table, whatever the running CPU has.
    Avx512Bw,
    /// The AVX2 table, whatever the running CPU has.
    Avx2,
}

impl Table {
    /// The four tables of amd64 in the order of preference, which a coding walks and a test names.
    pub const ALL: [Table; 4] = [Table::Gfni512, Table::Gfni256, Table::Avx512Bw, Table::Avx2];

    /// Whether the CPU has the features the kernels of this table are built with, and the operating system keeps
    /// the register state those features need. [`Table::Auto`] answers false.
    pub fn ready(self) -> bool {
        machine::ready(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taking an instruction set away leaves exactly the tables that are built without it, in their order. A
    /// codec without AVX2 runs the portable kernel.
    #[test]
    fn a_table_that_needs_a_set_taken_away_is_skipped() {
        let names = |isa_off| X86Kernel::allowed(isa_off).table_names();
        let ready = names(IsaSet::default());
        for (isa_off, gone) in [
            (IsaSet::GFNI512, &[NAME_GFNI512][..]),
            (IsaSet::GFNI256, &[NAME_GFNI256]),
            (IsaSet::AVX512, &[NAME_GFNI512, NAME_AVX512BW]),
            (IsaSet::AVX2, &ready),
            (IsaSet::NEON.with(IsaSet::SVE), &[]),
        ] {
            let mut left = ready.clone();
            left.retain(|name| !gone.contains(name));
            assert_eq!(names(isa_off), left, "{isa_off:?} taken away");
        }
        assert_eq!(X86Kernel::allowed(IsaSet::AVX2).table_name(), "table");
    }
}
