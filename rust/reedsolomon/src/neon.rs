//! The generated kernels of arm64.
//!
//! The sibling files that `cargo xtask lower` wrote hold their machine code, from the one run of LLVM that wrote the
//! Go assembly, so nothing here builds anything at build time. The modules `machine` and `machine_leo` pick and run
//! the kernels. arm64 has no masked tail kernel, so the portable kernel codes the bytes a block loop leaves below its
//! last whole pass.

use crate::machine::{self, KernelSet, sve_bytes};
use crate::options::IsaSet;

pub use crate::machine::MachineKernel as NeonKernel;

// The generated files hold naked functions, whose bodies are machine code. The `unsafe_code` lint of the crate
// rejects such functions, so these modules allow it. The kernels keep the names that they have in the Go package.
#[path = "neon_leo.rs"]
#[allow(unsafe_code, non_snake_case)]
mod leo;
#[path = "neon_nosha3.rs"]
#[allow(unsafe_code, non_snake_case)]
mod neon_nosha3;
#[path = "neon_sha3.rs"]
#[allow(unsafe_code, non_snake_case)]
mod neon_sha3;
#[path = "neon_sve256.rs"]
#[allow(unsafe_code, non_snake_case)]
mod neon_sve256;
#[path = "neon_xor.rs"]
#[allow(unsafe_code, non_snake_case)]
mod xor;

/// The name of the table of a CPU whose SVE registers hold 256 bits.
pub const NAME_SVE256: &str = "sve256";

/// The name of the SHA3 table.
pub const NAME_SHA3: &str = "neon";

/// The name of the table of a core without SHA3.
pub const NAME_NO_SHA3: &str = "nosha3";

/// The bytes an SVE register holds on every CPU that may run the SVE kernels.
const SVE_VECTOR: usize = 32;

/// The kernels of the three targets of arm64 in the order of preference, which is the order of [`Table::ALL`]. A
/// grouped coding of the SVE table runs the pairs of the SHA3 table.
pub(crate) static SETS: [&KernelSet; 3] = [&neon_sve256::SET, &neon_sha3::SET, &neon_nosha3::SET];

/// The instruction sets of the CPU. An SVE kernel steps 32 bytes per register. On registers of another length it would
/// code wrong bytes without a fault, so the length is part of the check.
pub(crate) fn cpu() -> IsaSet {
    IsaSet::from([
        (true, IsaSet::NEON),
        (sve_bytes() == SVE_VECTOR, IsaSet::SVE),
        (have_sha3(), IsaSet::SHA3),
    ])
}

/// The table of machine code a [`NeonKernel`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// The tables of the running CPU, in the order of preference that [`Table::ready`] reports.
    Auto,
    /// The table of SVE registers of 256 bits, whatever the running CPU has.
    Sve256,
    /// The SHA3 table, whatever the running CPU has.
    Sha3,
    /// The table of a core without SHA3, whatever the running CPU has.
    NoSha3,
}

impl Table {
    /// The three tables of arm64 in the order of preference, which a coding walks and a test names.
    pub const ALL: [Table; 3] = [Table::Sve256, Table::Sha3, Table::NoSha3];

    /// Whether the CPU can run this table. Every arm64 core runs the table without SHA3, and [`Table::Auto`]
    /// picks tables the CPU runs.
    pub fn ready(self) -> bool {
        self == Table::Auto || machine::ready(self)
    }
}

/// Whether the CPU has the SHA3 extension, whose `eor3` the SHA3 table needs.
fn have_sha3() -> bool {
    std::arch::is_aarch64_feature_detected!("sha3")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taking an instruction set away leaves exactly the tables that are built without it, in their order. A
    /// codec without NEON runs the portable kernel.
    #[test]
    fn a_table_that_needs_a_set_taken_away_is_skipped() {
        let names = |isa_off| NeonKernel::allowed(isa_off).table_names();
        let ready = names(IsaSet::default());
        let mut without_sve = ready.clone();
        without_sve.retain(|&name| name != NAME_SVE256);
        assert_eq!(names(IsaSet::SVE), without_sve);
        assert_eq!(names(IsaSet::NEON), [""; 0]);
        assert_eq!(names(IsaSet::AVX2.with(IsaSet::AVX512)), ready);
        assert_eq!(NeonKernel::allowed(IsaSet::NEON).table_name(), "table");
    }

    /// The SVE table stands at the head of the order exactly where the CPU has SHA3 and registers of 32 bytes.
    #[test]
    fn the_register_length_decides_over_the_sve_table() {
        let bytes = sve_bytes();
        eprintln!(
            "SVE registers of {bytes} bytes, SHA3 {}: the head table is {}",
            have_sha3(),
            NeonKernel::new().table_name()
        );
        assert_eq!(
            bytes != 0,
            std::arch::is_aarch64_feature_detected!("sve"),
            "a CPU with SVE has registers of at least 16 bytes"
        );
        assert_eq!(
            NeonKernel::new().table_name() == NAME_SVE256,
            bytes == SVE_VECTOR && have_sha3()
        );
    }
}
