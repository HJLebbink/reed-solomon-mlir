//! The generated kernels of arm64.
//!
//! The sibling files that `cargo xtask lower` wrote hold their machine code, from the one run of LLVM that wrote the
//! Go assembly, so nothing here builds anything at build time. The modules `machine` and `machine_leo` pick and run
//! the kernels. arm64 has no masked tail kernel, so the portable kernel codes the bytes a block loop leaves below its
//! last whole pass.

use crate::constant::Form;
use crate::machine::{KernelSet, sve_bytes};
use crate::machine_leo::{FieldKernels, Fours, LeopardKernels};
use crate::options::IsaSet;

pub use crate::machine::{
    KernelFn, MachineKernel as NeonKernel, Pair, Ran, Row, SliceHeader, pairs, rows,
};

// The generated files hold naked functions, whose bodies are machine code. The `unsafe_code` lint of the crate
// rejects such functions, so these modules allow it. The kernels keep the names that they have in the Go package.
#[path = "neon_leo.rs"]
#[allow(unsafe_code, non_snake_case)]
mod neon_leo;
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
mod neon_xor;

/// The name of the table of a CPU whose SVE registers hold 256 bits.
pub const NAME_SVE256: &str = "sve256";

/// The name of the SHA3 table.
pub const NAME_SHA3: &str = "neon";

/// The name of the table of a core without SHA3.
pub const NAME_NO_SHA3: &str = "nosha3";

/// The form of a coefficient. The block holds each 16-byte nibble table twice. An SVE kernel loads both copies, and a
/// NEON kernel loads one.
const NIBBLES: Form = Form::Nibbles(32);

/// The bytes an SVE register holds on every CPU that may run the SVE kernels.
const SVE_VECTOR: usize = 32;

/// The kernels of the three targets of arm64 in the order of preference, which is the order of [`Table::ALL`].
///
/// On GF(2^16) no target runs the butterflies of four buffers, which were slower than those of two buffers on shards
/// of 4096 bytes. `go/leopard16_kernel_arm64.go` describes the measurement.
pub(crate) static SETS: [KernelSet; 3] = [
    // The coefficient-bit rows of this table are those of the SHA3 table, so it needs NEON too. A grouped coding runs
    // the pairs of the SHA3 table.
    KernelSet {
        name: NAME_SVE256,
        rows: &neon_sve256::ROWS,
        pairs: &[],
        form: NIBBLES,
        needs: IsaSet::NEON.with(IsaSet::SVE),
        leopard: None,
    },
    // The kernels use the ternary XOR of SHA3.
    KernelSet {
        name: NAME_SHA3,
        rows: &neon_sha3::ROWS,
        pairs: &neon_sha3::PAIRS,
        form: NIBBLES,
        needs: IsaSet::NEON,
        leopard: Some(LeopardKernels {
            bytes: 64,
            add: (64, neon_xor::xorNeon_into_16_u4),
            gf8: FieldKernels {
                ifft: neon_leo::leoNeon_ifftDIT28_16_u2,
                fft: neon_leo::leoNeon_fftDIT28_16_u2,
                four: Some(Fours {
                    ifft: neon_leo::leoNeon_ifftDIT48_16_u2,
                    ifft_no12: neon_leo::leoNeon_ifftDIT48No12_16_u2,
                    fft: neon_leo::leoNeon_fftDIT48_16_u2,
                    fft_no12: neon_leo::leoNeon_fftDIT48No12_16_u2,
                }),
                multiply: None,
            },
            gf16: FieldKernels {
                ifft: neon_leo::leoNeon_ifftDIT2_16_u2,
                fft: neon_leo::leoNeon_fftDIT2_16_u2,
                four: None,
                multiply: Some([
                    neon_leo::leoNeon_mulgf16_16_u2,
                    neon_leo::leoNeon_mulgf16Xor_16_u2,
                ]),
            },
        }),
    },
    // The kernels use binary XOR where those of the SHA3 table use `eor3`.
    KernelSet {
        name: NAME_NO_SHA3,
        rows: &neon_nosha3::ROWS,
        pairs: &neon_nosha3::PAIRS,
        form: NIBBLES,
        needs: IsaSet::NEON,
        leopard: Some(LeopardKernels {
            bytes: 64,
            add: (64, neon_xor::xorNeon_into_16_u4),
            gf8: FieldKernels {
                ifft: neon_leo::leoNeonNoSHA3_ifftDIT28_16_u2,
                fft: neon_leo::leoNeonNoSHA3_fftDIT28_16_u2,
                four: Some(Fours {
                    ifft: neon_leo::leoNeonNoSHA3_ifftDIT48_16_u2,
                    ifft_no12: neon_leo::leoNeonNoSHA3_ifftDIT48No12_16_u2,
                    fft: neon_leo::leoNeonNoSHA3_fftDIT48_16_u2,
                    fft_no12: neon_leo::leoNeonNoSHA3_fftDIT48No12_16_u2,
                }),
                multiply: None,
            },
            gf16: FieldKernels {
                ifft: neon_leo::leoNeonNoSHA3_ifftDIT2_16_u2,
                fft: neon_leo::leoNeonNoSHA3_fftDIT2_16_u2,
                four: None,
                multiply: Some([
                    neon_leo::leoNeonNoSHA3_mulgf16_16_u2,
                    neon_leo::leoNeonNoSHA3_mulgf16Xor_16_u2,
                ]),
            },
        }),
    },
];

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
    ///
    /// An SVE kernel steps 32 bytes per register. On registers of another length it would code wrong bytes
    /// without a fault, so the length is part of the check.
    pub fn ready(self) -> bool {
        match self {
            Table::Sve256 => have_sha3() && sve_bytes() == SVE_VECTOR,
            Table::Sha3 => have_sha3(),
            Table::Auto | Table::NoSha3 => true,
        }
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
