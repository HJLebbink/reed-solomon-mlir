//! The generated kernels of amd64.
//!
//! The sibling files that `cargo xtask lower` wrote hold their machine code. Those files come from the one run of
//! LLVM that wrote the Go assembly, so nothing here builds anything at build time. The modules `machine` and
//! `machine_leo` pick and run the kernels.

use crate::constant::Form;
use crate::machine::KernelSet;
use crate::machine_leo::{FieldKernels, Fours, LeopardKernels};
use crate::options::IsaSet;

pub use crate::machine::{
    KernelFn, MachineKernel as X86Kernel, Pair, Ran, Row, SliceHeader, pairs, rows,
};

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

/// The kernels of the four targets of amd64 in the order of preference, which is the order of [`Table::ALL`]. AVX2
/// brings the vector registers that all four targets run on.
///
/// On GF(2^16) only the 512-bit target runs the butterflies of four buffers. On the 256-bit registers they were
/// slower than those of two buffers on shards of 4096 bytes, which `go/leopard16_kernel_amd64.go` describes.
pub(crate) static SETS: [KernelSet; 4] = [
    // The affine transform on the widest vectors.
    KernelSet {
        name: NAME_GFNI512,
        rows: &gfni512::ROWS,
        pairs: &gfni512::PAIRS,
        form: Form::Matrix,
        needs: IsaSet::GFNI512.with(IsaSet::AVX512).with(IsaSet::AVX2),
        leopard: Some(LeopardKernels {
            bytes: 128,
            add: (64, xor::xorAvx512_into_64_u1),
            gf8: FieldKernels {
                ifft: leo::leoGFNI_ifftDIT28_64_u1,
                fft: leo::leoGFNI_fftDIT28_64_u1,
                four: Some(Fours {
                    ifft: leo::leoGFNI_ifftDIT48_64_u1,
                    ifft_no12: leo::leoGFNI_ifftDIT48No12_64_u1,
                    fft: leo::leoGFNI_fftDIT48_64_u1,
                    fft_no12: leo::leoGFNI_fftDIT48No12_64_u1,
                }),
                multiply: None,
            },
            gf16: FieldKernels {
                ifft: leo::leoGFNI_ifftDIT2_64_u1,
                fft: leo::leoGFNI_fftDIT2_64_u1,
                four: Some(Fours {
                    ifft: leo::leoGFNI_ifftDIT4_64_u1,
                    ifft_no12: leo::leoGFNI_ifftDIT4No12_64_u1,
                    fft: leo::leoGFNI_fftDIT4_64_u1,
                    fft_no12: leo::leoGFNI_fftDIT4No12_64_u1,
                }),
                multiply: Some([leo::leoGFNI_mulgf16_64_u1, leo::leoGFNI_mulgf16Xor_64_u1]),
            },
        }),
    },
    KernelSet {
        name: NAME_GFNI256,
        rows: &gfni256::ROWS,
        pairs: &gfni256::PAIRS,
        form: Form::Matrix,
        needs: IsaSet::GFNI256.with(IsaSet::AVX2),
        leopard: Some(LeopardKernels {
            bytes: 64,
            add: (128, xor::xorAvx2_into_32_u4),
            gf8: FieldKernels {
                ifft: leo::leoGFNI256_ifftDIT28_32_u1,
                fft: leo::leoGFNI256_fftDIT28_32_u1,
                four: Some(Fours {
                    ifft: leo::leoGFNI256_ifftDIT48_32_u1,
                    ifft_no12: leo::leoGFNI256_ifftDIT48No12_32_u1,
                    fft: leo::leoGFNI256_fftDIT48_32_u1,
                    fft_no12: leo::leoGFNI256_fftDIT48No12_32_u1,
                }),
                multiply: None,
            },
            gf16: FieldKernels {
                ifft: leo::leoGFNI256_ifftDIT2_32_u1,
                fft: leo::leoGFNI256_fftDIT2_32_u1,
                four: None,
                multiply: Some([
                    leo::leoGFNI256_mulgf16_32_u1,
                    leo::leoGFNI256_mulgf16Xor_32_u1,
                ]),
            },
        }),
    },
    // A CPU with AVX-512BW and no GFNI. A grouped coding of this table runs the pairs of the AVX2 table. A nibble
    // table sits in every 16-byte copy of the half of the block it is looked up in.
    KernelSet {
        name: NAME_AVX512BW,
        rows: &avx512bw::ROWS,
        pairs: &[],
        form: Form::Nibbles(64),
        needs: IsaSet::AVX512.with(IsaSet::AVX2),
        leopard: None,
    },
    KernelSet {
        name: NAME_AVX2,
        rows: &avx2::ROWS,
        pairs: &avx2::PAIRS,
        form: Form::Nibbles(32),
        needs: IsaSet::AVX2,
        leopard: Some(LeopardKernels {
            bytes: 64,
            add: (128, xor::xorAvx2_into_32_u4),
            gf8: FieldKernels {
                ifft: leo::leoAvx2_ifftDIT28_32_u1,
                fft: leo::leoAvx2_fftDIT28_32_u1,
                four: Some(Fours {
                    ifft: leo::leoAvx2_ifftDIT48_32_u1,
                    ifft_no12: leo::leoAvx2_ifftDIT48No12_32_u1,
                    fft: leo::leoAvx2_fftDIT48_32_u1,
                    fft_no12: leo::leoAvx2_fftDIT48No12_32_u1,
                }),
                multiply: None,
            },
            gf16: FieldKernels {
                ifft: leo::leoAvx2_ifftDIT2_32_u1,
                fft: leo::leoAvx2_fftDIT2_32_u1,
                four: None,
                multiply: Some([leo::leoAvx2_mulgf16_32_u1, leo::leoAvx2_mulgf16Xor_32_u1]),
            },
        }),
    },
];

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
    /// the register state those features need. The gate of every table starts with AVX2, because the vector
    /// registers of all four targets are the AVX ones. The two AVX-512 tables also ask for AVX-512 F, BW and VL,
    /// and for BMI1 and BMI2, which their masked tails run. The 512-bit GFNI table asks for DQ on top. Both
    /// GFNI tables ask for the affine transform. [`Table::Auto`] answers false.
    pub fn ready(self) -> bool {
        match self {
            Table::Auto => false,
            Table::Gfni512 => {
                have_avx2()
                    && have_gfni()
                    && have_avx512bw()
                    && have_avx512dq()
                    && have_bmi1_and_bmi2()
            }
            Table::Gfni256 => have_avx2() && have_gfni(),
            Table::Avx512Bw => have_avx2() && have_avx512bw() && have_bmi1_and_bmi2(),
            Table::Avx2 => have_avx2(),
        }
    }
}

/// Whether the CPU has AVX2 and the operating system keeps the vector register state, which every table asks for.
fn have_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// Whether the CPU has the affine transform of GFNI, which covers both vector widths of that family.
fn have_gfni() -> bool {
    std::arch::is_x86_feature_detected!("gfni")
}

/// Whether the CPU has AVX-512 F, BW and VL and keeps the AVX-512 register state. Both AVX-512 tables ask for
/// this triple.
fn have_avx512bw() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

/// Whether the CPU has the AVX-512 doubleword and quadword forms, which the widest table asks for on top.
fn have_avx512dq() -> bool {
    std::arch::is_x86_feature_detected!("avx512dq")
}

/// Whether the CPU has BMI1 and BMI2, the two sets of scalar bit manipulation that the masked tails of the two
/// AVX-512 tables run. `detectCPU` of the Go package asks for the same two.
fn have_bmi1_and_bmi2() -> bool {
    std::arch::is_x86_feature_detected!("bmi1") && std::arch::is_x86_feature_detected!("bmi2")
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
