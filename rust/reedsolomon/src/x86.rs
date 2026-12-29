//! The kernel that runs the generated machine code of the four dispatch tables of amd64.
//!
//! The four sibling files that `cargo xtask lower` wrote hold that machine code. Those files come from
//! the one run of LLVM that wrote the Go assembly, so nothing here builds anything at build time. The
//! module `machine` picks and runs the kernels of a coding. A coding walks the tables the CPU runs in
//! the order of the Go package.

use crate::machine::{multiply_one, Dispatch, Kernels};
use crate::machine_leo::{Form, Fours, LeoKernels, Multiply};
use crate::machine_xor::XorKernels;
use crate::options::IsaSet;
use crate::Kernel;

pub use crate::machine::{KernelFn, Pair, Ran, Row, SliceHeader};

// The machine code of each generated file stands in `global_asm!`, which the `unsafe_code` lint of the crate
// rejects, so these modules allow it.
#[path = "x86_avx2.rs"]
#[allow(unsafe_code)]
mod avx2;
#[path = "x86_avx512bw.rs"]
#[allow(unsafe_code)]
mod avx512bw;
#[path = "x86_gfni256.rs"]
#[allow(unsafe_code)]
mod gfni256;
#[path = "x86_gfni512.rs"]
#[allow(unsafe_code)]
mod gfni512;
#[path = "x86_leo.rs"]
#[allow(unsafe_code)]
mod leo;
#[path = "x86_xor.rs"]
#[allow(unsafe_code)]
mod xor;

/// The name of the GFNI table on 512-bit vectors.
pub const NAME_GFNI512: &str = "gfni512";

/// The name of the GFNI table on 256-bit vectors.
pub const NAME_GFNI256: &str = "gfni256";

/// The name of the AVX-512BW table.
pub const NAME_AVX512BW: &str = "avx512bw";

/// The name of the AVX2 table.
pub const NAME_AVX2: &str = "avx2";

// The instruction sets that the kernels of each target are built with. Every set of kernels of a target names
// the constant of that target. AVX2 brings the vector registers that all four targets run on.
const GFNI512_NEEDS: IsaSet = IsaSet::GFNI512.with(AVX512_NEEDS);
const GFNI256_NEEDS: IsaSet = IsaSet::GFNI256.with(AVX2_NEEDS);
const AVX512_NEEDS: IsaSet = IsaSet::AVX512.with(AVX2_NEEDS);
const AVX2_NEEDS: IsaSet = IsaSet::AVX2;

/// The GFNI table on 512-bit vectors, whose kernels run the affine transform on the widest vectors of the
/// target.
static GFNI512: Kernels = Kernels {
    name: NAME_GFNI512,
    rows: &gfni512::ROWS,
    pairs: &gfni512::PAIRS,
    nibble: 0,
    needs: GFNI512_NEEDS,
};

/// The GFNI table on 256-bit vectors.
static GFNI256: Kernels = Kernels {
    name: NAME_GFNI256,
    rows: &gfni256::ROWS,
    pairs: &gfni256::PAIRS,
    nibble: 0,
    needs: GFNI256_NEEDS,
};

/// The table of a CPU with AVX-512BW and no GFNI, whose kernels look each nibble up in one vector-wide table.
/// The target holds no grid, so a grouped coding of it runs the pairs of the AVX2 table.
static AVX512BW: Kernels = Kernels {
    name: NAME_AVX512BW,
    rows: &avx512bw::ROWS,
    pairs: &[],
    nibble: AVX512BW_VECTOR,
    needs: AVX512_NEEDS,
};

/// The table of a CPU with AVX2 and nothing wider, whose kernels look each nibble up in one vector-wide table.
static AVX2: Kernels = Kernels {
    name: NAME_AVX2,
    rows: &avx2::ROWS,
    pairs: &avx2::PAIRS,
    nibble: AVX2_VECTOR,
    needs: AVX2_NEEDS,
};

/// The vector length, in bytes, of the AVX2 target. The block of one coefficient holds each 16-byte nibble table
/// twice.
const AVX2_VECTOR: usize = 32;

/// The vector length, in bytes, of the AVX-512BW target. A data vector is twice an AVX2 one, so a nibble table
/// has to sit in every 16-byte copy of the half of the block it is looked up in.
const AVX512BW_VECTOR: usize = 64;

/// The binary XOR kernels of amd64, in the order of preference. A sum multiplies nothing, so GFNI brings no set
/// of its own.
pub(crate) static XOR: [XorKernels; 2] = [
    XorKernels {
        name: "xorAvx512",
        bytes: 64,
        needs: AVX512_NEEDS,
        ready: || Table::Avx512Bw.ready(),
        into: xor::xorAvx512_into_64_u1,
    },
    XorKernels {
        name: "xorAvx2",
        bytes: 128,
        needs: AVX2_NEEDS,
        ready: || Table::Avx2.ready(),
        into: xor::xorAvx2_into_32_u4,
    },
];

/// The Leopard kernels of GF(2^8), in the order of preference.
pub(crate) static LEO8: [LeoKernels; 3] = [
    LeoKernels {
        name: "leoGFNI",
        bytes: 128,
        needs: GFNI512_NEEDS,
        ready: || Table::Gfni512.ready(),
        form: Form::Matrix,
        parts: 1,
        ifft: leo::leoGFNI_ifftDIT28_64_u1,
        fft: leo::leoGFNI_fftDIT28_64_u1,
        four: Some(Fours {
            ifft: leo::leoGFNI_ifftDIT48_64_u1,
            ifft_no12: leo::leoGFNI_ifftDIT48No12_64_u1,
            fft: leo::leoGFNI_fftDIT48_64_u1,
            fft_no12: leo::leoGFNI_fftDIT48No12_64_u1,
        }),
        multiply: Multiply::Table(|constant, input, output| {
            multiply_one(&GFNI512, constant, input, output)
        }),
        multiply_add: None,
    },
    LeoKernels {
        name: "leoGFNI256",
        bytes: 64,
        needs: GFNI256_NEEDS,
        ready: || Table::Gfni256.ready(),
        form: Form::Matrix,
        parts: 1,
        ifft: leo::leoGFNI256_ifftDIT28_32_u1,
        fft: leo::leoGFNI256_fftDIT28_32_u1,
        four: Some(Fours {
            ifft: leo::leoGFNI256_ifftDIT48_32_u1,
            ifft_no12: leo::leoGFNI256_ifftDIT48No12_32_u1,
            fft: leo::leoGFNI256_fftDIT48_32_u1,
            fft_no12: leo::leoGFNI256_fftDIT48No12_32_u1,
        }),
        multiply: Multiply::Table(|constant, input, output| {
            multiply_one(&GFNI256, constant, input, output)
        }),
        multiply_add: None,
    },
    LeoKernels {
        name: "leoAvx2",
        bytes: 64,
        needs: AVX2_NEEDS,
        ready: || Table::Avx2.ready(),
        form: Form::Nibbles,
        parts: 1,
        ifft: leo::leoAvx2_ifftDIT28_32_u1,
        fft: leo::leoAvx2_fftDIT28_32_u1,
        four: Some(Fours {
            ifft: leo::leoAvx2_ifftDIT48_32_u1,
            ifft_no12: leo::leoAvx2_ifftDIT48No12_32_u1,
            fft: leo::leoAvx2_fftDIT48_32_u1,
            fft_no12: leo::leoAvx2_fftDIT48No12_32_u1,
        }),
        multiply: Multiply::Table(|constant, input, output| {
            multiply_one(&AVX2, constant, input, output)
        }),
        multiply_add: None,
    },
];

/// The Leopard kernels of GF(2^16), in the order of preference. Only the 512-bit set runs the butterflies of four
/// buffers. On the 256-bit registers they were slower than those of two buffers on shards of 4096 bytes, which
/// `go/leopard16_kernel_amd64.go` describes.
pub(crate) static LEO16: [LeoKernels; 3] = [
    LeoKernels {
        name: "leoGFNI",
        bytes: 128,
        needs: GFNI512_NEEDS,
        ready: || Table::Gfni512.ready(),
        form: Form::Matrix,
        parts: 4,
        ifft: leo::leoGFNI_ifftDIT2_64_u1,
        fft: leo::leoGFNI_fftDIT2_64_u1,
        four: Some(Fours {
            ifft: leo::leoGFNI_ifftDIT4_64_u1,
            ifft_no12: leo::leoGFNI_ifftDIT4No12_64_u1,
            fft: leo::leoGFNI_fftDIT4_64_u1,
            fft_no12: leo::leoGFNI_fftDIT4No12_64_u1,
        }),
        multiply: Multiply::Own(leo::leoGFNI_mulgf16_64_u1),
        multiply_add: Some(leo::leoGFNI_mulgf16Xor_64_u1),
    },
    LeoKernels {
        name: "leoGFNI256",
        bytes: 64,
        needs: GFNI256_NEEDS,
        ready: || Table::Gfni256.ready(),
        form: Form::Matrix,
        parts: 4,
        ifft: leo::leoGFNI256_ifftDIT2_32_u1,
        fft: leo::leoGFNI256_fftDIT2_32_u1,
        four: None,
        multiply: Multiply::Own(leo::leoGFNI256_mulgf16_32_u1),
        multiply_add: Some(leo::leoGFNI256_mulgf16Xor_32_u1),
    },
    LeoKernels {
        name: "leoAvx2",
        bytes: 64,
        needs: AVX2_NEEDS,
        ready: || Table::Avx2.ready(),
        form: Form::Nibbles,
        parts: 4,
        ifft: leo::leoAvx2_ifftDIT2_32_u1,
        fft: leo::leoAvx2_fftDIT2_32_u1,
        four: None,
        multiply: Multiply::Own(leo::leoAvx2_mulgf16_32_u1),
        multiply_add: Some(leo::leoAvx2_mulgf16Xor_32_u1),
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

    /// The table this names. For [`Table::Auto`] it is the head of the order the CPU allows, and `None` where the
    /// CPU runs none of the four tables.
    fn kernels(self) -> Option<&'static Kernels> {
        match self {
            Table::Auto => ready_tables().first().copied(),
            Table::Gfni512 => Some(&GFNI512),
            Table::Gfni256 => Some(&GFNI256),
            Table::Avx512Bw => Some(&AVX512BW),
            Table::Avx2 => Some(&AVX2),
        }
    }

    /// Where this table stands in the order of [`Table::ALL`].
    fn index(self) -> usize {
        match self {
            Table::Auto => 0,
            Table::Gfni512 => 0,
            Table::Gfni256 => 1,
            Table::Avx512Bw => 2,
            Table::Avx2 => 3,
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

/// The tables the CPU runs, in the order of preference.
fn ready_tables() -> Vec<&'static Kernels> {
    tables(None)
}

/// The tables a coding walks: the table a test pins to the head, then the later tables whose features the CPU
/// has. `None` is the choice of an unpinned call, which is the head of the order the CPU allows.
fn tables(pinned: Option<Table>) -> Vec<&'static Kernels> {
    // The list is built once per kernel and holds at most four tables.
    let mut list = Vec::with_capacity(Table::ALL.len());
    let from = match pinned {
        Some(table) => {
            list.extend(table.kernels());
            table.index() + 1
        }
        None => 0,
    };
    for &table in &Table::ALL[from..] {
        if table.ready() {
            list.extend(table.kernels());
        }
    }
    list
}

/// The rows of one table, in the order of preference. The crate tests walk them, and they may change in any
/// release.
#[doc(hidden)]
pub fn rows(table: Table) -> &'static [Row] {
    table.kernels().map_or(&[], |kernels| kernels.rows)
}

/// The kernel pairs of the grid of one table. The crate tests walk them, and they may change in any release.
#[doc(hidden)]
pub fn pairs(table: Table) -> &'static [Pair] {
    table.kernels().map_or(&[], |kernels| kernels.pairs)
}

/// The kernel that runs the machine code `cargo xtask lower` wrote for the four dispatch tables of amd64.
///
/// The coefficient argument holds one word per coefficient of a GFNI shape, and 64 or 128 bytes per coefficient
/// of a nibble shape. A storage server rebuilds the same matrix for every block of an object, so a plan is kept
/// once its coding is seen, as the Go package does.
pub struct X86Kernel {
    dispatch: Dispatch,
}

impl X86Kernel {
    /// Builds the kernel of the running CPU: the tables whose features the CPU has, widest first.
    pub fn new() -> Self {
        Self::allowed(IsaSet::default())
    }

    /// Builds the kernel of the running CPU without the tables that need an instruction set of `isa_off`. Where
    /// none is left, the portable kernel codes every call.
    pub(crate) fn allowed(isa_off: IsaSet) -> Self {
        let mut tables = ready_tables();
        tables.retain(|kernels| !kernels.needs.meets(isa_off));
        Self {
            dispatch: Dispatch::new(tables),
        }
    }

    /// Builds the kernel that puts one table at the head of the order. A test uses this to run the
    /// table of a narrower target on a CPU with wider ones. The features are read once here, so no
    /// call reads them per block.
    ///
    /// # Panics
    ///
    /// When the CPU cannot run the table, which [`Table::ready`] reports.
    pub fn pinned(table: Table) -> Self {
        assert!(
            table == Table::Auto || table.ready(),
            "the CPU cannot run the {table:?} table"
        );
        Self {
            dispatch: Dispatch::new(tables((table != Table::Auto).then_some(table))),
        }
    }

    /// The name of the head table, which is also the name [`Kernel::name`] reports. A CPU with none of the four
    /// tables reports the name of the portable kernel.
    pub fn table_name(&self) -> &'static str {
        self.dispatch.name()
    }

    /// The name of the kernels a coding of these coefficients runs, or `None` where the coding runs the portable
    /// kernel. The crate tests use it, and it may change in any release.
    #[doc(hidden)]
    pub fn plan_name(
        &self,
        coefs: &[u8],
        inputs: usize,
        outputs: usize,
        clear: bool,
    ) -> Option<String> {
        self.dispatch.plan_name(coefs, inputs, outputs, clear)
    }

    /// Codes the whole call with one row, which is how a test runs a row that an earlier row of the same shape
    /// would cover. `row` comes from [`rows`], and `coefs` holds `inputs.len()` coefficients per output. `clear`
    /// picks the build that writes the outputs over the build that binary XORs into them. The crate tests use it,
    /// and it may change in any release.
    ///
    /// # Panics
    ///
    /// When `row` is not a row of a table this kernel walks, or the call does not match `row`.
    #[doc(hidden)]
    pub fn code_row(
        &self,
        row: &Row,
        coefs: &[u8],
        inputs: &[&[u8]],
        outputs: &mut [&mut [u8]],
        clear: bool,
    ) -> Ran {
        self.dispatch.code_row(row, coefs, inputs, outputs, clear)
    }

    /// Codes the whole call with one kernel pair, which is how a test runs a pair that the grouping of a shape
    /// would pick another build for. `pair` comes from [`pairs`], and `coefs` holds the coefficients of the whole
    /// shape. The crate tests use it, and it may change in any release.
    ///
    /// # Panics
    ///
    /// When `pair` is not a pair of a table this kernel walks, or the call does not match `pair`.
    #[doc(hidden)]
    pub fn code_pair(
        &self,
        pair: &Pair,
        coefs: &[u8],
        inputs: &[&[u8]],
        outputs: &mut [&mut [u8]],
        clear: bool,
    ) -> Ran {
        self.dispatch.code_pair(pair, coefs, inputs, outputs, clear)
    }
}

impl Default for X86Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for X86Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("X86Kernel")
            .field("tables", &self.dispatch.table_names())
            .finish()
    }
}

impl Kernel for X86Kernel {
    fn name(&self) -> &'static str {
        self.dispatch.name()
    }

    fn code(&self, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], clear: bool) {
        self.dispatch.code(coefs, inputs, outputs, clear);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taking an instruction set away leaves exactly the tables that are built without it, in their order. A
    /// codec without AVX2 runs the portable kernel.
    #[test]
    fn a_table_that_needs_a_set_taken_away_is_skipped() {
        let names = |isa_off| X86Kernel::allowed(isa_off).dispatch.table_names();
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
