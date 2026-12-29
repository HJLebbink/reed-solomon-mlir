//! The kernel that runs the generated machine code of the three dispatch tables of arm64.
//!
//! The three sibling files that `cargo xtask lower` wrote hold that machine code, from the one run of LLVM that
//! wrote the Go assembly, so nothing here builds anything at build time. The module `machine` picks and runs
//! the kernels of a coding. A coding walks the tables the CPU runs in the order of the Go package. arm64 has
//! no masked tail kernel, so the portable kernel codes the bytes a block loop leaves below its last whole pass.

use crate::machine::{multiply_one, sve_bytes, Dispatch, Kernels};
use crate::machine_leo::{Form, Fours, LeoKernels, Multiply};
use crate::machine_xor::XorKernels;
use crate::options::IsaSet;
use crate::Kernel;

pub use crate::machine::{KernelFn, Pair, Ran, Row, SliceHeader};

// The machine code of each generated file stands in `global_asm!`, which the `unsafe_code` lint of the crate
// rejects, so these modules allow it.
#[path = "neon_leo.rs"]
#[allow(unsafe_code)]
mod neon_leo;
#[path = "neon_nosha3.rs"]
#[allow(unsafe_code)]
mod neon_nosha3;
#[path = "neon_sha3.rs"]
#[allow(unsafe_code)]
mod neon_sha3;
#[path = "neon_sve256.rs"]
#[allow(unsafe_code)]
mod neon_sve256;
#[path = "neon_xor.rs"]
#[allow(unsafe_code)]
mod neon_xor;

/// The name of the table of a CPU whose SVE registers hold 256 bits.
pub const NAME_SVE256: &str = "sve256";

/// The name of the SHA3 table.
pub const NAME_SHA3: &str = "neon";

/// The name of the table of a core without SHA3.
pub const NAME_NO_SHA3: &str = "nosha3";

/// The vector length, in bytes, that the kernels build a nibble block at. The block holds each 16-byte table
/// twice. An SVE kernel loads both copies, and a NEON kernel loads one.
const NIBBLE_VECTOR: usize = 32;

/// The bytes an SVE register holds on every CPU that may run the SVE kernels.
const SVE_VECTOR: usize = 32;

/// The table of a CPU with SHA3 and SVE registers of 256 bits. Its coefficient-bit rows are those of the SHA3
/// table, so it needs NEON too. It holds no pairs: a grouped coding runs the pairs of the SHA3 table.
static SVE256: Kernels = Kernels {
    name: NAME_SVE256,
    rows: &neon_sve256::ROWS,
    pairs: &[],
    nibble: NIBBLE_VECTOR,
    needs: IsaSet::NEON.with(IsaSet::SVE),
};

/// The table of a CPU with SHA3, whose kernels use the ternary XOR of that extension.
static SHA3: Kernels = Kernels {
    name: NAME_SHA3,
    rows: &neon_sha3::ROWS,
    pairs: &neon_sha3::PAIRS,
    nibble: NIBBLE_VECTOR,
    needs: IsaSet::NEON,
};

/// The table of a core without SHA3, whose kernels use binary XOR where the SHA3 table uses `eor3`.
static NO_SHA3: Kernels = Kernels {
    name: NAME_NO_SHA3,
    rows: &neon_nosha3::ROWS,
    pairs: &neon_nosha3::PAIRS,
    nibble: NIBBLE_VECTOR,
    needs: IsaSet::NEON,
};

/// The binary XOR kernels of arm64. The sum of two buffers is one XOR, so the set needs no SHA3.
pub(crate) static XOR: [XorKernels; 1] = [XorKernels {
    name: "xorNeon",
    bytes: 64,
    needs: IsaSet::NEON,
    ready: || true,
    into: neon_xor::xorNeon_into_16_u4,
}];

/// The Leopard kernels of GF(2^8), in the order of preference. The first set uses the ternary XOR of SHA3.
pub(crate) static LEO8: [LeoKernels; 2] = [
    LeoKernels {
        name: "leoNeon",
        bytes: 64,
        needs: IsaSet::NEON,
        ready: have_sha3,
        form: Form::Nibbles,
        parts: 1,
        ifft: neon_leo::leoNeon_ifftDIT28_16_u2,
        fft: neon_leo::leoNeon_fftDIT28_16_u2,
        four: Some(Fours {
            ifft: neon_leo::leoNeon_ifftDIT48_16_u2,
            ifft_no12: neon_leo::leoNeon_ifftDIT48No12_16_u2,
            fft: neon_leo::leoNeon_fftDIT48_16_u2,
            fft_no12: neon_leo::leoNeon_fftDIT48No12_16_u2,
        }),
        multiply: Multiply::Table(|constant, input, output| {
            multiply_one(&SHA3, constant, input, output)
        }),
        multiply_add: None,
    },
    LeoKernels {
        name: "leoNeonNoSHA3",
        bytes: 64,
        needs: IsaSet::NEON,
        ready: || true,
        form: Form::Nibbles,
        parts: 1,
        ifft: neon_leo::leoNeonNoSHA3_ifftDIT28_16_u2,
        fft: neon_leo::leoNeonNoSHA3_fftDIT28_16_u2,
        four: Some(Fours {
            ifft: neon_leo::leoNeonNoSHA3_ifftDIT48_16_u2,
            ifft_no12: neon_leo::leoNeonNoSHA3_ifftDIT48No12_16_u2,
            fft: neon_leo::leoNeonNoSHA3_fftDIT48_16_u2,
            fft_no12: neon_leo::leoNeonNoSHA3_fftDIT48No12_16_u2,
        }),
        multiply: Multiply::Table(|constant, input, output| {
            multiply_one(&NO_SHA3, constant, input, output)
        }),
        multiply_add: None,
    },
];

/// The Leopard kernels of GF(2^16), in the order of preference. Neither set runs the butterflies of four buffers,
/// which were slower than those of two buffers on shards of 4096 bytes. `go/leopard16_kernel_arm64.go` describes
/// the measurement.
pub(crate) static LEO16: [LeoKernels; 2] = [
    LeoKernels {
        name: "leoNeon",
        bytes: 64,
        needs: IsaSet::NEON,
        ready: have_sha3,
        form: Form::Nibbles,
        parts: 4,
        ifft: neon_leo::leoNeon_ifftDIT2_16_u2,
        fft: neon_leo::leoNeon_fftDIT2_16_u2,
        four: None,
        multiply: Multiply::Own(neon_leo::leoNeon_mulgf16_16_u2),
        multiply_add: Some(neon_leo::leoNeon_mulgf16Xor_16_u2),
    },
    LeoKernels {
        name: "leoNeonNoSHA3",
        bytes: 64,
        needs: IsaSet::NEON,
        ready: || true,
        form: Form::Nibbles,
        parts: 4,
        ifft: neon_leo::leoNeonNoSHA3_ifftDIT2_16_u2,
        fft: neon_leo::leoNeonNoSHA3_fftDIT2_16_u2,
        four: None,
        multiply: Multiply::Own(neon_leo::leoNeonNoSHA3_mulgf16_16_u2),
        multiply_add: Some(neon_leo::leoNeonNoSHA3_mulgf16Xor_16_u2),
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

    /// The table this names. For [`Table::Auto`] it is the head of the order the CPU allows.
    fn kernels(self) -> &'static Kernels {
        match self {
            Table::Auto => tables(Table::Auto)[0],
            Table::Sve256 => &SVE256,
            Table::Sha3 => &SHA3,
            Table::NoSha3 => &NO_SHA3,
        }
    }
}

/// Whether the CPU has the SHA3 extension, whose `eor3` the SHA3 table needs.
fn have_sha3() -> bool {
    std::arch::is_aarch64_feature_detected!("sha3")
}

/// The tables a coding walks from the table `head` on: those of the order of preference that the CPU runs.
/// [`Table::Auto`] starts at the head of the order.
fn tables(head: Table) -> Vec<&'static Kernels> {
    Table::ALL
        .into_iter()
        .skip_while(|&table| head != Table::Auto && table != head)
        .filter(|table| table.ready())
        .map(Table::kernels)
        .collect()
}

/// The rows of one table, in the order of preference. The crate tests walk them, and they may change in any
/// release.
#[doc(hidden)]
pub fn rows(table: Table) -> &'static [Row] {
    table.kernels().rows
}

/// The kernel pairs of the grid of one table. The crate tests walk them, and they may change in any release.
#[doc(hidden)]
pub fn pairs(table: Table) -> &'static [Pair] {
    table.kernels().pairs
}

/// The kernel that runs the machine code `cargo xtask lower` wrote for the three dispatch tables of arm64.
///
/// The coefficient argument of a coding holds 64 bytes per coefficient. A storage server rebuilds the same
/// matrix for every block of an object, so a plan is kept once its coding is seen, as the Go package does.
pub struct NeonKernel {
    dispatch: Dispatch,
}

impl NeonKernel {
    /// Builds the kernel of the running CPU: the tables whose features the CPU has, in the order of preference.
    pub fn new() -> Self {
        Self::allowed(IsaSet::default())
    }

    /// Builds the kernel of the running CPU without the tables that need an instruction set of `isa_off`. Where
    /// none is left, the portable kernel codes every call.
    pub(crate) fn allowed(isa_off: IsaSet) -> Self {
        let mut tables = tables(Table::Auto);
        tables.retain(|kernels| !kernels.needs.meets(isa_off));
        Self {
            dispatch: Dispatch::new(tables),
        }
    }

    /// Builds the kernel that puts one table at the head of the order. A test uses this to run the table of a
    /// core without SHA3 on a CPU that has it. The features are read once here, so no call reads them per
    /// block.
    ///
    /// # Panics
    ///
    /// When the CPU cannot run the table, which [`Table::ready`] reports.
    pub fn pinned(table: Table) -> Self {
        assert!(table.ready(), "the CPU cannot run the {table:?} table");
        Self {
            dispatch: Dispatch::new(tables(table)),
        }
    }

    /// The name of the head table, which is also the name [`Kernel::name`] reports. A kernel whose tables were
    /// all taken away reports the name of the portable kernel.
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
    /// picks the build that writes the outputs over the build that binary XORs into them. The bytes below the
    /// last whole pass go to the portable kernel. The crate tests use it, and it may change in any release.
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

impl Default for NeonKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for NeonKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NeonKernel")
            .field("tables", &self.dispatch.table_names())
            .finish()
    }
}

impl Kernel for NeonKernel {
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
    /// codec without NEON runs the portable kernel.
    #[test]
    fn a_table_that_needs_a_set_taken_away_is_skipped() {
        let names = |isa_off| NeonKernel::allowed(isa_off).dispatch.table_names();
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
