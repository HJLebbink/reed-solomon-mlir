//! The kernel that runs the generated machine code of the four dispatch tables of amd64.
//!
//! The four sibling files that `cargo xtask lower` wrote hold that machine code. Those files come from
//! the one run of LLVM that wrote the Go assembly, so nothing here builds anything at build time. The
//! module `machine` picks and runs the kernels of a coding. A coding walks the tables the CPU runs in
//! the order of the Go package.

use crate::machine::{Dispatch, Kernels};
use crate::Kernel;

pub use crate::machine::{KernelFn, Pair, Ran, Row, SliceHeader};

// Each generated file imports the types of its rows, its pairs and its shard headers in one line. Its
// machine code stands in `global_asm!`, which the `unsafe_code` lint of the crate rejects, so these modules
// allow it.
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

/// The name of the GFNI table on 512-bit vectors.
pub const NAME_GFNI512: &str = "gfni512";

/// The name of the GFNI table on 256-bit vectors.
pub const NAME_GFNI256: &str = "gfni256";

/// The name of the AVX-512BW table.
pub const NAME_AVX512BW: &str = "avx512bw";

/// The name of the AVX2 table.
pub const NAME_AVX2: &str = "avx2";

/// The GFNI table on 512-bit vectors, whose kernels run the affine transform on the widest vectors of the
/// target.
static GFNI512: Kernels = Kernels {
    name: NAME_GFNI512,
    rows: &gfni512::ROWS,
    pairs: &gfni512::PAIRS,
    nibble: 0,
};

/// The GFNI table on 256-bit vectors.
static GFNI256: Kernels = Kernels {
    name: NAME_GFNI256,
    rows: &gfni256::ROWS,
    pairs: &gfni256::PAIRS,
    nibble: 0,
};

/// The table of a CPU with AVX-512BW and no GFNI, whose kernels look each nibble up in one vector-wide table.
/// The target holds no grid, so a grouped coding of it runs the pairs of the AVX2 table.
static AVX512BW: Kernels = Kernels {
    name: NAME_AVX512BW,
    rows: &avx512bw::ROWS,
    pairs: &[],
    nibble: AVX512BW_VECTOR,
};

/// The table of a CPU with AVX2 and nothing wider, whose kernels look each nibble up in one vector-wide table.
static AVX2: Kernels = Kernels {
    name: NAME_AVX2,
    rows: &avx2::ROWS,
    pairs: &avx2::PAIRS,
    nibble: AVX2_VECTOR,
};

/// The vector length, in bytes, of the AVX2 target. The block of one coefficient holds each 16-byte nibble table
/// twice.
const AVX2_VECTOR: usize = 32;

/// The vector length, in bytes, of the AVX-512BW target. A data vector is twice an AVX2 one, so a nibble table
/// has to sit in every 16-byte copy of the half of the block it is looked up in.
const AVX512BW_VECTOR: usize = 64;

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
        Self::pinned(Table::Auto)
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
