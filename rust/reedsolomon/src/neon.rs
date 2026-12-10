//! The kernel that runs the generated NEON machine code of the two arm64 dispatch tables.
//!
//! The two sibling files that `cargo xtask lower` wrote hold that machine code, from the one run of LLVM that
//! wrote the Go assembly, so nothing here builds anything at build time. The module `machine` picks and runs
//! the kernels of a coding. arm64 has no masked tail kernel, so the portable kernel codes the bytes a block loop
//! leaves below its last whole pass.

use crate::machine::{Dispatch, Kernels};
use crate::Kernel;

pub use crate::machine::{KernelFn, Pair, Ran, Row, SliceHeader};

// Each generated file imports the types of its rows, its pairs and its shard headers in one line. Its
// machine code stands in `global_asm!`, which the `unsafe_code` lint of the crate rejects, so these modules
// allow it.
#[path = "neon_nosha3.rs"]
#[allow(unsafe_code)]
mod neon_nosha3;
#[path = "neon_sha3.rs"]
#[allow(unsafe_code)]
mod neon_sha3;

/// The name of the SHA3 table.
pub const NAME_SHA3: &str = "neon";

/// The name of the table of a core without SHA3.
pub const NAME_NO_SHA3: &str = "nosha3";

/// The vector length, in bytes, that the kernels build a nibble block at. A shuffle works on the two halves of
/// its operand separately, so the block repeats each 16-byte table.
const NEON_VECTOR: usize = 32;

/// The table of a CPU with SHA3, whose kernels use the ternary XOR of that extension.
static SHA3: Kernels = Kernels {
    name: NAME_SHA3,
    rows: &neon_sha3::ROWS,
    pairs: &neon_sha3::PAIRS,
    nibble: NEON_VECTOR,
};

/// The table of a core without SHA3, whose kernels use binary XOR where the SHA3 table uses `eor3`.
static NO_SHA3: Kernels = Kernels {
    name: NAME_NO_SHA3,
    rows: &neon_nosha3::ROWS,
    pairs: &neon_nosha3::PAIRS,
    nibble: NEON_VECTOR,
};

/// The table of machine code a [`NeonKernel`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// The table of the CPU the kernel runs on. [`NeonKernel::pinned`] reads it once.
    Auto,
    /// The SHA3 table, whatever the running CPU has.
    Sha3,
    /// The table of a core without SHA3, whatever the running CPU has.
    NoSha3,
}

impl Table {
    /// Whether the CPU can run this table. Every arm64 core runs the table without SHA3, and [`Table::Auto`]
    /// picks a table the CPU runs.
    pub fn ready(self) -> bool {
        match self {
            Table::Sha3 => have_sha3(),
            Table::Auto | Table::NoSha3 => true,
        }
    }
}

/// Whether the CPU has the SHA3 extension, whose `eor3` the SHA3 table needs.
fn have_sha3() -> bool {
    std::arch::is_aarch64_feature_detected!("sha3")
}

/// The table `table` names, settled against the CPU where `table` is [`Table::Auto`].
fn of(table: Table) -> &'static Kernels {
    match table {
        Table::Auto if have_sha3() => &SHA3,
        Table::Auto => &NO_SHA3,
        Table::Sha3 => &SHA3,
        Table::NoSha3 => &NO_SHA3,
    }
}

/// The rows of one table, in the order of preference. The crate tests walk them, and they may change in any
/// release.
#[doc(hidden)]
pub fn rows(table: Table) -> &'static [Row] {
    of(table).rows
}

/// The kernel pairs of the grid of one table. The crate tests walk them, and they may change in any release.
#[doc(hidden)]
pub fn pairs(table: Table) -> &'static [Pair] {
    of(table).pairs
}

/// The kernel that runs the machine code `cargo xtask lower` wrote for the two NEON dispatch tables of arm64.
///
/// The coefficient argument of a coding holds 64 bytes per coefficient. A storage server rebuilds the same
/// matrix for every block of an object, so a plan is kept once its coding is seen, as the Go package does.
pub struct NeonKernel {
    dispatch: Dispatch,
}

impl NeonKernel {
    /// Builds the kernel of the running CPU: the SHA3 table where the CPU has that extension.
    pub fn new() -> Self {
        Self::pinned(Table::Auto)
    }

    /// Builds the kernel that runs one table, which is how a test runs the table of a core without SHA3 on a
    /// CPU that has it. The feature is read once here, so no call reads it per block.
    ///
    /// # Panics
    ///
    /// When the CPU cannot run the table, which [`Table::ready`] reports.
    pub fn pinned(table: Table) -> Self {
        assert!(table.ready(), "the CPU cannot run the {table:?} table");
        Self {
            dispatch: Dispatch::new(vec![of(table)]),
        }
    }

    /// The name of the table this kernel runs, which is also the name [`Kernel::name`] reports.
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
    /// When `row` is not a row of the table this kernel runs, or the call does not match `row`.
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
    /// When `pair` is not a pair of the table this kernel runs, or the call does not match `pair`.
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
