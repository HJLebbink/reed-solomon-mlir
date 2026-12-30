//! The kernel that runs the generated machine code of the dispatch tables.
//!
//! The module `arch` is `neon` on arm64 and `x86` on x86-64. It lists the kernels of its architecture, one
//! [`KernelSet`] per target. On every other target the list is empty, and the portable kernel codes every call.
//!
//! A coding picks kernels the way `gf256KernelOf` of the Go package does. The tables stand in the order of
//! preference, and a coding walks them. Within a table the first row of the shape whose coefficients the
//! coding may run wins. Where the table holds no such row the shape goes to the kernel pairs of the grid of
//! that table, in groups of at most ten inputs and ten outputs. A table whose own grid holds no pair is
//! skipped, so a grouped coding of the AVX-512BW table reaches the pairs of the AVX2 table.
//!
//! The two families differ in the coefficient argument. A GFNI kernel reads one 8-byte affine matrix word per
//! coefficient. A kernel without GFNI reads the two nibble tables of a coefficient as one block of twice the
//! vector length of its target. The table names which of the two its kernels read, so a plan never hands the
//! argument of one family to the other.
//!
//! The rows of the two AVX-512 tables also have a masked build of their shape, the masked tail. It codes the
//! bytes a block loop leaves below its last whole pass and touches no byte above the count it is given. Where
//! a plan has no masked tail, the portable kernel codes those bytes.
//!
//! The kernels of arm64 and of x86-64 take the same five arguments and differ only in the calling
//! convention, which [`KernelFn`] names. A build holds the tables of one architecture only.

// Only this module and `machine_leo` call the generated machine code, so only they allow the `unsafe` the crate
// denies. Every `unsafe` block names the invariant its call rests on.
#![allow(unsafe_code)]

use crate::Kernel;
use crate::arch::{SETS, Table};
use crate::cache::Cache;
use crate::constant::Form;
use crate::gf256::MUL_TABLE;
use crate::kernel::TableKernel;
use crate::machine_leo::LeopardKernels;
use crate::options::IsaSet;
use std::sync::{Arc, OnceLock};

/// A grouped coding cuts a shape into groups of at most this many inputs and outputs, the width of the grid.
const GROUP_MAX: usize = 10;

/// One shard entry of a kernel call. The crate tests use it, and it may change in any release.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SliceHeader {
    base: *mut u8,
    len: usize,
    cap: usize,
}

impl SliceHeader {
    /// The entry of a shard that the kernel only reads.
    fn input(shard: &[u8]) -> Self {
        Self {
            base: shard.as_ptr() as *mut u8,
            len: shard.len(),
            cap: shard.len(),
        }
    }

    /// The entry of a shard that the kernel writes.
    fn output(shard: &mut [u8]) -> Self {
        Self {
            base: shard.as_mut_ptr(),
            len: shard.len(),
            cap: shard.len(),
        }
    }
}

/// Declares the type of a generated kernel. The kernels of x86-64 follow the System V convention and all others the
/// standard convention of C. Rust on Windows uses another convention for `extern "C"`, so the kernels of x86-64 name
/// theirs outright.
macro_rules! kernel_type {
    ($(#[$doc:meta])* $visible:vis $name:ident($($argument:ident: $type:ty),+ $(,)?)) => {
        $(#[$doc])*
        #[cfg(target_arch = "x86_64")]
        $visible type $name = unsafe extern "sysv64" fn($($argument: $type),+);
        $(#[$doc])*
        #[cfg(not(target_arch = "x86_64"))]
        $visible type $name = unsafe extern "C" fn($($argument: $type),+);
    };
}
pub(crate) use kernel_type;

kernel_type! {
    /// The signature every generated kernel of a dispatch table is entered with.
    pub(crate) KernelFn(
        matrix: *const u8,
        inputs: *const SliceHeader,
        outputs: *mut SliceHeader,
        start: usize,
        bytes: usize,
    )
}

/// One row of a dispatch table: the shape, the bytes of one block pass, the coefficients its code holds, and its
/// builds.
#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub inputs: usize,
    pub outputs: usize,
    pub bytes: usize,
    /// The parity coefficients the code holds inside itself. `None` for a table-family row.
    pub fixed: Option<&'static [u8]>,
    /// The build that writes its outputs.
    pub kernel: KernelFn,
    /// The build that binary XORs into its outputs.
    pub add: Option<KernelFn>,
    /// The masked build, for the bytes the block loop of `kernel` leaves.
    pub tail: Option<KernelFn>,
}

/// One kernel pair of the grid: the shape, the bytes of one block pass, and the two builds. A pair whose setting
/// covers more bytes per pass holds that wider pass and its own two builds.
#[derive(Clone, Copy)]
pub(crate) struct Pair {
    pub inputs: usize,
    pub outputs: usize,
    pub bytes: usize,
    /// The build that writes its outputs.
    pub kernel: KernelFn,
    /// The build that binary XORs into its outputs, which lets a shape of the grid keep what its outputs hold.
    pub add: KernelFn,
    /// The wide builds: the bytes one pass of their block loop covers, the build that writes the outputs and
    /// the build that binary XORs into them.
    pub wide: Option<(usize, KernelFn, KernelFn)>,
}

/// The kernels of one target: its dispatch table, which is its rows and the pairs of its grid, and its kernels for
/// the Leopard codecs.
pub(crate) struct KernelSet {
    pub name: &'static str,
    pub rows: &'static [Row],
    /// Empty for a target that holds no grid.
    pub pairs: &'static [Pair],
    /// The form in which the rows and the pairs read a coefficient.
    pub form: Form,
    /// The instruction sets the kernels are built with. A codec whose caller took one of them away skips the set.
    pub needs: IsaSet,
    /// `None` leaves the Leopard codecs to a later set.
    pub leopard: Option<LeopardKernels>,
}

impl KernelSet {
    /// The kernel pair of one shape, where the grid holds it.
    fn pair(&self, inputs: usize, outputs: usize) -> Option<&'static Pair> {
        let mut pairs = self.pairs.iter();
        pairs.find(|pair| pair.inputs == inputs && pair.outputs == outputs)
    }
}

/// The sets that the CPU runs and that need no instruction set of `isa_off`, in the order of preference from the set
/// at `first` on.
pub(crate) fn sets(first: usize, isa_off: IsaSet) -> impl Iterator<Item = &'static KernelSet> {
    let sets = Table::ALL.into_iter().zip(&SETS).skip(first);
    sets.filter(move |(table, set)| table.ready() && !set.needs.meets(isa_off))
        .map(|(_, set)| set)
}

/// The place of the set that `table` names, or `None` for [`Table::Auto`].
fn place(table: Table) -> Option<usize> {
    Table::ALL.iter().position(|&other| other == table)
}

/// The bytes an SVE register of the calling thread holds, or 0 on a CPU without SVE.
///
/// Linux keeps the length per thread, and a new thread takes the length of the thread that started it. One
/// answer therefore holds for every thread of a program that never sets the length itself.
#[cfg(target_arch = "aarch64")]
pub(crate) fn sve_bytes() -> usize {
    /// # Safety
    ///
    /// The CPU has SVE.
    #[target_feature(enable = "sve")]
    unsafe fn count_bytes() -> usize {
        let bytes: usize;
        // SAFETY: the caller proved that the CPU has SVE. CNTB writes the register length into the one register
        // it names, and it touches no memory, no stack and no flag.
        unsafe {
            std::arch::asm!("cntb {}", out(reg) bytes, options(pure, nomem, nostack, preserves_flags));
        }
        bytes
    }
    if !std::arch::is_aarch64_feature_detected!("sve") {
        return 0;
    }
    // SAFETY: the line above proved that the CPU has SVE.
    unsafe { count_bytes() }
}

/// One generated kernel call of a plan: the kernel, the argument it reads, and the corner it codes.
struct Part {
    kernel: KernelFn,
    /// Empty where the code of the kernel holds its own coefficients.
    matrix: Vec<u64>,
    /// The wide build of `kernel` and the bytes one pass of its block loop covers, where the pair of the corner
    /// holds one.
    wide: Option<(KernelFn, usize)>,
    /// The corner of the call the part codes, and the counts of the kernel, which its machine code already
    /// holds.
    in_from: usize,
    out_from: usize,
    inputs: usize,
    outputs: usize,
}

/// The coding of one matrix by the generated kernels of its shape. A plan holds nothing a call changes, so one
/// plan serves every call of that coding from any thread.
struct Plan {
    /// The kernel calls, in order. A coding that keeps what its outputs hold and has only zero coefficients has
    /// no part.
    parts: Vec<Part>,
    /// The bytes one pass of the widest block loop covers.
    bytes: usize,
    /// Whether the plan writes its outputs, the form the portable kernel codes the leftovers in.
    clear: bool,
    /// The masked kernel for the bytes the block loops leave, which only the plan of one writing row has. It
    /// reads the argument of the single part.
    tail: Option<KernelFn>,
}

impl Plan {
    /// The bytes of the kernel arguments, which are most of the memory of a plan.
    fn bytes_held(&self) -> usize {
        let of_part = |part: &Part| size_of::<Part>() + size_of_val(&part.matrix[..]);
        self.parts.iter().map(of_part).sum()
    }
}

/// The key of the plan cache: one coding, named by its coefficients, its shape and the form of its outputs.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ArgKey {
    inputs: usize,
    outputs: usize,
    /// Whether the coding writes its outputs instead of adding to what they hold.
    clear: bool,
    /// The coefficients of the coding, one byte each. The cache holds each key twice: once in the map and once
    /// in the drop order. The `Arc` lets both share one copy of these bytes.
    coefs: Arc<[u8]>,
}

impl ArgKey {
    fn new(coefs: &[u8], inputs: usize, outputs: usize, clear: bool) -> Self {
        let coefs = Arc::from(coefs);
        Self {
            inputs,
            outputs,
            clear,
            coefs,
        }
    }
}

/// The kernel that runs the machine code `cargo xtask lower` wrote.
///
/// A coding walks the tables that the CPU runs, in the order of the Go package. A storage server rebuilds the same
/// matrix for every block of an object, so a plan is kept once its coding is seen, as the Go package does.
pub struct MachineKernel {
    /// The sets whose tables a coding walks, in the order of preference.
    sets: Vec<&'static KernelSet>,
    /// The first coding and its plan, which is the encode of most codecs. A call of it takes no lock.
    first: OnceLock<(ArgKey, Option<Plan>)>,
    /// The plans of the other codings. A plan counts with the bytes of its coefficients.
    plans: Cache<ArgKey, Plan>,
}

impl MachineKernel {
    /// Builds the kernel of the running CPU: the tables whose features the CPU has, in the order of preference.
    pub fn new() -> Self {
        Self::allowed(IsaSet::default())
    }

    /// Builds the kernel of the running CPU without the tables that need an instruction set of `isa_off`. Where
    /// none is left, the portable kernel codes every call.
    pub(crate) fn allowed(isa_off: IsaSet) -> Self {
        Self::over(sets(0, isa_off).collect())
    }

    /// Builds the kernel that puts one table at the head of the order. A test uses this to run the table of an
    /// older CPU on a CPU with newer ones. The features are read once here, so no call reads them per block.
    ///
    /// # Panics
    ///
    /// When the CPU cannot run the table, which [`Table::ready`] reports.
    pub fn pinned(table: Table) -> Self {
        assert!(
            table == Table::Auto || table.ready(),
            "the CPU cannot run the {table:?} table"
        );
        Self::over(sets(place(table).unwrap_or(0), IsaSet::default()).collect())
    }

    fn over(sets: Vec<&'static KernelSet>) -> Self {
        Self {
            sets,
            first: OnceLock::new(),
            plans: Cache::default(),
        }
    }

    /// The name of the head table, which is also the name [`Kernel::name`] reports. A kernel without a table
    /// reports the name of the portable kernel.
    pub fn table_name(&self) -> &'static str {
        let head = self.sets.first();
        head.map_or_else(|| TableKernel.name(), |set| set.name)
    }

    /// The names of the tables a coding walks, in their order.
    pub(crate) fn table_names(&self) -> Vec<&'static str> {
        self.sets.iter().map(|set| set.name).collect()
    }

    /// The plan of a coding, or `None` where the portable kernel codes it.
    fn plan(&self, coefs: &[u8], inputs: usize, outputs: usize, clear: bool) -> Option<Arc<Plan>> {
        let key = ArgKey::new(coefs, inputs, outputs, clear);
        let size = |plan: &Plan| coefs.len() + plan.bytes_held();
        self.plans.get(key, size, || {
            plan_of(&self.sets, coefs, inputs, outputs, clear)
        })
    }
}

impl Default for MachineKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for MachineKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MachineKernel")
            .field("tables", &self.table_names())
            .finish()
    }
}

impl Kernel for MachineKernel {
    fn name(&self) -> &'static str {
        self.table_name()
    }

    /// Runs the plan of the coding. Where the shards differ in length, or where no table serves the shape, the call
    /// runs the portable kernel.
    fn code(&self, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], clear: bool) {
        let shape = (inputs.len(), outputs.len(), clear);
        let (key, first) = self.first.get_or_init(|| {
            let plan = plan_of(&self.sets, coefs, shape.0, shape.1, clear);
            (ArgKey::new(coefs, shape.0, shape.1, clear), plan)
        });
        let is_first = (key.inputs, key.outputs, key.clear) == shape && *key.coefs == *coefs;
        let other = match is_first {
            true => None,
            false => self.plan(coefs, shape.0, shape.1, clear),
        };
        let plan = if is_first {
            first.as_ref()
        } else {
            other.as_deref()
        };
        let (Some(plan), Some(width)) = (plan, call_width(inputs, outputs)) else {
            TableKernel.code(coefs, inputs, outputs, clear);
            return;
        };
        if plan.parts.is_empty() {
            // The coding adds nothing to its outputs, which is the whole of what it does.
            debug_assert!(!clear, "a coding that writes its outputs runs one kernel");
            return;
        }
        run_plan(plan, coefs, inputs, outputs, width);
    }
}

/// Runs the parts of a plan over one call, whose shards all hold `width` bytes. Each part runs its kernel over
/// the bytes one pass of the widest block loop covers. A part with a wide build runs that build over the head of
/// that range and its narrow build over the rest. What the passes leave goes to the masked kernel of the plan. Where
/// the plan has none, a plan that writes its outputs runs one more pass over the end of the call. The portable kernel
/// codes what is left otherwise.
fn run_plan(plan: &Plan, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], width: usize) {
    debug_assert!(
        plan.tail.is_none() || plan.parts.len() == 1,
        "only the plan of one row has a masked kernel"
    );
    // The bytes of the call rounded down to one pass of the widest block loop.
    let whole = width & !(plan.bytes - 1);
    let tail = plan.tail.filter(|_| whole != width);
    if whole == 0 && tail.is_none() {
        return run_portable(plan, coefs, inputs, outputs, 0);
    }
    let in_headers = headers_in(inputs);
    let out_headers = headers_out(outputs);
    // Runs one build of one part over `n` bytes that start at `start` in every shard of the call.
    let run = |part: &Part, kernel: KernelFn, start: usize, n: usize| {
        debug_assert!(part.in_from + part.inputs <= in_headers.len());
        debug_assert!(part.out_from + part.outputs <= out_headers.len());
        debug_assert!(n != 0);
        // SAFETY: `call_width` proved that every input and every output reaches `start + n` bytes, so the
        // kernel touches only bytes of a live slice. Each header list holds one 24-byte entry per shard. The
        // part indexes from its own corner, and the counts of that corner are those of the kernel. The kernel
        // loads only the base pointer of an entry, one word at 8-byte alignment. The argument holds the
        // affine matrix word or the nibble block of every coefficient of the part, which is what the kernel
        // was built to read. Where the code of the kernel holds the default matrix inside itself, the argument
        // is empty. The kernel is entered at its start, aligned to 64 bytes. Its five arguments sit in the
        // registers of its convention: X0 to X4 on arm64, RDI, RSI, RDX, RCX and R8 on x86-64. The kernel
        // moves the stack pointer before it stores anything, and it calls nothing. It keeps every register its
        // convention makes it keep, which `xtask lower` checked in the object file. No x86-64 kernel reaches
        // deeper than the guard page of a Windows stack.
        unsafe {
            (kernel)(
                part.matrix.as_ptr().cast(),
                in_headers.as_ptr().add(part.in_from),
                out_headers.as_ptr().add(part.out_from) as *mut SliceHeader,
                start,
                n,
            )
        }
    };
    // Runs every part over `n` bytes that start at `start`, which are whole passes of the plan. The wide build of a
    // part covers the head of the range, over the largest multiple of its pass that the range holds. The narrow
    // build covers what the wide build leaves, which is a multiple of the narrow pass.
    let run_parts = |start: usize, n: usize| {
        for part in &plan.parts {
            let head = part.wide.map_or(0, |(_, bytes)| n & !(bytes - 1));
            if let Some((wide, _)) = part.wide.filter(|_| head != 0) {
                run(part, wide, start, head);
            }
            if head != n {
                run(part, part.kernel, start + head, n - head);
            }
        }
    };
    if whole != 0 {
        run_parts(0, whole);
    }
    match tail {
        // The masked kernel reads and writes no byte at or above `width`, which is where the count it is given
        // stops. The masked kernel reads the argument of the single part.
        Some(tail) => run(&plan.parts[0], tail, whole, width - whole),
        // Writing a byte twice leaves the same byte, so the last whole pass of the call covers the rest.
        None if plan.clear && whole != 0 && whole != width => {
            run_parts(width - plan.bytes, plan.bytes);
        }
        None => run_portable(plan, coefs, inputs, outputs, whole),
    }
}

/// Codes the bytes from `whole` to the end of every shard with the portable kernel, in the form of the plan,
/// which the plan is keyed on.
fn run_portable(
    plan: &Plan,
    coefs: &[u8],
    inputs: &[&[u8]],
    outputs: &mut [&mut [u8]],
    whole: usize,
) {
    if inputs.first().is_some_and(|shard| shard.len() > whole) {
        let tails: Vec<&[u8]> = inputs.iter().map(|shard| &shard[whole..]).collect();
        let mut heads: Vec<&mut [u8]> = outputs
            .iter_mut()
            .map(|shard| &mut shard[whole..])
            .collect();
        TableKernel.code(coefs, &tails, &mut heads, plan.clear);
    }
}

/// The bytes one call codes, which every shard of the call has to hold.
///
/// A generated kernel reads and writes one range of every shard, where the portable kernel stops at the shorter
/// of two shards.
fn call_width(inputs: &[&[u8]], outputs: &[&mut [u8]]) -> Option<usize> {
    let first = inputs.first()?.len();
    if inputs.iter().any(|shard| shard.len() != first) {
        return None;
    }
    if outputs.iter().any(|shard| shard.len() != first) {
        return None;
    }
    Some(first)
}

/// The shard headers of the inputs of a call.
fn headers_in(inputs: &[&[u8]]) -> Vec<SliceHeader> {
    inputs
        .iter()
        .map(|shard| SliceHeader::input(shard))
        .collect()
}

/// The shard headers of the outputs of a call.
fn headers_out(outputs: &mut [&mut [u8]]) -> Vec<SliceHeader> {
    outputs
        .iter_mut()
        .map(|shard| SliceHeader::output(shard))
        .collect()
}

/// The plan of `coefs` for the shape of `inputs` by `outputs`. The plan names the first row of that shape, in
/// the table order, whose coefficients the coding may run. Where a table holds no such row, the plan names the
/// groups of the grid of that table, and only where the grid of that table holds pairs. A coding without shards,
/// or with another count of coefficients than its shape has, has no plan.
fn plan_of(
    sets: &[&'static KernelSet],
    coefs: &[u8],
    inputs: usize,
    outputs: usize,
    clear: bool,
) -> Option<Plan> {
    if coefs.is_empty() || coefs.len() != inputs * outputs {
        return None;
    }
    for set in sets.iter().copied() {
        for row in set.rows {
            if row.inputs != inputs || row.outputs != outputs {
                continue;
            }
            if let Some(fixed) = row.fixed
                && coefs != fixed
            {
                continue;
            }
            if let Some(plan) = plan_of_row(set, row, coefs, clear) {
                return Some(plan);
            }
        }
        if let Some(plan) = plan_of_groups(set, coefs, inputs, outputs, clear) {
            return Some(plan);
        }
    }
    None
}

/// The plan of one call of one row, in the build that fits `clear`. Where the coding writes its outputs and the
/// row has a masked kernel, the plan holds that kernel too. `None` lets the caller try the next row.
fn plan_of_row(set: &KernelSet, row: &Row, coefs: &[u8], clear: bool) -> Option<Plan> {
    let (kernel, tail) = if clear {
        (row.kernel, row.tail)
    } else {
        (row.add?, None)
    };
    Some(Plan {
        parts: vec![Part {
            kernel,
            // A coefficient-bit row holds the default matrix inside its own code, so its argument is empty.
            matrix: match row.fixed {
                Some(_) => Vec::new(),
                None => argument(set.form, coefs, row.inputs, row.inputs, 0, row.outputs, 0),
            },
            wide: None,
            in_from: 0,
            out_from: 0,
            inputs: row.inputs,
            outputs: row.outputs,
        }],
        bytes: row.bytes,
        clear,
        tail,
    })
}

/// The build of `pair` for a part, with the wide build of that form and its pass. The `writes` argument says
/// whether the part writes its outputs or binary XORs into them.
fn builds(pair: &Pair, writes: bool) -> (KernelFn, Option<(KernelFn, usize)>) {
    if writes {
        (pair.kernel, pair.wide.map(|(bytes, wide, _)| (wide, bytes)))
    } else {
        (pair.add, pair.wide.map(|(bytes, _, wide)| (wide, bytes)))
    }
}

/// The plan that codes the shape with the kernel pairs of the grid of one table. The inputs and the outputs are
/// cut into groups of at most [`GROUP_MAX`], and one kernel call runs per pair of groups.
///
/// The head group of inputs writes an output group. The later groups binary XOR into that output group, as
/// they do where the coding keeps what the outputs hold. The plan leaves out a group of only zero coefficients,
/// so a coding of only zero coefficients runs no kernel.
fn plan_of_groups(
    set: &KernelSet,
    coefs: &[u8],
    inputs: usize,
    outputs: usize,
    clear: bool,
) -> Option<Plan> {
    let mut parts = Vec::new();
    let mut bytes = 0;
    for out_from in (0..outputs).step_by(GROUP_MAX) {
        let o = GROUP_MAX.min(outputs - out_from);
        for in_from in (0..inputs).step_by(GROUP_MAX) {
            let i = GROUP_MAX.min(inputs - in_from);
            let pair = set.pair(i, o)?;
            bytes = bytes.max(pair.bytes);
            let writes = clear && in_from == 0;
            if !writes && coefs_zero(coefs, inputs, i, in_from, o, out_from) {
                continue;
            }
            let (kernel, wide) = builds(pair, writes);
            parts.push(Part {
                kernel,
                matrix: argument(set.form, coefs, inputs, i, in_from, o, out_from),
                wide,
                in_from,
                out_from,
                inputs: i,
                outputs: o,
            });
        }
    }
    Some(Plan {
        parts,
        bytes,
        clear,
        tail: None,
    })
}

/// Whether one corner of a coding multiplies nothing. `coefs` is flat and row-major, with `stride` coefficients
/// per row. The corner covers `inputs` coefficients of each of `outputs` rows, from `in_from` and `out_from`.
fn coefs_zero(
    coefs: &[u8],
    stride: usize,
    inputs: usize,
    in_from: usize,
    outputs: usize,
    out_from: usize,
) -> bool {
    (0..outputs).all(|i| {
        let head = (out_from + i) * stride + in_from;
        coefs[head..head + inputs].iter().all(|coef| *coef == 0)
    })
}

/// The coefficient argument a generated kernel reads, in the form of its table. The argument of
/// `coefs[(out_from + i) * stride + in_from + j]` sits at entry `j * outputs + i`. `stride` is the count of inputs of
/// the coding.
fn argument(
    form: Form,
    coefs: &[u8],
    stride: usize,
    inputs: usize,
    in_from: usize,
    outputs: usize,
    out_from: usize,
) -> Vec<u64> {
    let per_coef = form.words();
    let mut matrix = vec![0u64; inputs * outputs * per_coef];
    for i in 0..outputs {
        for j in 0..inputs {
            let row = &MUL_TABLE[usize::from(coefs[(out_from + i) * stride + in_from + j])];
            let product = |byte: u8| row[usize::from(byte)];
            let at = (j * outputs + i) * per_coef;
            form.fill(product, &mut matrix[at..at + per_coef]);
        }
    }
    matrix
}

/// Writes the products of `input` with one constant over `output`, or adds them where `clear` is false, with the
/// kernel pair of the shape 1x1 of `set`. `constant` is the constant in the form of the set. The call codes the whole
/// passes that the shorter buffer holds and answers their bytes. The caller codes the rest.
///
/// The CPU must be able to run `set`, which every set of [`sets`] can.
pub(crate) fn multiply_one(
    set: &KernelSet,
    constant: &[u64],
    input: &[u8],
    output: &mut [u8],
    clear: bool,
) -> usize {
    let pair = set.pair(1, 1).expect("the grid holds the shape 1x1");
    assert_eq!(
        constant.len(),
        set.form.words(),
        "the constant of another set"
    );
    let bytes = input.len().min(output.len());
    let whole = bytes - bytes % pair.bytes;
    if whole != 0 {
        let (kernel, _) = builds(pair, clear);
        let input = SliceHeader::input(input);
        let mut output = SliceHeader::output(output);
        // SAFETY: both buffers hold at least `whole` bytes, and the kernel touches no byte above that count. Each
        // list holds the one entry the shape asks for, and `constant` holds the argument of its one coefficient.
        // The caller proved that the CPU runs the set. The rest is as in `run_plan`.
        unsafe { kernel(constant.as_ptr().cast(), &input, &mut output, 0, whole) }
    }
    whole
}

#[cfg(test)]
mod tests;
