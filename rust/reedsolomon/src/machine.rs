//! The dispatch that runs the generated machine code of the dispatch tables, which `neon` and `x86`
//! share.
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

// Only this module, `machine_leo` and `machine_xor` call the generated machine code, so only they allow the
// `unsafe` the crate denies. Every `unsafe` block names the invariant its call rests on.
#![allow(unsafe_code)]

use crate::constant::{gfni_word, nibble_words};
use crate::gf256::MUL_TABLE;
use crate::kernel::TableKernel;
use crate::options::IsaSet;
use crate::Kernel;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

/// A grouped coding cuts a shape into groups of at most this many inputs and outputs, the width of the grid.
const GROUP_MAX: usize = 10;

/// One shard entry of a kernel call. The crate tests use it, and it may change in any release.
#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SliceHeader {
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

/// The signature every generated kernel of the three arm64 tables is entered with, in the Arm procedure call
/// standard. The crate tests use it, and it may change in any release.
#[cfg(target_arch = "aarch64")]
#[doc(hidden)]
pub type KernelFn = unsafe extern "C" fn(
    matrix: *const u8,
    inputs: *const SliceHeader,
    outputs: *mut SliceHeader,
    start: usize,
    bytes: usize,
);

/// The signature every generated kernel of the four amd64 tables is entered with, in the System V convention
/// of x86-64. Rust on Windows uses another convention for `extern "C"`, so naming the System V convention
/// outright lets one declaration serve both systems. The crate tests use it, and it may change in any release.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub type KernelFn = unsafe extern "sysv64" fn(
    matrix: *const u8,
    inputs: *const SliceHeader,
    outputs: *mut SliceHeader,
    start: usize,
    bytes: usize,
);

/// One row of a dispatch table: the shape, the bytes of one block pass, the coefficients its code holds, and its
/// builds. The crate tests use it, and it may change in any release.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Row {
    pub name: &'static str,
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
/// covers more bytes per pass holds that wider pass and its own two builds. The crate tests use it, and it may
/// change in any release.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Pair {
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

/// One dispatch table: its rows, the pairs of its grid, and the form of the coefficient argument.
pub(crate) struct Kernels {
    pub name: &'static str,
    pub rows: &'static [Row],
    /// Empty for the one target that holds no grid.
    pub pairs: &'static [Pair],
    /// The vector length, in bytes, that the kernels build nibble blocks at, or 0 where they read the GFNI word
    /// instead.
    pub nibble: usize,
    /// The instruction sets the kernels are built with. A codec whose caller took one of them away skips the
    /// table.
    pub needs: IsaSet,
}

impl Kernels {
    /// The 64-bit words the argument of one coefficient takes: the affine matrix of a GFNI kernel, or the two
    /// nibble tables of the other family, each as long as a vector.
    fn words(&self) -> usize {
        match self.nibble {
            0 => 1,
            vector_len => 2 * vector_len / size_of::<u64>(),
        }
    }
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

/// What coded a call that a test handed one row or one pair. The crate tests use it, and it may change in any
/// release.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ran {
    /// A block pass ran, and the portable kernel coded what it left.
    Kernel,
    /// A block pass ran, and the masked kernel coded what it left.
    KernelAndTail,
    /// The masked kernel coded the whole call.
    TailOnly,
    /// Nothing coded, which leaves the whole call to the portable kernel.
    NoKernel,
    /// Nothing ran, because the row has no build of that form.
    NoBuild,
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
    /// The name of the kernels the plan runs.
    name: String,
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

/// The most plans one dispatch keeps. When a new plan would pass this count, the dispatch drops the plan it has
/// kept longest. A server that rebuilds a new pattern of lost shards in every block therefore keeps a bounded
/// cache. The bound equals `maxCachePatterns` of `go/rebuild_cache.go`.
const MAX_CACHE_PATTERNS: usize = 1024;

/// The most coefficient bytes, 1 MiB, that one dispatch keeps in the keys of its plans. A key holds one byte per
/// coefficient, so 16 codings of the shape 256x256 fill the bound. When a new plan would pass the bound, the
/// dispatch drops the plans it has kept longest until the bound holds again. It never drops the plan it stored
/// last. The bound equals `maxCacheBytes` of `go/rebuild_cache.go`.
const MAX_CACHE_BYTES: usize = 1 << 20;

/// The plans one dispatch has built, held within the two bounds above.
#[derive(Default)]
struct Plans {
    /// The plan of every coding the cache keeps.
    by_key: HashMap<ArgKey, Arc<Plan>>,
    /// The key of every entry of `by_key`, the one kept longest first. The queue holds one entry per map entry,
    /// in the order the entries were stored, which is the order [`Plans::keep`] drops them in.
    order: VecDeque<ArgKey>,
    /// The coefficient bytes of the keys of `by_key`, which is what [`MAX_CACHE_BYTES`] bounds.
    bytes: usize,
}

impl Plans {
    /// Keeps `plan` as the plan of `key`. Drops the plans kept longest until the cache again holds at most
    /// [`MAX_CACHE_PATTERNS`] plans and at most [`MAX_CACHE_BYTES`] of coefficient bytes. The plan kept last
    /// always stays, so a plan of more coefficients than [`MAX_CACHE_BYTES`] is all the cache holds. `key`
    /// names a coding the caller looked for in the cache and did not find.
    fn keep(&mut self, key: ArgKey, plan: Arc<Plan>) {
        debug_assert!(
            !self.by_key.contains_key(&key),
            "the caller looked the coding up first"
        );
        self.bytes += key.coefs.len();
        self.by_key.insert(key.clone(), plan);
        self.order.push_back(key);
        while self.order.len() > 1
            && (self.order.len() > MAX_CACHE_PATTERNS || self.bytes > MAX_CACHE_BYTES)
        {
            let oldest = self
                .order
                .pop_front()
                .expect("the queue holds the key of every entry");
            self.bytes -= oldest.coefs.len();
            self.by_key
                .remove(&oldest)
                .expect("the queue and the map hold the same keys");
        }
    }
}

/// The tables one kernel walks and the plans of the codings it has seen.
///
/// A storage server rebuilds the same matrix for every block of an object, so a plan is kept once its coding
/// is seen. The Go package keeps its plans the same way.
pub(crate) struct Dispatch {
    /// The tables a coding walks, in the order of preference.
    tables: Vec<&'static Kernels>,
    /// The plans by coding: coefficients, shape and form of the outputs, within the bounds of
    /// [`MAX_CACHE_PATTERNS`] and [`MAX_CACHE_BYTES`].
    plans: Mutex<Plans>,
}

impl Dispatch {
    /// The dispatch that walks `tables` in their order.
    pub fn new(tables: Vec<&'static Kernels>) -> Self {
        Self {
            tables,
            plans: Mutex::new(Plans::default()),
        }
    }

    /// The name of the head table, or of the portable kernel where the dispatch walks no table.
    pub fn name(&self) -> &'static str {
        self.tables
            .first()
            .map_or_else(|| TableKernel.name(), |head| head.name)
    }

    /// The names of the tables a coding walks, in their order.
    pub fn table_names(&self) -> Vec<&'static str> {
        self.tables.iter().map(|kernels| kernels.name).collect()
    }

    /// The name of the kernels a coding of these coefficients runs, or `None` where the coding runs the portable
    /// kernel.
    pub fn plan_name(
        &self,
        coefs: &[u8],
        inputs: usize,
        outputs: usize,
        clear: bool,
    ) -> Option<String> {
        self.plan(coefs, inputs, outputs, clear)
            .map(|plan| plan.name.clone())
    }

    /// The plan of a coding, from the cache where one exists. A hit takes the lock once and clones one `Arc`. A
    /// miss builds the plan and lets [`Plans::keep`] drop the plans kept longest until the cache is bounded again.
    fn plan(&self, coefs: &[u8], inputs: usize, outputs: usize, clear: bool) -> Option<Arc<Plan>> {
        if inputs == 0 || outputs == 0 || coefs.len() != inputs * outputs {
            return None;
        }
        let key = ArgKey {
            inputs,
            outputs,
            clear,
            coefs: Arc::from(coefs),
        };
        let mut held = self.plans.lock().expect("the plan cache is never poisoned");
        if let Some(plan) = held.by_key.get(&key) {
            return Some(Arc::clone(plan));
        }
        let plan = Arc::new(plan_of(&self.tables, coefs, inputs, outputs, clear)?);
        held.keep(key, Arc::clone(&plan));
        Some(plan)
    }

    /// The count of plans the cache holds, which the crate tests read.
    #[cfg(test)]
    fn plan_count(&self) -> usize {
        self.plans
            .lock()
            .expect("the plan cache is never poisoned")
            .by_key
            .len()
    }

    /// The coefficient bytes the cache holds in the keys of its plans, which the crate tests read.
    #[cfg(test)]
    fn plan_bytes(&self) -> usize {
        self.plans
            .lock()
            .expect("the plan cache is never poisoned")
            .bytes
    }

    /// Whether the cache holds the plan of a coding, which is how the crate tests see a plan that was dropped.
    #[cfg(test)]
    fn holds_plan(&self, coefs: &[u8], inputs: usize, outputs: usize, clear: bool) -> bool {
        let key = ArgKey {
            inputs,
            outputs,
            clear,
            coefs: Arc::from(coefs),
        };
        self.plans
            .lock()
            .expect("the plan cache is never poisoned")
            .by_key
            .contains_key(&key)
    }

    /// Codes the whole call with one row of a table this dispatch walks.
    ///
    /// # Panics
    ///
    /// When `row` is not a row of such a table, or the call does not match `row`.
    pub fn code_row(
        &self,
        row: &Row,
        coefs: &[u8],
        inputs: &[&[u8]],
        outputs: &mut [&mut [u8]],
        clear: bool,
    ) -> Ran {
        let kernels = self
            .tables
            .iter()
            .find(|kernels| kernels.rows.iter().any(|held| std::ptr::eq(held, row)))
            .expect("the row is not a row of a table this kernel walks");
        check_call(row.inputs, row.outputs, coefs, inputs, outputs);
        run_once(
            plan_of_row(kernels, row, coefs, clear),
            coefs,
            inputs,
            outputs,
        )
    }

    /// Codes the whole call with one kernel pair of a table this dispatch walks. `coefs` holds the coefficients
    /// of the whole shape.
    ///
    /// # Panics
    ///
    /// When `pair` is not a pair of such a table, or the call does not match `pair`.
    pub fn code_pair(
        &self,
        pair: &Pair,
        coefs: &[u8],
        inputs: &[&[u8]],
        outputs: &mut [&mut [u8]],
        clear: bool,
    ) -> Ran {
        let kernels = self
            .tables
            .iter()
            .find(|kernels| kernels.pairs.iter().any(|held| std::ptr::eq(held, pair)))
            .expect("the pair is not a pair of a table this kernel walks");
        check_call(pair.inputs, pair.outputs, coefs, inputs, outputs);
        run_once(
            Some(plan_of_pair(kernels, pair, coefs, inputs.len(), clear)),
            coefs,
            inputs,
            outputs,
        )
    }

    /// Codes one call as [`Kernel::code`] does. The call runs the plan of its coding. Where the shards differ
    /// in length, or where no table serves the shape, the call runs the portable kernel.
    pub fn code(&self, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], clear: bool) {
        let plan = call_width(inputs, outputs).and_then(|width| {
            self.plan(coefs, inputs.len(), outputs.len(), clear)
                .map(|plan| (plan, width))
        });
        let Some((plan, width)) = plan else {
            TableKernel.code(coefs, inputs, outputs, clear);
            return;
        };
        if plan.parts.is_empty() {
            // The coding adds nothing to its outputs, which is the whole of what it does.
            debug_assert!(!clear, "a coding that writes its outputs runs one kernel");
            return;
        }
        run_plan(&plan, coefs, inputs, outputs, width);
    }
}

/// Runs the parts of a plan over one call, whose shards all hold `width` bytes. Each part runs its kernel over
/// the bytes one pass of the widest block loop covers. A part with a wide build runs that build over the head of
/// that range and its narrow build over the rest. What a pass leaves goes to the masked kernel of the plan, or
/// to the portable kernel where the plan has no masked kernel. The answer says what coded the call.
fn run_plan(
    plan: &Plan,
    coefs: &[u8],
    inputs: &[&[u8]],
    outputs: &mut [&mut [u8]],
    width: usize,
) -> Ran {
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
    if whole != 0 {
        for part in plan.parts.iter() {
            // The wide build covers the head of the range, over the largest multiple of its pass that the
            // range holds. The narrow build of the part covers what the wide build leaves. That remainder is
            // a multiple of the narrow pass, because the range of a plan is a multiple of the widest narrow
            // pass of its parts.
            let head = part.wide.map_or(0, |(wide, bytes)| {
                let head = whole & !(bytes - 1);
                if head != 0 {
                    run(part, wide, 0, head);
                }
                head
            });
            if head != whole {
                run(part, part.kernel, head, whole - head);
            }
        }
    }
    match tail {
        // The masked kernel reads and writes no byte at or above `width`, which is where the count it is given
        // stops. The masked kernel reads the argument of the single part.
        Some(tail) => {
            run(&plan.parts[0], tail, whole, width - whole);
            if whole == 0 {
                Ran::TailOnly
            } else {
                Ran::KernelAndTail
            }
        }
        None => run_portable(plan, coefs, inputs, outputs, whole),
    }
}

/// Codes the bytes from `whole` to the end of every shard with the portable kernel, in the form of the plan,
/// which the plan is keyed on. The answer says whether a block pass coded the bytes below `whole`.
fn run_portable(
    plan: &Plan,
    coefs: &[u8],
    inputs: &[&[u8]],
    outputs: &mut [&mut [u8]],
    whole: usize,
) -> Ran {
    if inputs.first().is_some_and(|shard| shard.len() > whole) {
        let tails: Vec<&[u8]> = inputs.iter().map(|shard| &shard[whole..]).collect();
        let mut heads: Vec<&mut [u8]> = outputs
            .iter_mut()
            .map(|shard| &mut shard[whole..])
            .collect();
        TableKernel.code(coefs, &tails, &mut heads, plan.clear);
    }
    if whole == 0 {
        Ran::NoKernel
    } else {
        Ran::Kernel
    }
}

/// Codes one call with one plan and reports what coded it. `None` leaves `outputs` as the caller left them.
fn run_once(plan: Option<Plan>, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]]) -> Ran {
    let Some(plan) = plan else {
        return Ran::NoBuild;
    };
    let width = inputs.first().map_or(0, |shard| shard.len());
    run_plan(&plan, coefs, inputs, outputs, width)
}

/// Checks that a call of one row or one pair matches the kernel: the shape, the coefficient count, and one byte
/// count for every shard. The machine code trusts all three. These asserts run in a release build too, where a
/// wrong call would read past the shards.
fn check_call(
    kernel_inputs: usize,
    kernel_outputs: usize,
    coefs: &[u8],
    inputs: &[&[u8]],
    outputs: &[&mut [u8]],
) {
    assert_eq!(kernel_inputs, inputs.len(), "the kernel of another shape");
    assert_eq!(kernel_outputs, outputs.len(), "the kernel of another shape");
    assert_eq!(
        coefs.len(),
        inputs.len() * outputs.len(),
        "the coefficients of another shape"
    );
    assert!(
        call_width(inputs, outputs).is_some(),
        "every shard of a call of the machine code holds the same count of bytes"
    );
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
/// groups of the grid of that table, and only where the grid of that table holds pairs.
fn plan_of(
    tables: &[&'static Kernels],
    coefs: &[u8],
    inputs: usize,
    outputs: usize,
    clear: bool,
) -> Option<Plan> {
    for kernels in tables.iter().copied() {
        for row in kernels.rows {
            if row.inputs != inputs || row.outputs != outputs {
                continue;
            }
            if let Some(fixed) = row.fixed {
                if coefs != fixed {
                    continue;
                }
            }
            if let Some(plan) = plan_of_row(kernels, row, coefs, clear) {
                return Some(plan);
            }
        }
        if !kernels.pairs.is_empty() {
            if let Some(plan) = plan_of_groups(kernels, coefs, inputs, outputs, clear) {
                return Some(plan);
            }
        }
    }
    None
}

/// The plan of one call of one row, in the build that fits `clear`. Where the coding writes its outputs and the
/// row has a masked kernel, the plan holds that kernel too. `None` lets the caller try the next row.
fn plan_of_row(kernels: &Kernels, row: &Row, coefs: &[u8], clear: bool) -> Option<Plan> {
    let (kernel, tail) = if clear {
        (row.kernel, row.tail)
    } else {
        (row.add?, None)
    };
    Some(Plan {
        name: row.name.to_string(),
        parts: vec![Part {
            kernel,
            // A coefficient-bit row holds the default matrix inside its own code, so its argument is empty.
            matrix: match row.fixed {
                Some(_) => Vec::new(),
                None => argument(kernels, coefs, row.inputs, row.inputs, 0, row.outputs, 0),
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

/// The plan of one call of one kernel pair, in the build that fits `clear`. Where the pair has a wide build,
/// the part names that build. [`run_plan`] runs the wide build over the head of the range. `inputs` is the
/// stride of the matrix rows, so the argument of the pair covers the whole matrix.
fn plan_of_pair(kernels: &Kernels, pair: &Pair, coefs: &[u8], inputs: usize, clear: bool) -> Plan {
    let (kernel, wide) = builds(pair, clear);
    Plan {
        name: format!("{}x{} of the grid", pair.inputs, pair.outputs),
        parts: vec![Part {
            kernel,
            matrix: argument(kernels, coefs, inputs, pair.inputs, 0, pair.outputs, 0),
            wide,
            in_from: 0,
            out_from: 0,
            inputs: pair.inputs,
            outputs: pair.outputs,
        }],
        bytes: pair.bytes,
        clear,
        tail: None,
    }
}

/// The plan that codes the shape with the kernel pairs of the grid of one table. The inputs and the outputs are
/// cut into groups of at most [`GROUP_MAX`], and one kernel call runs per pair of groups.
///
/// The head group of inputs writes an output group. The later groups binary XOR into that output group, as
/// they do where the coding keeps what the outputs hold. The plan leaves out a group of only zero coefficients,
/// so a coding of only zero coefficients runs no kernel.
fn plan_of_groups(
    kernels: &Kernels,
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
            let pair = kernels
                .pairs
                .iter()
                .find(|pair| pair.inputs == i && pair.outputs == o)?;
            bytes = bytes.max(pair.bytes);
            let writes = clear && in_from == 0;
            if !writes && coefs_zero(coefs, inputs, i, in_from, o, out_from) {
                continue;
            }
            let (kernel, wide) = builds(pair, writes);
            parts.push(Part {
                kernel,
                matrix: argument(kernels, coefs, inputs, i, in_from, o, out_from),
                wide,
                in_from,
                out_from,
                inputs: i,
                outputs: o,
            });
        }
    }
    Some(Plan {
        name: format!("groups of {inputs}x{outputs}"),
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

/// The coefficient argument a generated kernel reads, in the form the table names. The argument of
/// `coefs[(out_from + i) * stride + in_from + j]` sits at entry `j * outputs + i`. A GFNI table keeps one word of
/// affine matrix in that entry, and the other family keeps one nibble block of twice the vector length. `stride`
/// is the count of inputs of the coding.
fn argument(
    kernels: &Kernels,
    coefs: &[u8],
    stride: usize,
    inputs: usize,
    in_from: usize,
    outputs: usize,
    out_from: usize,
) -> Vec<u64> {
    let per_coef = kernels.words();
    let mut matrix = vec![0u64; inputs * outputs * per_coef];
    for i in 0..outputs {
        for j in 0..inputs {
            let row = &MUL_TABLE[usize::from(coefs[(out_from + i) * stride + in_from + j])];
            let product = |byte: u8| row[usize::from(byte)];
            let at = (j * outputs + i) * per_coef;
            match kernels.nibble {
                0 => matrix[at] = gfni_word(product),
                _ => nibble_words(product, &mut matrix[at..at + per_coef]),
            }
        }
    }
    matrix
}

/// Writes the products of `input` with one constant over `output`, with the kernel of the shape 1x1 of the grid
/// of `kernels`. `constant` is the argument of the constant, in the form the table names. The call codes the whole
/// passes that the shorter buffer holds and answers their bytes. The caller codes the rest.
///
/// The CPU must be able to run `kernels`. The sets of `machine_leo` name this call beside the check of the CPU.
pub(crate) fn multiply_one(
    kernels: &Kernels,
    constant: &[u64],
    input: &[u8],
    output: &mut [u8],
) -> usize {
    let pair = kernels
        .pairs
        .iter()
        .find(|pair| pair.inputs == 1 && pair.outputs == 1)
        .expect("the grid holds the shape 1x1");
    assert!(
        constant.len() >= kernels.words(),
        "the constant of another table"
    );
    let bytes = input.len().min(output.len());
    let whole = bytes - bytes % pair.bytes;
    if whole != 0 {
        let input = SliceHeader::input(input);
        let mut output = SliceHeader::output(output);
        // SAFETY: both buffers hold at least `whole` bytes, and the kernel touches no byte above that count. Each
        // list holds the one entry the shape asks for, and `constant` holds the argument of its one coefficient.
        // The caller proved that the CPU runs the table. The rest is as in `run_plan`.
        unsafe { (pair.kernel)(constant.as_ptr().cast(), &input, &mut output, 0, whole) }
    }
    whole
}

/// The tests of the plan cache: the two bounds and the rule that drops the plan kept longest. A test asks a
/// dispatch only which plan the dispatch picks for a coding, so the fixture table holds rows that no test runs.
#[cfg(test)]
mod tests {
    use super::*;

    // The shape of a coding call, whose key holds 32 coefficients.
    const INPUTS: usize = 8;
    const OUTPUTS: usize = 4;

    /// The count of inputs and of outputs of the wide fixture row. One key of that shape holds 64 KiB of
    /// coefficients, so 16 of them fill [`MAX_CACHE_BYTES`] exactly.
    const WIDE: usize = 256;

    /// The build a fixture row names. No test runs it. A test reads the name of the plan a dispatch picks, so a
    /// fixture row needs a function pointer and never calls that pointer. The two spellings are the two
    /// declarations of [`KernelFn`].
    #[cfg(target_arch = "aarch64")]
    unsafe extern "C" fn unused_build(
        _matrix: *const u8,
        _inputs: *const SliceHeader,
        _outputs: *mut SliceHeader,
        _start: usize,
        _bytes: usize,
    ) {
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "sysv64" fn unused_build(
        _matrix: *const u8,
        _inputs: *const SliceHeader,
        _outputs: *mut SliceHeader,
        _start: usize,
        _bytes: usize,
    ) {
    }

    /// A table-family row of one shape. The row reads the coefficients of the coding it plans, so every coding
    /// of that shape gets a plan of one part. The pass width of 64 bytes matters to no test, because a test
    /// runs no part.
    const fn table_row(name: &'static str, inputs: usize, outputs: usize) -> Row {
        Row {
            name,
            inputs,
            outputs,
            bytes: 64,
            fixed: None,
            kernel: unused_build,
            add: Some(unused_build),
            tail: None,
        }
    }

    /// The rows of the fixture table: the row of the coding shape, then the row of the wide shape.
    static ROWS: [Row; 2] = [
        table_row("mulTest_8x4_mlir", INPUTS, OUTPUTS),
        table_row("mulTest_256x256_mlir", WIDE, WIDE),
    ];

    /// The table a cache test walks: the two fixture rows, no grid, and the coefficient argument of one word per
    /// coefficient.
    static TABLE: Kernels = Kernels {
        name: "test",
        rows: &ROWS,
        pairs: &[],
        nibble: 0,
        needs: IsaSet::AVX2,
    };

    /// The dispatch of the fixture table.
    fn dispatch() -> Dispatch {
        Dispatch::new(vec![&TABLE])
    }

    /// `count` coefficients of a coding, drawn from `seed`. Two codings of one seed are the same coding, and two
    /// codings of different seeds differ. The draw is the 64-bit linear congruential generator with the
    /// constants of Knuth's MMIX. Each byte comes from bits 33 to 40 of the state, because the low bits of such
    /// a generator repeat with a short period.
    fn coefs(seed: u64, count: usize) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) as u8
            })
            .collect()
    }

    /// The invariant: however many codings a dispatch sees, it keeps at most [`MAX_CACHE_PATTERNS`] plans. The
    /// 2000 codings here share one small shape. Their keys stay far below the byte bound, so the count bound is
    /// the one that acts.
    #[test]
    fn the_cache_holds_no_more_than_max_cache_patterns_plans_after_2000_codings() {
        let cache = dispatch();
        for seed in 0..2000u64 {
            let name = cache
                .plan_name(&coefs(seed, INPUTS * OUTPUTS), INPUTS, OUTPUTS, true)
                .expect("the fixture table holds a row of the coding shape");
            assert_eq!(name, ROWS[0].name, "the coding of seed {seed}");
        }
        assert_eq!(
            cache.plan_count(),
            MAX_CACHE_PATTERNS,
            "the cache holds the newest plans of the 2000 codings"
        );
        assert!(
            cache.plan_bytes() <= MAX_CACHE_BYTES,
            "the cache holds {} bytes of coefficients",
            cache.plan_bytes()
        );
    }

    /// The invariant: a coding whose plan the cache dropped gets the same kernels when the dispatch sees that
    /// coding again. Dropping a plan costs only the work of building the plan again.
    #[test]
    fn a_coding_whose_plan_the_cache_dropped_gets_the_same_kernels_again() {
        let cache = dispatch();
        let first = coefs(1, INPUTS * OUTPUTS);
        let before = cache
            .plan_name(&first, INPUTS, OUTPUTS, true)
            .expect("the fixture table holds a row of the coding shape");
        assert!(
            cache.holds_plan(&first, INPUTS, OUTPUTS, true),
            "the first coding kept its plan"
        );
        // The churn is longer than the cache and holds the coding of `first` nowhere in it. The cache therefore
        // drops that plan before the coding of `first` is seen again.
        for seed in 100..1300u64 {
            cache
                .plan_name(&coefs(seed, INPUTS * OUTPUTS), INPUTS, OUTPUTS, true)
                .expect("the fixture table holds a row of the coding shape");
        }
        assert_eq!(
            cache.plan_count(),
            MAX_CACHE_PATTERNS,
            "the churn filled the cache"
        );
        assert!(
            !cache.holds_plan(&first, INPUTS, OUTPUTS, true),
            "the churn dropped the plan kept longest"
        );
        let again = cache
            .plan_name(&first, INPUTS, OUTPUTS, true)
            .expect("the fixture table holds a row of the coding shape");
        assert_eq!(again, before, "the plan built again names the same kernels");
        assert!(
            cache.holds_plan(&first, INPUTS, OUTPUTS, true),
            "the plan built again is cached again"
        );
    }

    /// The invariant: the byte bound holds on its own, whatever a caller codes. The 20 codings here share one wide
    /// shape. Sixteen of them fill [`MAX_CACHE_BYTES`], while the count bound stays far from full.
    #[test]
    fn the_byte_bound_holds_for_a_shape_with_large_keys() {
        let cache = dispatch();
        let wide = WIDE * WIDE;
        for seed in 0..20u64 {
            let name = cache
                .plan_name(&coefs(seed, wide), WIDE, WIDE, true)
                .expect("the fixture table holds a row of the wide shape");
            assert_eq!(name, ROWS[1].name, "the coding of seed {seed}");
        }
        assert_eq!(
            cache.plan_bytes(),
            MAX_CACHE_BYTES,
            "the cache holds the newest plans that fit the byte bound"
        );
        assert_eq!(
            cache.plan_count(),
            MAX_CACHE_BYTES / wide,
            "the count bound stayed clear of the cache"
        );
        assert!(
            cache.holds_plan(&coefs(19, wide), WIDE, WIDE, true),
            "the newest plan stayed"
        );
        assert!(
            !cache.holds_plan(&coefs(0, wide), WIDE, WIDE, true),
            "the plan kept longest went first"
        );
    }
}
