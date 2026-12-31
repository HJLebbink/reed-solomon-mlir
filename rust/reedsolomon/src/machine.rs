//! Runs the generated kernels of the matrix codec.
//!
//! The module `arch` is `x86` or `neon`. It lists one [`KernelSet`] per set of instruction sets, the fastest first. On
//! other targets the list is empty, and [`TableKernel`] does all the work. docs/dispatch.md describes how a shape finds
//! its kernel. The Go package chooses in the same way.

// Only this module and `machine_leo` call machine code. Every `unsafe` block says why its call is sound.
#![allow(unsafe_code)]

use crate::Kernel;
use crate::arch::{SETS, cpu};
use crate::cache::Cache;
use crate::constant::Form;
use crate::gf256::MUL_TABLE;
use crate::kernel::TableKernel;
use crate::machine_leo::LeopardKernels;
use crate::options::IsaSet;
use std::sync::{Arc, OnceLock};

/// The most inputs, and the most outputs, of a kernel pair. A wider shape takes several calls.
const GROUP_MAX: usize = 10;

/// A Go slice, which is how the kernels expect a shard. They read only `base`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SliceHeader {
    pub(crate) base: *mut u8,
    pub(crate) len: usize,
    cap: usize,
}

impl SliceHeader {
    pub(crate) fn input(shard: &[u8]) -> Self {
        Self {
            base: shard.as_ptr() as *mut u8,
            len: shard.len(),
            cap: shard.len(),
        }
    }

    pub(crate) fn output(shard: &mut [u8]) -> Self {
        Self {
            base: shard.as_mut_ptr(),
            len: shard.len(),
            cap: shard.len(),
        }
    }
}

/// Declares the type of a generated kernel. The kernels for x86-64 use the System V convention on every system. On
/// Windows, `extern "C"` would be another one.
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
    /// Codes the bytes from `start` to `start + bytes` of every shard. `bytes` is a multiple of the pass, which is the
    /// count of bytes per shard that one iteration of the loop codes. A masked kernel takes any count below that.
    pub(crate) KernelFn(
        matrix: *const u8,
        inputs: *const SliceHeader,
        outputs: *mut SliceHeader,
        start: usize,
        bytes: usize,
    )
}

/// A kernel for one shape. `bytes` is its pass.
#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub inputs: usize,
    pub outputs: usize,
    pub bytes: usize,
    /// The matrix that is built into the kernel, or `None` for a kernel that takes any matrix.
    pub fixed: Option<&'static [u8]>,
    /// Overwrites the outputs.
    pub kernel: KernelFn,
    /// Adds to the outputs.
    pub add: Option<KernelFn>,
    /// Codes fewer bytes than a pass, with masked loads and stores.
    pub tail: Option<KernelFn>,
}

/// Two kernels for one shape. `bytes` is their pass.
#[derive(Clone, Copy)]
pub(crate) struct Pair {
    pub inputs: usize,
    pub outputs: usize,
    pub bytes: usize,
    /// Overwrites the outputs.
    pub kernel: KernelFn,
    /// Adds to the outputs.
    pub add: KernelFn,
    /// The same two kernels with a longer pass, which stands first.
    pub wide: Option<(usize, KernelFn, KernelFn)>,
}

/// The kernels for one set of instruction sets.
pub(crate) struct KernelSet {
    pub name: &'static str,
    pub rows: &'static [Row],
    /// One pair for each shape up to [`GROUP_MAX`] inputs and outputs, or none at all.
    pub pairs: &'static [Pair],
    /// How a coefficient is written in the argument of the kernels.
    pub form: Form,
    /// What a CPU needs for these kernels.
    pub needs: IsaSet,
    /// `None` where a later set has the kernels for the Leopard codecs.
    pub leopard: Option<LeopardKernels>,
}

impl KernelSet {
    fn pair(&self, inputs: usize, outputs: usize) -> Option<&'static Pair> {
        let mut pairs = self.pairs.iter();
        pairs.find(|pair| pair.inputs == inputs && pair.outputs == outputs)
    }
}

/// The sets for this CPU without those that `isa_off` forbids, the fastest first.
pub(crate) fn sets(isa_off: IsaSet) -> impl Iterator<Item = &'static KernelSet> {
    let isa = cpu().without(isa_off);
    SETS.into_iter().filter(move |set| isa.holds(set.needs))
}

/// The length of an SVE register, or 0 without SVE. Linux keeps it per thread and new threads inherit it, so one answer
/// holds for a program that does not change it.
#[cfg(target_arch = "aarch64")]
pub(crate) fn sve_bytes() -> usize {
    /// # Safety
    ///
    /// The CPU has SVE.
    #[target_feature(enable = "sve")]
    unsafe fn count_bytes() -> usize {
        let bytes: usize;
        // SAFETY: the caller proved that the CPU has SVE. CNTB only writes the register that it names.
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

/// One kernel call of a plan. It covers a part of the matrix: some of the inputs and some of the outputs.
struct Part {
    kernel: KernelFn,
    /// The argument of the kernel. It is empty when the matrix is built into the kernel.
    matrix: Vec<u64>,
    /// The same kernel with a longer pass, and that pass.
    wide: Option<(KernelFn, usize)>,
    in_from: usize,
    out_from: usize,
    inputs: usize,
    outputs: usize,
}

/// A coding turned into kernel calls. It does not change after it is built.
struct Plan {
    parts: Vec<Part>,
    /// The longest pass of the parts.
    bytes: usize,
    /// Whether the plan overwrites its outputs or adds to them.
    clear: bool,
    /// Codes a rest that is shorter than a pass. Only a plan of one part has it.
    tail: Option<KernelFn>,
}

impl Plan {
    /// The size of the arguments, which are most of a plan.
    fn bytes_held(&self) -> usize {
        let of_part = |part: &Part| size_of::<Part>() + size_of_val(&part.matrix[..]);
        self.parts.iter().map(of_part).sum()
    }
}

/// A coding, as the key of its plan.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ArgKey {
    inputs: usize,
    outputs: usize,
    clear: bool,
    /// The cache holds a key twice, in its map and in its order. The `Arc` lets both share the bytes.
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

/// The kernel that runs machine code. It keeps the plan of every coding, because a server that lost a drive codes with
/// the same matrix for every block.
pub struct MachineKernel {
    /// The fastest first.
    sets: Vec<&'static KernelSet>,
    /// The first coding, which is the encode of most codecs. Finding it takes no lock.
    first: OnceLock<(ArgKey, Option<Plan>)>,
    plans: Cache<ArgKey, Plan>,
}

impl MachineKernel {
    /// The kernel for this CPU.
    pub fn new() -> Self {
        Self::allowed(IsaSet::default())
    }

    /// The kernel for this CPU without the instruction sets `isa_off`.
    pub(crate) fn allowed(isa_off: IsaSet) -> Self {
        Self::over(sets(isa_off).collect())
    }

    fn over(sets: Vec<&'static KernelSet>) -> Self {
        Self {
            sets,
            first: OnceLock::new(),
            plans: Cache::default(),
        }
    }

    /// The name of the first set, or that of [`TableKernel`] without a set.
    pub fn table_name(&self) -> &'static str {
        let head = self.sets.first();
        head.map_or_else(|| TableKernel.name(), |set| set.name)
    }

    pub(crate) fn table_names(&self) -> Vec<&'static str> {
        self.sets.iter().map(|set| set.name).collect()
    }

    /// The plan of a coding, or `None` when no set has kernels for it.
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

    /// Shards of different lengths go to [`TableKernel`], which stops at the shorter one of a pair.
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
        run_plan(plan, coefs, inputs, outputs, width);
    }
}

/// Runs a plan over shards of `width` bytes. The parts code the whole passes. The masked kernel codes the rest. Without
/// one, a plan that overwrites its outputs runs the last whole pass of the shards again, which overlaps the pass before
/// it and writes the same bytes. [`TableKernel`] does what is left.
fn run_plan(plan: &Plan, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], width: usize) {
    debug_assert!(
        plan.tail.is_none() || plan.parts.len() == 1,
        "only the plan of one row has a masked kernel"
    );
    let whole = width & !(plan.bytes - 1);
    let tail = plan.tail.filter(|_| whole != width);
    if whole == 0 && tail.is_none() {
        return run_portable(plan, coefs, inputs, outputs, 0);
    }
    let in_headers = headers_in(inputs);
    let out_headers = headers_out(outputs);
    let run = |part: &Part, kernel: KernelFn, start: usize, n: usize| {
        debug_assert!(part.in_from + part.inputs <= in_headers.len());
        debug_assert!(part.out_from + part.outputs <= out_headers.len());
        debug_assert!(n != 0);
        // SAFETY: `call_width` proved that every shard holds at least `start + n` bytes, and the kernel touches no byte
        // beyond them. The lists hold one header per shard. The part indexes from its own corner, whose counts are
        // those of the kernel. The argument holds every coefficient of the part in the form of the set, or it is empty
        // when the matrix is built into the kernel. `sets` returned only sets that the CPU can run. The type of the
        // kernel names its calling convention, and `xtask lower` checked in the object file that the kernel keeps to
        // it, calls nothing and uses little stack.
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
    // Codes `n` bytes, a multiple of every pass. A wide kernel takes as much as it can.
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
        // The masked kernel stops at the count that it is given, which is the end of the shards.
        Some(tail) => run(&plan.parts[0], tail, whole, width - whole),
        None if plan.clear && whole != 0 && whole != width => {
            run_parts(width - plan.bytes, plan.bytes);
        }
        None => run_portable(plan, coefs, inputs, outputs, whole),
    }
}

/// Codes from `whole` to the end of the shards in Rust.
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

/// The length that all shards have, or `None` when they differ.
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

fn headers_in(inputs: &[&[u8]]) -> Vec<SliceHeader> {
    inputs
        .iter()
        .map(|shard| SliceHeader::input(shard))
        .collect()
}

fn headers_out(outputs: &mut [&mut [u8]]) -> Vec<SliceHeader> {
    outputs
        .iter_mut()
        .map(|shard| SliceHeader::output(shard))
        .collect()
}

/// Builds the plan of a coding from the first set that has kernels for its shape. `None` also answers a call without
/// shards, or with the wrong count of coefficients.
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

/// The plan that runs `row`, or `None` when the row cannot do this coding.
fn plan_of_row(set: &KernelSet, row: &Row, coefs: &[u8], clear: bool) -> Option<Plan> {
    let (kernel, tail) = if clear {
        (row.kernel, row.tail)
    } else {
        (row.add?, None)
    };
    Some(Plan {
        parts: vec![Part {
            kernel,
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

/// The kernels of `pair` that overwrite the outputs, or those that add to them.
fn builds(pair: &Pair, writes: bool) -> (KernelFn, Option<(KernelFn, usize)>) {
    if writes {
        (pair.kernel, pair.wide.map(|(bytes, wide, _)| (wide, bytes)))
    } else {
        (pair.add, pair.wide.map(|(bytes, _, wide)| (wide, bytes)))
    }
}

/// The plan that cuts the matrix into parts of at most [`GROUP_MAX`] inputs and outputs. The first part of an output
/// overwrites it, and the others add to it.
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

/// Writes a part of the matrix in the form that the kernels read. The coefficient of input j and output i is entry `j *
/// outputs + i`. `stride` is the count of coefficients per row of `coefs`.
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

/// Multiplies `input` by one constant with the 1x1 kernels of `set`, over whole passes, and returns the count of bytes
/// it coded. With `clear` it overwrites `output`, and without it adds. The CPU must be able to run `set`, as it can for
/// every set of [`sets`].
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
        // SAFETY: both buffers hold at least `whole` bytes, and the kernel touches no byte beyond them. Each list has
        // the one entry of a 1x1 shape, and `constant` holds its one coefficient. The caller proved that the CPU can
        // run the set. The rest is as in `run_plan`.
        unsafe { kernel(constant.as_ptr().cast(), &input, &mut output, 0, whole) }
    }
    whole
}

#[cfg(test)]
mod tests;
