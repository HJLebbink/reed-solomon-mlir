//! Every row and every kernel pair of the tables that the CPU runs, against the portable kernel.

use super::*;
use crate::leopard::tests::common::{Rand, fnv1a};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The bytes on either side of a shard that no kernel may change.
const GUARD: usize = 64;

/// Codes calls of `inputs` by `outputs` shards with the kernels of `set` that `rows` and `pairs` hold and with the
/// portable kernel. The lengths stand around one pass of `bytes` bytes, and one is that of a shard of a server. Every
/// shard starts at an odd address of its own. Every byte has to match, those next to the outputs too.
fn check(
    set: &KernelSet,
    (rows, pairs): (&'static [Row], &'static [Pair]),
    (inputs, outputs, bytes): (usize, usize, usize),
    fixed: Option<&[u8]>,
    clear: bool,
    random: &mut Rand,
) {
    // The set holds nothing else, so no earlier row covers the shape.
    let alone = KernelSet {
        rows,
        pairs,
        leopard: None,
        ..*set
    };
    let kernel = MachineKernel::over(vec![Box::leak(Box::new(alone))]);
    let coefs = fixed.map_or_else(|| random.bytes(inputs * outputs), <[u8]>::to_vec);
    assert!(kernel.plan(&coefs, inputs, outputs, clear).is_some());
    for size in [
        1,
        bytes - 1,
        bytes,
        bytes + 1,
        2 * bytes,
        3 * bytes + 1,
        87382,
    ] {
        let range = |index: usize| {
            let start = GUARD + (2 * index + 1) % 64;
            start..start + size
        };
        let sources = random.shards(inputs, 3 * GUARD + size);
        let views = sources.iter().enumerate();
        let views: Vec<&[u8]> = views.map(|(index, shard)| &shard[range(index)]).collect();
        let mut want = random.shards(outputs, 3 * GUARD + size);
        let mut have = want.clone();
        for (buffers, by) in [
            (&mut want, &TableKernel as &dyn Kernel),
            (&mut have, &kernel),
        ] {
            let out = buffers.iter_mut().enumerate();
            let mut out: Vec<&mut [u8]> = out
                .map(|(index, shard)| &mut shard[range(inputs + index)])
                .collect();
            by.code(&coefs, &views, &mut out, clear);
        }
        let name = set.name;
        assert!(
            want == have,
            "{name} {inputs}x{outputs}: {size} bytes, clear {clear}"
        );
    }
}

#[test]
fn every_row_and_pair_codes_like_the_portable_kernel() {
    let mut random = Rand {
        state: fnv1a(b"rows, pairs and tails against the portable kernel"),
    };
    for set in sets(0, IsaSet::default()) {
        for row in set.rows {
            let shape = (row.inputs, row.outputs, row.bytes);
            for clear in [true, false]
                .into_iter()
                .filter(|clear| *clear || row.add.is_some())
            {
                let only = (std::slice::from_ref(row), &[][..]);
                check(set, only, shape, row.fixed, clear, &mut random);
            }
        }
        for pair in set.pairs {
            let bytes = pair.wide.map_or(pair.bytes, |(bytes, ..)| bytes);
            let shape = (pair.inputs, pair.outputs, bytes);
            for clear in [true, false] {
                let only = (&[][..], std::slice::from_ref(pair));
                check(set, only, shape, None, clear, &mut random);
            }
        }
        eprintln!(
            "{}: {} rows and {} pairs",
            set.name,
            set.rows.len(),
            set.pairs.len()
        );
    }
}

/// The invariant this guards: a CPU with SVE registers of 256 bits runs the rows of the `sve256` table first,
/// among them the coefficient-bit kernels of NEON. A shape without such a row runs the row or the kernel pairs
/// of the NEON table behind it.
#[cfg(target_arch = "aarch64")]
#[test]
fn a_shape_without_an_sve_row_runs_the_neon_table() {
    if !Table::Sve256.ready() {
        eprintln!("the CPU cannot run the sve256 table, so its order is not checked here");
        return;
    }
    let kernel = MachineKernel::new();
    let mut random = Rand {
        state: fnv1a(b"shapes with and without an sve row"),
    };
    // The first kernel of the plan tells which table codes the shape.
    let first = |coefs: &[u8], inputs, outputs| {
        let plan = kernel.plan(coefs, inputs, outputs, true);
        plan.expect("a table of the CPU serves the shape").parts[0].kernel as usize
    };
    let [sve, neon, _] = &SETS;
    let row = |inputs, outputs| {
        let of_shape = |row: &&Row| (row.inputs, row.outputs) == (inputs, outputs);
        let row = sve
            .rows
            .iter()
            .find(|row| of_shape(row) && row.fixed.is_none());
        row.expect("a row of the shape").kernel as usize
    };
    assert_eq!(first(&random.bytes(32), 8, 4), row(8, 4));
    for (inputs, outputs) in [(10, 10), (20, 4)] {
        let coefs = random.bytes(inputs * outputs);
        let pair = neon.pair(10, outputs).expect("a pair of the grid");
        assert_eq!(first(&coefs, inputs, outputs), pair.kernel as usize);
    }
    let fixed = &sve.rows[0];
    let coefs = fixed.fixed.expect("the coefficient-bit rows stand first");
    assert_eq!(
        first(coefs, fixed.inputs, fixed.outputs),
        fixed.kernel as usize
    );
}

/// The calls of the kernel that [`counting_kernel`] declares.
static CALLS: AtomicUsize = AtomicUsize::new(0);

/// Declares a kernel that only counts its calls, in the convention of the generated kernels.
macro_rules! counting_kernel {
    ($abi:literal) => {
        unsafe extern $abi fn count(
            _: *const u8,
            _: *const SliceHeader,
            _: *mut SliceHeader,
            _: usize,
            _: usize,
        ) {
            CALLS.fetch_add(1, Ordering::Relaxed);
        }
    };
}
#[cfg(target_arch = "x86_64")]
counting_kernel!("sysv64");
#[cfg(not(target_arch = "x86_64"))]
counting_kernel!("C");

/// The portable kernel writes the same bytes as every generated one, so a comparison of bytes does not notice a
/// call that went there.
#[test]
fn a_coding_runs_the_kernels_of_its_plan() {
    let pair = Pair {
        inputs: 1,
        outputs: 1,
        bytes: 64,
        kernel: count,
        add: count,
        wide: None,
    };
    let set = KernelSet {
        rows: &[],
        pairs: Box::leak(Box::new([pair])),
        leopard: None,
        ..*SETS[0]
    };
    let kernel = MachineKernel::over(vec![Box::leak(Box::new(set))]);
    let (input, mut output) = ([0; 128], [0; 128]);
    // The first coding of a kernel, another matrix, and a coding that keeps what its outputs hold.
    for (coef, clear) in [(2, true), (3, true), (2, false)] {
        kernel.code(&[coef], &[&input], &mut [&mut output], clear);
    }
    assert_eq!(CALLS.load(Ordering::Relaxed), 3);
}
