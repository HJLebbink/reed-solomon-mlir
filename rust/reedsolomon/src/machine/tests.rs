//! Compares every kernel that this CPU can run with [`TableKernel`].

use super::*;
use crate::leopard::tests::common::{Rand, fnv1a};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The bytes around a shard, which must not change.
const GUARD: usize = 64;

/// Compares the kernels of `rows` and `pairs` with [`TableKernel`], for lengths around one pass and that of a MinIO
/// shard. Every shard starts at an odd address.
fn check(
    set: &KernelSet,
    (rows, pairs): (&'static [Row], &'static [Pair]),
    (inputs, outputs, bytes): (usize, usize, usize),
    fixed: Option<&[u8]>,
    clear: bool,
    random: &mut Rand,
) {
    // Alone in its set, no other kernel can hide a wrong one.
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
    for set in sets(IsaSet::default()) {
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

/// The SVE table goes first, with the coefficient-bit kernels of NEON among its rows. A shape without a row there runs
/// the NEON table.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
#[test]
fn a_shape_without_an_sve_row_runs_the_neon_table() {
    if MachineKernel::new().table_name() != "sve256" {
        eprintln!("the CPU cannot run the sve256 table, so its order is not checked here");
        return;
    }
    let kernel = MachineKernel::new();
    let mut random = Rand {
        state: fnv1a(b"shapes with and without an sve row"),
    };
    // The first kernel of a plan shows which table it came from.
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

/// How often the kernel of [`counting_kernel`] ran.
static CALLS: AtomicUsize = AtomicUsize::new(0);

/// A kernel that only counts its calls.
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

/// [`TableKernel`] writes the same bytes, so a comparison would not show a kernel that never runs.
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
        name: "counting",
        rows: &[],
        pairs: Box::leak(Box::new([pair])),
        form: Form::Nibbles(16),
        needs: IsaSet::default(),
        leopard: None,
    };
    let kernel = MachineKernel::over(vec![Box::leak(Box::new(set))]);
    let (input, mut output) = ([0; 128], [0; 128]);
    // The first coding, one with another matrix, and one that adds to its outputs.
    for (coef, clear) in [(2, true), (3, true), (2, false)] {
        kernel.code(&[coef], &[&input], &mut [&mut output], clear);
    }
    assert_eq!(CALLS.load(Ordering::Relaxed), 3);
}

/// A codec without options uses the fastest table.
#[test]
fn a_codec_runs_the_first_table_of_the_cpu() {
    let first = sets(IsaSet::default()).next();
    let codec = crate::ReedSolomon::new(12, 4).unwrap();
    assert_eq!(codec.kernel_name(), first.map_or("table", |set| set.name));
}
