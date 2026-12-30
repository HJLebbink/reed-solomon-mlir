//! The generated kernels of the dispatch tables, checked against the portable kernel.
//!
//! The rows and the kernel pairs of the tables come from the files that `cargo xtask lower` writes into the crate.
//! The test therefore walks exactly what the dispatch of the crate walks. Each row and each pair codes a call of its
//! own shape, in the form that writes its outputs and in the form that binary XORs into them. The bytes are compared
//! with those the portable kernel gives for the same coefficients and the same shards.
//!
//! The two tables of the AVX-512 targets also hold a masked build of their shapes, which codes the
//! bytes a block loop leaves below its last whole pass. The test names the build that coded every call:
//! the block loop alone, the block loop and the masked kernel, the masked kernel alone, or the portable
//! kernel alone. The two smallest sizes of [`SIZES`] are where a masked kernel runs alone.
//!
//! The file runs on arm64 and on x86-64 only: the generated machine code and the module that runs it exist on no
//! other target.

#![cfg(any(
    all(target_arch = "aarch64", target_os = "linux"),
    all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )
))]

mod common;

use common::{Rand, fnv1a, refs, views};
#[cfg(target_arch = "aarch64")]
use reedsolomon::neon::{NeonKernel as Generated, Ran, Table, pairs, rows};
#[cfg(target_arch = "x86_64")]
use reedsolomon::x86::{Ran, Table, X86Kernel as Generated, pairs, rows};
use reedsolomon::{Kernel, Options, ReedSolomon, TableKernel};

/// The count of bytes of every shard of a coding that a row or a pair is checked at. The two smallest
/// counts lie below the block loop of every kernel whose loop is wider than they are. In that case a
/// masked kernel of a row codes the call alone. Where the row has no masked kernel, the portable
/// kernel codes the call.
const SIZES: [usize; 6] = [1, 63, 4096, 4133, 87382, 131072];

/// The size of the block of the codec test, in bytes.
const BLOCK: usize = 1 << 20;

/// The shapes of the codec test: the two that a storage server encodes.
const SHAPES: [(usize, usize); 2] = [(8, 4), (12, 4)];

/// The build that has to code a call of `width` bytes. `bytes` is the count one pass of the block loop
/// covers, and `tail` says whether the row has a masked kernel for the form of the call.
///
/// The block loop codes the whole passes. The masked kernel codes the bytes they leave, or the whole call
/// when it is shorter than one pass. Without a masked kernel, the portable kernel codes those bytes.
fn expected(width: usize, bytes: usize, tail: bool) -> Ran {
    let whole = width & !(bytes - 1);
    match whole {
        0 if tail => Ran::TailOnly,
        0 => Ran::NoKernel,
        left if left < width && tail => Ran::KernelAndTail,
        _ => Ran::Kernel,
    }
}

/// Codes one call with the portable kernel and with the machine code that `generated` names. It requires the
/// two lists of outputs to be equal byte for byte, and `generated` to report `expect`.
///
/// `inputs` holds the shards the coding reads. `start` holds the bytes every output starts with, so both
/// kernels see the same bytes in both forms of the outputs. `at` names the call in a failure message.
fn compare(
    at: &str,
    coefs: &[u8],
    inputs: &[Vec<u8>],
    start: &[Vec<u8>],
    clear: bool,
    expect: Ran,
    generated: impl FnOnce(&[&[u8]], &mut [&mut [u8]]) -> Ran,
) -> Ran {
    let inputs = refs(inputs);
    let mut want = start.to_vec();
    TableKernel.code(coefs, &inputs, &mut views(&mut want), clear);
    let mut have = start.to_vec();
    let ran = generated(&inputs, &mut views(&mut have));

    assert_eq!(ran, expect, "{at}: the call was coded by something else");
    for (index, (want, have)) in want.iter().zip(&have).enumerate() {
        assert!(want == have, "{at}: output {index} differs");
    }
    ran
}

/// The bytes on either side of a shard of [`compare_around_a_pass`] that no kernel may change.
const GUARD: usize = 64;

/// Codes calls of `inputs` by `outputs` shards whose lengths stand around one pass of `bytes` bytes, with
/// the portable kernel and with the machine code that `generated` names. Every shard starts at an odd
/// address of its own. Every byte has to match, those next to the outputs too.
///
/// `coefs` holds the coefficients of the call, and `clear` picks its form. `at` names the kernel in a
/// failure message.
fn compare_around_a_pass(
    at: &str,
    (inputs, outputs, bytes): (usize, usize, usize),
    coefs: &[u8],
    clear: bool,
    random: &mut Rand,
    generated: impl Fn(&[&[u8]], &mut [&mut [u8]]) -> Ran,
) {
    for size in [
        bytes - 1,
        bytes,
        bytes + 1,
        2 * bytes - 1,
        2 * bytes,
        3 * bytes + 1,
    ] {
        // Shard `index` starts at an odd offset below 64 inside its guard.
        let range = |index: usize| {
            let start = GUARD + (2 * index + 1) % 64;
            start..start + size
        };
        let sources = random.shards(inputs, 3 * GUARD + size);
        let views: Vec<&[u8]> = sources
            .iter()
            .enumerate()
            .map(|(index, shard)| &shard[range(index)])
            .collect();
        let mut want = random.shards(outputs, 3 * GUARD + size);
        let mut have = want.clone();
        for (buffers, portable) in [(&mut want, true), (&mut have, false)] {
            let mut out: Vec<&mut [u8]> = buffers
                .iter_mut()
                .enumerate()
                .map(|(index, shard)| &mut shard[range(inputs + index)])
                .collect();
            if portable {
                TableKernel.code(coefs, &views, &mut out, clear);
            } else {
                generated(&views, &mut out);
            }
        }
        assert!(
            want == have,
            "{at}: {size} bytes at odd addresses, clear {clear}"
        );
    }
}

/// The invariant this guards covers every row and every kernel pair of every dispatch table that
/// the CPU runs. The machine code of that row or pair has to give the same bytes as
/// the same coding by the portable kernel. The same holds at every size of [`SIZES`], in the form
/// that writes its outputs and in the form that binary XORs into them.
///
/// A coding of a row of the coefficient-bit family takes the parity coefficients of the default matrix
/// of its shape, which the code of that row holds inside itself. Every other row and every pair takes
/// coefficients drawn at random.
#[test]
fn every_row_and_pair_codes_like_the_portable_kernel() {
    for table in Table::ALL {
        if !table.ready() {
            eprintln!(
                "table {table:?}: the CPU has none of its instructions, so it is not run here"
            );
            continue;
        }
        let kernel = Generated::pinned(table);
        let mut random = Rand {
            state: fnv1a(b"rows, pairs and tails against the portable kernel"),
        };
        let mut tally = Tally::default();

        for row in rows(table) {
            let mut coded = false;
            for clear in [true, false] {
                if !clear && row.add.is_none() {
                    // The row holds no build that binary XORs into its outputs, so it serves the form
                    // that writes them only.
                    tally.rows_without_add += 1;
                    continue;
                }
                // The masked kernel is the build of the shape that writes its outputs, so a coding that
                // keeps what its outputs hold never runs it.
                let tail = clear && row.tail.is_some();
                let coefs = match row.fixed {
                    Some(fixed) => fixed.to_vec(),
                    None => random.bytes(row.inputs * row.outputs),
                };
                coded = true;
                if tail {
                    tally.rows_with_tail += 1;
                }
                for (position, &size) in SIZES.iter().enumerate() {
                    let form = if clear { "writes" } else { "adds" };
                    let at = format!(
                        "{} row {} of {}x{} that {form} its outputs, {size} bytes",
                        kernel.table_name(),
                        row.name,
                        row.inputs,
                        row.outputs
                    );
                    let inputs = random.shards(row.inputs, size);
                    let start = random.shards(row.outputs, size);
                    let ran = compare(
                        &at,
                        &coefs,
                        &inputs,
                        &start,
                        clear,
                        expected(size, row.bytes, tail),
                        |views, out| kernel.code_row(row, &coefs, views, out, clear),
                    );
                    tally.count(ran, tail, position);
                }
            }
            if coded {
                tally.rows += 1;
            }
        }

        for pair in pairs(table) {
            tally.pairs += 1;
            for clear in [true, false] {
                let coefs = random.bytes(pair.inputs * pair.outputs);
                for (position, &size) in SIZES.iter().enumerate() {
                    let form = if clear { "writes" } else { "adds" };
                    let at = format!(
                        "{} pair of {}x{} that {form} its outputs, {size} bytes",
                        kernel.table_name(),
                        pair.inputs,
                        pair.outputs
                    );
                    let inputs = random.shards(pair.inputs, size);
                    let start = random.shards(pair.outputs, size);
                    let ran = compare(
                        &at,
                        &coefs,
                        &inputs,
                        &start,
                        clear,
                        expected(size, pair.bytes, false),
                        |views, out| kernel.code_pair(pair, &coefs, views, out, clear),
                    );
                    tally.count(ran, false, position);
                }
            }
        }

        let (row_count, pair_count) = (rows(table).len(), pairs(table).len());
        let Tally {
            rows,
            pairs,
            rows_without_add,
            rows_with_tail,
            loops,
            tails,
            both,
            loops_at,
            tails_at,
            calls_at,
        } = tally;
        let per_size: Vec<String> = SIZES
            .iter()
            .enumerate()
            .map(|(position, &size)| {
                format!(
                    "  {size} bytes: {} of {} calls ran a block loop and {} ran a masked kernel",
                    loops_at[position], calls_at[position], tails_at[position]
                )
            })
            .collect();
        eprintln!(
            "table {}: {rows} of {row_count} rows and {pairs} of {pair_count} pairs coded every size \
             of {SIZES:?} in both forms against the portable kernel; of those rows, {rows_with_tail} \
             hold a masked kernel; {loops} calls ran a block loop, {tails} calls ran a masked kernel \
             and {both} calls ran both builds; rows with no build that binary XORs into its outputs: \
             {rows_without_add}\n{}",
            kernel.table_name(),
            per_size.join("\n"),
        );
    }
}

/// The invariant this guards: the generated machine code of every table the CPU runs gives the same bytes as the
/// portable kernel. Both the encode of a 1 MiB block and the rebuild of one lost data shard of it are checked.
#[test]
fn a_mebiblock_encodes_and_rebuilds_like_the_portable_kernel() {
    let mut random = Rand {
        state: fnv1a(b"mebiblock of the block path"),
    };
    let payload = random.bytes(BLOCK);
    for (data, parity) in SHAPES {
        let portable =
            ReedSolomon::with_kernel(data, parity, &Options::new(), Box::new(TableKernel))
                .expect("the shape builds");
        let want = encode_of(&portable, &payload);

        for table in Table::ALL.into_iter().filter(|table| table.ready()) {
            let kernel = Box::new(Generated::pinned(table));
            let rs = ReedSolomon::with_kernel(data, parity, &Options::new(), kernel)
                .expect("the shape builds");
            let at = format!(
                "{} block of {data}+{parity}, table {table:?}",
                rs.kernel_name()
            );

            let got = encode_of(&rs, &payload);
            assert!(
                got == want,
                "{at}: the parity is not that of the portable kernel"
            );

            let mut lost = common::without(&want, &[0]);
            rs.reconstruct_data(&mut lost).expect("rebuild");
            assert!(
                lost[0].as_deref() == Some(want[0].as_slice()),
                "{at}: the rebuild of data shard 0 is not the shard the block held"
            );
            eprintln!("ok {at}: {BLOCK} bytes encoded and data shard 0 rebuilt");
        }
    }
}

/// The shards of an encode of `payload` by `rs`, the data shards followed by the parity shards.
fn encode_of(rs: &ReedSolomon, payload: &[u8]) -> Vec<Vec<u8>> {
    let mut buf = vec![0u8; rs.split_buffer_len(payload.len())];
    buf[..payload.len()].copy_from_slice(payload);
    let mut shards = rs.split(&mut buf, payload.len()).expect("split");
    rs.encode(&mut shards).expect("encode");
    shards.iter().map(|shard| shard.to_vec()).collect()
}

/// The invariant this guards: every row and every kernel pair gives the bytes of the portable kernel at the
/// lengths around one pass of its block loop, whatever address a shard starts at. No kernel writes a byte
/// next to an output.
#[test]
fn every_row_and_pair_codes_misaligned_shards_around_one_pass() {
    for table in Table::ALL.into_iter().filter(|table| table.ready()) {
        let kernel = Generated::pinned(table);
        let mut random = Rand {
            state: fnv1a(b"misaligned shards around one pass"),
        };
        for row in rows(table) {
            let shape = (row.inputs, row.outputs, row.bytes);
            let coefs = match row.fixed {
                Some(fixed) => fixed.to_vec(),
                None => random.bytes(row.inputs * row.outputs),
            };
            for clear in [true, false] {
                if clear || row.add.is_some() {
                    compare_around_a_pass(
                        row.name,
                        shape,
                        &coefs,
                        clear,
                        &mut random,
                        |views, out| kernel.code_row(row, &coefs, views, out, clear),
                    );
                }
            }
        }
        for pair in pairs(table) {
            let bytes = pair.wide.map_or(pair.bytes, |(bytes, ..)| bytes);
            let shape = (pair.inputs, pair.outputs, bytes);
            let at = format!("{table:?} pair of {}x{}", pair.inputs, pair.outputs);
            let coefs = random.bytes(pair.inputs * pair.outputs);
            for clear in [true, false] {
                compare_around_a_pass(&at, shape, &coefs, clear, &mut random, |views, out| {
                    kernel.code_pair(pair, &coefs, views, out, clear)
                });
            }
        }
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
    let kernel = Generated::new();
    let mut random = Rand {
        state: fnv1a(b"shapes with and without an sve row"),
    };
    for (inputs, outputs, want) in [
        (8, 4, "mulSve256_8x4_"),
        (10, 10, "mulNeon_10x10_"),
        (20, 4, "groups of 20x4"),
    ] {
        let coefs = random.bytes(inputs * outputs);
        let name = kernel.plan_name(&coefs, inputs, outputs, true);
        let name = name.expect("a table of the CPU serves the shape");
        assert!(name.starts_with(want), "{inputs}x{outputs} runs {name}");
    }
    let row = &rows(Table::Sve256)[0];
    let fixed = row.fixed.expect("the coefficient-bit rows stand first");
    let name = kernel.plan_name(fixed, row.inputs, row.outputs, true);
    assert_eq!(name.as_deref(), Some(row.name));
    assert!(row.name.starts_with("mulNeon_"), "{}", row.name);
}

/// The count of calls a table made and how each of them was coded.
#[derive(Default)]
struct Tally {
    /// Rows that coded at least one call.
    rows: usize,
    /// Kernel pairs that coded at least one call.
    pairs: usize,
    /// Rows skipped in the form that binary XORs into the outputs, for want of that build.
    rows_without_add: usize,
    /// Calls of a form that a masked kernel serves, of a row that has one.
    rows_with_tail: usize,
    /// Calls that a block loop of a kernel coded for at least one whole pass.
    loops: usize,
    /// Calls that a masked kernel coded any part of.
    tails: usize,
    /// Calls that ran a block loop and a masked kernel both.
    both: usize,
    /// Calls that a block loop coded, one entry per size of [`SIZES`].
    loops_at: [usize; SIZES.len()],
    /// Calls that a masked kernel coded any part of, one entry per size of [`SIZES`].
    tails_at: [usize; SIZES.len()],
    /// Calls made, one entry per size of [`SIZES`].
    calls_at: [usize; SIZES.len()],
}

impl Tally {
    /// Records one call, made at the size of [`SIZES`] at `position`. `tail` says that the row of the
    /// call has a masked kernel and coded the form that kernel serves. A call that the portable kernel
    /// coded alone then counts as `Ran::NoKernel` and not as `Ran::NoBuild`.
    fn count(&mut self, ran: Ran, tail: bool, position: usize) {
        self.calls_at[position] += 1;
        match ran {
            Ran::Kernel => {
                self.loops += 1;
                self.loops_at[position] += 1;
            }
            Ran::KernelAndTail => {
                self.loops += 1;
                self.loops_at[position] += 1;
                self.tails += 1;
                self.tails_at[position] += 1;
                self.both += 1;
            }
            Ran::TailOnly => {
                self.tails += 1;
                self.tails_at[position] += 1;
            }
            Ran::NoKernel => {
                assert!(
                    !tail,
                    "{position}: a row with a masked kernel left the whole call to the portable kernel"
                );
            }
            Ran::NoBuild => {
                assert!(
                    !tail,
                    "{position}: a row that holds no build of the form was asked for that form"
                );
            }
        }
    }
}
