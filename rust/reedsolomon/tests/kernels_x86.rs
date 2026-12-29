//! The generated machine code of the four dispatch tables of amd64, checked against the portable
//! kernel.
//!
//! The rows and the kernel pairs of the four tables come from the four files that `cargo xtask lower`
//! writes into the crate. The test therefore walks exactly what the dispatch of the crate walks. Each
//! row and each pair codes a call of its own shape, in the form that writes its outputs and in the
//! form that binary XORs into them. The bytes are compared with those the portable kernel gives for
//! the same coefficients and the same shards.
//!
//! The two tables of the AVX-512 targets also hold a masked build of their shapes, which codes the
//! bytes a block loop leaves below its last whole pass. The test names the build that coded every call:
//! the block loop alone, the block loop and the masked kernel, the masked kernel alone, or the portable
//! kernel alone. The two smallest sizes of [`SIZES`] are where a masked kernel runs alone.
//!
//! The file is x86-64 only: the generated machine code and the module that runs it exist on no other
//! target.

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

mod common;
#[path = "common/compare.rs"]
mod compare;

use common::{fnv1a, Rand};
use compare::{
    a_mebiblock_codes_like_the_portable_kernel, compare, compare_around_a_pass, expected,
    random_coefs, shards, SIZES,
};
use reedsolomon::x86::{pairs, rows, Ran, Table, X86Kernel};
use reedsolomon::Kernel;

/// The invariant this guards covers every row and every kernel pair of every dispatch table of
/// amd64 that the CPU runs. The machine code of that row or pair has to give the same bytes as
/// the same coding by the portable kernel. The same holds at every size of [`SIZES`], in the form
/// that writes its outputs and in the form that binary XORs into them.
///
/// A coding of a row of the coefficient-bit family takes the parity coefficients of the default matrix
/// of its shape, which the code of that row holds inside itself. Every other row and every pair takes
/// coefficients drawn at random.
#[test]
fn every_row_and_pair_of_the_amd64_tables_codes_like_the_portable_kernel() {
    for table in Table::ALL {
        if !table.ready() {
            eprintln!(
                "table {table:?}: the CPU has none of its instructions, so it is not run here"
            );
            continue;
        }
        let kernel = X86Kernel::pinned(table);
        let mut gen = Rand {
            state: fnv1a(b"amd64 rows, pairs and tails against the portable kernel"),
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
                    None => random_coefs(&mut gen, row.inputs * row.outputs),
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
                    let inputs = shards(row.inputs, size, &mut gen);
                    let start = shards(row.outputs, size, &mut gen);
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
                let coefs = random_coefs(&mut gen, pair.inputs * pair.outputs);
                for (position, &size) in SIZES.iter().enumerate() {
                    let form = if clear { "writes" } else { "adds" };
                    let at = format!(
                        "{} pair of {}x{} that {form} its outputs, {size} bytes",
                        kernel.table_name(),
                        pair.inputs,
                        pair.outputs
                    );
                    let inputs = shards(pair.inputs, size, &mut gen);
                    let start = shards(pair.outputs, size, &mut gen);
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

/// The invariant this guards: the generated machine code of every table the CPU runs gives the same
/// bytes as the portable kernel. Both the encode of a 1 MiB block and the rebuild of one lost data
/// shard of it are checked.
#[test]
fn a_mebiblock_encodes_and_rebuilds_like_the_portable_kernel() {
    a_mebiblock_codes_like_the_portable_kernel(b"amd64 mebiblock of the block path", || {
        Table::ALL
            .into_iter()
            .filter(|table| table.ready())
            .map(|table| {
                let kernel: Box<dyn Kernel> = Box::new(X86Kernel::pinned(table));
                (format!("{table:?}"), kernel)
            })
            .collect()
    });
}

/// The invariant this guards: every row and every kernel pair gives the bytes of the portable kernel at the
/// lengths around one pass of its block loop, whatever address a shard starts at. No kernel writes a byte
/// next to an output.
#[test]
fn every_row_and_pair_codes_misaligned_shards_around_one_pass() {
    for table in Table::ALL.into_iter().filter(|table| table.ready()) {
        let kernel = X86Kernel::pinned(table);
        let mut gen = Rand {
            state: fnv1a(b"misaligned shards around one pass"),
        };
        for row in rows(table) {
            let shape = (row.inputs, row.outputs, row.bytes);
            let coefs = match row.fixed {
                Some(fixed) => fixed.to_vec(),
                None => random_coefs(&mut gen, row.inputs * row.outputs),
            };
            for clear in [true, false] {
                if clear || row.add.is_some() {
                    compare_around_a_pass(
                        row.name,
                        shape,
                        &coefs,
                        clear,
                        &mut gen,
                        |views, out| kernel.code_row(row, &coefs, views, out, clear),
                    );
                }
            }
        }
        for pair in pairs(table) {
            let bytes = pair.wide.map_or(pair.bytes, |(bytes, ..)| bytes);
            let shape = (pair.inputs, pair.outputs, bytes);
            let at = format!("{table:?} pair of {}x{}", pair.inputs, pair.outputs);
            let coefs = random_coefs(&mut gen, pair.inputs * pair.outputs);
            for clear in [true, false] {
                compare_around_a_pass(&at, shape, &coefs, clear, &mut gen, |views, out| {
                    kernel.code_pair(pair, &coefs, views, out, clear)
                });
            }
        }
    }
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
                assert!(!tail, "{position}: a row with a masked kernel left the whole call to the portable kernel");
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
