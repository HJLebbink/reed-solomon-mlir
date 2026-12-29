//! The generated kernels of the three dispatch tables of arm64, checked against the portable kernel.
//!
//! The rows and the kernel pairs of the tables come from the three files that `cargo xtask lower`
//! writes into the crate. The test therefore walks exactly what the dispatch of the crate walks. Each
//! row and each pair codes a call of its own shape, in the form that writes its outputs and in the
//! form that binary XORs into them. The bytes are compared with those the portable kernel gives for
//! the same coefficients and the same shards.
//!
//! The file is arm64 only: the generated machine code and the module that runs it exist on no other
//! target.

#![cfg(all(target_arch = "aarch64", target_os = "linux"))]

mod common;
#[path = "common/compare.rs"]
mod compare;

use common::{fnv1a, Rand};
use compare::{
    a_mebiblock_codes_like_the_portable_kernel, compare, compare_around_a_pass, expected,
    random_coefs, shards, SIZES,
};
use reedsolomon::neon::{pairs, rows, NeonKernel, Ran, Table};
use reedsolomon::Kernel;

/// The invariant this guards covers every row and every kernel pair of every table the CPU runs. The machine
/// code of that row or pair has to give the same bytes as the same coding by the portable kernel. The
/// same holds at every size of [`SIZES`], in the form that writes its outputs and in the form that
/// binary XORs into them.
///
/// A coding of a row of the coefficient-bit family takes the parity coefficients of the default matrix
/// of its shape, which the code of that row holds inside itself. Every other row and every pair takes
/// coefficients drawn at random.
#[test]
fn every_row_and_pair_of_the_arm64_tables_codes_like_the_portable_kernel() {
    for table in Table::ALL {
        if !table.ready() {
            eprintln!("table {table:?}: the CPU cannot run it, so it is not run here");
            continue;
        }
        let kernel = NeonKernel::pinned(table);
        let mut gen = Rand {
            state: fnv1a(b"neon rows and pairs against the portable kernel"),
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
                let coefs = match row.fixed {
                    Some(fixed) => fixed.to_vec(),
                    None => random_coefs(&mut gen, row.inputs * row.outputs),
                };
                coded = true;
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
                        expected(size, row.bytes, false),
                        |views, out| kernel.code_row(row, &coefs, views, out, clear),
                    );
                    tally.count(ran, position);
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
                    tally.count(ran, position);
                }
            }
        }

        let (row_count, pair_count) = (rows(table).len(), pairs(table).len());
        let Tally {
            rows,
            pairs,
            rows_without_add,
            kernels,
            tails,
            kernels_at,
            calls_at,
        } = tally;
        let per_size: Vec<String> = SIZES
            .iter()
            .enumerate()
            .map(|(position, &size)| {
                format!(
                    "  {size} bytes: {} of {} calls ran a kernel of the table",
                    kernels_at[position], calls_at[position]
                )
            })
            .collect();
        eprintln!(
            "table {}: {rows} of {row_count} rows and {pairs} of {pair_count} pairs coded every size \
             of {SIZES:?} in both forms against the portable kernel; {kernels} codings ran a kernel of \
             the table and {tails} fell below one pass of a block loop; {rows_without_add} rows hold no \
             build that binary XORs into its outputs\n{}",
            kernel.table_name(),
            per_size.join("\n"),
        );
    }
}

/// The invariant this guards: the generated kernels of every table give the same bytes as the
/// portable kernel. Both the encode of a 1 MiB block and the rebuild of one lost data shard of it are
/// checked.
#[test]
fn a_mebiblock_encodes_and_rebuilds_like_the_portable_kernel() {
    a_mebiblock_codes_like_the_portable_kernel(b"neon mebiblock of the block path", || {
        Table::ALL
            .into_iter()
            .filter(|table| table.ready())
            .map(|table| {
                let kernel: Box<dyn Kernel> = Box::new(NeonKernel::pinned(table));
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
        let kernel = NeonKernel::pinned(table);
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

/// The invariant this guards: a CPU with SVE registers of 256 bits runs the rows of the `sve256` table first,
/// among them the coefficient-bit kernels of NEON. A shape without such a row runs the row or the kernel pairs
/// of the NEON table behind it.
#[test]
fn a_shape_without_an_sve_row_runs_the_neon_table() {
    if !Table::Sve256.ready() {
        eprintln!("the CPU cannot run the sve256 table, so its order is not checked here");
        return;
    }
    let kernel = NeonKernel::new();
    let mut gen = Rand {
        state: fnv1a(b"shapes with and without an sve row"),
    };
    for (inputs, outputs, want) in [
        (8, 4, "mulSve256_8x4_"),
        (10, 10, "mulNeon_10x10_"),
        (20, 4, "groups of 20x4"),
    ] {
        let coefs = random_coefs(&mut gen, inputs * outputs);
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
    /// Calls that a kernel of the table coded for at least one whole pass of its block loop.
    kernels: usize,
    /// Calls below one whole pass of a block loop, which the portable kernel coded alone.
    tails: usize,
    /// Calls that a kernel of the table coded, one entry per size of [`SIZES`].
    kernels_at: [usize; SIZES.len()],
    /// Calls made, one entry per size of [`SIZES`].
    calls_at: [usize; SIZES.len()],
}

impl Tally {
    /// Records one call, made at the size of [`SIZES`] at `position`. A call that ran no build at all
    /// is a bug in this file, which picks a form the row holds.
    fn count(&mut self, ran: Ran, position: usize) {
        self.calls_at[position] += 1;
        match ran {
            Ran::Kernel => {
                self.kernels += 1;
                self.kernels_at[position] += 1;
            }
            Ran::NoKernel => self.tails += 1,
            Ran::NoBuild => {}
            Ran::KernelAndTail | Ran::TailOnly => unreachable!("arm64 has no masked kernel"),
        }
    }
}
