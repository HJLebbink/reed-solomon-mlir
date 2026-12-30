# The tool `xtask`

`xtask` is the developer tool of this repository, written in Rust. Run it from `rust/` as
`cargo xtask <command>`. `cargo xtask <command> --help` lists every flag of a command.

| Command      | What it does                                                                  |
| ------------ | ----------------------------------------------------------------------------- |
| `lower`      | writes the generated files of the Go package and of the Rust crate            |
| `test`       | runs the checks that [testing.md](testing.md) lists                           |
| `vectors`    | writes the vector file of the Rust crate again, from upstream                 |
| `bench`      | times the benchmarks of `go/` against another tree or against upstream        |
| `search`     | finds the fastest kernel variant per shape: `gen`, `pick` and `clean`         |
| `search net` | searches the XOR networks in `kernels/nets/`, as [nets.md](nets.md) describes |

## `lower`

`lower` turns the MLIR sources into the generated files. [lowering.md](lowering.md) describes the
steps and lists the files.

    cargo xtask lower                 # writes the files into go/ and into the crate
    cargo xtask lower --check         # writes nothing, and fails with the name of each file that differs
    cargo xtask lower --out <dir>     # takes another checkout of the Go package

The files of the crate always go into `rust/reedsolomon/src/` of this repository, also with `--out`.

## `vectors`

`vectors` writes `rust/reedsolomon/testdata/vectors.bin` again. The file holds what upstream computes
at the commit that the tool pins, so every run writes the same bytes. The command copies upstream,
adds the writer `rust/reedsolomon/testdata/rs_vectors_test.go` to the copy and runs it there.

The go command downloads upstream. On a machine without network, `--package <dir>` names a local copy
at the pinned commit. The command writes nothing into that directory.

## `bench`

`bench` builds one test binary per tree and runs the two in turn. It prints the median, the slowest
and the fastest run of every benchmark.

    cargo xtask bench --base upstream
    cargo xtask bench --base upstream --filter BenchmarkBlock --count 10 --cpu 8
    cargo xtask bench --base upstream --grid --count 10 --cpu 8

`--base upstream` takes a copy of upstream, as `vectors` makes it. The command adds
`go/block_test.go`, `go/api_bench_test.go` and `go/isa_bench_test.go` to the copy. These files call
only the API that both packages share.

`--grid` makes the block benchmarks walk the 64 shapes of a MinIO erasure set that
[workload.md](workload.md) counts, on one goroutine. A row carries the name of its shape:
`BenchmarkBlock/8x4` is the encode of 8 data shards and 4 parity shards. The grid leaves out a rebuild
case that loses more shards than the shape has parity, and a case that repeats another one.

## `search`

`search` ranks the kernel variants of a shape on the machine at hand:

1. `search gen --arch <amd64 or arm64>` lowers the variants, ranks their block loops with `llvm-mca`,
   and writes those worth timing into `go/` under the build tag `gf256search`.
2. In `go/`, `go test -tags gf256search -run TestGF256Search` checks the variants against the portable
   kernel. `go test -tags gf256search -run - -bench BenchmarkGF256Search` times them.
   `BenchmarkGF256SearchBlock` times them at 4096 bytes and at the shard of a 1 MiB block.
3. `search pick <file>` reads the output of a benchmark. It prints every variant beside the kernel that
   the dispatch runs today, and the winner per shape.
4. `search clean` removes the files that `gen` wrote.

**The variants.** `gen` takes any shape that `--shapes` names, such as `12x4`. A name such as
`12x4/u1l` takes one setting only. A variant is a target, a setting and a scheduling model, as
`neon_u2l_x925`. [kernels.md](kernels.md) explains the parts. `gen` keeps the fastest variant of every
setting, and beside them the best `--keep` within 10 percent of the best modeled cycles.

**The coefficient-bit variants.** For every target, `gen` also builds coefficient-bit kernels of the
shape, such as `neon_cbit2_u2_x925`. Their beta is the one with the fewest operations in the greedy
network, or 2 on a target without GFNI. `pick` compares them with the table variants. They never win a
shape, because such a kernel codes one matrix only.

**The winner.** To pin a winner, write the text behind its target into the line of the shape in
`kernels/rows/`. The winner `neon_u2l_x925` becomes the setting `u2l_x925`.

## Shared flags

| Flag      | Meaning                                                   | When left out            |
| --------- | --------------------------------------------------------- | ------------------------ |
| `--out`   | the directory of the Go package to work on                | `go/` of this repository |
| `--llvm`  | the directory of the LLVM and MLIR tools                  | the tools on `PATH`      |
| `--work`  | where a run writes its files, which it removes at its end | `rust/target/xtask`      |
| `--color` | `auto`, `always` or `never`                               | `auto`: color a terminal |

`test` without `--out` checks the Rust workspace instead.

## Requirements

`lower` needs `mlir-opt`, `mlir-translate`, `opt`, `llc`, `llvm-mc` and `llvm-objdump`. `search gen`
also needs `llvm-mca`. LLVM 23.1.6 and 23.1.7 write the committed bytes. Another version may write
other bytes, and `lower --check` then fails.

## Change a kernel or add a shape

1. Change the MLIR, or add the shape to the file of its target in `kernels/rows/`.
   `rust/xtask/src/rows.rs` explains the lines. The tag of a coefficient-bit row is its beta. A row
   without a tag takes its betas from the table `UNTAGGED` in `rust/xtask/src/cbit.rs`.
2. Run `cargo xtask lower`.
3. Run `cargo xtask test --out ../go`.
4. Rank the variants with `search` on the machine that will run them.
5. Write the fastest setting into the line of the shape. Keep the row only when `cargo xtask bench`
   shows that `BenchmarkBlock` is faster with it.

## No environment variables

No program in this repository reads or sets an environment variable. A flag, a file in this
repository or an argument carries every setting, so the same arguments give the same result on every
machine. The rule covers variables that standard functions read, such as the temporary directory: a
program that needs scratch space takes `--work`.

Three things are allowed:

- Constants that Cargo fixes at build time, such as `env!("CARGO_MANIFEST_DIR")`.
- Finding other programs on `PATH`.
- `cargo xtask test` names the architecture to the go command with `GOARCH`, because the go command
  takes it from no flag.
