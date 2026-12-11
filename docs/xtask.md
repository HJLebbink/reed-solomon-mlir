# The tool `xtask`

`xtask` is the developer tool of this repository, written in Rust. Run it from `rust/` as
`cargo xtask <command>`. `cargo xtask <command> --help` prints every flag of a command.

## Commands

| Command           | What it does                                                                                                    |
| ----------------- | --------------------------------------------------------------------------------------------------------------- |
| `lower`           | writes the 24 generated files, 18 into `go/` and six into `rust/reedsolomon/src/`; `--check` only compares them |
| `test`            | checks the Rust workspace, or with `--out` the Go package                                                       |
| `vectors`         | writes the vector file of the Rust crate again, from upstream                                                   |
| `bench`           | times the benchmarks of `go/` against another tree or against upstream                                          |
| `search`          | finds the fastest kernel variant per shape: `gen`, `pick`, `net`, `clean`                                       |
| `graph`           | draws the XOR network of a shape                                                                                |
| `export-upstream` | writes the kernel pairs of the grid as Go files for github.com/klauspost/reedsolomon                            |

### `lower`

`lower` turns the MLIR sources into the generated files of the package and of the Rust crate.
[lowering.md](lowering.md) describes the steps.

    cargo xtask lower                 # writes the generated files into go/ and the crate
    cargo xtask lower --check         # fails, naming each file, when either side differs
    cargo xtask lower --out <dir>     # writes the Go files into another checkout of the package

`--leo` lowers the Leopard kernels only, and leaves the six Rust files of the crate as they stand.
The six Rust files of a full run always go into `rust/reedsolomon/src/` of this worktree, also with
`--out`.

### `export-upstream`

`export-upstream` writes the kernels of this repository in the form that the Go package
github.com/klauspost/reedsolomon ("upstream") compiles in place of its avo matrix kernels.

    cargo xtask export-upstream --out <dir>           # writes six files into a checkout of upstream
    cargo xtask export-upstream --out <dir> --check   # fails, naming each file, when one differs

The command reads the generated files of `go/` and runs no LLVM tool. It writes one pair of files
per build:

- `galois_mlir_amd64.s` and `.go`: the GFNI tables of AVX-512 and of AVX2;
- `galois_mlir_pshufb_amd64.s` and `.go`: the AVX2 table, which upstream's `nopshufb` build leaves out;
- `galois_mlir_arm64.s` and `.go`: the NEON tables with and without SHA3.

Each table holds the 100 kernel pairs of the grid in `galois_gf256_dispatch_small_*.go`: one pair
per shape from 1x1 to 10x10. The `.s` file holds the machine code of each kernel byte for byte, with
its constant pool. The `.go` file holds the declarations and two functions per table that upstream
calls, for example `galMulSlicesGFNI` and `galMulSlicesGFNIXor`. A function picks the kernel by the
count of inputs and outputs.

Upstream codes a large matrix in groups of up to 10 inputs and 10 outputs. It codes the rest of the
bytes after the count that the last call returns. So every call of one coding must return the same
count. A function therefore rounds the count down to the largest block of its table, which the
constant `<function>Block` names. Every block is a power of two, so every kernel of the table codes
exactly that count. Upstream also cuts its work into pieces whose count is a multiple of 64 bytes:
`New` rounds the bytes of one round up to that multiple, and so does each of the three coding
functions. A kernel that codes more than 64 bytes per pass leaves the bytes of one whole piece to the
byte loop that upstream runs beside the kernels. The command therefore fails when the largest block of
a table is above 64 bytes, and its message names the table and every pair of it above 64 bytes. The
block of a table is the largest pass of its narrow kernels, because the wide kernels of a pair round
the count of a call down on their own. The pair of a shape normally runs the setting that
`grid_knob` gives it. In the AVX2 table that setting covers more than 64 bytes in one pass. Such a
pair names the two kernels of that setting too, with the pass of the block loop of each kernel.
Each exported function then codes such a shape in two calls: the wide kernel over the largest
multiple of its pass that the count holds, and the narrow kernel over the rest, which is 0 or 64
bytes. The export reads the wide kernels out of the same pair table the package reads, so the
exported function and the dispatch of the package run the same kernels of a shape.

Each declaration carries one sentence: the shape and the bytes per pass. One comment above the
kernels of a table says what they multiply with, what `matrix` holds and what their names say.

A kernel of the AVX2 table takes its nibble tables as `[]uint64` in `go/`. Upstream passes them as
`[]byte`, so the command changes the type of the declaration, and the comment of the table names the
offset in bytes. The machine code reads only the base pointer of the slice.

The command fails when a kernel uses an instruction of an extension that some CPU of its table
lacks: AVX-512 in the two 256-bit tables, GFNI in the AVX2 table, and SHA3 in the NEON table without
it.

### `test`

Without `--out`, `test` runs `cargo fmt --check`, `cargo clippy` and `cargo test` of the Rust
workspace. With `--out <dir>`, it runs gofmt, go vet and the short tests of the Go package in
`<dir>`. `--full` runs the whole test suite instead of the short one. The command stops at the
first check that fails. [testing.md](testing.md) describes the tests.

### `vectors`

`vectors` writes `rust/reedsolomon/testdata/vectors.bin` again. The file holds what upstream
computes at the commit that the tool pins, so every run writes the same bytes.

The command asks the go command for upstream at that commit and copies it into the work directory.
It adds the writer `rust/reedsolomon/testdata/rs_vectors_test.go` to the copy and runs it there.
On a machine without network, `--package <dir>` names a local copy of upstream at the pinned
commit. The command copies that directory and writes nothing into it.

### `bench`

`bench` times the package that `--out` names against the tree that `--base` names. It builds one
test binary per tree and runs the two binaries in turn.

    cargo xtask bench --base upstream
    cargo xtask bench --base upstream --filter BenchmarkBlock --count 10 --cpu 8

`--base upstream` takes upstream at the pinned commit, copied the way `vectors` copies it. The
command adds `go/block_test.go`, `go/api_bench_test.go` and `go/isa_bench_test.go` to that copy.
These files call only the API that both packages share, so both trees run the same benchmarks
under the same names.

| Flag        | Meaning                                                   |
| ----------- | --------------------------------------------------------- |
| `--filter`  | the benchmarks to run, passed to `-test.bench`            |
| `--count`   | the runs of each tree; 5 when left out                    |
| `--cpu`     | the core every run is pinned to; no pinning when left out |
| `--tags`    | the build tags of both trees                              |
| `--package` | a local copy of upstream, for a machine without network   |

### `search`

`search` ranks the kernel variants of a shape on the machine at hand:

1. `search gen --arch <amd64 or arm64>` writes the kept variants into `go/`, under the build tag
   `gf256search`.
2. `go test -tags gf256search -bench BenchmarkGF256Search` in `go/` times them.
3. `search pick` reads that output and writes the fastest variant per shape into `tuned.json`.
4. `search clean` removes the files that `search gen` wrote.

`search net` searches the XOR networks in `nets/`. [nets.md](nets.md) describes that search and
`graph`, which draws a network.

## Shared flags

| Flag      | Meaning                                        | When left out            | Commands                                          |
| --------- | ---------------------------------------------- | ------------------------ | ------------------------------------------------- |
| `--out`   | the directory of the Go package to work on     | `go/` of this repository | `lower`, `bench`, `search`                        |
| `--llvm`  | the directory of the LLVM and MLIR tools       | the tools on `PATH`      | `lower`, `search gen`                             |
| `--work`  | where a run writes its files, removed after it | `rust/target/xtask`      | `lower`, `test`, `bench`, `vectors`, `search gen` |
| `--color` | `auto`, `always` or `never`                    | `auto`: color a terminal | all                                               |

`test` takes `--out` too, but without it the command checks the Rust workspace instead.

## Requirements

`lower` needs `mlir-opt`, `mlir-translate`, `opt`, `llc`, `llvm-mc` and `llvm-objdump`.
`search gen` also needs `llvm-mca`, and `gofmt` on `PATH`. LLVM 23.1.3 and 23.1.6 write the
committed bytes. Another version may write other bytes, and `lower --check` then fails.

`lower` reads the rows of the six Rust files from `go/galois_gf256_dispatch_arm64.go` and
`go/galois_gf256_dispatch_amd64.go`, which stay the one hand-written source of them. A row it cannot read
fails the run, with the file and the line named. [lowering.md](lowering.md) describes the six files.

## Change a kernel or add a shape

1. Change the MLIR, or add the shape to the generator.
   - A table kernel goes in the target tables of `rust/xtask/src/kernels.rs`. They hold the shapes,
     the `_xor` forms, the variant of each form and the masked rows.
   - A coefficient-bit kernel goes in `CBIT_SHAPES` of `rust/xtask/src/cbit.rs`.
     [kernels.md](kernels.md) explains how to choose its beta.
2. Run `cargo xtask lower`, then `cargo xtask lower --check`.
3. Run `cargo xtask test --out ../go`.
4. Rank the variants with `search` on the machine that will run them.
5. Add the row of the fastest kernel to the dispatch table in `go/`. The dispatch tables are
   written by hand. Keep the row only when `cargo xtask bench` shows that `BenchmarkBlock` is
   faster with it.

## No environment variables

No program in this repository reads or sets an environment variable. A flag, a file in this
repository or an argument carries every setting, so the same arguments give the same result on
every machine. The rule covers variables that standard functions read, such as the temporary
directory: a program that needs scratch space takes `--work`.

Three things are allowed:

- Constants that Cargo fixes at build time, such as `env!("CARGO_MANIFEST_DIR")`.
- Finding other programs on `PATH`.
- `cargo xtask test` names the architecture to the go command with `GOARCH`, because the go command
  takes it from no flag.
