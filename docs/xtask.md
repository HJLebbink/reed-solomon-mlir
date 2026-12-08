# The tool `xtask`

`xtask` is the developer tool of this repository, written in Rust. Run it from `rust/` as
`cargo xtask <command>`. `cargo xtask <command> --help` prints every flag of a command.

## Commands

| Command   | What it does                                                              |
| --------- | ------------------------------------------------------------------------- |
| `lower`   | writes the 18 generated files into `go/`; `--check` only compares them    |
| `test`    | checks the Rust workspace, or with `--out` the Go package                 |
| `vectors` | writes the vector file of the Rust crate again, from upstream             |
| `bench`   | times the benchmarks of `go/` against another tree or against upstream    |
| `search`  | finds the fastest kernel variant per shape: `gen`, `pick`, `net`, `clean` |
| `graph`   | draws the XOR network of a shape                                          |

### `lower`

`lower` turns the MLIR sources into the Go assembly files of the package.
[lowering.md](lowering.md) describes the steps.

    cargo xtask lower                 # writes the generated files into go/
    cargo xtask lower --check         # fails, naming each file, when go/ differs
    cargo xtask lower --out <dir>     # writes into another checkout of the package

`--leo` lowers the Leopard kernels only.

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
