# The tool `xtask`

`xtask` is the developer tool of this repository, written in Rust. Run it from `rust/` as
`cargo xtask <command>`. `cargo xtask <command> --help` prints every flag of a command.

## Commands

| Command   | What it does                                                                                                    |
| --------- | --------------------------------------------------------------------------------------------------------------- |
| `lower`   | writes the 26 generated files, 20 into `go/` and six into `rust/reedsolomon/src/`; `--check` only compares them |
| `test`    | checks the Rust workspace, or with `--out` the Go package                                                       |
| `vectors` | writes the vector file of the Rust crate again, from upstream                                                   |
| `bench`   | times the benchmarks of `go/` against another tree or against upstream                                          |
| `search`  | finds the fastest kernel variant per shape: `gen`, `pick`, `net`, `clean`                                       |

### `lower`

`lower` turns the MLIR sources into the generated files of the package and of the Rust crate.
[lowering.md](lowering.md) describes the steps.

    cargo xtask lower                 # writes the generated files into go/ and the crate
    cargo xtask lower --check         # fails, naming each file, when either side differs
    cargo xtask lower --out <dir>     # writes the Go files into another checkout of the package

`--leo` lowers the Leopard kernels only, and leaves the six Rust files of the crate as they stand.
The six Rust files of a full run always go into `rust/reedsolomon/src/` of this worktree, also with
`--out`.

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
    cargo xtask bench --base upstream --grid --count 10 --cpu 8

`--base upstream` takes upstream at the pinned commit, copied the way `vectors` copies it. The
command adds `go/block_test.go`, `go/api_bench_test.go` and `go/isa_bench_test.go` to that copy.
These files call only the API that both packages share, so both trees run the same benchmarks
under the same names.

| Flag        | Meaning                                                                             |
| ----------- | ----------------------------------------------------------------------------------- |
| `--filter`  | the benchmarks to run, passed to `-test.bench`                                      |
| `--count`   | the runs of each tree; 5 when left out                                              |
| `--cpu`     | the core every run is pinned to; no pinning when left out                           |
| `--tags`    | the build tags of both trees                                                        |
| `--package` | a local copy of upstream, for a machine without network                             |
| `--grid`    | walk the 64 shapes of a MinIO erasure set, by passing `-grid` to both test binaries |

**The grid.** `--grid` passes `-grid` to both test binaries. The flag lives in `go/block_test.go`,
which the command copies into upstream, so both trees walk the same rows under the same names. The
rows are the 64 shapes of a MinIO erasure set. A shape has 1 to 15 data shards and 1 to 8 parity
shards. A shape has no more parity shards than data shards and at most 16 shards in all, as
[workload.md](workload.md) counts them. A row of one shape carries the name of that shape.
`BenchmarkBlock/8x4` is the encode of 8 data shards and 4 parity shards, and `--filter` picks
shapes by that name. Every row of a grid times one goroutine. The rows of the goroutines that the
tuning picks stay out of a grid. A run pinned to one core would put all the goroutines of such a
row on that core. A rebuild case that loses more shards than the shape has parity is left out of
that shape. A rebuild case that repeats another rebuild case of the same shape is left out too.
With one parity shard, `dataP` loses the shard that `data1` loses.

### `search`

`search` ranks the kernel variants of a shape on the machine at hand:

1. `search gen --arch <amd64 or arm64>` writes the kept variants into `go/`, under the build tag
   `gf256search`. Beside the variants of the kernel table the command enumerates those of the
   coefficient-bit family of the architecture. The command takes any shape it is asked for, not
   only the shapes the generator holds. The enumeration gives one kernel per target of the
   family, per scheduling model, and per count of data vectors that target allows. Each output
   of such a kernel folds its Horner levels with one beta: the beta that the greedy builder of
   the network charges the fewest operations for. That is the rule the betas of
   [kernels.md](kernels.md) follow. For a target whose multiply reads no operand the beta is 2,
   because such a target knows no other beta. The network of the shape is that greedy one. A
   shape whose network the builder turns down is reported with its reason and left out, and the
   run goes on with the rest. The name of a variant of the family carries `cbit` and that beta,
   as `neon_cbit2_u2_x925` beside a variant of the table such as `neon_u2l_x925`. The kernel of
   such a variant reads no matrix argument. A committed kernel is lowered at two settings of the
   H knob. The search enumerates a table variant at a third setting too. In the third setting
   the block loop keeps the coefficients whose tables fit the vector registers of the target.
   The loop reads the other coefficients inside the loop, right before their use. The name of
   such a variant carries `p` in place of `h` or `l`, as `neon_u2p_x925`. The count of
   coefficients such a variant holds follows the register budget of the kernel, so a shape whose
   pair of settings already fills those registers has no such variant.
2. `go test -tags gf256search -bench BenchmarkGF256Search` in `go/` times them, at the sizes of
   the search. `BenchmarkGF256SearchBlock` times the same variants at two sizes. The first is
   the short call of 4096 bytes. The second is the shard that a block of 1 MiB of the shape
   gives every shard of the block. That shard is the size a storage server codes at.
   `TestGF256Search` checks every variant against the portable kernel. `TestGF256Search` checks
   a variant of the coefficient-bit family against the default parity rows of its shape alone,
   because the test carries those rows in its code and reads no matrix.
3. `search pick` reads that output and prints the fastest table variant per shape. Beside it, the
   command prints the fastest coefficient-bit variant of every size, with the MB/s of the one over
   those of the other. To pin a winner, change the line of its shape in the file of `rows/`.
4. `search clean` removes the files that `search gen` wrote.

`search net` searches the XOR networks in `nets/`. [nets.md](nets.md) describes that search.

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
`search gen` also needs `llvm-mca`, and `gofmt` on `PATH`. LLVM 23.1.6 and 23.1.7 write the
committed bytes. Another version may write other bytes, and `lower --check` then fails.

The files of `rows/` are built into the tool. A line that is no row stops the first command that needs
the tables, and the message quotes the line.

## Change a kernel or add a shape

1. Change the MLIR, or add the shape to the generator.
   - A table kernel needs one line in the file of its target in `rows/`. `rust/xtask/src/rows.rs`
     explains the lines.
   - A coefficient-bit kernel needs such a line too, and its shape stands in `CBIT_SHAPES` of
     `rust/xtask/src/cbit.rs`.
     [kernels.md](kernels.md) explains how to choose its beta.
2. Run `cargo xtask lower`, then `cargo xtask lower --check`.
3. Run `cargo xtask test --out ../go`.
4. Rank the variants with `search` on the machine that will run them.
5. Write the fastest setting into the line of the shape. Keep the row only when `cargo xtask bench` shows that `BenchmarkBlock` is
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
