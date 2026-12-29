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
- `galois_mlir_arm64.s` and `.go`: the NEON tables with and without SHA3. The SVE target has no kernel
  pairs, so the command leaves it out.

Each table holds the 100 kernel pairs of the grid in `galois_gf256_dispatch_small_*.go`: one pair
per shape from 1x1 to 10x10. The `.s` file holds the machine code of each kernel byte for byte, with
its constant pool. The `.go` file holds the declarations and two functions per table that upstream
calls, for example `galMulSlicesGFNI` and `galMulSlicesGFNIXor`. A function picks the kernel by the
count of inputs and outputs.

Upstream codes a large matrix in groups of up to 10 inputs and 10 outputs. It codes the rest of
the bytes after the count that the last call returns. So every call of one coding must return the
same count. A function therefore rounds the count down to the largest block of its table, which
the constant `<function>Block` names. Every block is a power of two, so every kernel of the table
codes exactly that count. Upstream also cuts its work into pieces whose count is a multiple of 64
bytes. `New` rounds the bytes of one round up to that multiple, and so does each of the three
coding functions. A kernel that codes more than 64 bytes per pass leaves the bytes of one whole
piece to the byte loop that upstream runs beside the kernels. The command therefore fails when the
largest block of a table is above 64 bytes, and its message names the table and every pair of it
above 64 bytes. The block of a table is the largest pass of its narrow kernels, because the wide
kernels of a pair round the count of a call down on their own. The pair of a shape normally runs
the setting that `grid_knob` gives it. In the AVX2 table that setting covers more than 64 bytes in
one pass. Such a pair names the two kernels of that setting too, with the pass of the block loop
of each kernel. Each exported function then codes such a shape in two calls. The function runs the
wide kernel over the largest multiple of the pass of the wide kernel that the count holds, and the
narrow kernel over the rest. The rest is 0 or 64 bytes. The export reads the wide kernels out of
the same pair table the package reads. The exported function and the dispatch of the package
therefore run the same kernels of a shape.

Each declaration carries one sentence: the shape and the bytes per pass. One comment above the
kernels of a table says what they multiply with, what `matrix` holds and what their names say.

A kernel of the AVX2 table takes its nibble tables as `[]uint64` in `go/`. Upstream passes them as
`[]byte`, so the command changes the type of the declaration, and the comment of the table names the
offset in bytes. The machine code reads only the base pointer of the slice.

The command fails when a kernel uses an instruction of an extension that some CPU of its table
lacks. The checks cover AVX-512 in the two 256-bit tables, GFNI in the AVX2 table, and SHA3 in the
NEON table without it.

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
    cargo xtask bench --base upstream --grid --count 10 --cpu 8 --report bench.md

`--base upstream` takes upstream at the pinned commit, copied the way `vectors` copies it. The
command adds `go/block_test.go`, `go/api_bench_test.go` and `go/isa_bench_test.go` to that copy.
These files call only the API that both packages share, so both trees run the same benchmarks
under the same names.

| Flag           | Meaning                                                                                                                       |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `--filter`     | the benchmarks to run, passed to `-test.bench`                                                                                |
| `--count`      | the runs of each tree; 5 when left out                                                                                        |
| `--cpu`        | the core every run is pinned to; no pinning when left out                                                                     |
| `--tags`       | the build tags of both trees                                                                                                  |
| `--package`    | a local copy of upstream, for a machine without network                                                                       |
| `--grid`       | walk the 64 shapes of a MinIO erasure set, by passing `-grid` to both test binaries                                           |
| `--no-sha3`    | leave the kernels with the ternary XOR of the SHA3 extension out of both trees, by passing `-no-sha3` to both                 |
| `--report`     | write the table of the run, with the method of both trees, to a Markdown file; needs `--base upstream`                        |
| `--print-rule` | print the rule of upstream for every row of the grid on `amd64` or `arm64`, and end the run without timing; needs no `--base` |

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

**The report.** `--report <file>` writes the table of the run as Markdown. Beside the median, the
smallest and the largest run of each tree it holds the ratio of the two medians, the method `go/`
ran and the method upstream ran. The table printed to the terminal stays as it is. The command
writes the file only for `--base upstream` and without `--tags`, because the two columns name the
kernels of the default build of both packages.

**The method of `go/` is read, not derived.** `go/grid_methods_test.go` holds the test
`TestGF256GridMethods`. The test builds the codec of every row of the grid and prints what the
dispatch of that codec runs for the coding behind the row. The answer is a coefficient-bit row, a
table row with the name of its kernel, the groups of kernel pairs that cover a wider shape, or the
portable kernel. The test reads the answer out of the kernels the codec was built with, through
the same functions a coding call uses. The command runs that test once for the tree of `--out`,
before anything is timed, and fills the column out of the lines of the test. The file is no
benchmark file of the set that joins upstream, and the file reaches the internals of the package.
That is what lets the test report the dispatch instead of stating a second rule beside the
dispatch. A marker behind a method names the bytes one shard holds below the last whole pass of
the kernel of the row. The marker is `+masked` where the row has a masked kernel for those bytes,
and `+portable` where the portable kernel writes them.

**The method of upstream is one rule.** `upstream_method` of `rust/xtask/src/bench.rs` answers on
four things and on nothing else:

- the architecture;
- the option set of the row;
- the machine that the two binaries of the run report;
- the coding of that row.

`upstream_method` states the answer that the coding path of upstream, `codeSomeShards`, gives for
one goroutine, which is what every row of the grid is.

- A coding runs a generated kernel on three conditions. The shard holds 64 bytes or more. The coding
  has three shards in all or more. The coding has at most 10 inputs and at most 10 outputs. Upstream
  holds these limits in `codeGenMinSize`, `codeGenMinShards`, `codeGenMaxInputs` and
  `codeGenMaxOutputs`.
- On amd64, `canGFNI` answers the affine transform: the 512-bit registers while `useAvx512GFNI`
  stands, and the 256-bit registers while `useAvxGNFI` stands. On arm64, `canGFNI` answers nothing,
  because that architecture holds no kernel of the transform.
- Where no transform serves the coding, `hasCodeGen` answers the generated kernel of the coding. On
  amd64 that kernel is the nibble shuffles of AVX2, the only kernels that the amd64 switch of
  upstream holds. On arm64 the kernel is the scalable vector kernels while `useSVE` stands, and the
  kernels of Advanced SIMD otherwise. The arm64 kernels use the ternary XOR of SHA3 while `neonEOR3`
  stands, and not otherwise. `useSVE` never stands on a core whose SVE vectors hold 128 bits, so the
  rows of the GB10 run the NEON kernels of upstream.
- A coding wider than those limits, of more than three shards in all, runs those kernels in
  groups. The coding takes the inputs in sets of at most 10, each of them against the outputs in
  sets of at most 10. Upstream runs those two sets as two nested loops. The rule names the shape of
  every group.
- A coding below those limits runs no kernel at all. The coding runs the multiply of one shard at a
  time, `galMulSlice`, of both architectures. That multiply is the whole of what a shape of one data
  shard and one parity shard has.
- Every generated kernel of either architecture returns the count the kernel coded, rounded down
  to a multiple of 64 bytes. `codeSomeShards` codes the rest of the shard with that multiply. A
  shard of 87382 bytes, which is what a block of 1 MiB over 12 data shards leaves, therefore runs
  both the kernel and the multiply. The marker `+multiply` behind an upstream method names those
  bytes. No marker stands where the shard is a whole count of such passes.

**The machine the rule reads comes out of the two binaries.** The line `Using ...` comes from the
binary of upstream. The `TestMain` of upstream prints that line, and the line names the option
state the CPU left upstream in. The dispatch tables that the binary of `go/` reported ready name
the ternary XOR of the SHA3 extension, which no option of either package names. `--print-rule
amd64` and `--print-rule arm64` print the rule of an architecture with every kernel family of that
architecture standing. That print is the rule itself. The answer of a machine that lacks a family
is that rule with the answers of that family replaced by the answers below it.

**Neither flag of the SHA3 extension is an environment variable.** `--no-sha3` passes `-no-sha3`
to both test binaries. Upstream defines a test flag of that name, and the `TestMain` of upstream
applies it once for the whole binary. The flag clears `neonEOR3` and leaves the NEON kernels
without the ternary XOR standing. The flag of `go/` lives in `go/grid_methods_test.go`, a file the
command never copies into upstream, so the two names never meet inside one binary. That flag pins
the choice of `New` to the dispatch table named `nosha3` before a benchmark builds a codec. Every
codec of the binary then runs that table, and the method column names `nosha3` for every row of
the grid. The flag exists on amd64 as well and changes nothing there, because no table of that
architecture is built with the extension.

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
3. `search pick` reads that output and writes the fastest table variant per shape into
   `tuned.json`. The two knobs of the entry name the setting to lower the variant again. A
   variant of the coefficient-bit family is never such an entry, and neither is a variant that
   holds part of its coefficients. The reason is that an entry names the H knob with a boolean
   that says whether the kernel reads every coefficient before the block loop. Such a variant is
   timed beside the pair of settings, and a row of a dispatch table is where a faster one gets
   pinned. The command prints the fastest variant of each family at every size beside the other,
   with the MB/s of the one over those of the other.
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
`search gen` also needs `llvm-mca`, and `gofmt` on `PATH`. LLVM 23.1.6 and 23.1.7 write the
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
