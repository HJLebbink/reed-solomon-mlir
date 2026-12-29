# GF(2^8) kernels: avo and MLIR compared

The upstream package `github.com/klauspost/reedsolomon` codes with avo kernels. The Go package in
`go/` codes with MLIR kernels. Both sets write the same bytes from the same coefficients. The two
sets come from different generators, and the two packages choose a kernel in a different way. The
MLIR set adds a second method: the coefficient-bit kernel.
[docs/kernels.md](docs/kernels.md) explains both methods.

## Terms

- The avo kernels are in `galois_gen_*.s` of the upstream package.
- The MLIR kernels are in `galois_gf256*.s` of `go/`. `xtask lower` writes these files.
- A shape such as 12x4 means 12 input shards and 4 output shards.
- A table kernel reads the coefficients from an array that the caller passes in. A table kernel works
  for any matrix.
- A coefficient-bit kernel has one fixed matrix built into the code.
- GFNI is a set of x86 instructions that multiply bytes in GF(2^8).
- NEON and SVE are vector instruction sets of Arm cores. SHA3 is an Arm extension that adds `eor3`.
- A binary XOR combines two values: `a XOR b`. A ternary XOR combines three: `a XOR b XOR c`.
  `vpternlogq` on AVX-512 and `eor3` on Arm cores with SHA3 do a ternary XOR in one instruction.

## What is the same

- **Result.** Both sets write the same output bytes. The row tests of `go/`
  (`galois_gf256_dispatch_*_test.go`) compare every row with the portable kernel. The vector and API
  tests of `go/` compare its output with records that upstream wrote.
- **Table method.** Both sets compute a table kernel with the same GFNI matrices and lookup tables.
  Both sets XOR each product into a register per output and store each output once per loop pass.
- **Go signature.** Both sets take the coefficients, the input shards, the output shards, a start
  and a length, as `mulGFNI_10x4_64_mlir_u2l(matrix []uint64, in, out [][]byte, start, n int)` does.
- **Output forms.** One form overwrites the outputs. The other form XORs into the outputs. The name of
  the second form ends in `Xor` in the avo set and in `_xor` in the MLIR set. `go/` runs an `_xor`
  kernel in two cases:
  - a call that adds into its outputs, such as `EncodeIdx` and `Update`;
  - every group of inputs after the first, when a shape without a row runs as groups.
- **Build.** Each package holds its set as generated files. Building either package needs Go only.

## What differs

### How the two sets are built

- **Generator.** On amd64, `_gen/gen.go` of the upstream package writes the avo kernels with the avo
  library. On arm64, `_gen/gen-arm-sve.go` translates the avo AVX2 kernels to SVE.
  `_gen/gen-arm-neon.go` then translates the SVE kernels to NEON. `xtask lower` builds every MLIR
  kernel from MLIR files and compiles the kernels with LLVM.
- **Tools to regenerate.** The avo kernels need Go only. The MLIR kernels also need LLVM 23 with the
  MLIR tools.
- **Assembly text.** The avo assembly holds readable instructions. The MLIR assembly holds machine
  code bytes, with each instruction as a comment.
- **Instruction order.** The avo generator fixes the order of the instructions. LLVM picks the order
  of the MLIR instructions for a named CPU model, such as `sapphirerapids` or `cortex-x925`.
- **Size.** The avo assembly of upstream v1.15.0 has 148,985 lines in `galois_gen_amd64.s` and
  72,599 lines in `galois_gen_nopshufb_amd64.s`, the file a build with the `nopshufb` tag uses. On
  arm64 it has 109,362 lines in `galois_gen_arm64.s`. The MLIR assembly of `go/` holds about
  370,000 lines in `galois_gf256_amd64.s` and about 8,000 lines in `galois_gf256cbit_amd64.s`. On
  arm64 it holds about 136,000 lines in `galois_gf256_arm64.s` and about 6,100 lines in
  `galois_gf256cbit_arm64.s`. The two Leopard files of `go/`, `galois_leo_amd64.s` and
  `galois_leo_arm64.s`, add about 5,100 lines and about 2,000 lines.

### How the two sets run

- **Call from Go.** Go calls an avo kernel directly. Go calls an MLIR kernel through a glue function.
  The glue function loads the Go arguments into the registers of the C calling convention. The LLVM
  code reads the arguments from those registers.
- **Data per loop pass.** An avo kernel on amd64 and a NEON kernel of upstream move a fixed 32 or 64
  bytes per input on each loop pass. An SVE kernel of upstream moves one or two vectors of the
  hardware: 16 or 32 bytes on a core with 128-bit SVE. An MLIR kernel moves one, two or four vectors
  per input, chosen per shape.
- **Coefficient loads.** An avo kernel loads as many coefficients into registers as fit before the
  loop, and loads the rest inside the loop. An MLIR kernel loads all coefficients either before the
  loop or inside the loop, chosen per shape.
- **Ternary XOR.** Some avo kernels on amd64 use `vpternlogd`. The avo kernels on arm64 use none. In
  the MLIR kernels, LLVM forms `vpternlogq` on AVX-512 and `eor3` on Arm cores with SHA3. AVX2 and
  Arm cores without SHA3 have no such instruction. The MLIR kernels of those CPUs keep binary XORs.
- **Last bytes of a call.** Upstream gives the bytes after the last whole loop pass to its multiply
  of one shard at a time. That multiply runs vector code over the longer pieces and a Go loop over
  the rest. Some MLIR rows have a masked kernel that writes those bytes. On AVX-512 GFNI these are
  the shapes 4x4, 11x4 and 12x4. On AVX-512 without GFNI every row of that table has one: the 34
  table rows and the coefficient-bit row of 12x4. The other MLIR
  kernels leave those bytes to the portable kernel of `go/`.

### What the two sets cover

- **Methods.** The avo set has table kernels only. The MLIR set has table kernels and coefficient-bit
  kernels.
- **Inputs per call.** An avo kernel takes up to 10 inputs. A call with more inputs runs the avo
  kernels on groups of 10 inputs. Each group after the first XORs into the outputs. An MLIR row
  takes up to 14 inputs in one call, on both architectures. `go/` codes a shape without a row in
  groups of at most 10 inputs and 10 outputs, in the same way.
- **Shapes.** The avo set has every shape up to 10x10 on amd64. On arm64 the avo set has only 10x1 to
  10x10. There, a call with fewer than 10 inputs gets zero coefficients for the missing inputs and
  does the work of 10 inputs. [docs/dispatch.md](docs/dispatch.md) lists the shapes of the MLIR set.
- **Fallback.** Upstream runs an avo kernel, or a group of them, on two conditions. Every shard of
  the call holds at least 64 bytes, and the call has at least three shards. Upstream runs the
  multiply of one shard at a time for the other calls. In `go/`, every shape has MLIR kernels, a row
  or a group of them, for every coding call.
  [docs/dispatch.md](docs/dispatch.md) lists the few cases that run the portable kernel of `go/`, a
  plain Go multiply that is many times slower.
- **Calls.** Upstream runs vector code for every coding call: its avo kernels for encodes, rebuilds
  and `EncodeIdx`, and a vector multiply of one shard at a time for `Update`. `go/` runs MLIR
  kernels for the same calls.
- **Kernel choice.** Upstream picks an avo kernel by the count of inputs and outputs of each call.
  `go/` picks an MLIR kernel for `Encode` once per encoder, in `New`, from a dispatch table per CPU,
  by shape. A rebuild picks the kernels of its own shape from the same tables and keeps them per
  matrix.
  Each MLIR shape has the variant that measured fastest.
- **CPUs without AVX-512 GFNI.** Each of these CPUs gets MLIR kernels of a separate target:
  - AVX-512 without GFNI: the avo set runs the AVX2 table kernels. The MLIR set has table kernels
    for the 34 shapes that [dispatch.md](docs/dispatch.md) lists. Those are the shapes of the 8+4
    and 12+4 layouts and the rebuild shapes that the block search measured faster than the AVX2
    pairs. The set also has a coefficient-bit kernel for 12x4.
  - AVX2 only: the avo set runs the AVX2 table kernels. The MLIR set has table kernels for every
    shape of its grid and coefficient-bit kernels for 3x3, 5x3, 6x2, 6x3, 7x2 and 12x4, each with
    beta 2. The set has no table kernel of 12x4, so a rebuild of four lost shards of 12+4 runs the
    pairs of the grid there.
  - GFNI on 256-bit registers only: the avo set runs the 256-bit GFNI table kernels. The MLIR set
    has table kernels and a coefficient-bit kernel for 12x4.
  - Arm cores: upstream runs its SVE kernels on a core whose SVE vectors hold more than 128 and at
    most 256 bits, and its NEON kernels on every other Arm core. The MLIR set runs SVE kernels on a core whose
    SVE vectors hold exactly 256 bits, and NEON kernels on every other Arm core. It has a second NEON
    set, built without `eor3`, for the cores without SHA3.

## Measured speed

These rows time `go/` at `cbab3b3` against upstream v1.15.0 on one core of an Intel Core i9-11900K, with
one goroutine. That CPU has AVX-512 and GFNI. `go/` ran the `gfni512` table.

| Benchmark                         | upstream MB/s | `go/` MB/s | Ratio |
| --------------------------------- | ------------: | ---------: | ----: |
| `BenchmarkBlock/8x4`              |        53,614 |     54,565 |  1.02 |
| `BenchmarkBlock/12x4`             |        51,860 |     66,035 |  1.27 |
| `BenchmarkReconstruct/8x4/data1`  |       112,290 |    120,931 |  1.08 |
| `BenchmarkReconstruct/8x4/dataP`  |        71,739 |     78,889 |  1.10 |
| `BenchmarkReconstruct/8x4/heal1`  |       112,082 |    117,548 |  1.05 |
| `BenchmarkReconstruct/8x4/heal2`  |        98,906 |    101,460 |  1.03 |
| `BenchmarkReconstruct/12x4/data1` |       105,219 |    114,540 |  1.09 |
| `BenchmarkReconstruct/12x4/dataP` |        61,896 |     79,827 |  1.29 |
| `BenchmarkReconstruct/12x4/heal1` |       103,777 |    113,618 |  1.09 |
| `BenchmarkReconstruct/12x4/heal2` |        85,637 |     97,156 |  1.13 |

Each value is the median of 6 runs: 2 runs in each of 3 function layouts, which the `-randlayout` flag
of the Go linker made. The two trees ran in turn. The runs of one row spread by up to 5.3%. The Ratio
column is the MB/s of `go/` divided by the MB/s of upstream.

The same run timed all 64 shapes of a MinIO erasure set:

| Benchmark              | Rows | Mean ratio | Lowest | Highest | Rows below 0.98 |
| ---------------------- | ---: | ---------: | -----: | ------: | --------------: |
| `BenchmarkBlock`       |   64 |       1.16 |   0.98 |    1.53 |               1 |
| `BenchmarkReconstruct` |  226 |       1.08 |   0.92 |    1.54 |               4 |

The mean is the geometric mean. The rows below 0.98 are the encode of 7x7 and the `dataP` rebuild of
9x7, 7x2, 9x3 and 5x3.

`BenchmarkBlock` times `Split` and `Encode` of one 1 MiB block on one goroutine, the path a storage
server takes per block. A 12x4 shard of that block holds 87,382 bytes and an 8x4 shard holds
131,072 bytes. `BenchmarkReconstruct` times the read path of the same block. Its four cases are
`data1`, `dataP`, `heal1` and `heal2`. `data1` loses one data shard and `dataP` loses as many data
shards as the shape has parity shards. `heal1` loses the first parity shard, and `heal2` loses that
parity shard with one data shard. Every case counts the bytes of the whole block, as
`BenchmarkBlock` does, so a case that writes few shards scores below the bytes it moved.

`go/` runs generated kernels for every coding call: `Encode`, `Verify`, every rebuild, `DecodeIdx`,
`EncodeIdx` and `Update`. A rebuild builds the coefficient argument of its matrix once and keeps
it, so a reader that loses the same shards in every block builds it once.
[docs/dispatch.md](docs/dispatch.md) lists what still runs the portable kernel.

`cargo xtask bench --base upstream` times `go/` against upstream at v1.15.0. The command copies that
package to a work directory and adds `go/block_test.go`, `go/api_bench_test.go` and
`go/isa_bench_test.go` to the copy. It builds one test binary per tree and runs the two binaries in turn
on one pinned core, so both trees time the same benchmarks under the same names. The command uses one
function layout:

    cd rust
    cargo xtask bench --base upstream --grid --filter 'Benchmark(Block|Reconstruct)$' --count 6 --cpu 2

The flag `--grid` times all 64 shapes of a MinIO erasure set. Each grid row carries the name of its
shape. So `--filter 'BenchmarkBlock/(8x4|12x4)$'` times only the encode of those two shapes.
[docs/xtask.md](docs/xtask.md), section `bench`, describes the grid.

### Graviton 3 (guessed; to be determined)

The numbers below are guesses. Nobody has timed `go/` on a Graviton 3. `llvm-mca` computed them from a
model of its core, the Neoverse V1. The model covers one pass of the block loop and no cache misses. Fewer
cycles per byte of input are better.

| Coding                       | upstream, SVE | `go/`, NEON alone | `go/`, `sve256` table |
| ---------------------------- | ------------- | ----------------- | --------------------- |
| Encode of 8x4                | 0.364         | 0.626             | 0.274                 |
| Encode of 12x4               | 0.490         | 0.206             | 0.206                 |
| Rebuild of 4 lost data, 12x4 | 0.490         | 0.625             | 0.278                 |

The `sve256` table runs the NEON coefficient-bit kernel for the encode of 12x4, so its two `go/` columns
are equal.

### The two NEON tables against each other

`BenchmarkGF256Block` of `go/benchmark_gf256_test.go` times the block encode above once per
dispatch table of the running architecture. The benchmark therefore times the kernels of one shape
against each other in one test binary. The `neon` table and the `nosha3` table hold the same
shapes and settings. They differ in two ways. The `neon` kernels use `eor3`, the ternary XOR of
SHA3, and LLVM schedules them for the Cortex-X925. LLVM schedules the `nosha3` kernels for the
Neoverse N1. With one goroutine, one second of work per run and 10 runs per core, the median of
the 12x4 block was:

| Table    | CPU core        | Median MB/s |
| -------- | --------------- | ----------- |
| `neon`   | Arm Cortex-X925 | 25,658.03   |
| `nosha3` | Arm Cortex-X925 | 21,208.93   |
| `neon`   | Arm Cortex-A725 | 10,187.85   |
| `nosha3` | Arm Cortex-A725 | 8,586.84    |

The rows are the `g1` cases, the ones of a single goroutine. The `nosha3` kernels are 17.3% slower
than the `neon` kernels on the Cortex-X925 and 15.7% slower on the Cortex-A725. The commands below
printed the runs of the Cortex-X925. Each pass of the loop times both tables once, so a slow period
of the core slows both tables alike. `taskset -c 2` prints the runs of the Cortex-A725.

    cd go
    go test -c -o gf256.test .
    for i in $(seq 10); do
      taskset -c 8 ./gf256.test -test.run '^$' -test.benchtime=1s \
        -test.bench 'BenchmarkGF256Block/12x4/(neon|nosha3)/g1'
    done

Each sub-benchmark pins one table before it builds its encoder. On a core without the SHA3
extension the `neon` rows are left out and the `nosha3` rows are timed. The reason is that the
`neon` table asks for that feature and the `nosha3` table asks for nothing.
