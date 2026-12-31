# GF(2^8) kernels: avo and MLIR compared

The upstream package `github.com/klauspost/reedsolomon` codes with avo kernels. The Go package in
`go/` codes with MLIR kernels. This document describes upstream v1.15.0. Both sets write the same
bytes from the same coefficients. The two sets come from different generators, and the two packages
choose a kernel in a different way. The MLIR set adds a second method: the coefficient-bit kernel.
[kernels.md](kernels.md) explains both methods.

## Terms

- The avo kernels are in `galois_gen_*.s` of the upstream package. This document also uses the name for
  the NEON kernels in those files, which another generator writes.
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
  (`galois_gf256_dispatch_test.go`) compare every row with the portable kernel. The vector and API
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
  library. On arm64, `_gen/gen-arm-sve.go` translates the avo AVX2 kernels to SVE, and
  `_gen/gen-arm-neon.go` writes the NEON kernels as assembly text. `xtask lower` builds every MLIR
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
  204,000 lines in `galois_gf256_amd64.s` and about 4,700 lines in `galois_gf256cbit_amd64.s`. On
  arm64 it holds about 132,000 lines in `galois_gf256_arm64.s` and about 5,800 lines in
  `galois_gf256cbit_arm64.s`. The two Leopard files of `go/`, `galois_leo_amd64.s` and
  `galois_leo_arm64.s`, add about 4,500 lines and about 2,600 lines.
- **Size of a program.** A small Linux program that calls `New` and `Encode`, without debug information,
  has 3.3 MB with upstream and 4.3 MB with `go/` on amd64. On arm64 it has 2.7 MB and 3.0 MB.

### How the two sets run

- **Call from Go.** Go calls an avo kernel directly. Go calls an MLIR kernel through a glue function.
  The glue function loads the Go arguments into the registers of the C calling convention. The LLVM
  code reads the arguments from those registers.
- **Data per loop pass.** An avo kernel on amd64 moves a fixed 32 or 64 bytes per input on each loop
  pass. An SVE kernel of upstream moves one or two vectors of the hardware. A NEON kernel of upstream
  and an MLIR kernel move one, two or four vectors per input, chosen per shape.
- **Coefficient loads.** An avo kernel on amd64 loads as many coefficients into registers as fit before
  the loop, and loads the rest inside the loop. A NEON kernel of upstream and an MLIR kernel load all
  coefficients either before the loop or inside the loop, chosen per shape.
- **Ternary XOR.** Some avo kernels on amd64 use `vpternlogd`. Upstream has two sets of NEON kernels.
  One set uses `eor3` and runs on Arm cores with SHA3. The SVE kernels of upstream use no ternary XOR.
  In the MLIR kernels, LLVM forms `vpternlogq` on AVX-512 and `eor3` on Arm cores with SHA3. AVX2 and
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
  takes up to 14 inputs in one call on amd64 and up to 15 on arm64. `go/` codes a shape without a
  row in groups of at most 10 inputs and 10 outputs, in the same way.
- **Shapes.** The avo set has every shape up to 10x10, on amd64 and with NEON on arm64. With SVE the
  avo set has only 10x1 to 10x10. There, a call with fewer than 10 inputs gets zero coefficients for
  the missing inputs and does the work of 10 inputs. The files of [kernels/rows/](../kernels/rows/) list
  the shapes of the MLIR set.
- **Fallback.** Upstream runs an avo kernel, or a group of them, on two conditions. Every shard of
  the call holds at least 64 bytes, and the call has at least three shards. Upstream runs the
  multiply of one shard at a time for the other calls. In `go/`, every shape has MLIR kernels, a row
  or a group of them, for every coding call.
  [dispatch.md](dispatch.md) lists the few cases that run the portable kernel of `go/`, a
  plain Go multiply that is many times slower.
- **Calls.** Upstream runs vector code for every coding call. Its avo kernels run the encodes, the
  rebuilds, and an `EncodeIdx` of large shards with at least three parity shards. A vector multiply of
  one shard at a time runs `Update` and every other `EncodeIdx`. `go/` runs MLIR kernels for all of
  these calls.
- **Kernel choice.** Upstream picks an avo kernel by the count of inputs and outputs of each call.
  `go/` picks an MLIR kernel for `Encode` once per encoder, in `New`, from a dispatch table per CPU,
  by shape. A rebuild picks the kernels of its own shape from the same tables and keeps them per
  matrix. Each MLIR shape has the variant that measured fastest.
- **CPUs without AVX-512 GFNI.** Each of these CPUs gets MLIR kernels of a separate target:
  - AVX-512 without GFNI: the avo set runs the AVX2 table kernels. The MLIR set has table kernels
    for the 34 shapes that [avx512bw.txt](../kernels/rows/avx512bw.txt) lists. Those are the shapes of
    the 8+4 and 12+4 layouts and the rebuild shapes that the block search measured faster than the
    AVX2 pairs. The set also has a coefficient-bit kernel for 12x4.
  - AVX2 only: the avo set runs the AVX2 table kernels. The MLIR set has table kernels for every
    shape of its grid and coefficient-bit kernels for 3x3, 5x3, 6x2, 6x3, 7x2 and 12x4, each with
    beta 2. The set has no table kernel of 12x4, so a rebuild of four lost shards of 12+4 runs the
    pairs of the grid there.
  - GFNI on 256-bit registers only: the avo set runs the 256-bit GFNI table kernels. The MLIR set
    has table kernels and a coefficient-bit kernel for 12x4.
  - Arm cores: upstream runs its SVE kernels on a core whose SVE vectors hold more than 128 and at
    most 256 bits, and its NEON kernels on every other Arm core. The MLIR set runs SVE kernels on a
    core whose SVE vectors hold exactly 256 bits, and NEON kernels on every other Arm core. Both
    packages have a second NEON set, built without `eor3`, for the cores without SHA3.

## Measured speed

These rows time `go/` at `d992383` against upstream v1.15.0 on one core of an Intel Core i9-11900K, with
one goroutine. That CPU has AVX-512 and GFNI. `go/` ran the `gfni512` table.

| Benchmark                         | upstream MB/s | `go/` MB/s | Ratio |
| --------------------------------- | ------------: | ---------: | ----: |
| `BenchmarkBlock/8x4`              |        52,734 |     53,531 |  1.02 |
| `BenchmarkBlock/12x4`             |        51,070 |     65,024 |  1.27 |
| `BenchmarkReconstruct/8x4/data1`  |       114,580 |    120,211 |  1.05 |
| `BenchmarkReconstruct/8x4/dataP`  |        70,601 |     77,454 |  1.10 |
| `BenchmarkReconstruct/8x4/heal1`  |       111,212 |    117,139 |  1.05 |
| `BenchmarkReconstruct/8x4/heal2`  |        97,086 |    100,619 |  1.04 |
| `BenchmarkReconstruct/12x4/data1` |       103,020 |    119,561 |  1.16 |
| `BenchmarkReconstruct/12x4/dataP` |        61,743 |     79,470 |  1.29 |
| `BenchmarkReconstruct/12x4/heal1` |       101,374 |    118,316 |  1.17 |
| `BenchmarkReconstruct/12x4/heal2` |        85,244 |    104,053 |  1.22 |

Each value is the median of 6 runs: 2 runs in each of 3 function layouts, which the `-randlayout` flag
of the Go linker made. The two trees ran in turn. The runs of one row spread by up to 3.8%. The Ratio
column is the MB/s of `go/` divided by the MB/s of upstream.

The same run timed all 64 shapes of a MinIO erasure set:

| Benchmark              | Rows | Mean ratio | Lowest | Highest | Rows below 0.98 |
| ---------------------- | ---: | ---------: | -----: | ------: | --------------: |
| `BenchmarkBlock`       |   64 |       1.18 |   0.98 |    1.50 |               0 |
| `BenchmarkReconstruct` |  226 |       1.10 |   0.96 |    1.55 |               2 |

The mean is the geometric mean. The rows below 0.98 are the `dataP` rebuild of 7x2 and of 9x7.

`BenchmarkISA` takes instruction sets away with the options of `New`, on the same CPU. A ratio below 1
means that upstream is faster:

| Instruction set           | Encode 8x4 | Encode 12x4 | Rebuild 1 lost, 8x4 | Rebuild 1 lost, 12x4 | Rebuild 4 lost, 8x4 | Rebuild 4 lost, 12x4 |
| ------------------------- | ---------: | ----------: | ------------------: | -------------------: | ------------------: | -------------------: |
| GFNI on 256-bit registers |       0.93 |        1.12 |                1.03 |                 1.13 |                1.14 |                 1.11 |
| AVX-512 without GFNI      |       1.67 |        2.06 |                1.42 |                 1.39 |                1.83 |                 1.95 |
| AVX2                      |       1.03 |        1.42 |                1.04 |                 1.11 |                1.18 |                 1.02 |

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
[dispatch.md](dispatch.md) lists what still runs the portable kernel.

`cargo xtask bench --base upstream` times `go/` against upstream at v1.15.0. The command copies that
package to a work directory and adds `go/block_test.go` to the copy. It builds one test binary per
tree and runs the two binaries in turn on one pinned core, so both trees time the same benchmarks
under the same names. The command uses one function layout:

    cd rust
    cargo xtask bench --base upstream --grid --filter 'Benchmark(Block|Reconstruct)$' --count 6 --cpu 2

The flag `--grid` times all 64 shapes of a MinIO erasure set. Each grid row carries the name of its
shape. So `--filter 'BenchmarkBlock/(8x4|12x4)$'` times only the encode of those two shapes.
[xtask.md](xtask.md), section `bench`, describes the grid.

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
