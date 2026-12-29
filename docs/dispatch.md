# Which kernel a call runs

The Go package in `go/` chooses a kernel for each call from a dispatch table. This document lists:

- the tables;
- the conditions under which a call runs a generated kernel;
- the shapes that each table covers;
- the calls and shapes that still run the portable kernel.

This document writes a shape as inputs x outputs. A range such as 10x4 to 12x4 means 10x4, 11x4 and
12x4. The portable kernel is `tableKernel` in `go/kernel.go`: a plain Go multiply that runs every
call without a generated kernel.

## The tables

`go/galois_gf256_dispatch_amd64.go` and `go/galois_gf256_dispatch_arm64.go` list the tables. `New`
tries the tables in the order of this list. It starts at the first table whose features the CPU has.
It moves on to a later table only when the earlier table holds neither a row nor the kernel pairs
that the shape needs. The instruction set options, such as `WithAVX2(false)`, take every table built
with that instruction set out of the list for one codec. `go/options_isa.go` names the tables each
option takes away.

| Table      | Rows                  | Architecture | Features                                      |
| ---------- | --------------------- | ------------ | --------------------------------------------- |
| `gfni512`  | `gf256Gfni512Rows`    | amd64        | AVX-512 F, BW, DQ and VL, GFNI, BMI1 and BMI2 |
| `gfni256`  | `gf256Gfni256Rows`    | amd64        | AVX2 with GFNI                                |
| `avx512bw` | `gf256Avx512BWRows`   | amd64        | AVX-512 F, BW and VL, BMI1 and BMI2           |
| `avx2`     | `gf256Avx2Rows`       | amd64        | AVX2                                          |
| `sve256`   | `gf256Sve256Rows`     | arm64        | SVE of exactly 256 bits, Advanced SIMD, SHA3  |
| `neon`     | `gf256NeonRows`       | arm64        | Advanced SIMD with SHA3                       |
| `nosha3`   | `gf256NeonNoSHA3Rows` | arm64        | Advanced SIMD without SHA3                    |

The Features column is the gate of the table. `detectCPU` of `go/galois_cpu_amd64.go` asks the CPU for
these features, and `Table::ready` of `rust/reedsolomon/src/x86.rs` asks for the same. On arm64,
`go/galois_cpu_linux_arm64.go` and `Table::ready` of `rust/reedsolomon/src/neon.rs` do so. The two
AVX-512 tables ask for BMI1 and BMI2 beside their AVX-512 features, because the masked tail of one of
their kernels shifts and masks with those two sets. No kernel of the two narrower tables runs either
set, so their gate stays as it is. `go/galois_gf256_gate_test.go` checks the column against the machine
code of the kernels, and it fails a kernel that reaches an instruction of a feature its gate leaves out.

The files of `rows/` list the rows, one file per target and one line per row. `xtask lower` reads them,
writes the kernels they name and no others, and writes the tables of the Go package and of the Rust
crate. `rust/xtask/src/rows.rs` explains the lines. The generated files
`go/galois_gf256_dispatch_rows_*.go` hold the rows.
`go/galois_gf256_dispatch.go` holds what the architectures share: the row type, the kernel that runs
a row or a set of groups, and the choice between them.

## When a call runs a generated kernel

`New` chooses the kernel of an encoder once. The choice is the row of the shape data shards x parity
shards. The coefficient argument of that row comes from the parity rows of the encoder. A
shape without a row runs as groups of kernel pairs, which [Kernel pairs and
groups](#kernel-pairs-and-groups) describes. `Encode` and `Verify` run that kernel.

The other coding calls multiply another matrix: the rebuilds (`Reconstruct`, `ReconstructData` and
`ReconstructSome`), `DecodeIdx`, `EncodeIdx` and `Update`. Such a call looks up the row or the
kernel pairs of its own shape in the tables of the encoder. It builds their coefficient argument
from its own matrix. `go/galois_gf256_call.go` keeps that argument in a table of plans, keyed on the
matrix and the options of the codec. A reader that loses the same shards in every block of an
object therefore builds the argument once. A call that keeps what its outputs hold runs the `_xor`
form of the kernels.

A call runs the generated kernels when all of these conditions hold:

- The CPU has the features of one of the tables, and the options of the codec left that table in.
- That table holds a row of the shape of the call, or the kernel pairs that cover the shape.
- Every input and every output holds the bytes the call codes.

Every other call runs the portable kernel.

A coefficient-bit row has the default parity matrix of its shape built into its code, so it reads no
coefficients. It applies only to an encoder whose parity rows are that matrix. Every other encoder
of the shape takes the table row of the shape.

A row covers the bytes of a call in whole loop iterations. A row with a masked kernel also writes
the bytes after the last whole iteration. A row without one leaves those bytes to the portable
kernel. The `gfni512` table has masked kernels for five rows: the row of 4x4, and both rows of
11x4 and of 12x4. The `avx512bw` table has one for each of its 35 rows: the 34 table rows of
the target and its coefficient-bit row of 12x4. A masked kernel codes the shape of its row one
data vector at a time. The masked kernel of a table row has the setting and the scheduling
model of its row. The masked kernel of a coefficient-bit row is the plain build of its shape, lowered
for the model of its target, as every coefficient-bit kernel of the target is. A masked kernel reads
and writes with the masked byte load and store of the target, so it touches no byte past the end of
the call.

## Kernel pairs and groups

Each table of the table family also holds 100 kernel pairs, one pair for every shape of 1 to 10
inputs and 1 to 10 outputs. A pair has an overwrite kernel and a kernel that XORs into its outputs.
The pairs are in `go/galois_gf256_dispatch_small_amd64.go` and
`go/galois_gf256_dispatch_small_arm64.go`. The two kernels of a pair run one setting of the shape,
the setting of the row of the shape. A `pair` line of a file of `rows/` names another setting. A shape
with neither takes the first setting that `search_knobs` in `rust/xtask/src/kernels.rs` allows. Where the
row runs the setting of the pair, the two share their kernels.

A pair codes at most 64 bytes per pass, whatever the setting of its shape is. That bounds the bytes a
group leaves to the portable kernel. In the AVX2 table, a pair whose setting covers more also keeps the
two builds of that setting as its wide build: `wideBytes`, `wideKernel` and `wideAddKernel` of the pair. A
coding of such a pair runs the wide kernel over the largest multiple of its pass that the count holds, and
the narrow kernel over the rest. The field `wide_pairs` of a target in `rust/xtask/src/kernels.rs` says
which tables keep a wide build, and the timing that decided it.

Two calls of one part of a coding, a wide one and a narrow one, replace the single call such a pair
would otherwise need. `gf256Plan.code` of `go/galois_gf256_call.go` runs them for the package, the
dispatch of `rust/reedsolomon/src/machine.rs` runs them for the crate, and each exported function of
the upstream export runs them for upstream.

A shape without a row runs as groups:

- The inputs are cut into groups of at most 10, and the outputs into groups of at most 10.
- Each combination of an input group and an output group is one call of the pair of that shape.
- The first input group of an output group overwrites the outputs. Each later input group XORs into
  them.

A row always wins over groups, so 12x4 runs a row on the tables that hold one for the matrix of the
call. A shape of at most 10x10 without a row runs as one group. Groups have no masked kernel, so the
portable kernel writes the bytes after the last whole iteration of the widest group.

The `avx512bw` target holds no kernel pairs, so its table names no pairs of its own. A coding that the
rows of that table do not answer runs the pairs of the `avx2` table, because a CPU with AVX-512 BW also
has AVX2. The `sve256` table names no pairs either. A coding that its rows do not answer runs the pairs
of the `neon` table.

## Rows per table

The Rows column counts the entries of the Go literal that holds the table.

| Table      | Rows | Table kernels                     | Coefficient-bit kernels             |
| ---------- | ---- | --------------------------------- | ----------------------------------- |
| `gfni512`  | 91   | see [AVX-512 GFNI](#avx-512-gfni) | 7x4, 9x4 to 12x4, 14x2              |
| `gfni256`  | 46   | see [256-bit GFNI](#256-bit-gfni) | 12x4                                |
| `avx512bw` | 35   | see [AVX-512 BW](#avx-512-bw)     | 12x4                                |
| `avx2`     | 44   | see [AVX2](#avx2)                 | 3x3, 5x3, 6x2, 6x3, 7x2, 12x4       |
| `sve256`   | 86   | see [256-bit SVE](#256-bit-sve)   | the 22 rows of `neon`               |
| `neon`     | 133  | see [NEON](#neon)                 | 22 rows, listed under [NEON](#neon) |
| `nosha3`   | 133  | the same shapes as `neon`         | the 22 shapes `neon` lists          |

The counts of the coefficient-bit column are part of the Rows count of the same row. The `gfni512`
table holds 6 coefficient-bit rows and 85 table rows. The `avx2` table holds 6 of the former and 38
of the latter. Each NEON table holds 22 of the former and 111 of the latter. The `sve256` table holds
22 of the former and 64 of the latter.

Forty-seven rows also name the `_xor` form of their kernel, the form that XORs into the outputs:

- `gfni512`, `neon` and `nosha3`: the rows of 12x1, 12x2 and 12x3.
- `gfni256`: the rows of 12x1 and 12x3.
- `avx2`: the rows of 12x1 and 12x2.
- `avx512bw`: every one of its 34 table rows.

A coding call that keeps what its outputs hold runs that form. The groups run the `_xor` kernels of
the pairs.

### AVX-512 GFNI

The table kernels of `gfni512` cover these shapes:

- 1 output: 2 to 4, 6 to 12 inputs.
- 2 outputs: 1 to 12, 14 inputs.
- 3 outputs: 1, 3, 4, 6 to 13 inputs.
- 4 outputs: 1 to 12 inputs.
- 5 outputs: 3 to 11 inputs.
- 6 outputs: 2 to 10 inputs.
- 7 outputs: 4 to 10 inputs.
- 8 outputs: 2, 4 to 6, 8, 10 inputs.
- 9 or 10 outputs: 1, 2, 8, 10 inputs.

14x2 has a coefficient-bit row and a table row. The table row covers the matrices a rebuild carries
in one call, where the grid of pairs leaves the shape to two grouped calls of ten inputs each.

### 256-bit GFNI

The table kernels of `gfni256` cover 4x4, 12x1, 12x3, 12x4 and these shapes:

- 1 output: 2 to 4, 6, 8 to 10 inputs.
- 2 outputs: 1 to 5, 8, 9 inputs.
- 3 outputs: 1 to 5, 7 inputs.
- 4 outputs: 1 to 3, 6, 8 to 11 inputs.
- 5 outputs: 1 to 3, 5 inputs.
- 6 outputs: 1, 2, 8, 10 inputs.
- 7, 9 or 10 outputs: 1 input.
- 8 outputs: 1, 8 inputs.

The other rows cover shapes of 1 to 10 inputs and 1 to 10 outputs. Such a shape has a row when the
generated kernel reached 0.98 of the avo kernel of the upstream package. The timing ran at 4096 and
at 87360 bytes on an Intel Core i9-11900K.

Most of those rows load two data vectors of one input per pass and read the coefficients before
the loop. 9x1 and 8x2 load four data vectors. The rows that read the coefficients inside the loop
follow below.

6x8 and 10x10 have no row. Their coefficients do not fit in twice the 16 vector registers of the
target. The one remaining variant reads the coefficients inside the loop. That variant measures 0.84
and 0.52 of the avo kernel at 4096 bytes.

Ten rows read their coefficients inside the loop: 4x4, 8x4, 9x4, 10x4, 11x4, 12x3, 12x4, 8x6, 10x6
and 8x8. Those coefficients fill all the registers of the target that the data leaves over. 4x4 and
8x8 load one data vector per pass, and the other eight rows load two. The block search of
[xtask.md](xtask.md) timed the two scheduling models of the architecture for 8x2, 8x4, 9x4, 10x4,
11x4, 8x6, 10x6 and 8x8. The search kept the build of the model that ran most MB/s at the shard that
a block of 1 MiB gives the shape. `MODELS_GFNI256` in the lowering holds those models.

The generator fixes one variant per shape of this target, so the generated files hold exactly one
variant per shape.

### AVX-512 BW

The table kernels of `avx512bw` cover these shapes:

- 1 output: 8, 12 inputs.
- 2 outputs: 4, 6, 7, 8, 10, 12, 14 inputs.
- 3 outputs: 3 to 8, 11 to 13 inputs.
- 4 outputs: 6 to 9, 11, 12 inputs.
- 5 outputs: 8, 10 inputs.
- 6 outputs: 6, 8 to 10 inputs.
- 7 outputs: 7 to 9 inputs.
- 8 outputs: 8 inputs.

The first eight of these are the shapes that the 8+4 and 12+4 layouts code. Each kernel looks up both
nibbles with `vpshufb` over a data vector of 64 bytes. A shape that the table leaves out runs the pairs
of the `avx2` table, which also answers the shapes above whenever no row covers the call.

The coefficient-bit row of 12x4 stands before the table row of 12x4. The parity of the default matrix
therefore still runs the coefficient-bit kernel, and the table row codes the matrices of a rebuild.

A shape got a row when its kernel passed two bars against the code the table ran before:

- At the shard of a 1 MiB block, it ran at least 2 percent faster. That shard is 131072 bytes for 8
  inputs, 104858 bytes for 10 and 87382 bytes for 12.
- At 4096 bytes, it ran at most 1 percent slower.

The code before was the pairs of the `avx2` table, or the coefficient-bit row for 12x4. The timings
ran on an Intel Core i9-11900K, a Rocket Lake processor. A Skylake-SP or Cascade Lake core lowers
its clock more on 512-bit instructions, so such a server gains less.

The search picked the setting of each row: the count of data vectors per pass, and whether the kernel
reads the coefficients before the loop or inside it. `knobs_avx512bw` in the lowering holds these
settings. `models_avx512bw` holds the scheduling model of a row whose fastest build named one. One pass
of the loop covers 64 bytes for one data vector, 128 for two and 256 for four.

Each of the 35 rows also has a masked kernel. `tail_rows_avx512bw` in the lowering holds the
settings of the 34 table rows, which are the settings of their rows. The field `tail_avx512bw` of
the 12x4 shape in `cbit.rs` asks for the masked kernel of the coefficient-bit row. The shard of a
1 MiB block of 12+4 is 87382 bytes, which leaves 86 bytes to a masked kernel. A row of 8 inputs
covers the 131072-byte shard of 8+4 in whole passes, so its masked kernel runs only on a shorter
block. A masked kernel stays in its row only while the row runs at least as fast as the same row
without a masked kernel. The check allows 1% and runs at a size that leaves a tail and at 4096
bytes. `BenchmarkGF256RowTail` measures the table rows at both sizes, and
`BenchmarkGF256CbitRowTail` measures the coefficient-bit row. On an Intel Core i9-11900K, the
masked kernel of the coefficient-bit row makes the encode of a 1 MiB block of 12+4
(`BenchmarkISA/avx512bw/encode/12x4/g1`) 8.5% faster: 52,754.71 MB/s against 48,635.60 MB/s.

### AVX2

The table kernels of `avx2` cover these shapes:

- 1 output: 2 to 10, 12 inputs.
- 2 outputs: 1, 2, 4 to 8, 10, 12 inputs.
- 3 outputs: 10, 11 inputs.
- 4 outputs: 1 to 6 inputs.
- 5 outputs: 1, 2, 5 inputs.
- 6 outputs: 1, 3, 6, 10 inputs.
- 7 outputs: 8, 9 inputs.
- 8 outputs: 8 inputs.
- 10 outputs: 1 input.

The table holds six coefficient-bit rows beside these: those of 3x3, 5x3, 6x2, 6x3, 7x2 and 12x4.
Each codes the default parity matrix of its shape from bits built into the code, and a row applies
only to an encoder whose parity rows are that matrix. The rows of 6x2, 7x2 and 12x4 stand beside the
table row of the same shape rather than in place of it. The reason is that a rebuild brings its own
matrix and needs the table kernel. The other three shapes have only the coefficient-bit row.

12x4 has no table kernel. That kernel gave 2.0
percent fewer MB/s than the two grouped calls of the grid at the rebuild of four lost shards. At the
same rebuild the rows of 12x1 and 12x2 gave 5.1 and 10.3 percent more.

### 256-bit SVE

The `sve256` table serves a CPU with SHA3 and with SVE registers of exactly 256 bits, such as the
Neoverse V1 of AWS Graviton 3. The dispatch reads the length of the registers from Linux. A CPU with
SVE registers of another length runs a NEON table.

The table holds an SVE table kernel for every shape of a MinIO erasure set of two or more data shards:

- at most 16 shards, data and parity together;
- at most as many parity shards as data shards.

The table also holds an SVE kernel for 14x3, because the NEON tables have a row for that shape.

The 22 coefficient-bit rows name the NEON kernels of the `neon` table, and they come first. The model of
the Neoverse V1 in `llvm-mca` puts each of them ahead of the SVE kernel of the same shape.

The speed of this table is guessed; to be determined. No timing on a real Neoverse V1 supports the order
of the rows or the choice of the kernels. The tests of the package have run on an emulated Neoverse V1
only. [COMPARISON.md](../COMPARISON.md#graviton-3-guessed-to-be-determined) lists the guessed numbers.

### NEON

The table kernels of both NEON tables cover these shapes:

- 1 output: 2 to 12 inputs.
- 2 or 3 outputs: 1 to 14 inputs.
- 4 outputs: 1 to 12 inputs.
- 5 to 10 outputs: 1 to 10 inputs.

The two NEON tables hold these 22 coefficient-bit rows beside the 111 table rows above:

- 1 output: 2, 3, 5, 6, 7, 11, 13, 14, 15 inputs.
- 2 outputs: 2, 3, 5, 6, 13, 14 inputs.
- 3 outputs: 3, 5, 11, 12, 13 inputs.
- 4 outputs: 12 inputs.
- 5 outputs: 11 inputs.

## What still runs the portable kernel

These cases run the portable kernel:

- A CPU that has the features of none of the tables.
- A codec whose instruction set options took away every table of its CPU, such as
  `WithAVX2(false)` on amd64 or `WithNEON(false)` on arm64.
- A coding call whose shards are shorter than the bytes it is told to code.
- The bytes after the last whole loop iteration of a row that has no masked kernel.

A MinIO erasure set has at most 16 drives, so MinIO uses shapes of at most 15 inputs and 8 outputs.
Every such shape runs generated kernels for `Encode`, `Verify` and every rebuild, through a row or
through groups. [COMPARISON.md](../COMPARISON.md) holds the speed of these calls against upstream.

## Other limits

- A coefficient-bit kernel computes only the default parity matrix of its shape.
- The SVE kernels run on registers of 256 bits only. A CPU with SVE registers of 128 or 512 bits runs
  NEON kernels.
- The Leopard codecs and the XOR kernels have no SVE kernels.
