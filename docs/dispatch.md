# Which kernel a call runs

The Go package in `go/` and the Rust crate choose a kernel for each call from a dispatch table. This
document describes the tables, the choice, and the calls that still run the portable kernel.

This document writes a shape as inputs x outputs. The portable kernel is `tableKernel` in
`go/kernel.go`: a plain Go multiply that runs every call without a generated kernel.

## The tables

`New` tries the tables in this order. It starts at the first table whose features the CPU has. It
moves on to a later table only when the earlier one holds neither a row nor the kernel pairs that the
shape needs.

| Table      | Rows                                         | Architecture | Features                                      |
| ---------- | -------------------------------------------- | ------------ | --------------------------------------------- |
| `gfni512`  | [gfni512.txt](../kernels/rows/gfni512.txt)   | amd64        | AVX-512 F, BW, DQ and VL, GFNI, BMI1 and BMI2 |
| `gfni256`  | [gfni256.txt](../kernels/rows/gfni256.txt)   | amd64        | AVX2 with GFNI                                |
| `avx512bw` | [avx512bw.txt](../kernels/rows/avx512bw.txt) | amd64        | AVX-512 F, BW and VL, BMI1 and BMI2           |
| `avx2`     | [avx2.txt](../kernels/rows/avx2.txt)         | amd64        | AVX2                                          |
| `sve256`   | [sve256.txt](../kernels/rows/sve256.txt)     | arm64        | SVE of exactly 256 bits, Advanced SIMD, SHA3  |
| `neon`     | [neon.txt](../kernels/rows/neon.txt)         | arm64        | Advanced SIMD with SHA3                       |
| `nosha3`   | the rows of `neon`                           | arm64        | Advanced SIMD without SHA3                    |

The files of `kernels/rows/` list the rows: one line per shape, with the setting of its kernel. Their
comments give the reasons for the rows. `rust/xtask/src/rows.rs` explains the lines. `xtask lower`
writes the kernels that the files name and no others, and it writes the tables of the Go package and
of the Rust crate from them.

The Features column is the gate of a table. `go/galois_cpu_amd64.go` and
`go/galois_cpu_linux_arm64.go` ask the CPU for these features, and so does the function `cpu` of `x86.rs` and `neon.rs` in the crate.
The gates of the AVX-512 tables ask for BMI1 and BMI2, because their masked kernels use those
instructions. The generator allows LLVM only the features of the gate, so no kernel can hold an
instruction that its gate leaves out.

The instruction set options, such as `WithAVX2(false)`, take tables out of the list for one codec.
An option takes away every table that needs its instruction set. The field `isa` of a table in
`go/galois_gf256_dispatch_rows_amd64.go` or `go/galois_gf256_dispatch_rows_arm64.go` names the sets that
the table needs.

## When a call runs a generated kernel

`New` chooses the kernel of an encoder once, for the shape data shards x parity shards. `Encode` and
`Verify` run that kernel. A shape without a row runs as
[groups of kernel pairs](#kernel-pairs-and-groups).

The other coding calls multiply another matrix: the rebuilds, `DecodeIdx`, `EncodeIdx` and `Update`.
Such a call looks up the row or the pairs of its own shape and builds their coefficient argument from
its matrix. `go/galois_gf256_call.go` keeps that argument. A reader that loses the same shards in every
block of an object therefore builds it once. A call that keeps what its outputs hold runs the `_xor`
form of the kernels.

A call runs the generated kernels when all of these conditions hold:

- The CPU has the features of one of the tables, and the options of the codec left that table in.
- That table holds a row of the shape of the call, or the kernel pairs that cover the shape.

A coefficient-bit row has the default parity matrix of its shape built into its code. It serves only an
encoder with that matrix. Every other call of the shape takes the table row, or the pairs.

A row covers the bytes of a call in whole passes. A row with a masked kernel, marked `tail` in its
file, also codes the bytes after the last whole pass. The portable kernel codes them for any other row.

## Kernel pairs and groups

A table also holds a kernel pair for every shape of 1 to 10 inputs and 1 to 10 outputs. A pair has a
kernel that overwrites its outputs and a kernel that XORs into them. A shape without a row runs as
groups:

- The inputs are cut into groups of at most 10, and the outputs into groups of at most 10.
- Each combination of an input group and an output group is one call of the pair of that shape.
- The first input group of an output group overwrites the outputs. Each later input group XORs into
  them.

A row always wins over groups. Groups have no masked kernel, so the portable kernel codes the bytes
after the last whole pass.

A pair runs the setting of the row of its shape. A `pair` line in the file of the rows names another
setting. A shape with neither takes the first setting that `settings` in `rust/xtask/src/kernels.rs`
allows.

A pair codes at most 64 bytes per pass, which bounds the bytes that a group leaves to the portable
kernel. Where the setting of a pair of the `avx2` table codes more, the pair also keeps that wide build.
A coding then runs the wide kernel over the largest multiple of its pass and the narrow kernel over the
rest. The field `wide_pairs` in `rust/xtask/src/kernels.rs` gives the timing behind that choice.

The `avx512bw` and `sve256` tables have no pairs. A coding that their rows do not answer runs the pairs
of the `avx2` or of the `neon` table.

## What still runs the portable kernel

- A CPU that has the features of none of the tables.
- A codec whose options took away every table of its CPU, such as `WithNEON(false)` on arm64.
- The bytes after the last whole pass of a row that has no masked kernel, and of groups.

A MinIO erasure set has at most 16 drives, so MinIO uses shapes of at most 15 inputs and 8 outputs.
Every such shape runs generated kernels for `Encode`, `Verify` and every rebuild.
[COMPARISON.md](../COMPARISON.md) holds the speed of these calls against upstream.

## Other limits

- A coefficient-bit kernel computes only the default parity matrix of its shape.
- The SVE kernels run on registers of 256 bits only. A CPU with SVE registers of another length runs
  NEON kernels.
- The Leopard codecs and the XOR kernels have no SVE kernels.
