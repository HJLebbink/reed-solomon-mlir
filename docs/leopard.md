# The Leopard kernels

A Leopard codec encodes with a fast Fourier transform (FFT) instead of a matrix. The Go package and
the Rust crate each hold one, which works in two fields. `New` and `Options::codec` pick the codec
of a shape by the same rules:

| Codec                                        | Shape                                                       |
| -------------------------------------------- | ----------------------------------------------------------- |
| Leopard in GF(2^16), `leopard[uint16]` in Go | more than 256 shards, or a caller that asks for it          |
| Leopard in GF(2^8), `leopard[uint8]` in Go   | at most 256 shards, where a caller asks for `WithLeopardGF` |
| The matrix codec                             | every other shape                                           |

When a caller passes both Leopard options, the one it passes last decides. A shard of a Leopard codec
is a multiple of 64 bytes long, which `ShardSizeMultiple` reports.

## Who needs a Leopard codec

The matrix codec takes at most 256 shards in total, data and parity together. The Leopard codec in
GF(2^16) takes up to 65,536 shards. Its FFT also keeps the work per byte low when there are many
parity shards, where the work of a matrix grows with every parity shard.

These systems spread one block over more than 256 parts:

- **Error correction for network packets.** A sender adds parity packets to a block of thousands of
  packets, so a receiver rebuilds lost packets without asking for them again.
- **Data availability in blockchains.** A chain extends each block of data with parity, so that a
  light client can check by sampling that the data was published.
- **Wide archives.** An archive spreads one object over hundreds of nodes, where a few parity shards
  protect it.

A MinIO object has at most 16 shards, so the matrix codec serves every MinIO call.

## The files

| Part                                       | Go package                        | Rust crate                                              |
| ------------------------------------------ | --------------------------------- | ------------------------------------------------------- |
| The calls, and the chunk loop over a shard | `leopard.go`                      | `leopard.rs`                                            |
| The two fields and their tables            | `leopard_field.go`                | `leopard/field.rs`, `leopard/gf8.rs`, `leopard/gf16.rs` |
| The operations on buffers                  | `leopard_kernel.go`               | `leopard/kernel.rs`                                     |
| The transforms                             | `leopard_kernel.go`               | `leopard/transform.rs`                                  |
| The generated kernels                      | `galois_leo_<arch>.s`             | `x86_leo.rs`, `neon_leo.rs`                             |
| The generated list of the sets             | `galois_gf256_dispatch_rows_*.go` | the file of each table                                  |

## What the kernels compute

The FFT needs two operations: a butterfly, which combines two buffers with one constant of the field,
and a multiply of a buffer by one constant. `xtask lower` writes these forms of them:

| Form of GF(2^16) | Form of GF(2^8) | Operation                                       |
| ---------------- | --------------- | ----------------------------------------------- |
| `fftDIT2`        | `fftDIT28`      | butterfly of the forward FFT                    |
| `ifftDIT2`       | `ifftDIT28`     | butterfly of the inverse FFT                    |
| `fftDIT4`        | `fftDIT48`      | four-buffer butterfly of the forward FFT        |
| `fftDIT4No12`    | `fftDIT48No12`  | the same, without the first and second multiply |
| `ifftDIT4`       | `ifftDIT48`     | four-buffer butterfly of the inverse FFT        |
| `ifftDIT4No12`   | `ifftDIT48No12` | the same, without the first and second multiply |
| `mulgf16`        | none            | multiply, overwriting the output                |
| `mulgf16Xor`     | none            | multiply, XORed into the output                 |

The codec of GF(2^8) multiplies a buffer with the 1x1 kernel pair of the matrix codec. A multiply by
one constant is linear over the bits of an element, so a kernel that reads tables or a bit matrix
serves any field.

`kernels/mlir/leo-body.mlir` holds the loop over two buffers and `leo-body4.mlir` the loop over four. A
small file per form, such as `leo-fft2.mlir`, holds one step. `leo-shard.mlir` explains how a shard
holds its elements, and one file per field and family of targets holds the multiply.

**The butterfly of four buffers.** A transform runs its layers in pairs, and the two layers of a pair
read the same three skew entries. This butterfly runs both layers in one pass, which reads and writes
each buffer once instead of twice. A skew entry can name the zero element, whose multiply a butterfly
leaves out. The skew table holds the zero element only at the positions `2^c-1`. In every
block of a transform, the first two entries therefore are both zero or neither is, and the third never
is. The two variants serve these two cases.

## The constants that a kernel reads

| Family     | Field    | The multiply it runs             | One constant is             |
| ---------- | -------- | -------------------------------- | --------------------------- |
| GFNI       | GF(2^16) | `vgf2p8affineqb`                 | four 8x8 bit matrices       |
| GFNI       | GF(2^8)  | `vgf2p8affineqb`                 | one 8x8 bit matrix          |
| AVX2, NEON | GF(2^16) | `vpshufb`, `tbl1` on each nibble | eight tables of 16 products |
| AVX2, NEON | GF(2^8)  | `vpshufb`, `tbl1` on each nibble | two tables of 16 products   |

- **The layout of a GF(2^16) shard.** A unit of 64 bytes holds 32 elements: their low bytes, and then
  their high bytes. Each byte of a product depends on both bytes of an element. That gives the four
  matrices and the eight tables.
- **No `vgf2p8mulb`.** That instruction reduces by the polynomial 0x11B. The polynomial of
  GF(2^16) is 0x1002D here, and that of GF(2^8) is 0x11D.
- **SHA3 on arm64.** The NEON kernels exist twice: with `eor3`, which XORs three registers, and with
  plain XORs for a core without SHA3.

## Which kernels each codec runs

Each dispatch table of [dispatch.md](dispatch.md) can hold one set for each field. A codec takes the
first set whose instruction sets the CPU has and the options left. Without a set it runs the Go loops.
The first column gives the start of the names of the kernels:

| Set             | Bytes per pass | Needs                  | Four-buffer kernels of GF(2^16) |
| --------------- | -------------: | ---------------------- | ------------------------------- |
| `leoGFNI`       |            128 | GFNI, AVX-512 and AVX2 | yes                             |
| `leoGFNI256`    |             64 | GFNI and AVX2          | no                              |
| `leoAvx2`       |             64 | AVX2                   | no                              |
| `leoNeon`       |             64 | NEON and SHA3          | no                              |
| `leoNeonNoSHA3` |             64 | NEON                   | no                              |

- A shard can leave 64 bytes behind the last pass of `leoGFNI`. The set `leoGFNI256` codes them, because
  both sets read the same constants.
- Every set of GF(2^8) runs the kernels of four buffers. On GF(2^16) they were slower for some sizes:
  9 to 12 percent on 4096-byte shards with the two narrower sets of an Intel Core i9-11900K, and 13
  percent on a Cortex-X925. The generator writes them for AVX-512 only.
- The options of an instruction set, such as `WithAVX2(false)`, take sets of amd64 away. In the Go
  package, no option takes a set of arm64 away, as in upstream. In the crate, `Options::neon(false)`
  takes both sets away.

## Tests

- `TestLeopardCodesFollowTheDefinition` compares every set of the CPU, and the Go loops, with the
  definition of each operation.
- `TestLeopard8Records` and `TestLeopard16Records` replay the answers of upstream.
  [testing.md](testing.md) describes the record files.
- `TestLeopardKernelsFollowTheOptions` builds a codec with every combination of the options that name an
  instruction set.
- `go/leopard_test.go` and `go/leopard_limits_test.go` cover old bytes in the buffers, long shards, the
  cache of error locators, a failing allocator and concurrent callers.

`BenchmarkAPI` times both fields.
