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
and a multiply of a buffer by one constant. `xtask lower` writes these forms of them for each set of
instructions and each field. The name of a kernel is `leo`, the bits of the field, the set and the form,
such as `leo16Avx2_ifft4`.

| Form                    | Operation                                              | Exists for        |
| ----------------------- | ------------------------------------------------------ | ----------------- |
| `ifft4`, `fft4`         | two layers of the inverse and of the forward FFT       | every set         |
| `ifft4Add`              | two layers of the inverse FFT, added to the output     | every set         |
| `ifft2`, `fft2`         | one layer of the inverse and of the forward FFT        | every set         |
| `ifft4Zero`, `fft4Zero` | two layers for a block whose first two constants are 0 | sets without GFNI |
| `mul`, `mulAdd`         | multiply, overwriting the output or adding to it       | GF(2^16)          |

The codec of GF(2^8) multiplies a buffer with the 1x1 kernel pair of the matrix codec. A multiply by
one constant is linear over the bits of an element, so a kernel that reads tables or a bit matrix
serves any field.

A kernel codes 64 bytes of each buffer at a time, which is one unit. `kernels/mlir/leo-unit.mlir` explains
how a unit holds its elements. `leo-layers.mlir` holds the loop of a transform, `leo-mul.mlir` that of a
multiply, and `leo-ifft.mlir` and `leo-fft.mlir` hold the two butterflies. `leo-gf8.mlir`, `leo-gf16.mlir`
and `leo-gfni16-wide.mlir` multiply a unit.

**One call per block.** A transform cuts its buffers into blocks, and all butterflies of a block share
their constants. A kernel takes the list of the buffers and runs a whole block. With 64 bytes per shard,
a call per butterfly took most of the time.

**Two layers at once.** A transform runs its layers in pairs, and the two layers of a pair read the same
three skew entries. A kernel for both reads and writes each buffer once instead of twice. When the count of
layers is odd, the pairs of neighbors get a layer of their own. The inverse transform starts with it, so that
its last step always is a pair, which can add.

**A block with zeros.** The skew table holds the zero element only at the positions `2^c-1`. In every block
of a transform, the first two entries therefore are both zero or neither is, and the third never is. With
AVX2, the `Zero` forms make a rebuild 10% to 20% faster. With GFNI, a multiply costs so little that the general
form does this block as well.

**Two lists.** A kernel reads one list of buffers and writes another. The first step of an encode reads
the data shards themselves, and its last step adds straight into the sum of the groups. That saves a copy
and a pass of XORs.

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
- **A unit in one register.** On AVX-512 a register holds a whole unit. A kernel multiplies it twice: as it
  stands, and with its halves swapped. One register holds two of the four matrices.
- **No `vgf2p8mulb`.** That instruction reduces by the polynomial 0x11B. The polynomial of
  GF(2^16) is 0x1002D here, and that of GF(2^8) is 0x11D.
- **No SHA3 on arm64.** That extension has `eor3`, which XORs three registers. `llvm-mca` gives the kernels
  with it fewer cycles on a Neoverse N2 and an Apple M1, but more on a Neoverse V1 and V2. One set
  without it serves every core.

## Which kernels each codec runs

Each dispatch table of [dispatch.md](dispatch.md) can hold one set for each field. A codec takes the
first set whose instruction sets the CPU has and the options left. Without a set it runs the Go loops.

| Set          | Needs                  |
| ------------ | ---------------------- |
| `Gfni512`    | GFNI, AVX-512 and AVX2 |
| `Gfni256`    | GFNI and AVX2          |
| `Avx2`       | AVX2                   |
| `NeonNoSHA3` | NEON                   |

- Every kernel takes any multiple of 64 bytes.
- The options of an instruction set, such as `WithAVX2(false)`, take sets away. `WithNEON(false)`
  leaves no set on arm64.

## How a call walks a block

A call cuts the shards into chunks and codes one chunk of all shards at a time. The size of a chunk
decides which cache holds the buffers of the transform:

- With at most 256 buffers, they take 128 to 256 KiB together, which fits the second level cache of a core.
- With more buffers, no chunk would keep them there. They then take up to 4 MiB together, which needs fewer
  calls.

A rebuild transforms the whole block, but its last transform computes only the lost shards. It leaves out
every block of buffers that holds none of them.

The times that chose these numbers come from one core of an Intel Core i9-11900K. The NEON kernels were not
timed.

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
