# The Leopard kernels

A Leopard codec encodes with a fast Fourier transform (FFT) instead of a matrix. The Go package in
`go/` holds two of them, beside the matrix codec. `New` picks the codec of a shape:

- `leopardFF16` codes in the field GF(2^16). `New` builds it for a shape of more than 256 shards,
  which the field of eight bits cannot reach, and for a caller that passes `WithLeopardGF16(true)`.
- `leopardFF8` codes in GF(2^8). `New` builds it for a caller that passes `WithLeopardGF(true)`,
  while the two shard counts stay within 256. Above that, the same option gets `leopardFF16`.
- Every other shape gets the matrix codec.

When a caller passes both Leopard options, the one it passes last decides. A shard of
`leopardFF16` is a multiple of 64 bytes long, which `ShardSizeMultiple` of the codec reports.
`WithWorkAllocator(alloc)` makes a Leopard codec take the scratch buffers of a call from `alloc`.
Without it, a codec reuses the buffers of its finished calls.

`xtask lower` writes the generated kernels of both fields into `go/`, and the same machine code into
the Rust crate. In the crate, `rust/reedsolomon/src/leopard.rs` holds the codec for both fields,
`machine_leo.rs` holds the calls of the kernels, and `x86.rs` and `neon.rs` list the kernels of each target. `Options::codec` picks a Leopard codec there, by the same rules.
The rest of this document describes the Go package.

A file that installs a set of those kernels into a codec is what decides whether the codec reaches
them. The package has four such files:

| Codec         | Field    | What its multiplies run on                               |
| ------------- | -------- | -------------------------------------------------------- |
| `leopardFF16` | GF(2^16) | GFNI or AVX2 on amd64, NEON on arm64, Go loops elsewhere |
| `leopardFF8`  | GF(2^8)  | GFNI or AVX2 on amd64, NEON on arm64, Go loops elsewhere |

## Who needs a Leopard codec

The matrix codec in GF(2^8) takes at most 256 shards in total, data and parity together. A Leopard
codec in GF(2^16) takes up to 65,536 shards. Its FFT also keeps the work per byte low when there
are many parity shards, where the work of a matrix grows with every parity shard.

These systems spread one block over more than 256 parts:

- **Error correction for network packets.** Each packet is a shard. A sender adds parity packets to
  a block of thousands of packets, so a receiver rebuilds lost packets without asking for them
  again. Satellite links, multicast and live video use such codes.
- **Data availability in blockchains.** A chain extends each block of data with parity, so that a
  light client can check by sampling that the data was published.
- **Wide archives.** A peer-to-peer or geo-distributed archive spreads one object over hundreds of
  nodes, where a few parity shards protect it at a low storage overhead.

MinIO is not one of them. A MinIO erasure set has at most 16 drives, so a MinIO object has at most
16 shards, and the matrix codec serves every MinIO call.

## The files of the two codecs

The GF(2^16) codec:

- `go/leopard16.go` holds the calls a caller makes and the chunk loop over a shard. A call takes
  its work buffers from the `WorkAllocator` of `go/work_alloc.go`.
- `go/leopard16_fft.go` holds the two butterflies, the two layer orders, the formal derivative, and
  the Go loop of every operation.
- `go/leopard16_field.go` holds the field: the exponent, logarithm, skew, Walsh and multiply
  tables.
- `go/leopard16_kernel.go` holds the type of a set of kernels and the table every constant of the
  field has for the kernels of the build.
- `go/leopard16_kernel_arm64.go` holds the two NEON sets of the field and the choice between them.
- `go/leopard16_kernel_amd64.go` holds the two GFNI sets and the AVX2 set of the field. The file
  holds the four affine matrices of every constant, the eight nibble tables of that constant,
  and the choice between the three sets.
- `go/leopard16_kernel_none.go` stands where no Leopard kernel is built, so that the set type keeps
  one signature for every build.

The GF(2^8) codec:

- `go/leopard8.go` holds the calls a caller makes and the shape rules of the codec.
- `go/leopard8_fft.go` holds the butterflies, the layer loops, and the Go loops of the multiply.
- `go/leopard8_rebuild.go` holds the error locator, the cache of the locators, and the writes of a
  rebuild.
- `go/leopard8_tables.go` holds the field: the tables of the Cantor basis and the multiply table of
  256 rows.
- `go/leopard8_kernel.go` holds the type of a set of kernels and the two nibble table shapes of
  every constant of the field.
- `go/leopard8_kernel_arm64.go` holds the two NEON sets of the field and the choice between them.
- `go/leopard8_kernel_amd64.go` holds the three sets of the field, the two GFNI sets and the AVX2
  one, and the choice between them. `go/leopard8_kernel_none.go` stands in for both of those files
  where a build carries no kernel of the field, and installs no set.

`xtask lower` writes the kernels of both fields into `go/galois_leo_amd64.s` with its Go file
beside it, and into `go/galois_leo_arm64.s` with its Go file beside that.

## What the kernels compute

The radix-4 FFT of a Leopard codec needs two operations:

- a butterfly, which combines two shards with one field constant;
- a multiply of a shard by one field constant.

`kernels/mlir/leo-body.mlir` holds the loop of the kernels of two buffers, and `leo-body4.mlir` that of
the kernels of four. The file of a form, such as `leo-fft2.mlir`, holds what one pass does. Every target shares
the hooks `@loadside` and `@storeside` of `kernels/mlir/leo-shard.mlir`. They build a data vector from
the halves of the units that the vector spans:

| Target of the family | One vector holds                 |
| -------------------- | -------------------------------- |
| GFNI 256-bit         | one half of one unit             |
| GFNI 512-bit         | the matching halves of two units |
| AVX2                 | one half of one unit             |
| NEON                 | half of one half of a unit       |

`xtask lower` writes fourteen forms of that loop:

| Form            | Field    | Operation                                       |
| --------------- | -------- | ----------------------------------------------- |
| `fftDIT2`       | GF(2^16) | butterfly of the forward FFT                    |
| `ifftDIT2`      | GF(2^16) | butterfly of the inverse FFT                    |
| `fftDIT4`       | GF(2^16) | four-buffer butterfly of the forward FFT        |
| `fftDIT4No12`   | GF(2^16) | the same, without the first and second multiply |
| `ifftDIT4`      | GF(2^16) | four-buffer butterfly of the inverse FFT        |
| `ifftDIT4No12`  | GF(2^16) | the same, without the first and second multiply |
| `mulgf16Xor`    | GF(2^16) | multiply, XORed into the output                 |
| `mulgf16`       | GF(2^16) | multiply, overwriting the output                |
| `fftDIT28`      | GF(2^8)  | butterfly of the forward FFT                    |
| `ifftDIT28`     | GF(2^8)  | butterfly of the inverse FFT                    |
| `fftDIT48`      | GF(2^8)  | four-buffer butterfly of the forward FFT        |
| `fftDIT48No12`  | GF(2^8)  | the same, without the first and second multiply |
| `ifftDIT48`     | GF(2^8)  | four-buffer butterfly of the inverse FFT        |
| `ifftDIT48No12` | GF(2^8)  | the same, without the first and second multiply |

The generator writes the eight GF(2^16) forms for every target of the field. The codec calls the
forms that the set of its run installs. The set names the two butterflies of two buffers, the
two multiplies, and the four kernels of the butterfly of four buffers of the section below.
`leoMul16To` of `go/leopard16_fft.go` replaces the bytes its output held, so `leoMul16To` asks
for `mulgf16`. `leoMul16Xor` adds the product into its output, so `leoMul16Xor` asks for
`mulgf16Xor`. For the field of eight bits the generator writes six forms for every target: the
two butterflies of two buffers and the four of the butterfly of four buffers. Every set of the
field of eight bits installs all six forms.

**The butterfly of four buffers.** The two-buffer butterfly takes one layer of the transform,
over two buffers. A transform runs its layers in pairs, and the two layers of one pair read the
same three skew entries. The layer of stride `d` multiplies the two pairs of a group of four
buffers with the entries at `d-1` and `3d-1` of the window. The layer of stride `2d` multiplies
the two results with the entry at `2d-1`. The butterfly of four buffers takes both layers in one
pass. That pass reads each of the four buffers once and writes each of the four buffers once,
where the two-buffer butterfly reads and writes each buffer twice. The three multipliers are the
three entries. That is why the knobs of the butterfly of four buffers name three constants of
the body. The kernel reads the block of each of the three constants from one argument.

The kernel hands its four buffers as the slice headers of a block of four. The kernel hands its
three constants as one block that `consts4` of the installing file fills. The registers of the
calling convention hold no more arguments than that.

Two variants of each of the two directions is what the transforms reach. A skew entry of `q16`
names the zero element, whose multiply the butterfly leaves out. `mul16LUTs` answers the row of
the multiplier one for such an entry, so a kernel must never be handed such an entry. The skew
table holds the zero element at the sixteen indices that are a power of two minus one. A check
walks the entries of the table for every size and window of a transform. The check finds two
kinds of group only: one kind with no zero element and one kind whose first two entries are the
zero element. `ifftDIT4` and `fftDIT4` multiply with all three constants. `ifftDIT4No12` and
`fftDIT4No12` leave the multiply of the first two out, and the first two are the pair the
constant `mask` of the form names. No other variant is written for any target: a variant costs
code size, and a case the transforms never reach needs none. `leoGroupKernel16` of
`go/leopard16_kernel.go` answers nil for a combination the two variants do not cover. The nil
answer is the sign to the caller to run the four butterflies of two buffers over the group.

**The butterfly of four buffers of the field of eight bits.** The same body writes the four
forms of the field, `ifftDIT48`, `ifftDIT48No12`, `fftDIT48` and `fftDIT48No12`. The four-buffer
function of the body is one function for both fields. The two fields differ in the one file that
holds `@mulpair`, and the four-buffer function of the body reads its multiplies through that
hook. The entry that names the multiplier zero is `leo8Cycle` rather than `q16`. The `leo8Cycle`
entry stands at the indices of the skew table that are a power of two minus one. The positions
of those entries and the strides a transform walks give two kinds of group and no third. The
three entries of a block sit at `base+r+d`, `base+r+2d` and `base+r+3d`. The start `r` of the
block is a multiple of `4d`. The window `base` of a transform is either the front of the table
or one below the end of the window of the group before it. So either the two entries that the
layer of stride `2d` reads both name the multiplier zero, or none of the three does.
`TestLeopard8GroupEntriesHaveTheTwoKindsTheTransformsReach` of `go/leopard8_kernel_test.go`
walks those entries for every size, window, limit and stride, and fails on a block outside the
two kinds.

Every set of the field of eight bits installs all six of its forms, each of its two directions
in both variants. The field of sixteen bits installs the butterfly of four buffers on its widest
set only. A set of the field of eight bits covers the same 64 or 128 bytes per pass that its
two-buffer butterflies cover. The block of three constants takes the shape of the read that the
set already has. The two affine sets of amd64 hold the three words of the three constants, one
word each. The
set that shuffles bytes holds the twelve words of the three nibble-table pairs. The two NEON
sets hold the three pairs of tables. `leoGroupConstsMats8` and `leoGroupTabs8` of the installing
files fill that block. `leoGroupKernel8` of `go/leopard8_kernel.go` answers the kernel of the
pair of layers a group needs, and answers nil for a group outside the two kinds.

The lowest layer of an inverse transform keeps its own path. That layer is where the data shards
of a group enter the work buffers. The layer reads the bytes of the block and writes two work
buffers. That is the shape `leo8InvLoad` exists for. The multiply of `leo8InvLoad` runs as the
1x1 multiply kernel of the set, and the sum with the lower input runs as a binary XOR. The
kernel of four buffers has no such shape, because one pass reads and writes each of its four
buffers. The four inputs of that layer are also not the four buffers the four outputs would have
to stand in. `leo8Inverse` therefore hands that pair of layers to the butterflies of two buffers
and takes every pair above it through the kernel.

The kernels share these steps with the other kernels:

- the list of MLIR and LLVM passes;
- the writer of the machine code;
- the glue function;
- the checks of [lowering.md](lowering.md).

`rust/xtask/src/leo.rs` holds the ten families of the body, one per target and field. Each family
names the file of the multiply of its field and the constant its kernels read:

| Family            | Field    | The multiply it runs         | Forms | The constant it reads |
| ----------------- | -------- | ---------------------------- | ----- | --------------------- |
| GFNI 512-bit      | GF(2^16) | `vgf2p8affineqb` on 64 bytes | eight | four 64-bit words     |
| GFNI 256-bit      | GF(2^16) | `vgf2p8affineqb` on 32 bytes | eight | four 64-bit words     |
| AVX2              | GF(2^16) | `vpshufb` on 32 bytes        | eight | sixteen 64-bit words  |
| NEON with SHA3    | GF(2^16) | `tbl1` on 16 bytes           | eight | `*[8 * 16]byte`       |
| NEON without SHA3 | GF(2^16) | `tbl1` on 16 bytes           | eight | `*[8 * 16]byte`       |
| GFNI 512-bit      | GF(2^8)  | `vgf2p8affineqb` on 64 bytes | six   | one 64-bit word       |
| GFNI 256-bit      | GF(2^8)  | `vgf2p8affineqb` on 32 bytes | six   | one 64-bit word       |
| AVX2              | GF(2^8)  | `vpshufb` on 32 bytes        | six   | four 64-bit words     |
| NEON with SHA3    | GF(2^8)  | `tbl1` on 16 bytes           | six   | `*[2 * 16]byte`       |
| NEON without SHA3 | GF(2^8)  | `tbl1` on 16 bytes           | six   | `*[2 * 16]byte`       |

A family of an x86 target hands the constant of its field as the slice `[]uint64` its Go
declaration takes. The reason is that a set names one signature for the four kernels that
install together. The widest read of the architecture has to fit every one of those kernels. A
`vpshufb` family reads the words as the bytes of its nibble tables, and an affine family reads
them as its matrices. The two arm64 families of a field read a concrete array instead, so that
the shape of the table stands in the type.

## GF(2^16) on GFNI

**The shard layout.** A GF(2^16) shard holds the elements in units of 64 bytes, which is
`shardUnit16` of `go/leopard16_field.go`:

- the first 32 bytes hold the low bytes of 32 elements;
- the next 32 bytes hold the high bytes of the same 32 elements.

**The multiply.** The multiply of one element reads the 4-bit halves of both bytes of the element.
One constant is therefore four `vgf2p8affineqb` matrices. `gf2p811dMulMatrices16` of
`go/leopard16_kernel_amd64.go` answers them as four `uint64`. `leoMulMats16` holds the four words of
every exponent and builds them on its first call. Both GFNI sets name `leoTabFor16`, which hands out
the slice of the four words of the constant a call names. A kernel of a GFNI target reads those four words as its `table`
argument.

**No `vgf2p8mulb`.** `vgf2p8mulb` reduces by the AES polynomial 0x11B. The Leopard codecs use other
polynomials:

| Codec    | Polynomial | Name in the Go package                |
| -------- | ---------- | ------------------------------------- |
| GF(2^16) | 0x1002D    | `reduce16` of `go/leopard16_field.go` |
| GF(2^8)  | 0x11D      | `polynomial` of `go/gf256.go`         |

The kernels therefore use the general affine transform `vgf2p8affineqb`.

## GF(2^8) on GFNI

A GF(2^8) shard holds one byte per element, with no split. An element is one byte and one
constant is one `vgf2p8affineqb` matrix. The multiply of a constant needs no nibble table. A
multiply by one constant is linear over the bits of an element, so the Cantor basis of the
Leopard field is irrelevant to the multiply. `kernels/mlir/leo-gfni8.mlir` therefore multiplies each of
the two data vectors of a group with one affine transform that reads the one word of the
constant. Both GFNI targets of the family write the six forms of the field: the two butterflies
of two buffers and the four of the butterfly of four buffers. Neither target writes a multiply
form. The 1x1 kernel pair of the matrix dispatch table of the same target does the multiply of a
shard by one constant.

`go/leopard8_kernel_amd64.go` installs these kernels for both GFNI targets of the family, beside the
AVX2 set of the field, and installs the ones this CPU runs at package start.

## The AVX2 kernels

AVX2 has no affine transform, so the kernels of the AVX2 target multiply by tables of 4-bit halves,
as the NEON kernels do. `kernels/mlir/leo-nibble.mlir` holds the table that one lookup reads. The AVX2 and
the NEON targets share that file and one multiply file per field.

**GF(2^16).** `kernels/mlir/leo-nibble16.mlir` gives each of the two data vectors of a group the two nibble
tables of the byte the vector holds. A constant therefore costs eight lookups: four for the low byte
of a product and four for the high byte of the product. The XOR of the four lookups is the product.
The argument is the sixteen 64-bit words that hold the eight 16-byte tables, and `leoTab16` of
`go/leopard16_kernel_amd64.go` names those sixteen words. Entry `k` of the eight is the table of
nibble `k & 3` of the element as the byte at `k >> 2` of a product reads it. `leo16NibbleTables` of
`go/leopard16_kernel.go` fills the eight tables in that order, for AVX2 and for NEON. The AVX2 set
names `leoNibbleTabFor16`, which hands out the sixteen words of the constant a call names. The two
GFNI sets name `leoTabFor16`, which hands out the four words of the read of the GFNI sets.
`@table` of `kernels/mlir/leo-nibble.mlir` reads the 16 bytes of one table and broadcasts them into both
128-bit halves of the data vector, so that a table lookup covers the whole vector. The index of a
`vpshufb` has to hold a clear bit 7 in every byte. The reason is that a byte of the index with bit 7
set tells `vpshufb` to write a zero byte instead of a table entry. The mask of `0x0F` gives the low
nibble that clear bit, and the
logical shift right that forms the high nibble leaves the four top bits zero already.

**GF(2^8).** `kernels/mlir/leo-nibble8.mlir` multiplies each of the two data vectors of a group by the pair of
nibble tables of one constant, four 64-bit words.

**Loop size.** A data vector of the target holds 32 bytes. 32 bytes is one whole side of a unit
of a shard of either field. The U knob of both AVX2 families is therefore 1, and one iteration
of a kernel of either field covers 64 bytes.

The GF(2^16) codec runs the four kernels of this target as the set `leoAvx2`. The codec takes
that set wherever the options of `go/options_isa.go` leave the codec no GFNI set, as the
paragraph "Which kernels each codec calls" below says. The field of eight bits installs the set
of its kernels for this target beside the two sets of the affine targets. A CPU without the
affine transform multiplies with the set of the AVX2 target.

## The NEON kernels

NEON has no affine transform. The NEON kernels multiply by tables of 4-bit halves, as `@mul` of
`kernels/mlir/nibble.mlir` does. They share every file with the AVX2 target.

**GF(2^16).** A constant has eight tables. Four tables write the low byte of a product, and four
tables write the high byte: one pair per 4-bit half of the element. `@mulpair` of
`kernels/mlir/leo-nibble16.mlir` gives each of the two data vectors of a group the two tables of the halves
that the vector holds. The XOR of the two lookups of one byte is that byte of the product. The
argument type is `*[8 * 16]byte`, which `leoTab16` of `go/leopard16_kernel_arm64.go` names.
`leo16NibbleTables` of `go/leopard16_kernel.go` fills the table of every exponent from `mul16LUTs`
of `go/leopard16_field.go`. `leoTabFor16` hands out the table of the constant a call names.

**GF(2^8).** A GF(2^8) shard holds one byte per element, with no split. The two data vectors of a
group are two runs of elements. One constant is the pair of tables of the GF(2^8) multiply, of the
type `*[2 * 16]byte`. `@mulpair` of `kernels/mlir/leo-nibble8.mlir` multiplies each of the two vectors by
that pair.

**Loop size.** A NEON data vector holds 16 bytes, half of one half of a unit. The U knob of the
NEON forms is therefore 2. One iteration of a kernel of either field covers 64 bytes.

**The two targets.**

| Target            | Built for   | The XOR of a butterfly |
| ----------------- | ----------- | ---------------------- |
| NEON with SHA3    | Cortex-X925 | one `eor3`             |
| NEON without SHA3 | Neoverse N1 | two instructions       |

## Which kernels each codec calls

**GF(2^16) on arm64.** `go/leopard16_kernel_arm64.go` holds the two sets and installs one of them
at package start. `cpuSHA3` of `go/galois_cpu_arm64.go` decides the choice. The CPU with the SHA3
extension gets the set `leoNeon_ifftDIT2_16_u2`, `leoNeon_fftDIT2_16_u2`, `leoNeon_mulgf16_16_u2`
and `leoNeon_mulgf16Xor_16_u2`. A CPU without that extension gets the set whose four kernels carry
the same names with `NoSHA3` in them. Neither set names a kernel of the butterfly of four buffers.
The pair of layers of a group therefore goes through the four butterflies of two buffers. The pass of
four buffers cost 13 percent on the rows of 4096-byte shards on the Arm Cortex-X925 core of an
NVIDIA GB10. The same pass gained only on the wider shapes. The calls that reach a kernel stand in
`go/leopard16_fft.go`:

| Call          | Kernel       |
| ------------- | ------------ |
| `leoIFFT16`   | `ifftDIT2`   |
| `leoFFT16`    | `fftDIT2`    |
| `leoMul16To`  | `mulgf16`    |
| `leoMul16Xor` | `mulgf16Xor` |

The kernels of four buffers that the generator writes into the arm64 file are named by no set, so the
linker leaves them out of the binary. `leoGroupKernel16` of `go/leopard16_kernel.go` answers nil for
every group of this architecture. The nil answer is the sign to the two transforms to run the four
butterflies over the whole width of the group.

Each call keeps a constant of the multiplier one out of the kernel. Such a constant leaves the
butterfly as a plain binary XOR and the multiply as a copy, which the Go loop of that branch
answers. The generated files of an architecture ask for build tags. On arm64 the tags are
`!appengine && !noasm && !gccgo && !nopshufb`, and on amd64 the tags are
`!appengine && !noasm && !nogen && !nopshufb && gc`. A build that turns any of those tags off
installs no set. Every multiply of the codec then goes the Go way.

The instruction set options of `go/options_isa.go`, such as `WithNEON(false)`, do not change this
choice. The arm64 Leopard codec of upstream ignores them too.

**GF(2^16) on amd64.** `go/leopard16_kernel_amd64.go` holds the three sets and installs the ones
this CPU runs at package start. `cpuAvx2`, `cpuGfni512` and `cpuGfni256` of
`go/galois_cpu_amd64.go` decide which of the three the CPU has. `leoKernelOf16` picks the last
of the installed sets whose instruction sets survived the options of `go/options_isa.go`. The
widest set holds `leoGFNI_ifftDIT2_64_u1`, `leoGFNI_fftDIT2_64_u1`, `leoGFNI_mulgf16_64_u1` and
`leoGFNI_mulgf16Xor_64_u1`. The widest set covers 128 bytes of a shard per pass and reads the
four matrices of the constant. `WithGFNI(false)`, `WithAVX512(false)` or `WithAVX2(false)` takes
the widest set away. The 256-bit set holds the four kernels with `leoGFNI256` in their names and
reads the same four matrices over 64 bytes per pass. `WithAVXGFNI(false)` or `WithAVX2(false)`
takes the 256-bit set away. The set of the byte shuffle holds the four kernels with `leoAvx2` in
their names and reads the eight nibble tables of the constant over 64 bytes per pass. The set of
the byte shuffle needs AVX2 and nothing else, so `WithAVX2(false)` takes that set away and no
GFNI option takes that set away. Only the widest set names the four kernels of the butterfly of
four buffers: the two kernels of each direction of the prefix of the widest set. The 256-bit set
and the set of the byte shuffle leave those fields nil. The transforms of those two sets take a
group through the four butterflies of two buffers. On an Intel Core i9-11900K the narrower sets
measure better on the rows of 65536-byte shards. The narrower sets are between 9 and 12 percent
slower on the rows of 4096-byte shards. On those rows the block of three constants is filled as
often as the four buffers are read. The calls that reach a kernel of a set that installs the
butterfly are:

| Call                      | Kernel                     |
| ------------------------- | -------------------------- |
| `leoIFFT16`               | `ifftDIT2`                 |
| `leoFFT16`                | `fftDIT2`                  |
| `leoMul16To`              | `mulgf16`                  |
| `leoMul16Xor`             | `mulgf16Xor`               |
| `leoInverse16` of a group | `ifftDIT4`, `ifftDIT4No12` |
| `leoForward16` of a group | `fftDIT4`, `fftDIT4No12`   |

A set that names none takes every group through the four butterflies of two buffers, which are
the first four calls of the table above.

A kernel of four buffers reads the block of words of each of the three constants of its group out of
one array. The `consts4` answer of the set fills that array. The array holds the twelve words of the
four matrices of each of the three constants. The twelve words are the widest read of the sets that
install the butterfly.

Each of the four calls asks the set that runs its kernel for the block of words of the constant.
One call therefore names the read of the set that runs the kernel, and no set is handed a block
wider than the block its own kernels read. The block of a set is built only where `init`
installed that set. That is what leaves the sixteen words of the nibble tables out of a CPU that
has no set that reads them.

**GF(2^16) on another architecture.** The codec codes with the Go loops of `go/leopard16_fft.go`,
because no file installs a set of kernels for an architecture outside arm64 and amd64.

**GF(2^8) on arm64.** `go/leopard8_kernel_arm64.go` holds the two sets and installs one of them
at package start, chosen by `cpuSHA3` as for GF(2^16). The set with SHA3 holds
`leoNeon_ifftDIT28_16_u2` and `leoNeon_fftDIT28_16_u2`, and the other set holds the two kernels
with `NoSHA3` in their names. Both sets name the four kernels of the butterfly of four buffers
too. The field of eight bits therefore runs that butterfly on arm64, where the field of sixteen
bits leaves the butterfly to the butterflies of two buffers. The calls that reach a kernel stand
in `go/leopard8_fft.go`:

| Call                              | Kernel                             |
| --------------------------------- | ---------------------------------- |
| `leo8InvButterfly`                | `ifftDIT28`                        |
| `leo8FwdButterfly`                | `fftDIT28`                         |
| `leo8MulSet`                      | the 1x1 kernel of the matrix codec |
| `leo8InvLoad`                     | the 1x1 kernel and a binary XOR    |
| `leo8Inverse` of a pair of layers | `ifftDIT48`, `ifftDIT48No12`       |
| `leo8Forward` of a pair of layers | `fftDIT48`, `fftDIT48No12`         |

The GF(2^8) family has no multiply kernel of its own. At package start, each set takes the 1x1
kernel pair of the matrix dispatch table of its target. That kernel reads the two nibble tables of
a constant. A multiply by one constant is linear over the bits of an element, so the Cantor basis
of the Leopard field does not matter to it.

A butterfly hands its kernel whole units of 64 bytes, and `leo8MulSet` and `leo8InvLoad` hand
their kernel whole passes. The Go loops take the bytes that are left. `leo8Group8` hands the
kernel of a pair of layers the whole blocks of the length of each of its four buffers. The four
butterflies of two buffers then finish the bytes below the last block, which is nothing where
the length is a whole count of blocks. A butterfly whose constant is zero stays a plain binary
XOR in Go. `leo8InvLoad` multiplies the higher output into the lower output with the 1x1 kernel
of the set. `leo8InvLoad` then adds the lower input with the binary XOR of two buffers. The two
outputs of `leo8InvLoad` are work buffers and the two inputs of `leo8InvLoad` are the bytes of
the block.

**GF(2^8) on amd64.** `go/leopard8_kernel_amd64.go` holds three sets and installs the ones this
CPU runs at package start. `cpuAvx2`, `cpuGfni256` and `cpuGfni512` of `go/galois_cpu_amd64.go`
decide which of them stand in the list. `leoKernelOf8` picks the last of the installed sets
whose instruction sets survived the options of `go/options_isa.go`, which is the same rule
`leoKernelOf16` follows. The narrowest set stands first, so the list ends with the set this CPU
prefers. The set `leoAvx2` holds `leoAvx2_ifftDIT28_32_u1` and `leoAvx2_fftDIT28_32_u1`, covers
64 bytes of a shard per pass, and reads the four words that hold the two nibble tables of a
constant. `WithAVX2(false)` takes the set `leoAvx2` away. The set `leoGFNI256` holds the two
butterflies with `leoGFNI256` in their names, covers 64 bytes per pass, and reads the one word
of the affine matrix of a constant. `WithAVXGFNI(false)` or `WithAVX2(false)` takes the set
`leoGFNI256` away. The set `leoGFNI` holds the two butterflies with `leoGFNI` in their names,
covers 128 bytes per pass, and reads that same one word. `WithGFNI(false)`, `WithAVX512(false)`
or `WithAVX2(false)` takes the set `leoGFNI` away. Each of the three sets installs the six forms
of its target: the two butterflies above and the four of the butterfly of four buffers. The
calls that reach a kernel are the six of arm64. Each set takes its 1x1 multiply kernel from the
matrix dispatch table of its own target, as the arm64 file does. Each set reads the multiplier
of a constant from the tables of the shape its own kernels were built for. The two affine sets
read the one matrix word. The set that shuffles bytes reads the nibble tables and the multiplier
block.

The option masks of `go/options_isa.go` drive the two families of kernels from one mask. A codec
that an option pushes onto a narrower GF(2^8) set loses the widest binary XOR set of the same
instruction set. The rows of `BenchmarkLeopard8Encode` and `BenchmarkLeopard8Rebuild` time that
loss. On arm64 the instruction set options leave the choice of a Leopard set alone, as they do
for GF(2^16).

**GF(2^8) on another architecture.** The codec codes with the Go loops of `go/leopard8_fft.go`.
No file installs a GF(2^8) set of kernels for an architecture outside arm64 and amd64. A build
that turns off one of the tags the generated files ask for installs no set either.

## Tests

`go/leopard16_kernels_test.go` holds `TestLeopard16KernelsMatchTheGoLoops`. The test reaches
every set the CPU runs. On arm64 these are the two NEON sets of a CPU with the SHA3 extension.
On amd64 these are the two GFNI sets beside the set of the byte shuffle, on a CPU with GFNI. The
test forces the codec to multiply with each set this CPU can run, and with the Go loops. For
each of those ways the test runs `leoIFFT16`, `leoFFT16`, `leoMul16To` and `leoMul16Xor` over
the same bytes twice: once with that way forced and once with the Go loops. The bytes of the two
runs have to be the same.

The constants of a run are the exponent 0, the exponent `q16`, and 64 drawn exponents. The lengths
are 64, 128, 192 and 320 bytes: one, two, three and five of the units a shard is dealt in.
The test logs the ways it ran, so the output of the test names the sets it reached. The test replays
`go/testdata/leopard16/vectors.bin` once per way too, except for the set the CPU prefers, which
`go/leopard16_vectors_test.go` replays. That replay catches a kernel that is right on its own and
wrong inside a transform.

`TestLeopard16GroupKernelsMatchTheGoLoops` of the same file does the same for the four kernels
of the butterfly of four buffers. For every set of the CPU and both transforms the test hands
the four buffers of a group to `leoGroup16`. `leoInverse16` and `leoForward16` reach the kernel
through `leoGroup16` too. The test compares the bytes with the four butterflies of two buffers
of the same order over the same bytes. The test walks the three skew entries of a group in the
two kinds the transforms reach. Either none of the three entries is the zero element, or the
first two of the three are the zero element. The walk covers the lengths above and the windows
of a run that holds every element value of the field. The same test checks that the entries of a
group answer the kernel of their own kind. The test also checks that a mix of the two kinds
answers no kernel at all, which is what sends such a group to the four butterflies.

`go/leopard8_kernel_test.go` does the same for the GF(2^8) codec:

- `TestLeopard8KernelSetsMatchThePortableCalls` runs the two butterflies and `leo8MulSet` with each
  set and with the Go loops. It covers every exponent, the constant zero, and lengths from 40 to
  320 bytes. The lengths 40 and 216 leave bytes below one unit, which the Go loops take.
- `TestLeopard8KernelSetsMatchThePortableLoad` does the same for `leo8InvLoad`, whose multiply runs
  as the 1x1 kernel of the set followed by the binary XOR of two buffers.
- `TestLeopard8GroupKernelsMatchThePortableGroups` does the same for the butterfly of four
  buffers, as `TestLeopard16GroupKernelsMatchTheGoLoops` does for the field of sixteen bits. For
  each set and both directions the test hands the four buffers of a group to `leo8Group8`, which
  is how the two transforms reach the kernel. The test compares the bytes with the four
  butterflies of two buffers of the same order over the same bytes. The test runs the three
  entries of the group in the two kinds the transforms reach. The lengths cover a whole count of
  blocks, a length with bytes below the last block, and a length below one block.
- `TestLeopard8GroupEntriesHaveTheTwoKindsTheTransformsReach` walks the three skew entries of
  every block of every size, window, limit and stride the two transforms run. The test fails on
  a block whose entries are neither of the two kinds. The generator writes two variants of a
  direction, because that walk reaches two kinds and no third. The check is the reason those two
  variants are enough.
- `TestLeopard8KernelSetsReplayTheVectors` replays `go/testdata/leopard8/records.bin` with the Go
  loops and with each set that the CPU does not prefer. `go/leopard8_test.go` replays it with the
  preferred set.
- `BenchmarkLeopard8KernelCodes` times the encode and the rebuild with each set without its multiply
  kernel. `BenchmarkLeopard8Encode` and `BenchmarkLeopard8Rebuild` time the whole set.

`go/leopard_kernels_test.go` holds one test for each field. The test builds a codec through `New` with
every combination of `WithGFNI(false)`, `WithAVXGFNI(false)`, `WithAVX2(false)`, `WithAVX512(false)`
and `WithNEON(false)`. The test checks the set the codec picked, and checks that every combination
codes the same bytes.

The record files are the other half of the checks:

- `go/leopard16_vectors_test.go` compares the field tables against the tables the Go codec
  multiplies with. The test replays every call record of `go/testdata/leopard16/vectors.bin`. The
  records hold the parity of an encode, the shards of a rebuild, the layout of `Split`, the bytes of
  `Join`, and the message of every refused call. The records of a shape whose two counts together go
  past 256 are skipped under `-short`.
- `go/leopard16_test.go` checks what a record cannot show. The test checks that `AllocAligned` hands
  out the buffers that `AllocAligned` promised. The test also checks that a rebuild gives a block back
  whole, and that the pools keep concurrent callers apart.
- `go/leopard8_test.go` replays `go/testdata/leopard8/records.bin` the same way, the field tables
  first and the calls after.
- `go/leopard8_methods_test.go` covers the shape the codec reports, and the three calls the codec
  cannot do. `go/leopard8_cache_test.go` runs the rebuild cases where the cache of
  error locators can hand one call the factors of another.
- `go/leopard16_bench_test.go` times `BenchmarkLeopard16Encode` and `BenchmarkLeopard16Reconstruct`
  at two shapes and two shard sizes. `go/leopard8_bench_test.go` times `BenchmarkLeopard8Encode`
  and `BenchmarkLeopard8Rebuild`.
- The two record files come from the writers beside them, `go/testdata/leopard16/writer_test.go`
  and `go/testdata/leopard8/leopard8_vectors_test.go`. The go command never compiles those two
  files here. [testing.md](testing.md) tells how a run writes a record file again.
