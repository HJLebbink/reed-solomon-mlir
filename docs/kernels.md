# What a kernel computes

This document explains the multiply that every GF(2^8) kernel does, the two families of kernels, and
the names of the kernels. [leopard.md](leopard.md) covers the Leopard kernels.

## The multiply

A kernel takes I input slices, O output slices, a start offset and a length. For each output i, the
kernel computes

    out[i] = c[0][i] * in[0]  XOR  c[1][i] * in[1]  XOR  ...  XOR  c[I-1][i] * in[I-1]

`c[j][i]` is the coefficient of input j in output i. `*` is the GF(2^8) multiply of the bytes at one
position.

A kernel keeps the outputs of one loop pass in vector registers. The kernel joins the products into
those registers with XOR and stores each output once per loop pass. A kernel writes whole loop iterations only. The
bytes after the last whole iteration go to the masked kernel of the shape, where the dispatch row
has one. Otherwise the byte loop of the Go package writes those bytes.

## The two families

| Family          | Reads a matrix per call | Works for                              |
| --------------- | ----------------------- | -------------------------------------- |
| table           | yes                     | any matrix                             |
| coefficient-bit | no                      | the default parity matrix of one shape |

A table kernel reads the coefficients from an array that the caller builds. A coefficient-bit kernel
has one matrix built into the code and reads no array.

The names of the kernels of each target:

| Target               | Table kernels                        | Coefficient-bit kernels              |
| -------------------- | ------------------------------------ | ------------------------------------ |
| AVX-512 with GFNI    | `mulGFNI_<I>x<O>_64_mlir_u<U><P>`    | `mulGFNI_<I>x<O>_64_cbit<B>_u<U>`    |
| 256-bit GFNI         | `mulGFNI256_<I>x<O>_32_mlir_u<U><P>` | `mulGFNI256_<I>x<O>_32_cbit<B>_u<U>` |
| AVX-512 without GFNI | `mulAvx512BW_<I>x<O>_mlir_u<U><P>`   | `mulAvx512BW_<I>x<O>_cbit<B>_u<U>`   |
| AVX2                 | `mulAvx2_<I>x<O>_mlir_u<U><P>`       | `mulAvx2_<I>x<O>_cbit<B>_u<U>`       |
| 256-bit SVE          | `mulSve256_<I>x<O>_mlir_u<U><P>`     | none                                 |
| NEON with SHA3       | `mulNeon_<I>x<O>_mlir_u<U><P>`       | `mulNeon_<I>x<O>_cbit<B>_u<U>`       |
| NEON without SHA3    | `mulNeonNoSHA3_<I>x<O>_mlir_u<U><P>` | `mulNeonNoSHA3_<I>x<O>_cbit<B>_u<U>` |

The files of `kernels/rows/` list the shapes that each target has. One arm64 binary holds the kernels
of the SVE target and of both NEON targets. The dispatch gives each core the table that it can run.

The two AVX-512 targets also have masked kernels. A masked kernel codes the bytes after the last whole
pass and touches no byte past the end of the range. It codes one data vector per pass, so its name
holds `tail_<P>` in place of `mlir_u<U><P>`, or `cbit<B>_tail` in place of `cbit<B>_u<U>`.

The parts of a name:

- `<I>` and `<O>` are the counts of inputs and outputs.
- `64` and `32` in a GFNI name are the size of a vector in bytes.
- `<U>` is the count of data vectors per input in one loop iteration: 1, 2 or 4. A vector is 64
  bytes on AVX-512, 32 bytes on 256-bit GFNI, AVX2 and 256-bit SVE, and 16 bytes on NEON.
- `<P>` says where the kernel loads its coefficients:
  - `h`: all of them once, before the loop.
  - `l`: each of them inside the loop, right before its use.
  - `p`: before the loop those that fit its vector registers, and the rest inside the loop.
- `<B>` tells two kernels of one shape apart. It is the beta of every output, or empty. [Beta](#beta)
  explains the choice.
- `<M>` is the scheduling model that orders the instructions, when a row names one. It ends the name,
  as in `mulAvx512BW_8x4_mlir_u4l_spr`. The models are `spr` (Sapphire Rapids) and `znver4` (Zen 4) on
  x86, and `x925`, `a725`, `nv2` (Neoverse V2) and `n1` on arm64. A name without `<M>` belongs to a
  kernel ordered for the model of its target.
- A name that ends in `_xor` belongs to a kernel that XORs the result into the outputs. A name
  without `_xor` belongs to a kernel that overwrites the outputs.

## Arithmetic on bits

GF(2) is the field of one bit: the values are 0 and 1. In GF(2), add is XOR and multiply is AND. A
coefficient of 1 keeps the input. A coefficient of 0 drops the input. An encode over GF(2) is
therefore XORs only: each output is the XOR of the inputs whose coefficient is 1. With the
coefficients 0, 0, 0, 1, 1, 0, 0, 1 for the inputs d0 to d7:

```
p = d3 XOR d4 XOR d7
```

GF(2^8) extends GF(2) to groups of 8 bits, b0 to b7. An add XORs the matching bits of two values. A
multiply by a fixed coefficient makes each output bit the XOR of some input bits. A multiply by 2,
for example, moves each bit up one place. The multiply then XORs the old bit 7 into bits 0, 2, 3 and 4. These four bits are the taps of the polynomial 0x11D, which the Go package uses:

```
out b0 = in b7
out b1 = in b0
out b2 = in b1 XOR in b7
out b3 = in b2 XOR in b7
out b4 = in b3 XOR in b7
out b5 = in b4
out b6 = in b5
out b7 = in b6
```

Every coefficient has such a pattern, an 8x8 bit matrix. Each output bit of a whole encode is
therefore the XOR of some input bits.

The examples below follow output 0 of the 8x4 shape, with the default coefficients of the Go
package. The inputs d0 to d7 and the output p0 are values of 8 bits:

```
p0 = 0x1A*d0 XOR 0x84*d1 XOR 0xBA*d2 XOR 0x33*d3 XOR 0xE7*d4 XOR 0x10*d5 XOR 0xC6*d6 XOR 0x27*d7
```

## The table method: multiply, then XOR

1. The kernel multiplies each input by the coefficient of that input. Output 0 takes 8 multiplies.
2. The kernel XORs the 8 products together. Output 0 takes 7 XORs.

The 4 outputs of 8x4 take 32 multiplies and 28 XORs: one multiply per input and output. For 12x4 the
count is 48 multiplies per data vector. The 48 multiplies share no work.

The coefficients arrive in the form that the target multiplies with:

- **GFNI.** One 64-bit word holds the 8x8 bit matrix of the coefficient. `vgf2p8affineqb` applies
  that matrix to every byte of a vector. The result is the product.
- **NEON, SVE and AVX2.** 64 bytes hold two tables of 16 bytes, each stored twice. One table
  serves the low 4 bits of a byte, the other table the high 4 bits. Two lookups and an XOR give the
  product, because the multiply splits over the two halves of a byte. The lookup is `tbl` on NEON
  and SVE, and `vpshufb` on AVX2.

The matrix of a coefficient c has one column per input bit b. The column holds the product of c and
2^b. `gf2p811dMulMatrices` of the upstream package holds the 256 matrices. `gf_affine` in
`rust/xtask/src/gf.rs` builds the same matrices. The matrix of 2
is `0x8001828488102040`. Counted from the high byte, byte k lists the input bits of output bit k:

    matrix byte:   80   01   82   84   88   10   20   40
    output bit:     0    1    2    3    4    5    6    7
    input bits:     7    0   1,7  2,7  3,7   4    5    6

Input bit 7 reaches output bits 0, 2, 3 and 4, which are the taps. The other entries are the shift by
one bit.

`vgf2p8affineqb` knows no polynomial: the matrix carries the polynomial. GFNI also has `vgf2p8mulb`,
which multiplies two bytes directly. `vgf2p8mulb` always reduces by 0x11B, the polynomial of AES.
The kernels therefore never use `vgf2p8mulb`.

## The coefficient-bit method: XOR, then multiply

The coefficient-bit method turns the encode over GF(2^8) into 8 encodes over GF(2), one per bit of
the coefficients. Horner's rule then combines the 8 results into the output. The example writes each
coefficient in powers of 2. A kernel can also use the powers of another value, called beta.

1. **Split each coefficient into powers of 2.** Bits 1, 3 and 4 of 0x1A are set. 0x1A is therefore
   `2 XOR 8 XOR 16`. The multiply distributes over XOR: `0x1A*d0 = 2*d0 XOR 8*d0 XOR 16*d0`. The bits
   of all 8 coefficients:

   ```
   input   coefficient   bits set
   d0      0x1A          1, 3, 4
   d1      0x84          2, 7
   d2      0xBA          1, 3, 4, 5, 7
   d3      0x33          0, 1, 4, 5
   d4      0xE7          0, 1, 2, 5, 6, 7
   d5      0x10          4
   d6      0xC6          1, 2, 6, 7
   d7      0x27          0, 1, 2, 5
   ```

2. **Group the pieces by bit, not by input.** The sum y[k] is the XOR of the inputs whose coefficient
   has bit k set. Each sum is an encode over GF(2). This step does no multiply:

   ```
   y[0] = d3 XOR d4 XOR d7
   y[1] = d0 XOR d2 XOR d3 XOR d4 XOR d6 XOR d7
   y[2] = d1 XOR d4 XOR d6 XOR d7
   y[3] = d0 XOR d2
   y[4] = d0 XOR d2 XOR d3 XOR d5
   y[5] = d2 XOR d3 XOR d4 XOR d7
   y[6] = d4 XOR d6
   y[7] = d1 XOR d2 XOR d4 XOR d6
   ```

3. **Combine the 8 sums into the output.** The output is
   `y[0] XOR 2*y[1] XOR 4*y[2] XOR ... XOR 128*y[7]`. Horner's rule, the usual way to evaluate a
   polynomial, computes this sum with 7 multiplies by 2:

   ```
   h  = y[7]
   h  = y[6] XOR 2*h
   h  = y[5] XOR 2*h
   h  = y[4] XOR 2*h
   h  = y[3] XOR 2*h
   h  = y[2] XOR 2*h
   h  = y[1] XOR 2*h
   p0 = y[0] XOR 2*h
   ```

Output 0 takes 21 XORs for the 8 sums. Horner's rule adds 7 multiplies and 7 XORs.

## From bits to vector lanes

A CPU does not compute one bit at a time. The kernels pack the values as bytes:

- One byte holds the 8 bits of one value. A vector register holds 16 to 64 values, one per byte
  position. A kernel computes each byte position apart from the other positions.
- One XOR instruction XORs every bit of a register. The sums of the coefficient-bit method therefore
  run unchanged on whole registers.
- A multiply mixes the bits inside each byte. Bit 2 of a product by 2, for example, needs bits 1 and
  7 of the input. A plain XOR combines only bits at the same position. The CPU therefore needs
  another instruction for a multiply:
  - With GFNI, one `vgf2p8affineqb` multiplies every byte by any beta.
  - Without GFNI, a multiply by 2 needs no table. The kernel adds each byte to itself and XORs 0x1D
    into the bytes whose top bit was set. On AVX-512 the steps are `vpaddb`, a `vpmovb2m` of the
    sign bits into a mask register, and a masked `vpxorq`. On AVX2 and NEON the steps are a shift, a
    mask and an XOR.

A CPU without GFNI therefore runs only the coefficient-bit kernels of beta 2.

Another packing puts the same bit of many values into one register. A multiply by 2 then costs only
the 3 XORs of the pattern, between whole registers. A kernel of that kind must first rearrange the
data into that packing and back. The Go package has no kernels of that kind.

## Sharing between outputs

The generator turns the sums and Horner steps of all outputs into one network. Each XOR and each
multiply of the network is a gate. The kernel runs every gate on each data vector. The greedy builder
of the generator keeps the network small in three ways:

- Rows that ask for the same set of inputs build that XOR sum once.
- Paar's greedy pair elimination finds a pair of signals that at least two rows hold. The builder
  makes the XOR of that pair a new signal. Every row that holds the pair then uses the new signal.
- Two outputs share a Horner step when the beta and the rows from that level upward are the same.
  The multiply under such a step is then one instruction for all of those outputs.

In 12x4 with beta 2, all four outputs have the same sums y[6] and y[7]. Two pairs of outputs also
share y[5]. The network then takes 66 XORs and 20 multiplies per data vector. Without the shared
Horner steps, the network would take 28 multiplies. The table kernel of the same shape takes 48
multiplies.

LLVM folds chains of binary XORs, which combine two values, into ternary XORs, which combine three.
A ternary XOR is `vpternlogq` on AVX-512 and `eor3` on NEON with SHA3. The NEON kernels for the cores
without SHA3 keep binary XORs.

[nets.md](nets.md) explains the committed networks, which a search found, and why no network is
proven minimal.

## Beta

Beta is the byte value that each Horner step multiplies by. Beta decides two things: which inputs go
into each sum, and what each multiply costs.

**Beta decides the sums.** The eight powers 1, beta, beta^2 up to beta^7 form a basis of GF(2^8) over
GF(2). Any byte c is the XOR of some of these powers. Eight bits, `a_0` to `a_7`, say which powers
take part:

```
c = a_0 * 1  XOR  a_1 * beta  XOR  a_2 * beta^2  XOR  ...  XOR  a_7 * beta^7
```

With beta 2, the eight powers are 1, 2, 4 up to 128. The bits are then the plain binary digits of c.
With beta 38, the eight powers are 0x01, 0x26, 0x60, 0xC1, 0xB9, 0x0F, 0xDF and 0x1A. The same
coefficients then get other bits. For example, 0x1A is beta^7. The input d0 then goes into y[7] only.
The bits and sums of output 0 of 8x4 with beta 38:

```
input   coefficient   bits set
d0      0x1A          7
d1      0x84          0, 1, 4, 7
d2      0xBA          0, 2, 3, 7
d3      0x33          1, 5, 7
d4      0xE7          1, 3
d5      0x10          0, 3, 5, 6
d6      0xC6          0, 2, 3, 4, 6
d7      0x27          0, 1

y[0] = d1 XOR d2 XOR d5 XOR d6 XOR d7
y[1] = d1 XOR d3 XOR d4 XOR d7
y[2] = d2 XOR d6
y[3] = d2 XOR d4 XOR d5 XOR d6
y[4] = d1 XOR d6
y[5] = d3 XOR d5
y[6] = d5 XOR d6
y[7] = d0 XOR d1 XOR d2 XOR d3
```

The 8 sums now take 17 XORs, where the sums of beta 2 take 21. Horner's rule keeps the same form,
with 38 in place of 2: each step computes `h = y[k] XOR 38*h`.

Not every byte can be beta. The eight powers of beta must be independent: no XOR of one or more of
these powers gives zero. Each coefficient then has exactly one set of bits. 240 of the 256 bytes pass
this test.

**Beta decides the cost of a multiply.** A CPU with GFNI multiplies by any beta with one instruction.
A CPU without GFNI multiplies cheaply only by 2.

**The betas of the committed kernels.** The tag of a row in `kernels/rows/` is the beta of its kernel. A
row without a tag takes its betas from the table `UNTAGGED` in `rust/xtask/src/cbit.rs`. Some shapes
give each output a beta of its own.

- A target without GFNI has beta 2 for every shape.
- A beta other than 2 is one for which the greedy builder needs the fewest operations. The test
  `a_beta_is_a_cheapest_one` runs the builder over every beta whose eight powers are independent, with
  the same beta for every output.

Two targets can therefore have different versions of one shape:

- 12x4 has beta 145 on AVX-512 GFNI, where that version measured fastest, and beta 2 on the other
  targets.
- 14x2 has beta 3 on AVX-512 GFNI: 28 XORs and 3 multiplies, where beta 2 costs 34 operations. The
  other targets have beta 2.

A cheapest greedy network is no proof that a beta is best. A smaller network for another beta can beat
it.

`cargo xtask search gen` builds such kernels for any shape and target, and folds every output with one
beta. That is 2 without GFNI and the cheapest one with GFNI. Their network is the greedy one. Their
names carry the beta and the model, as `mulNeon_8x4_cbit2_u1_x925`.

## The two methods compared

| Kernel of 12x4            | Multiplies | XOR gates | Reads matrix | Built for                            |
| ------------------------- | ---------- | --------- | ------------ | ------------------------------------ |
| Table                     | 48         | 44        | yes          | all targets but AVX2                 |
| Coefficient-bit, beta 2   | 20         | 66        | no           | all targets but AVX-512 GFNI and SVE |
| Coefficient-bit, beta 145 | 20         | 39        | no           | AVX-512 GFNI                         |

The counts are per data vector. The table kernel and the beta-2 kernel count binary XORs. 25 of the
39 XORs of beta 145 are ternary. The network of beta 145 comes from the search in [nets.md](nets.md).

- **Multiplies.** The table method does one multiply per input and output. The coefficient-bit method
  does at most 7 multiplies per output, whatever the number of inputs.
- **XORs.** The coefficient-bit method needs more XORs. More inputs add only XORs, and an XOR costs
  less than a multiply.
- **When the trade pays.** The coefficient-bit method trades multiplies for XORs. The trade pays most
  for shapes with many inputs. For 8x4, a cost model finds a gain only with a better basis than the
  powers of 2, such as beta 38. The Go package runs no coefficient-bit kernel of 8x4.
