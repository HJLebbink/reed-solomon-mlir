//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "encoding/binary"

// The dispatch tables of the GF(2^8) matrix kernels of amd64. There is one table for AVX-512 with GFNI, one
// for GFNI on the 256-bit registers, one for AVX-512 without any GFNI and one for AVX2. The generated file
// galois_gf256_dispatch_rows_amd64.go holds the rows, which the files of rows/ list. The types of a row,
// the kernel that runs a row and the choice of the row are in galois_gf256_dispatch.go.
//
// Each row names the setting of its shape that measured fastest on an Intel Core i9-11900K, at the shard
// sizes a storage server uses. A shape without a row runs the kernel pairs of the grid.

// gf256Matrix is one element of the coefficient argument that a kernel of these tables reads. A kernel
// of a GFNI target reads the GFNI word of a coefficient. A kernel of the AVX2 target reads one word of
// the 64-byte block of nibble tables that genCodeGenMatrix writes.
type gf256Matrix = uint64

// gf256MatrixBytes is the size of one element of the coefficient argument, in bytes.
const gf256MatrixBytes = 8

// gf256Avx2Vector is the vector length the nibble tables of a table kernel of the AVX2 target are
// built at, in bytes. The block of one input and one output holds the 16-byte table of the low nibble
// twice. The block holds the table of the high nibble twice after the first two copies. The 32-byte
// operand of one vpshufb therefore holds the table of a nibble in each of the two halves that the
// instruction shuffles on its own.
const gf256Avx2Vector = 32

// gf256Avx512BWVector is the vector length the nibble tables of a table kernel of the AVX-512BW target
// are built at, in bytes. A data vector of the AVX-512BW target is twice the width of an AVX2 data
// vector. The block of one input and one output is therefore 128 bytes wide. The block holds the
// 16-byte table of the low nibble repeated four times across the first 64 bytes. The block holds the
// table of the high nibble repeated four times across the last 64 bytes. The two vpshufb of a kernel
// shuffle on the 64 bytes they are given. Each half of the block therefore holds the table of one
// nibble in every one of its four 16-byte copies. A coefficient takes 16 words of the coefficient
// argument, where a coefficient of the AVX2 target takes 8.
const gf256Avx512BWVector = 64

// gf256Dispatches lists the four dispatch tables of amd64 in the order of preference. An encoder runs
// the first table of the list whose features the CPU has, so the tables never compete. The two tables
// with GFNI come before the two tables without GFNI. The affine transform of a GFNI kernel is one
// instruction, where a table without GFNI needs an add, a mask and a masked XOR for the same multiply.
// The wider of the two GFNI forms comes first, for the same reason.
//
// The three tables of the targets that hold the kernel pairs of the grid name them with their small
// field. The avx512bw table names no pairs, because the lowering writes no grid of pairs for the
// AVX-512BW target. The rows of the avx512bw table are the only codings that run a kernel of that
// target. A grouped coding on such a CPU reaches the pairs of the avx2 table through the tail of
// gf256Tables.
//
// The isa field of a table names the instruction sets its kernels are built with, as the instruction
// set options of the package name them. The readiness of a table asks the CPU for those same sets, so
// an option only ever takes a table away from an encoder and never hands one out.
var gf256Dispatches = [4]gf256Dispatch{
	{name: "gfni512", ready: func() bool { return cpuGfni512 },
		isa:  isaTargetGfni512,
		rows: gf256Gfni512Rows, small: gf256Gfni512Small, goroutineLimit: gf256GfniGoroutines},
	{name: "gfni256", ready: func() bool { return cpuGfni256 },
		isa:  isaTargetGfni256,
		rows: gf256Gfni256Rows, small: gf256Gfni256Small, goroutineLimit: gf256GfniGoroutines},
	{name: "avx512bw", ready: func() bool { return cpuAvx512BW },
		isa:  isaTargetAvx512,
		rows: gf256Avx512BWRows, nibble: gf256Avx512BWVector,
		goroutineLimit: gf256TableGoroutines},
	{name: "avx2", ready: func() bool { return cpuAvx2 },
		isa:  isaTargetAvx2,
		rows: gf256Avx2Rows, nibble: gf256Avx2Vector, small: gf256Avx2Small,
		goroutineLimit: gf256TableGoroutines},
}

// The largest count of goroutines one coding call of the kernels of a table starts, which [New] caps
// the goroutine count of a codec with; see kernelSpread. The two families of kernels of the target are
// capped at different counts, the GFNI family at the lower of the two.
const (
	// gf256TableGoroutines is the count the kernels of the table family of the target are capped at.
	gf256TableGoroutines = 8

	// gf256GfniGoroutines is the count the kernels of the GFNI family are capped at.
	gf256GfniGoroutines = 4
)

// The dispatch table a test pins the choice of New to, so that one machine reaches every table. The
// test is responsible for pinning a table the CPU of the machine can run, which the ready function of
// the table reports. gf256PinAuto leaves the choice to the order of preference above.
const (
	gf256PinGfni512 = iota + 1
	gf256PinGfni256
	gf256PinAvx512BW
	gf256PinAvx2
)

// gf256Pinned is the pinned dispatch table of this run of the package. It is written by a test before
// it builds an encoder and read by every New, so it holds no state a coding call depends on.
var gf256Pinned = gf256PinAuto

// gf256PinFirst is the pin of the first table of the architecture, the one that gf256Dispatches holds
// at index zero. A pin counts the tables from this constant, so a pin converts to an index of that
// array by subtracting this constant.
const gf256PinFirst = gf256PinGfni512

// gf256DispatchOfPin answers the dispatch table that pin names. The pins follow the order of
// gf256Dispatches. A caller names a table by its pin and needs no index into that array.
func gf256DispatchOfPin(pin int) *gf256Dispatch {
	return &gf256Dispatches[pin-gf256PinFirst]
}

// gf256Argument builds the coefficient argument that the kernel of a table row reads, in the form the
// table names. A GFNI table names the GFNI word of every coefficient. A table of the nibble family
// names the vector length of its nibble blocks. A coefficient-bit row holds its coefficients inside
// itself and has no argument.
func gf256Argument(d *gf256Dispatch, r *gf256Row, rows matrix) []gf256Matrix {
	if r.cbit {
		return nil
	}
	if d.nibble == 0 {
		return genGFNIMatrix(rows, r.inputs, 0, r.outputs, make([]gf256Matrix, r.inputs*r.outputs))
	}
	return genCodeGenMatrix(rows, r.inputs, 0, r.outputs, d.nibble,
		make([]gf256Matrix, r.inputs*r.outputs*gf256MatrixWords(d.nibble)))
}

// genGFNIMatrix fills matrix with the coefficient argument of the table kernels of the GFNI targets.
// The 8x8 bit matrix of the multiply by the coefficient of inputs[j] in outputs[i] sits at
// matrix[j*outputs+i]. That word is the one the affine transform of a kernel reads.
//
// rows holds one coefficient row per output, the way the coding matrix holds them. add is the input
// where the coefficients of the call start. The offset lets one call code a group of inputs that is
// not the first group of the shape. The caller gives room for inputs times outputs words.
func genGFNIMatrix(rows [][]byte, inputs, add, outputs int, matrix []gf256Matrix) []gf256Matrix {
	matrix = matrix[:inputs*outputs]
	for i := 0; i < outputs; i++ {
		row := rows[i]
		for j := 0; j < inputs; j++ {
			matrix[j*outputs+i] = gf256Affine(row[j+add])
		}
	}
	return matrix
}

// genCodeGenMatrix fills blocks with the coefficient argument of the table kernels of a target of the
// nibble family. The pair of nibble tables of the coefficient of inputs[j] in outputs[i] sits in the
// block of twice vectorLen bytes that begins at word gf256MatrixWords(vectorLen)*(j*outputs+i). The
// table of the low nibble lies across the vectorLen bytes at the head of the block. The table of the
// high nibble lies across the vectorLen bytes after the first half.
//
// rows holds one coefficient row per output. add is the input where the coefficients of the call
// start. vectorLen is the vector length of the target: gf256Avx2Vector for the AVX2 target, where the
// block is the one [gf256NibbleBlock] describes, and gf256Avx512BWVector for the AVX-512BW target. The
// block of the AVX-512BW target is twice as wide because a data vector of that target is twice as
// wide. The caller gives room for inputs times outputs times gf256MatrixWords(vectorLen) words.
func genCodeGenMatrix(rows [][]byte, inputs, add, outputs, vectorLen int, blocks []gf256Matrix) []gf256Matrix {
	words := gf256MatrixWords(vectorLen)
	blocks = blocks[:inputs*outputs*words]
	for i := 0; i < outputs; i++ {
		row := rows[i]
		for j := 0; j < inputs; j++ {
			var block [2 * gf256Block]byte
			gf256TableBlock(row[j+add], vectorLen, &block)
			base := (j*outputs + i) * words
			for w := 0; w < words; w++ {
				blocks[base+w] = binary.LittleEndian.Uint64(block[w*gf256MatrixBytes:])
			}
		}
	}
	return blocks
}

// gf256MatrixWords is the count of words of the coefficient argument one coefficient of a table kernel
// of the given vector length takes. The block of a coefficient holds the two nibble tables one after
// the other. Each nibble table is as wide as a data vector of the target, so the block is twice the
// vector length.
func gf256MatrixWords(vectorLen int) int {
	return 2 * vectorLen / gf256MatrixBytes
}

// gf256TableBlock fills the first twice vectorLen bytes of block with the two nibble tables of the
// multiply by coef. The 16-byte table of the low nibble is repeated across the vectorLen bytes at the
// head of the block. The table of the high nibble is repeated across the vectorLen bytes after the
// first half. The @coef of the target's MLIR source reads the two tables in this form.
//
// For the vector length of the AVX2 target the block is the one [gf256NibbleBlock] describes. A data
// vector of the AVX-512BW target spans more than the half of the block that [gf256Block] names. The
// table of a nibble therefore has to sit in every 16-byte copy of the half that the nibble is looked
// up in. The first copy of the half is not enough on its own. The bytes that the replications do not
// reach are left as they were.
func gf256TableBlock(coef byte, vectorLen int, block *[2 * gf256Block]byte) {
	for k := 0; k < 16; k++ {
		low := mulTable[coef][byte(k)]
		high := mulTable[coef][byte(k<<4)]
		for p := k; p < vectorLen; p += 16 {
			block[p] = low
			block[vectorLen+p] = high
		}
	}
}

// gf256GroupArgument builds the coefficient argument one group of a grouped coding reads, in the form
// the table names. The group covers the inputs from inFrom on and the outputs from outFrom on. rows
// holds one coefficient row per output of the shape, the way the coding matrix holds them. The
// argument of a group of outputs therefore starts at the row of the first output of the group.
func gf256GroupArgument(d *gf256Dispatch, rows matrix, inputs, inFrom, outputs, outFrom int) []gf256Matrix {
	tail := rows[outFrom:]
	if d.nibble == 0 {
		return genGFNIMatrix(tail, inputs, inFrom, outputs, make([]gf256Matrix, inputs*outputs))
	}
	return genCodeGenMatrix(tail, inputs, inFrom, outputs, d.nibble,
		make([]gf256Matrix, inputs*outputs*gf256MatrixWords(d.nibble)))
}

// gf256Affine is the 8x8 bit matrix of the multiply by c in the form the affine transform reads it as
// its matrix operand. Byte k of the word, counted from the high byte, holds the input bits whose
// product reaches output bit k. The word of 1 is therefore the identity 0x0102040810204080, and the
// word of 2 is 0x8001828488102040.
func gf256Affine(c byte) gf256Matrix {
	return gf256AffineOfRow(&mulTable[c])
}

// gf256AffineOfRow is the matrix of [gf256Affine] for the constant whose multiply row is row. The entry
// of a power of two holds the product of the element that holds only that bit. The exclusive-or of
// those products over the bits of an element is the product of the element. A field whose multiply is
// linear over the bits of a byte can build the matrix from a multiply row. The package uses the
// function for the GF(2^8) of Leopard.
func gf256AffineOfRow(row *[256]byte) gf256Matrix {
	var basis [8]byte
	for b := range basis {
		basis[b] = row[byte(1<<b)]
	}
	return gf256AffineOfBits(&basis)
}

// gf256AffineOfBits answers the matrix of a multiply that is linear over the bits of a byte. basis[b]
// holds the product of the byte that holds only bit b. Byte k of the word, counted from the high byte,
// holds the input bits whose product reaches output bit k. The affine transform reads its matrix in
// this form.
func gf256AffineOfBits(basis *[8]byte) gf256Matrix {
	var w gf256Matrix
	for k := 0; k < 8; k++ {
		var bits byte
		for b, product := range basis {
			if product&(1<<(7-k)) != 0 {
				bits |= 1 << b
			}
		}
		w |= gf256Matrix(bits) << (8 * k)
	}
	return w
}
