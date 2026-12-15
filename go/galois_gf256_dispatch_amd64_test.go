//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import (
	"fmt"
	"math/bits"
	"strings"
	"testing"
)

// This file tests the dispatch of the generated GF(2^8) matrix kernels of amd64 that belong to one
// architecture. The shared tests of galois_gf256_dispatch_test.go walk the list of tables this file
// names. The kernels of these tables read the coefficient argument in two forms.

// gf256TestTables names the four dispatch tables of amd64 and the value that pins New to each, in the
// order of preference the dispatch tries them in.
func gf256TestTables() []gf256TestTable {
	tables := make([]gf256TestTable, len(gf256Dispatches))
	for i := range gf256Dispatches {
		tables[i] = gf256TestTable{d: &gf256Dispatches[i], pin: gf256PinGfni512 + i}
	}
	return tables
}

// gf256NibbleTargets names the two targets of the nibble family of amd64. The kernels of the AVX2
// target look up a nibble across the 32 bytes of a YMM register. The kernels of the AVX-512 target
// without GFNI look one up across the 64 bytes of a ZMM register.
func gf256NibbleTargets() []gf256NibbleTarget {
	return []gf256NibbleTarget{
		{prefix: "mulAvx2", width: gf256Avx2Vector},
		{prefix: "mulAvx512BW", width: gf256Avx512BWVector},
	}
}

// TestGfniMatrixWordsAreTheCoefficients checks the coefficient argument of the GFNI kernels. The word
// of a coefficient has to be the matrix the affine transform of a kernel multiplies every byte of a
// vector with. The word has to sit at the place the kernel reads it. The invariant the test guards is
// the layout that the doc comments of the generated files name.
func TestGfniMatrixWordsAreTheCoefficients(t *testing.T) {
	rnd := &xorshift{state: 0x1234ABCD5678EF90}
	for c := 0; c < 256; c++ {
		word := gf256Affine(byte(c))
		for b := 0; b < 256; b++ {
			if got := gf256AffineApply(word, byte(b)); got != mulTable[c][byte(b)] {
				t.Fatalf("the affine transform of %#x by the word of %#x gives %#x, want %#x", byte(b), c, got, mulTable[c][byte(b)])
			}
		}
	}
	if got := gf256Affine(1); got != 0x0102040810204080 {
		t.Fatalf("the word of 1 is %#018x, want the identity", got)
	}
	if got := gf256Affine(2); got != 0x8001828488102040 {
		t.Fatalf("the word of 2 is %#018x, want 0x8001828488102040", got)
	}
	const inputs, outputs = 5, 3
	rows := make([][]byte, outputs)
	for i := range rows {
		rows[i] = rnd.bytes(inputs)
	}
	matrix := genGFNIMatrix(rows, inputs, 0, outputs, make([]gf256Matrix, inputs*outputs))
	if len(matrix) != inputs*outputs {
		t.Fatalf("the argument of %dx%d holds %d words", inputs, outputs, len(matrix))
	}
	for i := 0; i < outputs; i++ {
		for j := 0; j < inputs; j++ {
			if matrix[j*outputs+i] != gf256Affine(rows[i][j]) {
				t.Fatalf("word %d of %d inputs and %d outputs holds the matrix of another coefficient", j*outputs+i, inputs, outputs)
			}
		}
	}
	// The group of inputs that starts at the second one takes the coefficients of that group, which is
	// what the add argument of the builder is for.
	group := genGFNIMatrix(rows, inputs-1, 1, outputs, make([]gf256Matrix, (inputs-1)*outputs))
	for i := 0; i < outputs; i++ {
		for j := 0; j < inputs-1; j++ {
			if group[j*outputs+i] != gf256Affine(rows[i][j+1]) {
				t.Fatalf("the group of inputs that starts at the second one misreads word %d", j*outputs+i)
			}
		}
	}
}

// TestCodeGenMatrixBlocksHoldTheNibbleTables checks the coefficient argument of the table kernels of the
// targets of the nibble family. Every block of twice the vector length holds the two tables of one
// coefficient. The low-nibble table fills the vector length at the head of the block. The high-nibble
// table fills the vector length after it. Each of the two holds the 16-byte table repeated across the
// half it fills. The invariant is that a lookup of either nibble of a byte of a data vector gives the
// product of that nibble with the coefficient. That product has to stand in every one of the 16-byte
// copies the vector spans.
func TestCodeGenMatrixBlocksHoldTheNibbleTables(t *testing.T) {
	rnd := &xorshift{state: 0xFEEDFACEBAD0DEED}
	for _, vectorLen := range []int{gf256Avx2Vector, gf256Avx512BWVector} {
		const inputs, outputs = 3, 2
		rows := make([][]byte, outputs)
		for i := range rows {
			rows[i] = rnd.bytes(inputs)
		}
		words := gf256MatrixWords(vectorLen)
		blocks := genCodeGenMatrix(rows, inputs, 0, outputs, vectorLen,
			make([]gf256Matrix, inputs*outputs*words))
		for i := 0; i < outputs; i++ {
			for j := 0; j < inputs; j++ {
				coef := rows[i][j]
				base := (j*outputs + i) * words
				block := make([]byte, 2*vectorLen)
				for w := 0; w < words; w++ {
					binaryPut(block[w*gf256MatrixBytes:], blocks[base+w])
				}
				for half := 0; half <= vectorLen; half += vectorLen {
					// The low-nibble table fills the half at the head of the block and the
					// high-nibble table the half after it. Each of the two holds the 16-byte
					// table repeated as far as the half of the block reaches.
					for p := 0; p < vectorLen; p++ {
						want := mulTable[coef][byte(p%16)]
						if half != 0 {
							want = mulTable[coef][byte(p%16)<<4]
						}
						if block[half+p] != want {
							t.Fatalf("byte %d of the half at %d of the block of %#x at vector length %d is %#x, want %#x",
								p, half, coef, vectorLen, block[half+p], want)
						}
					}
				}
			}
		}
	}
}

// TestGf256Avx512BWRowsNameTheirMaskedKernel checks that every row of the avx512bw table names a
// masked kernel, and that this kernel has the target, the shape and the coefficient family of its
// row. The 87382-byte shard of a 1 MiB block of 12 inputs leaves a tail on every row of 12 inputs. A
// row without a masked kernel sends those bytes to the portable kernel. The test reads kernel names,
// so it also checks the table on a CPU that cannot run it.
func TestGf256Avx512BWRowsNameTheirMaskedKernel(t *testing.T) {
	const target = "mulAvx512BW_"
	rows := 0
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		if d.name != "avx512bw" {
			continue
		}
		for j := range d.rows {
			r := &d.rows[j]
			rows++
			if r.tail == nil {
				t.Errorf("row %s of the %s table names no masked kernel, so the bytes its call leaves below its last whole iteration go to the portable kernel",
					r.name, d.name)
				continue
			}
			name := gf256KernelName(r.tail)
			family := "table"
			if r.cbit {
				family = "coefficient-bit"
			}
			if head := fmt.Sprintf("%s%dx%d_", target, r.inputs, r.outputs); !strings.HasPrefix(name, head) {
				t.Errorf("the masked kernel %s of the %s row %s of the %s table is not a kernel of %s of %dx%d",
					name, family, r.name, d.name, target, r.inputs, r.outputs)
			}
			if !strings.Contains(name, "_tail") {
				t.Errorf("the name %s of the masked kernel of the %s row %s says a kernel that is not masked",
					name, family, r.name)
			}
			if strings.Contains(name, "cbit") != r.cbit {
				t.Errorf("the masked kernel %s of the %s row %s is of another coefficient family than its row",
					name, family, r.name)
			}
		}
	}
	if rows == 0 {
		t.Errorf("no dispatch table of this architecture is named avx512bw, so the check of the masked kernels of its rows guards nothing")
	}
}

// gf256AffineApply is the affine transform a GFNI kernel runs. Bit k of the product is the parity of
// the input ANDed with the byte of the word that holds the input bits of output bit k. That byte sits
// k places from the high end of the word.
func gf256AffineApply(word gf256Matrix, b byte) byte {
	var out byte
	for k := 0; k < 8; k++ {
		if bits.OnesCount8(byte(word>>(8*(7-k)))&b)&1 != 0 {
			out |= 1 << k
		}
	}
	return out
}

// binaryPut writes w at the head of b, low byte first, which is the order the tables of a block of the
// AVX2 target sit in.
func binaryPut(b []byte, w gf256Matrix) {
	for i := 0; i < gf256MatrixBytes; i++ {
		b[i] = byte(w >> (8 * i))
	}
}
