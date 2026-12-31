package reedsolomon

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"reflect"
	"runtime"
	"strings"
	"sync"
)

// The dispatch of the GF(2^8) matrix kernels that the MLIR lowering writes into this package. A dispatch table names
// one kernel per shape. [New] builds the plan of the parity of an encoder from the tables that the CPU runs, so an
// encode builds nothing. galois_gf256_call.go holds the plan of a coding, and docs/dispatch.md describes the choice.

// gf256KernelFunc is the one shape every generated kernel of a dispatch table has. A kernel codes the
// shape of the row or of the kernel pair that names it, over the bytes [start, start+n) of every shard it
// is given. The kernel reads matrix, the coefficient argument of that shape. n is a whole count of the bytes of one
// pass of its block loop, except for a masked kernel.
type gf256KernelFunc = func(matrix []gf256Matrix, in, out [][]byte, start, n int)

// gf256Row is one row of a dispatch table: one shape and the kernel that codes it.
type gf256Row struct {
	// inputs and outputs is the shape of the multiply the row covers.
	inputs, outputs int
	// bytes is the bytes one iteration of the block loop of the kernel covers, a power of two.
	bytes int
	// fixed is the flat parity coefficients that a coefficient-bit kernel holds inside itself, or nil for a kernel
	// that reads its matrix. Such a kernel writes the parity of that matrix and nothing else.
	fixed []byte
	// kernel writes the outputs.
	kernel gf256KernelFunc
	// tail is the masked kernel of the row, which writes the bytes that kernel leaves below its last whole
	// iteration. nil is the common case.
	tail gf256KernelFunc
	// addKernel XORs what kernel computes into the outputs. nil is the common case.
	addKernel gf256KernelFunc
}

// gf256Dispatch holds the generated kernels of one target: its dispatch table for the matrix codec, and its
// kernels for the low level calls, the binary XOR and the Leopard codecs.
type gf256Dispatch struct {
	// name names the table, for the report of a test.
	name string
	// isa is the set of instruction sets that the kernels of the table are built with.
	isa isaMask
	// nibble is the bytes of one half of the nibble block that the kernels of the matrix codec read for a
	// coefficient. It is 0 for a table whose kernels read the GFNI word of a coefficient; see gf256Argument.
	nibble int
	// rows are the rows of the table, in the order of preference. The rows of a shape stand in that
	// order, so a coefficient-bit row comes before the table row of its shape.
	rows []gf256Row
	// small are the kernel pairs of the grid of 1 to gf256GroupMax inputs and outputs. Each of the fields from here on
	// is nil for a target without such kernels, and the search for a kernel then goes on to the table behind it.
	small []gf256Small
	// one is the kernel pair of the shape 1x1, which multiplies one buffer by one constant.
	one *gf256One
	// xor adds two buffers.
	xor *xorKernel
	// leo8 and leo16 multiply in the transforms of the Leopard codecs of GF(2^8) and GF(2^16).
	leo8, leo16 *leoKernels
}

// gf256One is the kernel pair of the shape 1x1 of a table, which takes its two shards as plain slices.
type gf256One struct {
	// bytes is the bytes one iteration of the block loop covers, as in gf256Row.
	bytes int
	// kernel writes the products of the bytes [0, n) of in with one constant over out, and addKernel adds them
	// into out. matrix is the constant in the form of the table.
	kernel, addKernel gf256SliceFunc
}

// gf256SliceFunc is a kernel of the shape 1x1 that takes its two shards as plain slices.
type gf256SliceFunc = func(matrix []gf256Matrix, in, out []byte, n int)

// gf256TableOf returns the first table that the CPU runs, that needs no instruction set of off, and that has the
// kernels the caller looks for. The answer is nil where no table does.
func gf256TableOf(off isaMask, has func(d *gf256Dispatch) bool) *gf256Dispatch {
	isa := cpuISA &^ off
	for i := range gf256Dispatches {
		if d := &gf256Dispatches[i]; isa.runs(d.isa) && has(d) {
			return d
		}
	}
	return nil
}

// goroutineLimit is the largest count of goroutines one coding call of the kernels of the table may start; see
// kernelSpread.
func (d *gf256Dispatch) goroutineLimit() int {
	switch {
	case runtime.GOARCH == "arm64":
		return 16
	case d.nibble == 0:
		return 4
	}
	return 8
}

// gf256Small is the kernel pair of one shape of the grid. kernel writes the outputs of the shape, and addKernel XORs
// into them.
type gf256Small struct {
	// inputs and outputs is the shape of the multiply the pair does.
	inputs, outputs int
	// bytes is the bytes one iteration of the block loop of the two kernels covers, at most 64.
	bytes             int
	kernel, addKernel gf256KernelFunc
	// wideBytes, wideKernel and wideAddKernel are the same for a build of the pair with a wider iteration, or zero
	// and nil. A coding runs the wide kernel over the largest multiple of wideBytes and the narrow one over the
	// rest.
	wideBytes                 int
	wideKernel, wideAddKernel gf256KernelFunc
}

// gf256Kernel is the kernel of one encoder.
type gf256Kernel struct {
	// plan codes the parity of the encoder. New builds it once.
	plan *gf256Plan
	// isa is the set of instruction sets the encoder may use, which decides the tables of every other plan.
	isa isaMask
}

func (k *gf256Kernel) spread() kernelSpread {
	return kernelSpread{roundBytes: max(k.plan.bytes, cacheLine), goroutineLimit: k.plan.goroutineLimit}
}

// name is the name of the generated kernel the encoder runs, or the shape that several of them cover together.
func (k *gf256Kernel) name() string {
	if len(k.plan.parts) > 1 {
		return fmt.Sprintf("groups of %dx%d", k.plan.inputs, k.plan.outputs)
	}
	return gf256KernelFuncName(k.plan.parts[0].kernel)
}

// gf256KernelFuncName is the name of the generated function that a kernel field holds.
func gf256KernelFuncName(kernel gf256KernelFunc) string {
	name := runtime.FuncForPC(reflect.ValueOf(kernel).Pointer()).Name()
	return name[strings.LastIndexByte(name, '.')+1:]
}

// code runs the plan that New built, or the plan of another coding. The portable kernel codes where no table serves
// the call.
func (k *gf256Kernel) code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool) {
	plan := k.plan
	if clear != plan.clear || !bytes.Equal(coefs, plan.coefs) {
		plan = gf256PlanCached(k.isa, len(inputs), len(outputs), coefs, clear)
	}
	if plan == nil {
		tableKernel{}.code(coefs, inputs, outputs, start, stop, clear)
		return
	}
	plan.code(inputs, outputs, start, stop)
}

// gf256KernelOf returns the kernel of an encoder whose parity rows are coefs, flat and row-major: the plan of that
// coding, or the portable kernel where no dispatch table is left. off is the set of instruction sets that the options
// of the codec took away.
func gf256KernelOf(coefs []byte, inputs, outputs int, off isaMask) kernel {
	isa := cpuISA &^ off
	if plan := gf256CallPlanOf(gf256Tables(isa), inputs, outputs, coefs, true); plan != nil {
		return &gf256Kernel{plan: plan, isa: isa}
	}
	return tableKernel{}
}

// gf256SmallOf returns the kernel pair of the shape within a dispatch table, or nil where the table
// holds none.
func gf256SmallOf(d *gf256Dispatch, inputs, outputs int) *gf256Small {
	for i := range d.small {
		if s := &d.small[i]; s.inputs == inputs && s.outputs == outputs {
			return s
		}
	}
	return nil
}

// gf256Matrix is one element of the coefficient argument that the kernels of a dispatch table read. The
// words leave every read of a matrix or of a table of a kernel aligned.
type gf256Matrix = uint64

// gf256Argument builds the coefficient argument of one kernel call: the coefficients of the inputs from
// inFrom on and of the outputs from outFrom on. coefs holds the matrix of the whole coding, flat and
// row-major with stride coefficients per row.
//
// The coefficient of input j in output i stands at place j*outputs+i. Where the table names a nibble
// length, a place holds a nibble block of twice that length. Otherwise a place holds the word of the
// affine transform.
func gf256Argument(d *gf256Dispatch, coefs []byte, stride, inFrom, inputs, outFrom, outputs int) []gf256Matrix {
	words := 1
	if d.nibble != 0 {
		words = 2 * d.nibble / 8
	}
	matrix := make([]gf256Matrix, inputs*outputs*words)
	for i := range outputs {
		row := coefs[(outFrom+i)*stride+inFrom:]
		for j, coef := range row[:inputs] {
			at := matrix[(j*outputs+i)*words:]
			if d.nibble == 0 {
				at[0] = gf256Affine(coef)
				continue
			}
			gf256NibbleBlock(&mulTable[coef], at[:words])
		}
	}
	return matrix
}

// gf256NibbleBlock fills block with the two nibble tables of the constant whose multiply row is row. The
// first half of the block repeats the 16-byte table of the low nibble, and the second half that of the
// high nibble, because a shuffle looks nibbles up in every 16 bytes of its operand on its own.
//
// The entry of a nibble is the product of the element that holds only that nibble, so the row of any field whose
// multiply is linear over the bits of a byte serves, such as that of Leopard.
func gf256NibbleBlock(row *[256]byte, block []uint64) {
	low := [2]uint64{binary.LittleEndian.Uint64(row[0:]), binary.LittleEndian.Uint64(row[8:])}
	var high [2]uint64
	for k := range 16 {
		high[k/8] |= uint64(row[k<<4]) << (8 * (k % 8))
	}
	half := len(block) / 2
	for w := range half {
		block[w] = low[w%2]
		block[half+w] = high[w%2]
	}
}

// gf256Affine is the 8x8 bit matrix of the multiply by c in the form the affine transform reads it as
// its matrix operand. The word of 1 is the identity 0x0102040810204080, and the word of 2 is
// 0x8001828488102040.
func gf256Affine(c byte) uint64 {
	return gf256AffineWords()[c]
}

// gf256AffineWords holds the word of [gf256Affine] of every coefficient. The first call builds it.
var gf256AffineWords = sync.OnceValue(func() *[256]uint64 {
	words := new([256]uint64)
	for c := range words {
		gf256AffineBlock(&mulTable[c], words[c:])
	}
	return words
})

// gf256AffineBlock fills the one word of block with the matrix of [gf256Affine] for the constant whose multiply row is
// row. The multiply is linear over the bits of a byte, so the rows of the eight single bits hold all of it. Byte k of
// the word, counted from the high byte, holds the input bits whose product reaches output bit k.
func gf256AffineBlock(row *[256]byte, block []uint64) {
	var word uint64
	for bit := range 8 {
		for k := range 8 {
			word |= uint64(row[1<<bit]>>(7-k)&1) << (8*k + bit)
		}
	}
	block[0] = word
}

// gf256Tables returns the dispatch tables that the instruction sets of isa run, in the order of preference. A shape
// that the first table cannot serve runs the kernels of a later one.
func gf256Tables(isa isaMask) []*gf256Dispatch {
	var out []*gf256Dispatch
	for i := range gf256Dispatches {
		if d := &gf256Dispatches[i]; isa.runs(d.isa) {
			out = append(out, d)
		}
	}
	return out
}
