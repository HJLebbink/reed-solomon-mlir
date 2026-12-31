package reedsolomon

import (
	"slices"
	"sync"
)

// The kernel that turns input shards into output shards, and the portable kernel that does it without a
// generated kernel.
//
// One call multiplies a matrix of coefficients with the input shards and writes the output shards:
//
//	output[o] = over c of  coef[o][c] * input[c]
//
// where adding is the binary exclusive-or. New chooses the kernel once. A faster kernel therefore only
// has to implement kernel and be chosen by New, the way the dispatch of the generated files does it.

// kernel codes the shards of a block.
//
// A kernel holds no state that a call depends on, so one value serves every call of the encoder
// that owns it, from any goroutine.
//
// A call names the bytes to code by a range instead of by slices of the shards. A kernel of a
// generated table reads one byte range of every shard, with the same offset and length for each shard.
// The range also keeps the coding of one block free of the slice headers that a call would otherwise
// build.
type kernel interface {
	// name is the name of the kernel, for the report of a benchmark and for a test failure.
	name() string

	// code multiplies coefs with inputs into outputs over the bytes [start, stop) of every shard.
	//
	// coefs holds the coefficient matrix flat and row-major, one row per output.
	// coefs[o*len(inputs)+c] is the coefficient of inputs[c] in outputs[o], and len(coefs) is
	// len(outputs) times len(inputs). A kernel reads the coefficients in the same order for
	// every byte of the block, which is what lets the kernel keep one table per coefficient.
	//
	// With clear, the first input assigns to an output instead of adding into that output. An
	// output therefore starts empty, and the caller does not have to zero the output. With
	// clear and no input at all, an output keeps the bytes it came with.
	//
	// Every input and every output has to hold the bytes up to stop. A plan of generated kernels
	// panics on a shorter shard before it codes a byte, because no generated kernel checks a length.
	// A kernel writes no byte outside the range.
	code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool)

	// spread tells how the coding calls of a codec that runs this kernel share their bytes out. The
	// tuning of [New] asks the kernel once, while [New] builds the codec.
	spread() kernelSpread
}

// kernelSpread is how a coding call of one kernel family cuts the bytes of a block.
type kernelSpread struct {
	// roundBytes is the byte count that the range of a coding call has to be a whole count of. One
	// iteration of the block loop covers that many bytes, and the count is at least a cache line. A
	// range that is a whole count of iterations needs no tail of bytes coded by the portable loops.
	roundBytes int

	// goroutineLimit is the largest count of goroutines one coding call of the family may start, or
	// zero where the family sets no limit.
	goroutineLimit int
}

// gf256GroupMax is the largest count of inputs, and of outputs, that one call of a generated kernel codes. A
// wider shape is coded by several calls over the same bytes. The count is the width of the grid of shapes that
// the dispatch tables hold a kernel pair for.
const gf256GroupMax = 10

// tableKernel is the portable kernel: one 256-entry multiplication table per coefficient, which is
// the table method. It needs no instruction set beyond the base of the target.
type tableKernel struct{}

// name is the name of the portable kernel.
func (tableKernel) name() string {
	return "table"
}

// code multiplies one row of coefficients per output into that output. The method walks the bytes
// through the table of each coefficient, over the range that the shorter shard of the pair reaches.
func (tableKernel) code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool) {
	// The compiler can see that an index from here on is never negative, so the loops below cost no bounds
	// check per byte.
	start = max(start, 0)
	width := len(inputs)
	for o, output := range outputs {
		row := coefs[o*width : o*width+width]
		for c, input := range inputs {
			table := &mulTable[row[c]]
			n := min(stop, len(output), len(input))
			if c == 0 && clear {
				for i := start; i < n; i++ {
					output[i] = table[input[i]]
				}
			} else {
				for i := start; i < n; i++ {
					output[i] ^= table[input[i]]
				}
			}
		}
	}
}

// spread sets no limit on the count of goroutines, because the loops share no cache of the machine.
func (tableKernel) spread() kernelSpread {
	return kernelSpread{roundBytes: cacheLine}
}

// gf256Scratch is the memory one coding call borrows from the pool of the package, for the length of that
// call. A caller that rebuilds the same pattern of lost shards for every block of an object therefore
// allocates no memory for the coding of a block.
type gf256Scratch struct {
	// inputs and outputs are the shard lists of the coding.
	inputs, outputs [][]byte
	// coefs are the coefficients of the coding, flat and row-major.
	coefs []byte
	// valid holds the indices of the shards a reader still has.
	valid []int
}

// gf256ScratchTake returns the scratch of one coding call: empty lists with room for the given count of
// shards, and coefs bytes of coefficients, which hold what the last call left in them.
func gf256ScratchTake(shards, coefs int) *gf256Scratch {
	s := gf256ScratchPool.Get().(*gf256Scratch)
	s.inputs = slices.Grow(s.inputs[:0], shards)
	s.outputs = slices.Grow(s.outputs[:0], shards)
	s.valid = slices.Grow(s.valid[:0], shards)
	s.coefs = slices.Grow(s.coefs[:0], coefs)[:coefs]
	return s
}

// put returns the scratch to the pool, which keeps none that holds more than 1<<16 coefficient bytes.
func (s *gf256Scratch) put() {
	if cap(s.coefs) <= 1<<16 {
		gf256ScratchPool.Put(s)
	}
}

// gf256ScratchPool holds the scratch of the coding calls of this package.
var gf256ScratchPool = sync.Pool{New: func() any { return new(gf256Scratch) }}
