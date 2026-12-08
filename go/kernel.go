package reedsolomon

import "sync"

// The kernel that turns input shards into output shards, and the portable one that does it today.
//
// One call multiplies a matrix of coefficients with the input shards and writes the output shards:
//
//	output[o] = over c of  coef[o][c] * input[c]
//
// where adding is the binary exclusive-or. New chooses the kernel once, so a faster kernel only
// has to implement kernel and be chosen there, which is how the dispatch of the generated files
// works.

// The kernel that codes the shards of a block.
//
// A kernel holds no state that a call depends on, so one value serves every call of the encoder
// that owns it, from any goroutine.
//
// A call names the bytes it codes by a range instead of by slices of the shards, because a kernel
// of a generated table reads a byte range of every shard with the same offset and length, and the
// range keeps the coding of one block free of the slice headers a call would otherwise build.
type kernel interface {
	// name is the name of the kernel, for the report of a benchmark and for a test failure.
	name() string

	// code multiplies coefs with inputs into outputs over the bytes [start, stop) of every shard.
	//
	// coefs holds the coefficient matrix flat and row-major, one row per output, so
	// coefs[o*len(inputs)+c] is the coefficient of inputs[c] in outputs[o], and len(coefs) is
	// len(outputs) times len(inputs). A kernel reads the coefficients in the same order for
	// every byte of the block, which is what lets it keep one table per coefficient.
	//
	// With clear, the first input assigns to an output instead of adding into it, so an output
	// starts empty and the caller does not have to zero it. With clear and no input at all an
	// output keeps the bytes it came with, as it does in the Go package.
	//
	// A kernel reads the bytes two slices share within the range, up to the shorter of an input
	// and the output it codes, and writes no byte outside the range.
	code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool)

	// codeOther multiplies a matrix other than the one the kernel was built for, over the same
	// arguments code takes. A kernel that answers every matrix the same way has nothing to choose
	// and codes the call through code. A kernel that was built for one matrix of one shape looks for
	// the kernels of the shape of this call and runs those where it finds them.
	codeOther(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool)

	// spread tells how the coding calls of a codec that runs this kernel share their bytes out. The
	// tuning of [New] asks it once, when it builds the codec.
	spread() kernelSpread
}

// kernelSpread is how a coding call of one kernel family cuts the bytes of a block.
type kernelSpread struct {
	// roundBytes is the byte count that the range of a coding call has to be a whole count of, which
	// is the bytes one iteration of the block loop covers, at least a cache line: a range that is a
	// whole count of iterations needs no tail of bytes coded by the portable loops.
	roundBytes int

	// groupMax is the widest multiply the family codes in one call, counting its inputs and its
	// outputs separately. A shape wider than that is coded by several calls over the same bytes, and
	// those bytes then have to reach the smaller cache rather than stay in the bigger one.
	groupMax int

	// goroutineLimit is the largest count of goroutines one coding call of the family may start, or
	// zero where the family sets no limit.
	goroutineLimit int
}

// tableKernel is the portable kernel: one 256-entry multiplication table per coefficient, which is
// the table method. It needs no instruction set beyond the base of the target.
type tableKernel struct{}

// name is the name of the portable kernel.
func (tableKernel) name() string {
	return "table"
}

// code multiplies one row of coefficients per output into that output, byte by byte through the
// table of each coefficient, over the bytes of the range that the shard of the pair reaches.
func (tableKernel) code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool) {
	// The loops below start at the offset of the range, and an index the compiler can see is never
	// negative costs no check per byte of the block, which is what keeps the portable kernel as fast
	// as the one that was handed whole shards.
	if start < 0 {
		start = 0
	}
	width := len(inputs)
	for o, output := range outputs {
		row := coefs[o*width : o*width+width]
		for c, input := range inputs {
			table := &mulTable[row[c]]
			n := stop
			if len(output) < n {
				n = len(output)
			}
			if len(input) < n {
				n = len(input)
			}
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

// codeOther codes a matrix other than the one the kernel was built for. The portable kernel reads the
// coefficients of the call it is given, so it codes that matrix the way it codes every other one.
func (k tableKernel) codeOther(coefs []byte, inputs, outputs [][]byte, start, stop int, clear bool) {
	k.code(coefs, inputs, outputs, start, stop, clear)
}

// spread is the sharing out of a coding call of the portable kernel: a range has to reach a whole
// cache line, one multiply of the portable kernel is one input and one output, and the loops set no
// limit on the count of goroutines, because no cache of the machine is shared between them.
func (tableKernel) spread() kernelSpread {
	return kernelSpread{roundBytes: cacheLine, groupMax: 1}
}

// gf256Scratch is the memory one coding call of a rebuild borrows from the pool of the package: the
// shard lists it hands the kernel, the coefficient rows it builds, the coefficients flat, and the two
// index lists of the shards it counts. A call holds it for the length of the call and nothing else, so
// a caller that rebuilds the same pattern of lost shards for every block of an object allocates no
// memory for the coding of a block.
type gf256Scratch struct {
	// inputs and outputs are the shard lists of the coding.
	inputs, outputs [][]byte
	// coefs are the coefficients of the coding, flat and row-major. The bytes of the list are those the
	// last call left in them until the caller writes them, so a caller takes the length it fills.
	coefs []byte
	// row is one coefficient row a call builds on its own, for a coding whose rows are not rows of a
	// matrix the codec already holds.
	row []byte
	// valid and columns are the shard indices the call counts: the shards a reader still has, and the
	// inputs of the call among them.
	valid, columns []int
}

// gf256ScratchTake returns the scratch of one coding call: every shard list and index list and the row
// of shards entries, and the coefficients of coefs bytes. The lists of indices and the row are zeroed;
// a caller takes the length of each list it uses and writes every coefficient it hands to a kernel.
func gf256ScratchTake(shards, coefs int) *gf256Scratch {
	s := gf256ScratchPool.Get().(*gf256Scratch)
	s.inputs = gf256Grow(s.inputs, shards)
	s.outputs = gf256Grow(s.outputs, shards)
	s.valid = gf256Grow(s.valid, shards)
	s.columns = gf256Grow(s.columns, shards)
	s.row = gf256Grow(s.row, shards)
	if cap(s.coefs) < coefs {
		s.coefs = make([]byte, coefs)
	} else {
		s.coefs = s.coefs[:coefs]
	}
	return s
}

// put returns the scratch to the pool, which keeps the memory of the widest coding of a program rather
// than every coding it ever made.
func (s *gf256Scratch) put() {
	if cap(s.coefs) > 1<<16 {
		return
	}
	gf256ScratchPool.Put(s)
}

// gf256ScratchPool holds the scratch of the coding calls of this package. One value serves one call, so
// a call that codes its ranges in parallel takes one piece per goroutine.
var gf256ScratchPool = sync.Pool{New: func() any { return new(gf256Scratch) }}

// gf256Grow returns a list of n zeroed elements of the element type of list. The memory a caller gave
// back to the pool is kept, and the list is emptied of what the coding call before left in it.
func gf256Grow[T any](list []T, n int) []T {
	if cap(list) < n {
		return make([]T, n)
	}
	list = list[:n]
	clear(list)
	return list
}
