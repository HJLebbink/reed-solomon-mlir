package reedsolomon

import (
	"slices"
	"sync"
)

// Encoding and rebuilding are the same operation, a coding: a matrix of coefficients times the input shards gives the
// output shards.
//
//	output[o] = XOR over c of coefs[o][c] * input[c]
//
// A kernel does one coding.

// kernel is safe for concurrent use.
type kernel interface {
	name() string

	// code computes the bytes [start, stop) of the outputs. coefs holds the matrix row by row, one row per output. With
	// clear it overwrites the outputs, and without clear it adds to them.
	//
	// Every shard must hold the bytes up to stop. A plan of generated kernels panics on a shorter one, because the
	// kernels would write behind it.
	//
	// The shards come whole, with a range, so that a goroutine does not have to build a list of slices for its part.
	code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool)
	spread() kernelSpread
}

// kernelSpread is what [reedSolomon.tune] needs to know about a kernel.
type kernelSpread struct {
	// roundBytes is the pass of the block loop, and at least a cache line.
	roundBytes int

	// goroutineLimit is the most goroutines that one call should start, or 0 for no limit.
	goroutineLimit int
}

// gf256GroupMax is the most inputs, and the most outputs, of a kernel pair. A wider shape takes several calls.
const gf256GroupMax = 10

// tableKernel is the kernel in plain Go. It looks every product up in mulTable.
type tableKernel struct{}

func (tableKernel) name() string {
	return "table"
}

func (tableKernel) code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool) {
	// This tells the compiler that the index is never negative, which removes a check per byte.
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

func (tableKernel) spread() kernelSpread {
	return kernelSpread{roundBytes: cacheLine}
}

// gf256Scratch is the memory of one call. It is pooled, so that a call allocates nothing.
type gf256Scratch struct {
	inputs, outputs [][]byte
	coefs           []byte
	// valid holds the indices of shards that are present.
	valid []int
}

// gf256ScratchTake returns empty lists with room for the given count of shards. coefs holds old values.
func gf256ScratchTake(shards, coefs int) *gf256Scratch {
	s := gf256ScratchPool.Get().(*gf256Scratch)
	s.inputs = slices.Grow(s.inputs[:0], shards)
	s.outputs = slices.Grow(s.outputs[:0], shards)
	s.valid = slices.Grow(s.valid[:0], shards)
	s.coefs = slices.Grow(s.coefs[:0], coefs)[:coefs]
	return s
}

// put drops very large scratch, so that one call for a wide shape does not hold memory forever. It clears the lists,
// because the shards belong to the caller.
func (s *gf256Scratch) put() {
	if cap(s.coefs) <= 1<<16 {
		clear(s.inputs[:cap(s.inputs)])
		clear(s.outputs[:cap(s.outputs)])
		gf256ScratchPool.Put(s)
	}
}

var gf256ScratchPool = sync.Pool{New: func() any { return new(gf256Scratch) }}
