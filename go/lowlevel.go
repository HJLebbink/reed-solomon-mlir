package reedsolomon

import (
	"fmt"
	"sync"
)

// This file is the low level view of the field, for a caller that knows the bytes it wants multiplied: the two
// calls that multiply a slice of bytes by one coefficient, and the inverse of an element.
//
// Both calls run the generated kernel of the shape 1x1 over whole passes of its block loop. The portable kernel of
// kernel.go codes the rest, and every byte where no generated kernel is left. The instruction set options of
// [LowLevel.WithOptions] decide the kernel, as they do in [New].

// LowLevel multiplies slices of bytes in GF(2^8). Build one value and reuse it: it holds no state
// that a call changes, so one value serves any number of goroutines.
type LowLevel struct {
	// off is the set of instruction sets that the options of the value took away.
	off isaMask
}

// WithOptions makes opts the configuration of the value, on top of the configuration New starts
// from. Options that do not apply to the calls of this type are ignored. This should not be called
// concurrent with other calls.
func (l *LowLevel) WithOptions(opts ...Option) {
	cfg := defaultConfig()
	for _, opt := range opts {
		opt(&cfg)
	}
	l.off = cfg.isaOff
}

// KernelName is the name of the code that the calls of this value multiply with: a generated kernel of the
// shape 1x1, or the portable kernel.
func (l LowLevel) KernelName() string {
	if d := lowLevelTableOf(l.off); d != nil {
		return gf256KernelFuncName(gf256SmallOf(d, 1, 1).kernel)
	}
	return tableKernel{}.name()
}

// GalMulSlice multiplies the elements of in by c, writing the result to out: out[i] = c * in[i].
// out must be at least as long as in, and the call writes the len(in) first bytes of out and
// leaves the bytes past them as they were. It writes zeros with a c of 0 and copies in with a c of
// 1, and an empty in writes nothing.
func (l LowLevel) GalMulSlice(c byte, in, out []byte) {
	l.mul("GalMulSlice", c, in, out, false)
}

// GalMulSliceXor multiplies the elements of in by c and adds the product into out:
// out[i] ^= c * in[i]. out must be at least as long as in, and the call reads and writes the
// len(in) first bytes of out and leaves the bytes past them as they were. A c of 0 changes
// nothing, a c of 1 XORs the two slices together, and an empty in changes nothing.
func (l LowLevel) GalMulSliceXor(c byte, in, out []byte) {
	l.mul("GalMulSliceXor", c, in, out, true)
}

// mul multiplies the bytes of in by c into out, or adds the product into out where add is true. The generated kernel
// codes the whole iterations of its block loop, and the portable kernel codes the rest. call names the method for the
// message of a panic.
func (l LowLevel) mul(call string, c byte, in, out []byte, add bool) {
	if len(out) < len(in) {
		panic(fmt.Sprintf("reedsolomon: %s: len(out)=%d, must be >= len(in)=%d", call, len(out), len(in)))
	}
	out = out[:len(in)]
	switch {
	case c == 0 && add:
	case c == 0:
		clear(out)
	case c == 1 && add:
		xorSlices(xorKernelOf(l.off), out, in)
	case c == 1:
		copy(out, in)
	default:
		done := 0
		if d := lowLevelTableOf(l.off); d != nil {
			kernel := d.one.kernel
			if add {
				kernel = d.one.addKernel
			}
			if done = len(in) &^ (d.one.bytes - 1); done > 0 {
				kernel(d.constant(c), in, out, done)
			}
		}
		tableKernel{}.code([]byte{c}, [][]byte{in}, [][]byte{out}, done, len(in), !add)
	}
}

// lowLevelTableOf returns the first dispatch table with a kernel pair of the shape 1x1 that needs no instruction set of
// off, or nil where none is left.
func lowLevelTableOf(off isaMask) *gf256Dispatch {
	return gf256TableOf(off, func(d *gf256Dispatch) bool { return d.one != nil })
}

// constant is the coefficient c in the form that the kernel pair [gf256Dispatch.one] of the table reads.
func (d *gf256Dispatch) constant(c byte) []gf256Matrix {
	if d.nibble == 0 {
		return gf256AffineWords()[c:][:1]
	}
	return gf256Blocks()[c][:]
}

// gf256Blocks holds the nibble block of every coefficient. The first call builds it.
var gf256Blocks = sync.OnceValue(func() *[256][8]uint64 {
	blocks := new([256][8]uint64)
	for c := range blocks {
		gf256NibbleBlock(&mulTable[c], blocks[c][:])
	}
	return blocks
})

// Inv returns the multiplicative inverse of e in GF(2^8), which is the element that gives 1 when
// multiplied with e. Do not call it with 0, which has no inverse and which the table answers 0.
func Inv(e byte) byte {
	return invTable[e]
}
