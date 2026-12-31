package reedsolomon

import (
	"fmt"
	"sync"
)

// LowLevel gives access to the arithmetic of the codecs: products of whole slices in GF(2^8) and GF(2^16). The zero
// value is ready to use, by any number of goroutines.
type LowLevel struct {
	off isaMask
}

// WithOptions sets which instruction sets the calls in GF(2^8) may use. All other options have no effect. Do not call
// it at the same time as other methods.
func (l *LowLevel) WithOptions(opts ...Option) {
	cfg := defaultConfig()
	for _, opt := range opts {
		opt(&cfg)
	}
	l.off = cfg.isaOff
}

// KernelName names the code behind the calls in GF(2^8), for logs and benchmarks.
func (l LowLevel) KernelName() string {
	if d := lowLevelTableOf(l.off); d != nil {
		return gf256KernelFuncName(gf256SmallOf(d, 1, 1).kernel)
	}
	return tableKernel{}.name()
}

// GalMulSlice sets out[i] = c * in[i] in GF(2^8), for every byte of in. It panics when out is shorter than in, and
// leaves the rest of a longer out alone.
func (l LowLevel) GalMulSlice(c byte, in, out []byte) {
	l.mul("GalMulSlice", c, in, out, false)
}

// GalMulSliceXor adds c * in[i] to out[i] in GF(2^8), for every byte of in. It panics when out is shorter than in, and
// leaves the rest of a longer out alone.
func (l LowLevel) GalMulSliceXor(c byte, in, out []byte) {
	l.mul("GalMulSliceXor", c, in, out, true)
}

// mul implements both methods. call is the name of the method for the panic.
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

// lowLevelTableOf returns the table with the fastest 1x1 kernels, or nil.
func lowLevelTableOf(off isaMask) *gf256Dispatch {
	return gf256TableOf(off, func(d *gf256Dispatch) bool { return d.one != nil })
}

// constant returns c in the form that the kernels of d read.
func (d *gf256Dispatch) constant(c byte) []gf256Matrix {
	if d.nibble == 0 {
		return gf256AffineWords()[c:][:1]
	}
	return gf256Blocks()[c][:]
}

// gf256Blocks holds the block of [gf256NibbleBlock] for every constant.
var gf256Blocks = sync.OnceValue(func() *[256][8]uint64 {
	blocks := new([256][8]uint64)
	for c := range blocks {
		gf256NibbleBlock(&mulTable[c], blocks[c][:])
	}
	return blocks
})

// Inv returns 1/e in GF(2^8). The element 0 has no inverse, and Inv returns 0 for it.
func Inv(e byte) byte {
	return invTable[e]
}
