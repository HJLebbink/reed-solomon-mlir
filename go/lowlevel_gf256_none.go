//go:build !(amd64 || arm64) || appengine || noasm || nogen || nopshufb || !gc

package reedsolomon

import "sync/atomic"

// The stand-in for the generated kernels of the shape 1x1 where those kernels are not built: another
// architecture, or a build that leaves the assembly out. The low level calls of lowlevel.go run the
// portable loops of that file on every byte of their input.

// lowLevelKernel stands in for the kernel pair of the generated kernels of the shape 1x1 where those
// kernels are not built. No call of such a build reads a field of it, because every call answers 0 and
// leaves its bytes to the portable loops.
type lowLevelKernel struct{}

// lowLevelKernelOf answers nil for every set of instruction sets the options took away, which is the
// answer that leaves the bytes of a low level call to the portable loops of lowlevel.go. The argument
// stands unused here, because no dispatch table is built either.
func lowLevelKernelOf(off isaMask) *lowLevelKernel {
	return nil
}

// lowLevelKernelReady stands in for the published kernel of the shape 1x1 of the generated build. Nothing
// ever writes it here, so every low level call reads nil and multiplies its bytes with the portable loops
// of lowlevel.go.
var lowLevelKernelReady atomic.Pointer[lowLevelKernel]

// lowLevelKernelSlow answers nil, which is the kernel of every low level call of this build: the generated
// kernels of the shape 1x1 are not built, so no call has an answer to publish.
func lowLevelKernelSlow() *lowLevelKernel {
	return nil
}

// lowLevelKernelNameOf is the name of the code that a low level call multiplies with, which is the
// portable kernel of kernel.go: the generated kernels of the shape 1x1 are not built here, so no
// instruction set option has a table left to take away. The argument stands unused.
func lowLevelKernelNameOf(off isaMask) string {
	return tableKernel{}.name()
}

// lowLevelGf256Code answers 0, which is where a low level call multiplies the whole of its input by
// table. The arguments are those of the generated multiply of this shape and stand unused here.
func lowLevelGf256Code(k *lowLevelKernel, c byte, in, out []byte, xor bool) int {
	return 0
}
