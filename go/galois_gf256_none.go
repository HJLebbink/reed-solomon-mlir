//go:build !(amd64 || arm64) || appengine || noasm || nogen || nopshufb || !gc

package reedsolomon

// The stand-in for the dispatch of the generated GF(2^8) matrix kernels where those kernels are not
// built. Two builds leave the generated kernels out: an architecture whose tables this package does
// not hold, or a build that turns the assembly off. Every coding call of such a build runs the
// portable kernel of kernel.go.

// gf256KernelOf returns the kernel that codes the blocks of an encoder, which is the portable kernel
// where the generated kernels are not built. The arguments are what the generated dispatch reads to
// pick a kernel of the shape, and stand unused here.
func gf256KernelOf(rows matrix, coefs []byte, inputs, outputs int, off isaMask) kernel {
	return tableKernel{}
}
