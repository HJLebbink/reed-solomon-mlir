//go:build !(amd64 || arm64) || noasm || nogen || nopshufb || !gc

package reedsolomon

// The stand-ins for the generated kernels where they are not built: on an architecture that this package holds no
// kernels for, and in a build that turns the assembly off. Every call of such a build runs the Go loops.

// gf256KernelOf returns the portable kernel of kernel.go.
func gf256KernelOf(coefs []byte, inputs, outputs int, off isaMask) kernel { return tableKernel{} }

// lowLevelKernel has no field, because every low level call runs the loops of lowlevel.go.
type lowLevelKernel struct{}

// lowLevelKernelOf answers nil, which leaves the bytes of a low level call to the loops.
func lowLevelKernelOf(off isaMask) *lowLevelKernel { return nil }

// lowLevelKernelNameOf is the name of the portable kernel.
func lowLevelKernelNameOf(off isaMask) string { return tableKernel{}.name() }

// lowLevelGf256Code answers that no kernel coded a byte.
func lowLevelGf256Code(k *lowLevelKernel, c byte, in, out []byte, xor bool) int { return 0 }

// The constants of the Leopard kernels hold nothing. The types give the fields of leoKernelSet8 and of
// leoKernelSet16 a signature, and no set is installed.
type (
	leoTab8    = struct{}
	leo8MulArg = struct{}
	leoTab48   = [0]byte
	leoTab16   = [0]byte
	leoTab416  = [0]byte
)

// buildLeo8Tabs builds no table, because no kernel reads one.
func buildLeo8Tabs() {}
