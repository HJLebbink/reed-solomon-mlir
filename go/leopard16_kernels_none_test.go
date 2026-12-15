//go:build !(amd64 && !appengine && !noasm && !nogen && !nopshufb && gc) && !(arm64 && !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc)

package reedsolomon

// The set of kernels a codec of GF(2^16) is expected to run where no generated kernel of the Leopard
// family is built. The cases are an architecture whose kernels this package does not hold, or a build
// that leaves the assembly out.

// leo16ExpectedSet answers nil. This build installs no set of kernels. Every codec of GF(2^16)
// therefore multiplies with the Go loops, whatever the instruction set options named.
func leo16ExpectedSet(off isaMask) *leoKernelSet16 { return nil }
