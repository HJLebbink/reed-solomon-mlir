//go:build !(amd64 && !appengine && !noasm && !nogen && !nopshufb && gc) && !(arm64 && !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc)

package reedsolomon

// The set of kernels a codec of GF(2^8) is expected to multiply with where no generated kernel of the
// Leopard family is built: an architecture whose kernels this package does not hold, or a build that
// leaves the assembly or the byte shuffle out.

// leo8ExpectedSet answers nil: this build installs no set of kernels, so every codec of GF(2^8)
// multiplies with the portable path, whatever the instruction set options named.
func leo8ExpectedSet(off isaMask) *leoKernelSet8 { return nil }
