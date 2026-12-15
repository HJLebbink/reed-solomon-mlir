//go:build !(amd64 && !appengine && !noasm && !nogen && !nopshufb && gc) && !(arm64 && !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc)

package reedsolomon

// The stand-in for the kernels of GF(2^8) where no generated kernel of the Leopard family is built.
// The file is built where the architecture is one whose kernels this package does not hold, or where a
// build tag leaves the assembly or the byte shuffle out. Every butterfly and every multiply of every
// codec of such a build runs the Go loops of leopard8_fft.go. No multiplier table of a constant is
// built there, and none is read.

// leoTab8 is the constant one butterfly of this build reads. No kernel is built here, so the read of a
// constant names no bytes. leoTab8 carries nothing, and the type stands only to give the kernel fields
// of leoKernelSet8 a signature. A butterfly of this build therefore passes its field constant in the
// one word of the multiply row, which is all the portable loops read.
type leoTab8 = struct{}

// leo8MulArg is the coefficient argument one multiply kernel of this build reads, which no kernel of
// this build reads. It carries nothing for the same reason leoTab8 does.
type leo8MulArg = struct{}

// leoTab48 is the block of the three skew entries of one group of the butterfly of four buffers. No
// kernel is built here, so the block names no bytes. leoTab48 carries nothing for the same reason
// leoTab8 does. The type stands only to give the four-buffer kernel fields and the consts4 field of
// leoKernelSet8 a signature.
type leoTab48 = [0]byte

// buildLeo8Tabs builds no multiplier table, because this build installs no kernel that reads one.
func buildLeo8Tabs(leo8Tabs) {}
