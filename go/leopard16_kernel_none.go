//go:build !(amd64 && !appengine && !noasm && !nogen && !nopshufb && gc) && !(arm64 && !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc)

package reedsolomon

// The stand-in for the kernels of GF(2^16) where no generated kernel of the Leopard family is built.
// The file is built where the architecture is one whose kernels this package does not hold, or where a
// build tag leaves the assembly or the byte shuffle out. Every transform of every codec of such a
// build runs the Go loops of leopard16_fft.go. No multiplier table of a constant is built there, and
// none is read.

// leoTab16 is the multiplier table one field constant has for the kernels of this build. No kernel is
// built here, so the table of a constant is an array of no bytes. The type stands only to give the
// kernel fields and the tab field of leoKernelSet16 a signature. No set is installed, so the package
// never names an answer of that field.
type leoTab16 = [0]byte

// leoTab416 is the block of the three field constants of one group of the four-buffer butterfly for
// the kernels of this build. No kernel is built here, so the block is an array of no bytes. The type
// stands only to give the kernel fields and the consts4 field of leoKernelSet16 a signature. No set is
// installed, so the package never calls that field.
type leoTab416 = [0]byte
