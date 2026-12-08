//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc && arm64

package reedsolomon

// The set of kernels a codec of GF(2^8) is expected to multiply with on arm64, which is what
// TestLeopard8KernelSetsFollowTheOptions compares the codec it built against. The instruction set
// options of go/options_isa.go leave the Leopard codecs of this architecture alone, as the Leopard codec
// of upstream leaves them alone, so every codec runs the one of the two sets of Advanced SIMD that the
// CPU serves.

// leo8ExpectedSet is the set of kernels a codec of GF(2^8) multiplies with on this CPU: the CPU picks
// between the set that folds three registers with the SHA3 extension and the one of the plain binary
// XOR, and off names nothing that changes that choice.
func leo8ExpectedSet(off isaMask) *leoKernelSet8 {
	fold := 0
	if cpuSHA3 {
		fold = 1
	}
	return &leoKernelSets8[fold]
}
