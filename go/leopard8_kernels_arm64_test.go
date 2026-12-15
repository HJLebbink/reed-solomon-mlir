//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc && arm64

package reedsolomon

// The set of kernels a codec of GF(2^8) is expected to multiply with on arm64.
// TestLeopard8KernelSetsFollowTheOptions compares the codec it builds against that set. The
// instruction set options of go/options_isa.go leave the Leopard codecs of this architecture alone.
// The Leopard codec of upstream leaves those codecs alone too. Every codec therefore runs the one of
// the two sets of Advanced SIMD that the CPU serves.

// leo8ExpectedSet is the set of kernels a codec of GF(2^8) multiplies with on this CPU. The CPU picks
// between the set that folds three registers with the SHA3 extension and the set of the plain binary
// XOR. The off mask names nothing that changes that choice.
func leo8ExpectedSet(off isaMask) *leoKernelSet8 {
	fold := 0
	if cpuSHA3 {
		fold = 1
	}
	return &leoKernelSets8[fold]
}
