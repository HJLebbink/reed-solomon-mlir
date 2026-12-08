//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc && arm64

package reedsolomon

// The set of kernels a codec of GF(2^16) is expected to run on arm64, which is what
// TestLeopard16KernelSetsFollowTheOptions compares the codec it built against. The instruction set
// options of go/options_isa.go leave the Leopard codecs of this architecture alone, as the Leopard
// codec of upstream leaves them alone, so every codec runs the set of the two NEON sets that the CPU
// serves.

// leo16ExpectedSet is the set of kernels a codec of GF(2^16) multiplies with on this CPU: the CPU picks
// between the two NEON sets, and off names nothing that changes that choice.
func leo16ExpectedSet(off isaMask) *leoKernelSet16 {
	fold := 0
	if cpuSHA3 {
		fold = 1
	}
	return &leoKernelSets16[fold]
}
