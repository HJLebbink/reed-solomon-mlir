//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc && arm64

package reedsolomon

// The set of kernels a codec of GF(2^16) is expected to run on arm64.
// TestLeopard16KernelSetsFollowTheOptions compares the codec it builds against that set. The
// instruction set options of go/options_isa.go leave the Leopard codecs of this architecture alone.
// The Leopard codec of upstream leaves those codecs alone too. Every codec therefore runs the one of
// the two NEON sets that the CPU serves.

// leo16ExpectedSet is the set of kernels a codec of GF(2^16) multiplies with on this CPU. The CPU
// picks between the two NEON sets. The off mask names nothing that changes that choice.
func leo16ExpectedSet(off isaMask) *leoKernelSet16 {
	fold := 0
	if cpuSHA3 {
		fold = 1
	}
	return &leoKernelSets16[fold]
}
