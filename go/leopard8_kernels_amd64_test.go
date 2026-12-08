//go:build !appengine && !noasm && !nogen && !nopshufb && gc && amd64

package reedsolomon

// The set of kernels a codec of GF(2^8) is expected to multiply with on amd64, which is what
// TestLeopard8KernelSetsFollowTheOptions compares the codec it built against. The three sets and the
// instruction sets that take them away are the ones go/leopard8_kernel_amd64.go names beside them, and
// the CPU decides which of the three it has at all.

// leo8ExpectedSet is the set of kernels a codec of GF(2^8) multiplies with on this CPU once the
// instruction set options recorded in off took sets away. The widest set stands where the CPU has the
// affine transform of GFNI on the 512-bit registers. The options must also leave GFNI, AVX-512 and
// AVX2 in place for it. The set of GFNI on the 256-bit registers stands where the CPU has the affine transform
// there and neither that instruction set nor AVX2 was taken away. The set of the byte shuffle stands
// where the CPU has AVX2 and the two sets of GFNI were taken away. A codec that is left with none of
// them multiplies with the portable path, which is what nil names here.
func leo8ExpectedSet(off isaMask) *leoKernelSet8 {
	if cpuGfni512 && off&(isaGFNI512|isaAVX512|isaAVX2) == 0 {
		return leo8SetNamed("leoGFNI")
	}
	if cpuGfni256 && off&(isaGFNI256|isaAVX2) == 0 {
		return leo8SetNamed("leoGFNI256")
	}
	if cpuAvx2 && off&isaAVX2 == 0 {
		return leo8SetNamed("leoAvx2")
	}
	return nil
}
