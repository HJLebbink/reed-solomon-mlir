//go:build !appengine && !noasm && !nogen && !nopshufb && gc && amd64

package reedsolomon

// The set of kernels a codec of GF(2^16) is expected to run on amd64, which is what
// TestLeopard16KernelSetsFollowTheOptions compares the codec it built against. The three sets and the
// instruction sets that take them away are the ones go/leopard16_kernel_amd64.go names beside them, and
// the CPU decides which of the three it has at all.

// leo16ExpectedSet is the set of kernels a codec of GF(2^16) multiplies with on this CPU once the
// instruction set options recorded in off took sets away. The answer walks the sets this CPU installed
// from the widest, which is the way leoKernelOf16 walks them. The widest GFNI set stands where the CPU
// has the affine transform on the 512-bit registers. The options must also leave GFNI, AVX-512 and AVX2
// in place for it. The GFNI set of the 256-bit registers stands where the CPU has the affine transform there
// and neither it nor AVX2 was taken away. The AVX2 set stands where the CPU has AVX2 and that
// instruction set was left alone, which is the case both GFNI sets were taken away by. A codec that is
// left with none of the three multiplies with the Go loops, which is what nil names here.
func leo16ExpectedSet(off isaMask) *leoKernelSet16 {
	if cpuGfni512 && off&(isaGFNI512|isaAVX512|isaAVX2) == 0 {
		return leo16SetNamed("leoGFNI")
	}
	if cpuGfni256 && off&(isaGFNI256|isaAVX2) == 0 {
		return leo16SetNamed("leoGFNI256")
	}
	if cpuAvx2 && off&isaAVX2 == 0 {
		return leo16SetNamed("leoAvx2")
	}
	return nil
}
