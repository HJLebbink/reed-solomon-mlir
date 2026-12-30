//go:build !appengine && !noasm && !nogen && !nopshufb && gc && amd64

package reedsolomon

// leoExpectedSet names the set of kernels that a Leopard codec of either field multiplies with on this
// CPU, once the instruction set options recorded in off took sets away. The empty name stands for the Go
// loops. The answer walks the sets from the widest. The GFNI set of the 512-bit registers needs GFNI,
// AVX-512 and AVX2. The GFNI set of the 256-bit registers needs the affine transform there and AVX2. The
// set of the byte shuffle needs AVX2 alone.
func leoExpectedSet(off isaMask) string {
	switch {
	case cpuGfni512 && off&(isaGFNI512|isaAVX512|isaAVX2) == 0:
		return "leoGFNI"
	case cpuGfni256 && off&(isaGFNI256|isaAVX2) == 0:
		return "leoGFNI256"
	case cpuAvx2 && off&isaAVX2 == 0:
		return "leoAvx2"
	}
	return ""
}
