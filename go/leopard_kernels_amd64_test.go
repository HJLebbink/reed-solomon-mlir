//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

// leoExpectedSet names the set of kernels that a Leopard codec of either field multiplies with on this
// CPU, once the instruction set options recorded in off took sets away. The empty name stands for the Go
// loops. The answer walks the sets from the widest. The GFNI set of the 512-bit registers needs GFNI,
// AVX-512 and AVX2. The GFNI set of the 256-bit registers needs the affine transform there and AVX2. The
// set of the byte shuffle needs AVX2 alone.
func leoExpectedSet(off isaMask) string {
	switch isa := cpuISA &^ off; {
	case isa.runs(isaGFNI512 | isaAVX512 | isaAVX2):
		return "leoGFNI"
	case isa.runs(isaGFNI256 | isaAVX2):
		return "leoGFNI256"
	case isa.runs(isaAVX2):
		return "leoAvx2"
	}
	return ""
}
