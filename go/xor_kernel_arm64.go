//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc

package reedsolomon

// The arm64 build joins and splits buffers on the 128-bit registers of Advanced SIMD, which every
// arm64 CPU this package runs on has. A binary XOR multiplies nothing, so the two kernels of the set
// read and write one data vector of the target and hold no table. Neither kernel asks for the ternary
// XOR of the SHA3 extension, because the sum of two buffers is one XOR. The instruction set options
// of go/options_isa.go leave this choice alone, as they leave every other arm64 choice of a codec
// alone.

// xorKernelSets is the one set. The set names the generated kernel of each of the two forms. One form adds a
// buffer into what that form writes, and the other form writes the binary XOR of two buffers into a third.
// One pass of a kernel covers 64 bytes, four data vectors. The loop of xor_kernel.go finishes the bytes of a
// buffer that ends inside a group. XOR_FAMILIES of the generator holds the timings that chose the setting. A
// group is the unit of a Leopard shard, so a call over a chunk of such a shard leaves no byte to the loop.
var xorKernelSets = [1]xorKernelSet{
	{
		name:  "xorNeon",
		group: 4 * 16,
		into:  xorNeon_into_16_u4,
		to:    xorNeon_to_16_u4,
	},
}

// init installs the set this CPU runs, which the arm64 build always has. Every arm64 CPU this package
// runs on has the 128-bit registers of Advanced SIMD. No instruction set option of this package takes a
// set of this architecture away.
func init() {
	xorKernelSetsOfCPU = xorKernelSets[:]
}
