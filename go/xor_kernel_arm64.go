//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc

package reedsolomon

// The arm64 build joins and splits buffers on the 128-bit registers of Advanced SIMD, which every
// arm64 CPU this package runs on has. A binary XOR multiplies nothing, so the two kernels of the set
// read and write one data vector of the target and hold no table, and neither of them asks for the
// three-way XOR of the SHA3 extension: the sum of two buffers is one XOR. The instruction set options
// of go/options_isa.go leave this choice alone, as they leave every other arm64 choice of a codec
// alone.

// xorKernelSets is the one set, naming the generated kernel of each form: the form that adds a buffer
// into what it writes beside the form that writes the sum of two buffers into a third. One pass of a
// kernel of the set covers 64 bytes, the four data vectors of the setting the family pins, which is the
// count of bytes the loop of xor_kernel.go is then left to finish for a buffer that ends inside a group.
// The four vectors measured fastest on core 8 (the Cortex-X925) and on core 2 (the Cortex-A725) of the
// GB10 at 4096 bytes and at 87360 bytes, within 2.5 percent of the widest setting at every size on the
// slower core and 17 to 20 percent ahead of the narrowest of them at 4096 bytes, where the unroll is what
// carries the call; the numbers are beside the setting in XOR_FAMILIES. Four vectors also make the group
// the unit of a shard of both Leopard codecs, so a call over a whole chunk of a shard leaves no byte to
// that loop at all.
var xorKernelSets = [1]xorKernelSet{
	{
		name:  "xorNeon",
		group: 4 * 16,
		into:  xorNeon_into_16_u4,
		to:    xorNeon_to_16_u4,
	},
}

// init installs the set this CPU runs, which the arm64 build always has: every arm64 CPU this package
// runs on has the 128-bit registers of Advanced SIMD, and no instruction set option of this package takes
// a set of this architecture away.
func init() {
	xorKernelSetsOfCPU = xorKernelSets[:]
}
