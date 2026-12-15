//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc

package reedsolomon

// The arm64 build joins and splits buffers on the 128-bit registers of Advanced SIMD, which every
// arm64 CPU this package runs on has. A binary XOR multiplies nothing, so the two kernels of the set
// read and write one data vector of the target and hold no table. Neither kernel asks for the ternary
// XOR of the SHA3 extension, because the sum of two buffers is one XOR. The instruction set options
// of go/options_isa.go leave this choice alone, as they leave every other arm64 choice of a codec
// alone.

// xorKernelSets is the one set. The set names the generated kernel of each of the two forms. One
// form adds a buffer into what that form writes, and the other form writes the binary XOR of two
// buffers into a third. One pass of a kernel of the set covers 64 bytes, the four data vectors of
// the setting the family pins. The loop of xor_kernel.go is then left to finish the bytes of a
// buffer that ends inside a group. The four vectors measured fastest on core 8 (the Cortex-X925)
// and on core 2 (the Cortex-A725) of the NVIDIA GB10, at 4096 bytes and at 87360 bytes. On the
// slower core the four vectors stayed within 2.5 percent of the widest setting at every size. At
// 4096 bytes the four vectors ran 17 to 20 percent ahead of the narrowest of them, where the unroll
// is what carries the call. XOR_FAMILIES holds the numbers beside the setting. Four vectors also
// make the group the unit of a shard of both Leopard codecs. A call over a whole chunk of a shard
// therefore leaves no byte to that loop at all.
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
