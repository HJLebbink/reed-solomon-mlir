//go:build !appengine && !noasm && !nogen && !nopshufb && gc && amd64

package reedsolomon

// The amd64 build joins and splits buffers on the vector registers of the widest instruction set the
// CPU has: the 512-bit registers of AVX-512 where the CPU has their byte and word forms, and the
// 256-bit registers of AVX2 otherwise. A binary XOR multiplies nothing, so the two kernels of a set
// read and write one data vector of their target and hold no table.
//
// The option of a set names the instruction set its kernels are built with, beside the width they need
// for it. The 256-bit set comes first, so that the set this CPU prefers is the last of the ones this
// file installs, as xorKernelOf reads it.

// xorKernelSets is the two sets, each naming the generated kernel of its width, with the form that
// adds a buffer into what it writes beside the form that writes the sum of two buffers into a third.
// One pass of a kernel of either set covers the groups its data vectors span: 128 bytes of the 256-bit
// set, four vectors, and 64 bytes of the widest set, one vector, which is the count of bytes the loop of
// xor_kernel.go is then left to finish for a buffer that ends inside a group.
//
// Both settings are the ones that ran fastest on core 2 of the ice machine, an 11th Gen Intel
// i9-11900K, over a buffer of 4096 bytes and one of 87360 bytes of either form, in the medians of five
// runs of each candidate against the loop of xor_kernel.go; the numbers are beside each setting in
// XOR_FAMILIES. Of the four settings of the 256-bit family, four vectors lost the least, 0.76 percent of
// the widest setting at 4096 bytes, where one vector lost 7.11 percent of the form that adds. Of the
// four settings of the widest family none lost more than 2 percent of any other at either size, and one
// vector lost the least of them, 1.31 percent at 87360 bytes. One vector of 64 bytes is also the unit of
// a shard of both Leopard codecs, so a call over a whole chunk of a shard leaves no byte to the loop.
var xorKernelSets = [2]xorKernelSet{
	{
		name:  "xorAvx2",
		group: 4 * 32,
		needs: isaTargetAvx2,
		into:  xorAvx2_into_32_u4,
		to:    xorAvx2_to_32_u4,
	},
	{
		name:  "xorAvx512",
		group: 1 * 64,
		needs: isaTargetAvx512,
		into:  xorAvx512_into_64_u1,
		to:    xorAvx512_to_64_u1,
	},
}

// init installs the sets this CPU runs: both sets where the CPU has AVX-512 with its byte and word
// forms, the set of the 256-bit registers where it has AVX2, and none where it has neither. The
// detection of galois_cpu_amd64.go reports the widest set only on top of the narrower one, and it
// leaves both out where the operating system keeps no AVX-512 register state.
func init() {
	if cpuAvx2 {
		xorKernelSetsOfCPU = xorKernelSets[:1]
	}
	if cpuAvx512BW {
		xorKernelSetsOfCPU = xorKernelSets[:2]
	}
}
