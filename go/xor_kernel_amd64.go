//go:build !appengine && !noasm && !nogen && !nopshufb && gc && amd64

package reedsolomon

// The amd64 build joins and splits buffers on the vector registers of the widest instruction set the
// CPU has. The build uses the 512-bit registers of AVX-512 where the CPU has the byte and word forms
// of that set, and the 256-bit registers of AVX2 otherwise. A binary XOR multiplies nothing, so the two
// kernels of a set read and write one data vector of their target and hold no table.
//
// The option of a set names the instruction set its kernels are built with, beside the width they need
// for it. The 256-bit set comes first. The set this CPU prefers is therefore the last of the ones this
// file installs, and xorKernelOf reads the sets from the last one.

// xorKernelSets is the two sets. A set names the generated kernel of one width in the two forms of that
// kernel. One form adds a buffer into what that form writes, and the other form writes the binary XOR of
// two buffers into a third. One pass of a kernel covers the bytes that the data vectors of the kernel
// span. A pass of the 256-bit set covers 128 bytes, four data vectors, and a pass of the widest set
// covers 64 bytes, one data vector. The loop of xor_kernel.go finishes the bytes below the last whole
// group of a call.
//
// XOR_FAMILIES of the generator holds the timings that chose both settings. A group is a whole count of
// 64-byte units, so a call over a chunk of a Leopard shard leaves no byte to the loop.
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

// init installs the sets this CPU runs. The build installs both sets where the CPU has AVX-512 with the
// byte and word forms of that set. The build installs the set of the 256-bit registers where the CPU has
// AVX2, and neither set where the CPU has neither instruction set. The detection of
// galois_cpu_amd64.go reports the widest set only on top of the narrower one. The detection leaves both
// sets out where the operating system keeps no AVX-512 register state.
func init() {
	if cpuAvx2 {
		xorKernelSetsOfCPU = xorKernelSets[:1]
	}
	if cpuAvx512BW {
		xorKernelSetsOfCPU = xorKernelSets[:2]
	}
}
