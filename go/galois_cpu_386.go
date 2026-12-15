//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The CPUID instruction of a 386 program. The x86 probe of the caches and the cores reads its four
// numbers from this instruction. The 386 therefore needs the instruction of its own, even though
// none of the generated kernels of the package run on a 386.
//
// The 386 probe asks for leaves only. The amd64 detection of the instruction sets reads the register
// state of XGETBV too, and the 386 probe never reads that register. This file therefore declares
// [cpuID] alone and no read of XGETBV.

// cpuID runs CPUID with EAX set to leaf and ECX set to sub and returns the four registers.
// galois_cpu_386.s defines it.
func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
