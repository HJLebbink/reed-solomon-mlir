//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The CPUID instruction of a 386 program. The instruction is the one that the x86 probe of the caches
// and the cores reads its four numbers from, so this architecture needs the instruction of its own even
// though none of the generated kernels of the package run on it.
//
// The 386 probe asks for leaves only, never for the register state that the amd64 detection of the
// instruction sets asks for, so this file declares [cpuID] alone and no read of XGETBV.

// cpuID runs CPUID with EAX set to leaf and ECX set to sub and returns the four registers.
// galois_cpu_386.s defines it.
func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
