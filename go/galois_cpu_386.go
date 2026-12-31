//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The generated kernels do not run on a 386, but the probe of its caches and cores reads CPUID too.

// cpuID runs CPUID with EAX set to leaf and ECX set to sub and returns the four registers.
// galois_cpu_386.s defines it.
func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
