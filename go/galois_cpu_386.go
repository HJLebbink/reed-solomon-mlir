//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

// There are no kernels for 386. Only [probeTopology] needs CPUID.

// cpuID runs CPUID with leaf in EAX and sub in ECX.
func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
