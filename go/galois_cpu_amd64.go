//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

// cpuISA is the set of instruction sets that the kernels of this package may run on this machine.
//
// A set counts only where the CPU reports it and the operating system keeps the register state it needs. A
// kernel that runs an instruction whose state the operating system neither saves nor restores corrupts the
// program the kernel runs in.
//
//   - isaAVX2 is AVX2 with the AVX register state.
//   - isaGFNI256 is GFNI on top of it.
//   - isaAVX512 is AVX-512 F, BW and VL and the two scalar bit-manipulation sets, with the AVX-512 state.
//   - isaGFNI512 is GFNI and AVX-512 DQ on top of isaAVX512.
var cpuISA = detectCPU()

// The feature bits of CPUID and the register-state bits of XCR0 that the detection asks for.
const (
	// cpuLeafFeatures is the structured feature leaf.
	cpuLeafFeatures = 7

	// cpuHintVector is the AVX and the OSXSAVE bit of ECX of cpuidLeafHints. OSXSAVE says that XGETBV may run.
	cpuHintVector = 1<<28 | 1<<27

	// The bits of EBX of cpuLeafFeatures. cpuFeature512Gate is AVX-512 F, BW and VL with the scalar sets BMI1
	// and BMI2, which the masked tails of the AVX-512 kernels run.
	cpuFeatureAVX2    = 1 << 5
	cpuFeature512DQ   = 1 << 17
	cpuFeature512Gate = 1<<16 | 1<<30 | 1<<31 | 1<<3 | 1<<8

	// cpuFeatureGFNI is the GFNI bit of ECX of cpuLeafFeatures.
	cpuFeatureGFNI = 1 << 8

	// xcrAVX says that the operating system keeps the 256-bit registers, and xcrAVX512 that it also keeps the
	// mask registers and the 512-bit registers.
	xcrAVX    = 1<<1 | 1<<2
	xcrAVX512 = xcrAVX | 1<<5 | 1<<6 | 1<<7
)

// detectCPU answers cpuISA. A CPU that stops the detection early leaves no table for the dispatch to pick.
func detectCPU() (cpu isaMask) {
	maxLeaf, _, _, _ := cpuID(cpuidLeafMax, 0)
	_, _, hints, _ := cpuID(cpuidLeafHints, 0)
	if maxLeaf < cpuLeafFeatures || hints&cpuHintVector != cpuHintVector {
		return 0
	}
	state, _ := readXCR0(0)
	_, ebx, ecx, _ := cpuID(cpuLeafFeatures, 0)
	if state&xcrAVX != xcrAVX || ebx&cpuFeatureAVX2 == 0 {
		return 0
	}
	cpu = isaAVX2
	gfni := ecx&cpuFeatureGFNI != 0
	if gfni {
		cpu |= isaGFNI256
	}
	// macOS enables the AVX-512 state lazily, so XCR0 can lack its bits on a CPU that reports AVX-512.
	if ebx&cpuFeature512Gate == cpuFeature512Gate && state&xcrAVX512 == xcrAVX512 {
		cpu |= isaAVX512
		if gfni && ebx&cpuFeature512DQ != 0 {
			cpu |= isaGFNI512
		}
	}
	return cpu
}

// cpuID runs CPUID with EAX set to leaf and ECX set to sub and returns the four registers.
// galois_cpu_amd64.s defines it.
func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)

// readXCR0 runs XGETBV on the control register of the given index and returns its two halves. Register 0 lists the
// register state the operating system keeps across a task switch. Only a CPU that reports OSXSAVE may run it.
// galois_cpu_amd64.s defines it.
func readXCR0(index uint32) (low, high uint32)
