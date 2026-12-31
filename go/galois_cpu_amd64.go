//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

// cpuISA holds the instruction sets that a kernel may use on this machine.
var cpuISA = detectCPU()

const (
	// cpuLeafFeatures is the CPUID leaf with the features below.
	cpuLeafFeatures = 7

	// cpuHintVector is AVX and OSXSAVE, in ECX of cpuidLeafHints. XGETBV faults without OSXSAVE.
	cpuHintVector = 1<<28 | 1<<27

	// These bits are in EBX. The gate is AVX-512 F, BW and VL, and BMI1 and BMI2, which the masked kernels use.
	cpuFeatureAVX2    = 1 << 5
	cpuFeature512DQ   = 1 << 17
	cpuFeature512Gate = 1<<16 | 1<<30 | 1<<31 | 1<<3 | 1<<8

	// This bit is in ECX.
	cpuFeatureGFNI = 1 << 8

	// The bits of XCR0 for the 256-bit registers, and those for the 512-bit and the mask registers.
	xcrAVX    = 1<<1 | 1<<2
	xcrAVX512 = xcrAVX | 1<<5 | 1<<6 | 1<<7
)

// detectCPU asks the CPU for its features and the operating system for the registers that it saves. A kernel that uses
// a register which the system does not save would corrupt other programs.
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
	// On macOS, these bits of XCR0 can be missing although the CPU has AVX-512. The package then uses the kernels for
	// 256 bits.
	if ebx&cpuFeature512Gate == cpuFeature512Gate && state&xcrAVX512 == xcrAVX512 {
		cpu |= isaAVX512
		if gfni && ebx&cpuFeature512DQ != 0 {
			cpu |= isaGFNI512
		}
	}
	return cpu
}

// cpuID runs CPUID with leaf in EAX and sub in ECX.
func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)

// readXCR0 runs XGETBV. The caller has checked OSXSAVE.
func readXCR0(index uint32) (low, high uint32)
