//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The CPU features that the four generated dispatch tables of amd64 are built with. init below runs
// the detection once at package start, and the dispatch reads the four plain variables back.
//
// A table runs only where the CPU reports the features of its kernels and the operating system keeps
// the register state those features need. A CPU bit without its operating system state does not count.
// A kernel that runs an instruction whose state the operating system neither saves nor restores
// corrupts the program the kernel runs in.

var (
	// cpuAvx2 is true where the CPU has AVX2 and the operating system keeps the AVX register state,
	// which the vector registers of the target need.
	cpuAvx2 bool

	// cpuGfni256 is true where the CPU has GFNI on top of cpuAvx2, so that the affine transform of
	// the multiply runs on the 256-bit registers.
	cpuGfni256 bool

	// cpuAvx512BW is true where the CPU has AVX-512 F, BW and VL and the two scalar bit-manipulation
	// sets. The check also requires that the operating system keeps the AVX-512 register state on top of
	// cpuAvx2.
	cpuAvx512BW bool

	// cpuGfni512 is true where the CPU has GFNI on top of the AVX-512 of cpuAvx512BW, with AVX-512
	// DQ too, which is what the kernels of the widest target read.
	cpuGfni512 bool
)

func init() { detectCPU() }

// The CPUID leaves, the feature bits inside them, and the register-state bits the detection of the
// four tables asks for.
const (
	// cpuLeafVendor is the leaf that reports the largest leaf CPUID answers.
	cpuLeafVendor = 0

	// cpuLeafHints is the leaf with the feature bits of the base instruction set.
	cpuLeafHints = 1

	// cpuLeafFeatures is the structured feature leaf, whose subleaf 0 holds the bits below.
	cpuLeafFeatures = 7

	// cpuHintOSXSAVE is the bit of leaf 1 ECX that says XGETBV may run, which every read of the
	// operating system state is gated on.
	cpuHintOSXSAVE = 1 << 27

	// cpuHintAVX is the bit of leaf 1 ECX that reports the AVX instructions, whose registers the
	// operating system must keep for every one of the four tables.
	cpuHintAVX = 1 << 28

	// cpuFeatureAVX2 is the AVX2 bit of the structured feature leaf.
	cpuFeatureAVX2 = 1 << 5

	// cpuFeature512F is the AVX-512 foundation bit.
	cpuFeature512F = 1 << 16

	// cpuFeature512DQ is the AVX-512 bit for the doubleword and quadword forms.
	cpuFeature512DQ = 1 << 17

	// cpuFeature512BW is the AVX-512 bit for the byte and word forms.
	cpuFeature512BW = 1 << 30

	// cpuFeature512VL is the AVX-512 bit for the forms on 128-bit and 256-bit vectors.
	cpuFeature512VL = 1 << 31

	// cpuFeatureGFNI is the GFNI bit of the structured feature leaf, which covers both the 256-bit
	// and the 512-bit form of the affine transform.
	cpuFeatureGFNI = 1 << 8

	// cpuFeatureBMI1 is the bit 3 of EBX of the structured feature leaf: the first set of scalar bit
	// manipulation, whose forms a scalar tail of a kernel runs.
	cpuFeatureBMI1 = 1 << 3

	// cpuFeatureBMI2 is the bit 8 of EBX of the structured feature leaf: the second set of scalar bit
	// manipulation, whose forms the same tails run. The bit shares its number with cpuFeatureGFNI,
	// which sits in ECX of the same leaf.
	cpuFeatureBMI2 = 1 << 8

	// xcrAVX is the pair of bits of XCR0 that says the operating system keeps the upper halves of
	// the vector registers.
	xcrAVX = 1<<1 | 1<<2

	// xcrAVX512 is the triple of bits of XCR0 that says the operating system keeps the mask
	// registers and the upper halves of the wide vector registers.
	xcrAVX512 = 1<<5 | 1<<6 | 1<<7

	// cpuHintVector is the pair of bits of leaf 1 ECX that every table asks for: the AVX instructions
	// and OSXSAVE. The OSXSAVE bit is what makes the read of the register state below legal.
	cpuHintVector = cpuHintAVX | cpuHintOSXSAVE

	// cpuFeature512Gate is the feature set that the two tables of that width ask the CPU for: the
	// AVX-512 triple and the two scalar bit-manipulation sets. The masked tails of those tables run the
	// scalar sets. The table with GFNI answers with DQ on top of it.
	cpuFeature512Gate = cpuFeature512F | cpuFeature512BW | cpuFeature512VL |
		cpuFeatureBMI1 | cpuFeatureBMI2

	// xcrVector is the register state that an AVX-512 kernel needs: the vector state of every table,
	// and the AVX-512 state on top of it.
	xcrVector = xcrAVX | xcrAVX512
)

// detectCPU fills the four feature variables of this file. Every one of them starts false, so a CPU
// that stops the detection early leaves no table for the dispatch to pick.
func detectCPU() {
	if max, _, _, _ := cpuID(cpuLeafVendor, 0); max < cpuLeafFeatures {
		return
	}
	// The vector registers of every table are the AVX ones, and XGETBV only runs where the
	// operating system advertises it with OSXSAVE.
	_, _, hints, _ := cpuID(cpuLeafHints, 0)
	if hints&cpuHintVector != cpuHintVector {
		return
	}
	state := xcr0State()
	if state&xcrAVX != xcrAVX {
		return
	}
	_, ebx, ecx, _ := cpuID(cpuLeafFeatures, 0)
	cpuAvx2 = ebx&cpuFeatureAVX2 != 0
	if !cpuAvx2 {
		return
	}
	gfni := ecx&cpuFeatureGFNI != 0
	cpuGfni256 = gfni
	// The two AVX-512 tables ask for their features of the CPU and for the register state of the
	// operating system. macOS enables that state lazily, so XCR0 can lack the AVX-512 bits on a CPU
	// that reports AVX-512. The check below then leaves both AVX-512 tables out. An encoder then runs
	// one of the tables that need no AVX-512 state.
	if ebx&cpuFeature512Gate != cpuFeature512Gate {
		return
	}
	if state&xcrVector != xcrVector {
		return
	}
	cpuAvx512BW = true
	cpuGfni512 = gfni && ebx&cpuFeature512DQ != 0
}

// cpuID runs CPUID with EAX set to leaf and ECX set to sub and returns the four registers.
// galois_cpu_amd64.s defines it.
func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)

// xcr0State is the low half of the control register XCR0, which lists the register state the
// operating system keeps across a task switch. The caller runs it only where CPUID reported OSXSAVE.
func xcr0State() uint32 {
	low, _ := readXCR0(0)
	return low
}

// readXCR0 runs XGETBV on the control register of the given index and returns its two halves.
// galois_cpu_amd64.s defines it.
func readXCR0(index uint32) (low, high uint32)
