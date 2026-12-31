package reedsolomon

// The options that switch an instruction set off, for tests and benchmarks or to avoid a CPU problem. The next best
// kernels then run, and at the end the Go code. Passing true allows the instruction set again. It never makes the
// package run an instruction that the CPU lacks. An option for another architecture does nothing.

// isaMask is a set of instruction sets, one bit each.
type isaMask uint32

const (
	// No kernel depends on SSE2 or SSSE3 alone. The two bits exist only for the options of upstream.
	isaSSE2 isaMask = 1 << iota
	isaSSSE3
	isaAVX2
	// isaAVX512 stands for AVX-512 F, BW and VL, and BMI1 and BMI2.
	isaAVX512
	// isaGFNI512 stands for GFNI on 512-bit registers, and AVX-512 DQ.
	isaGFNI512
	// isaGFNI256 stands for GFNI on 256-bit registers.
	isaGFNI256
	isaNEON
	// isaSVE stands for SVE with registers of exactly 256 bits.
	isaSVE
	// isaSHA3 stands for the arm64 instruction that XORs three registers. No option names it.
	isaSHA3
)

// runs reports whether cpu holds every instruction set of needs.
func (cpu isaMask) runs(needs isaMask) bool { return needs&^cpu == 0 }

func allowISA(set isaMask, allowed bool) Option {
	return func(c *config) {
		c.isaOff |= set
		if allowed {
			c.isaOff &^= set
		}
	}
}

// WithSSE2 has no effect. It exists for programs that were written for upstream.
func WithSSE2(enabled bool) Option { return allowISA(isaSSE2, enabled) }

// WithSSSE3 has no effect. It exists for programs that were written for upstream.
func WithSSSE3(enabled bool) Option { return allowISA(isaSSSE3, enabled) }

// WithAVX2 allows or forbids AVX2. Every kernel for x86-64 needs AVX2, so WithAVX2(false) leaves only the Go code.
func WithAVX2(enabled bool) Option { return allowISA(isaAVX2, enabled) }

// WithAVX512 allows or forbids AVX-512, also together with GFNI.
func WithAVX512(enabled bool) Option { return allowISA(isaAVX512, enabled) }

// WithGFNI allows or forbids GFNI on 512-bit registers. [WithAVXGFNI] does the same for 256-bit registers.
func WithGFNI(enabled bool) Option { return allowISA(isaGFNI512, enabled) }

// WithAVXGFNI allows or forbids GFNI on 256-bit registers. [WithGFNI] does the same for 512-bit registers.
func WithAVXGFNI(enabled bool) Option { return allowISA(isaGFNI256, enabled) }

// WithNEON allows or forbids NEON. Every kernel for arm64 needs it, so WithNEON(false) leaves only the Go code, except for
// the XOR of two buffers.
func WithNEON(enabled bool) Option { return allowISA(isaNEON, enabled) }

// WithSVE allows or forbids SVE. The SVE kernels run only on a CPU with registers of 256 bits.
func WithSVE(enabled bool) Option { return allowISA(isaSVE, enabled) }
