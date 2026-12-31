package reedsolomon

// The options that name an instruction set. Three rules hold for all eight.
//
//   - An option set to false takes every kernel that is built with that instruction set away from the codec.
//     [New] then picks the next dispatch table, down to the portable kernel.
//   - An option set to true leaves the instruction set allowed. It never makes this package run an
//     instruction the CPU lacks.
//   - The last option that names one instruction set decides that instruction set.
//
// An option is accepted and ignored where no kernel of this architecture is built with its instruction set.

// isaMask is a set of instruction sets, one bit each. The options of a codec collect the sets they take away,
// and cpuISA holds the sets this machine runs.
type isaMask uint32

const (
	// isaSSE2 and isaSSSE3 stand for two options of the API. No kernel of this package needs only them, so no
	// table names these bits.
	isaSSE2 isaMask = 1 << iota
	isaSSSE3
	// isaAVX2 is AVX2, which every kernel of amd64 is built with.
	isaAVX2
	// isaAVX512 is the AVX-512 foundation with its byte and word forms and its narrow forms.
	isaAVX512
	// isaGFNI512 is the affine transform of GFNI on the 512-bit registers.
	isaGFNI512
	// isaGFNI256 is the affine transform of GFNI on the 256-bit registers.
	isaGFNI256
	// isaNEON is the Advanced SIMD of arm64, which every arm64 table holds kernels of.
	isaNEON
	// isaSVE is the scalable vector extension of arm64 with registers of 256 bits.
	isaSVE
	// isaSHA3 is the ternary XOR of the SHA3 extension of arm64. No option names it, so only the CPU decides.
	isaSHA3
)

// runs reports whether the instruction sets of cpu hold every set that a table or a kernel needs.
func (cpu isaMask) runs(needs isaMask) bool { return needs&^cpu == 0 }

// allowISA is the option that allows an instruction set or takes it away.
func allowISA(set isaMask, allowed bool) Option {
	return func(c *config) {
		c.isaOff |= set
		if allowed {
			c.isaOff &^= set
		}
	}
}

// WithSSE2 allows or takes away the SSE2 instructions of x86-64. No kernel of this package is built for SSE2
// alone, so the option is accepted and changes nothing.
func WithSSE2(enabled bool) Option { return allowISA(isaSSE2, enabled) }

// WithSSSE3 allows or takes away the SSSE3 instructions of x86-64. No kernel of this package is built with
// SSSE3, so the option is accepted and changes nothing.
func WithSSSE3(enabled bool) Option { return allowISA(isaSSSE3, enabled) }

// WithAVX2 allows or takes away the AVX2 instructions of x86-64. Disabled, the option takes every kernel of
// x86-64 away from the codec, because each of them multiplies on the AVX registers.
func WithAVX2(enabled bool) Option { return allowISA(isaAVX2, enabled) }

// WithAVX512 allows or takes away the AVX-512 instructions of x86-64. Disabled, the option takes away the two
// tables of the 512-bit registers, with GFNI and without.
func WithAVX512(enabled bool) Option { return allowISA(isaAVX512, enabled) }

// WithGFNI allows or takes away the GFNI instructions on the 512-bit registers of x86-64. The GFNI
// instructions on the 256-bit registers have their own option, [WithAVXGFNI].
func WithGFNI(enabled bool) Option { return allowISA(isaGFNI512, enabled) }

// WithAVXGFNI allows or takes away the GFNI instructions on the 256-bit registers of x86-64. The GFNI
// instructions on the 512-bit registers have their own option, [WithGFNI].
func WithAVXGFNI(enabled bool) Option { return allowISA(isaGFNI256, enabled) }

// WithNEON allows or takes away the Advanced SIMD instructions of arm64. Disabled, the option takes every
// dispatch table of arm64 away from the matrix codec. The Leopard codecs of arm64 keep their kernels.
func WithNEON(enabled bool) Option { return allowISA(isaNEON, enabled) }

// WithSVE allows or takes away the scalable vector extension of arm64. The SVE kernels of this package are
// built for registers of exactly 256 bits, and run on no other CPU.
func WithSVE(enabled bool) Option { return allowISA(isaSVE, enabled) }
