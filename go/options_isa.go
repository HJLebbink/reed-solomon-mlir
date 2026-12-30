package reedsolomon

// The options that name an instruction set. A codec codes with the first dispatch table of its
// architecture that the CPU serves and that no option took away. The portable kernel of kernel.go codes
// where no table is left.
//
// Two rules hold for all eight options.
//
//   - An option set to false removes every dispatch table that is built with that instruction set.
//     [New] then picks the next table, down to the portable tableKernel. A table stays a candidate
//     only where none of the instruction sets it is built with is taken away.
//   - An option set to true leaves the instruction set allowed. The option never makes this package
//     run an instruction the CPU lacks. The readiness of a table asks the CPU for every feature the
//     kernels of the table are built with. A table that asks for a feature the CPU does not report is
//     not a candidate whatever the options say.
//
// An option that names an instruction set of another architecture is accepted and ignored, because no
// table of this architecture is built with it. The same goes for an instruction set no kernel of this
// package is built with at all, which are SSE2 and SSSE3.
//
// The last option that names one instruction set decides that instruction set, whichever order the
// options came in. Two codecs of the same shape may run different tables, because the choice of a table
// is per codec. [New] reads the mask of its own [config], and the codec holds the kernel [New] picked.

// isaMask is the set of instruction sets that an option took away from a codec. One bit stands for
// one instruction set, and a bit is set where the matching option was last called with false. The
// zero value takes nothing away, which is the state of a codec built without any of these options.
type isaMask uint32

// The bit of every instruction set an option names. The tables of the two dispatch files name the sets
// the kernels of the tables are built with. A table is a candidate for a codec only where the mask of
// that codec sets none of those bits.
const (
	// isaSSE2 is SSE2, the vector base of x86-64. No kernel of this package is built for SSE2
	// alone, so no table names this bit.
	isaSSE2 isaMask = 1 << iota
	// isaSSSE3 is SSSE3, whose shuffle answers a nibble table lookup. The generated kernels of
	// this package multiply with the affine transform of GFNI or with the nibble shuffles of AVX2
	// and NEON, so no table names this bit.
	isaSSSE3
	// isaAVX2 is AVX2, the 256-bit vector base of the four amd64 tables. Every kernel of those
	// tables multiplies on the AVX register file that AVX2 brings, so all four name this bit.
	isaAVX2
	// isaAVX512 is the AVX-512 foundation with its byte and word forms and its narrow forms, which
	// is what the two tables of that width need on top of AVX2.
	isaAVX512
	// isaGFNI512 is the affine transform of GFNI on the 512-bit registers, which the widest table
	// multiplies with.
	isaGFNI512
	// isaGFNI256 is the affine transform of GFNI on the 256-bit registers, which the table of that
	// width multiplies with.
	isaGFNI256
	// isaNEON is the Advanced SIMD of arm64, which every arm64 table holds kernels of.
	isaNEON
	// isaSVE is the scalable vector extension of arm64, which the sve256 table multiplies with.
	isaSVE
	// isaSHA3 is the ternary XOR of the SHA3 extension of arm64. No option names it, so only the CPU decides.
	isaSHA3
)

// runs reports whether the instruction sets of cpu hold every set that a table or a kernel needs.
func (cpu isaMask) runs(needs isaMask) bool { return needs&^cpu == 0 }

// Each constant below names the instruction sets that the kernels of one amd64 target are built with.
// Every table of kernels of that target names this constant. A change to what a target needs is then
// one edit here.
const (
	// isaTargetAvx2 is the target of the 256-bit registers without GFNI.
	isaTargetAvx2 = isaAVX2
	// isaTargetAvx512 is the target of the 512-bit registers without GFNI.
	isaTargetAvx512 = isaAVX512 | isaAVX2
	// isaTargetGfni256 is the target of the affine transform of GFNI on the 256-bit registers.
	isaTargetGfni256 = isaGFNI256 | isaAVX2
	// isaTargetGfni512 is the target of the affine transform of GFNI on the 512-bit registers.
	isaTargetGfni512 = isaGFNI512 | isaAVX512 | isaAVX2
)

// enable records what one option asked for one instruction set. Where the option asked for the set,
// enable clears the bit again, so a table built with that set stays a candidate for the CPU. Where the
// option disabled the set, enable takes the set away by setting the bit.
func (m *isaMask) enable(bit isaMask, allowed bool) {
	if allowed {
		*m &^= bit
		return
	}
	*m |= bit
}

// WithSSE2 allows to disable SSE2 instructions on x86-64, where the setting of a codec follows the
// last call of this option. Enabling has no effect on a CPU that does not report SSE2, because the
// readiness of a table asks the CPU for every feature its kernels are built with.
//
// No kernel of this package is built for SSE2 alone. The generated kernels all need at least AVX2, and
// the portable kernel needs nothing beyond the base of the architecture. The option is therefore
// accepted and changes nothing, on any architecture.
func WithSSE2(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaSSE2, enabled)
	}
}

// WithSSSE3 allows to disable SSSE3 instructions on x86-64, where the setting of a codec follows the
// last call of this option. Enabling has no effect on a CPU that does not report SSSE3, because the
// readiness of a table asks the CPU for every feature its kernels are built with.
//
// No kernel of this package is built with SSSE3. The two GFNI tables multiply with the affine transform
// of GFNI. The tables of AVX2 and of NEON multiply with a nibble shuffle of their own target. The
// option is therefore accepted and changes nothing, on any architecture.
func WithSSSE3(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaSSSE3, enabled)
	}
}

// WithAVX2 allows to disable AVX2 instructions on x86-64, where the setting of a codec follows the
// last call of this option. Enabling has no effect on a CPU that does not report AVX2, because the
// readiness of a table asks the CPU for every feature its kernels are built with.
//
// Disabled, the option takes every kernel of this package away from a codec of x86-64. The four tables
// of that architecture all multiply on the AVX register file that AVX2 brings, so [New] reaches the
// portable kernel. The option is the strongest of the four amd64 options. That is why the two tables
// with GFNI name the AVX2 bit beside their own.
func WithAVX2(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaAVX2, enabled)
	}
}

// WithAVX512 allows to disable the AVX-512 instructions of x86-64, where the setting of a codec
// follows the last call of this option. Enabling has no effect on a CPU, or under an operating
// system, that does not keep the AVX-512 register state, because the readiness of a table asks for
// that state.
//
// Disabled, the option takes away the two tables of that width. Those are the table of AVX-512 without
// GFNI and the table of GFNI on the 512-bit registers, which are built with AVX-512 too. The two tables
// of the 256-bit registers stay candidates. That is what leaves the tables of GFNI with AVX2 and of
// AVX2 behind the option.
func WithAVX512(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaAVX512, enabled)
	}
}

// WithGFNI allows to disable the GFNI instructions of the 512-bit registers of x86-64, where the
// setting of a codec follows the last call of this option. Enabling has no effect on a CPU that
// does not report GFNI, because the readiness of a table asks the CPU for every feature its kernels
// are built with.
//
// Disabled, the option takes away the widest table, the one that multiplies with the affine transform
// of GFNI on the 512-bit registers. The table of GFNI on the 256-bit registers keeps its own option,
// [WithAVXGFNI], so disabling GFNI here leaves that table a candidate.
func WithGFNI(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaGFNI512, enabled)
	}
}

// WithAVXGFNI allows to disable the GFNI instructions of the 256-bit registers of x86-64, where the
// setting of a codec follows the last call of this option. Enabling has no effect on a CPU that does
// not report GFNI, because the readiness of a table asks the CPU for every feature its kernels are
// built with.
//
// Disabled, the option takes away the table that multiplies with the affine transform of GFNI on the
// 256-bit registers. The table of the 512-bit registers keeps its own option, [WithGFNI], so disabling
// GFNI here leaves that table a candidate.
func WithAVXGFNI(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaGFNI256, enabled)
	}
}

// WithNEON allows to disable the Advanced SIMD instructions of arm64, where the setting of a codec
// follows the last call of this option. Enabling has no effect on a CPU that does not report
// Advanced SIMD, because the readiness of a table asks the CPU for every feature its kernels are
// built with.
//
// Disabled, the option takes every table of arm64 away from a codec, because each of them holds kernels
// that multiply with the vector registers of Advanced SIMD. [New] then reaches the portable kernel. The
// two tables without SVE kernels differ in the ternary XOR of the SHA3 extension, which no option names.
// The CPU decides between those two, as [New] always has.
func WithNEON(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaNEON, enabled)
	}
}

// WithSVE allows to disable the scalable vector extension of arm64, where the setting of a codec
// follows the last call of this option. Enabling has no effect on a CPU whose SVE registers do not hold
// exactly 256 bits, because the SVE kernels of this package are built for that length.
//
// Disabled, the option takes the sve256 table away from a codec. [New] then moves on to the NEON tables.
func WithSVE(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaSVE, enabled)
	}
}
