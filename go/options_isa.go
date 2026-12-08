package reedsolomon

// The options that name an instruction set. A codec codes with the first dispatch table of its
// architecture that the CPU serves and that no option took away; the portable kernel of kernel.go
// codes where none is left.
//
// Two rules hold for all eight options:
//
//   - An option set to false removes every dispatch table whose kernels are built with that
//     instruction set, so [New] picks the next table, down to the portable tableKernel. A table
//     stays a candidate only where none of the instruction sets it is built with is taken away.
//   - An option set to true leaves the instruction set allowed. It never makes this package run an
//     instruction the CPU lacks: the readiness of a table asks the CPU for every feature its
//     kernels are built with, and a table that asks for a feature the CPU does not report is not a
//     candidate whatever the options say.
//
// An option that names an instruction set of another architecture is accepted and ignored, because
// no table of this architecture is built with it. The same goes for an instruction set no kernel of
// this package is built with at all: SSE2 and SSSE3, which the generated kernels of no target
// here need, and SVE, for which this package holds no target.
//
// The last option that names one instruction set decides that instruction set, whichever order the
// options came in. Two codecs of the same shape may run different tables, because the choice is
// per codec: [New] reads the mask of its own [config] and the codec holds the kernel it picked.

// isaMask is the set of instruction sets that an option took away from a codec. One bit stands for
// one instruction set, and a bit is set where the matching option was last called with false. The
// zero value takes nothing away, which is the state of a codec built without any of these options.
type isaMask uint32

// The bit of every instruction set an option names. The tables of the two dispatch files name the
// sets their kernels are built with, and a table is a candidate for a codec only where the mask of
// that codec sets none of its bits.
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
	// isaNEON is the Advanced SIMD of arm64, which the kernels of both arm64 tables multiply with.
	isaNEON
	// isaSVE is the scalable vector extension of arm64. This package holds no SVE target, so no
	// table names this bit.
	isaSVE
)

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
// allowed, the bit is cleared again, so a table built with that set stays a candidate for the CPU;
// disabled takes the set away by setting the bit.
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
// No kernel of this package is built for SSE2 alone: the generated kernels all need at least AVX2,
// and the portable kernel needs nothing beyond the base of the architecture. The option is
// therefore accepted and changes nothing, on any architecture.
func WithSSE2(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaSSE2, enabled)
	}
}

// WithSSSE3 allows to disable SSSE3 instructions on x86-64, where the setting of a codec follows the
// last call of this option. Enabling has no effect on a CPU that does not report SSSE3, because the
// readiness of a table asks the CPU for every feature its kernels are built with.
//
// No kernel of this package is built with SSSE3: the two GFNI tables multiply with the affine
// transform of GFNI and the tables of AVX2 and of NEON multiply with a nibble shuffle of their own
// target, so the option is accepted and changes nothing, on any architecture.
func WithSSSE3(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaSSSE3, enabled)
	}
}

// WithAVX2 allows to disable AVX2 instructions on x86-64, where the setting of a codec follows the
// last call of this option. Enabling has no effect on a CPU that does not report AVX2, because the
// readiness of a table asks the CPU for every feature its kernels are built with.
//
// Disabled, it takes every kernel of this package away from a codec of x86-64: the four tables of
// that architecture all multiply on the AVX register file that AVX2 brings, so [New] reaches the
// portable kernel. This is the strongest of the four amd64 options, and it is why the two tables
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
// Disabled, it takes away the two tables of that width: the table of AVX-512 without GFNI and the
// table of GFNI on the 512-bit registers, which are built with AVX-512 too. The two tables of the
// 256-bit registers stay candidates, which is what leaves the tables of GFNI with AVX2 and of AVX2
// behind the option.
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
// Disabled, it takes away the widest table, the one that multiplies with the affine transform of
// GFNI on the 512-bit registers. The table of GFNI on the 256-bit registers keeps its own option,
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
// Disabled, it takes away the table that multiplies with the affine transform of GFNI on the 256-bit
// registers. The table of the 512-bit registers keeps its own option, [WithGFNI], so disabling GFNI
// here leaves that table a candidate.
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
// Disabled, it takes both tables of arm64 away from a codec, because the kernels of both multiply
// with the vector registers of Advanced SIMD, so [New] reaches the portable kernel. The two tables
// differ in the ternary XOR of the SHA3 extension, which no option names: the CPU decides between
// them, as [New] always has.
func WithNEON(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaNEON, enabled)
	}
}

// WithSVE allows to disable the scalable vector extension of arm64, where the setting of a codec
// follows the last call of this option. Enabling it never makes this package run an SVE instruction:
// this package holds no SVE target, so no dispatch table is built with that extension and no kernel
// of the package runs one. The option is accepted and changes nothing.
func WithSVE(enabled bool) Option {
	return func(c *config) {
		c.isaOff.enable(isaSVE, enabled)
	}
}
