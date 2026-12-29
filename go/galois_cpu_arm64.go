//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The CPU features the three generated dispatch tables of arm64 are built with. init below runs the
// detection once at package start, and the dispatch reads the variables back.
//
// Advanced SIMD is part of every arm64 CPU that the Go compiler runs on. The table of the kernels
// without the SHA3 extension therefore needs no check of the CPU, and it always runs. The other two
// tables ask for a feature. A kernel that ran eor3 on a CPU without the SHA3 extension would fault, and
// so would an SVE kernel on a CPU without SVE.
//
// Where the detection cannot reach an answer, both variables stay false, which is the safe side. The
// encoder then runs the table whose kernels hold plain XORs. Every Advanced SIMD CPU runs a plain
// XOR.

// cpuSHA3 is true where the CPU has the SHA3 extension, which is what lets a kernel use its
// ternary XOR in one instruction.
var cpuSHA3 bool

// cpuSVE256 is true where the CPU has the SHA3 extension and SVE registers of exactly 256 bits. The
// kernels of the sve256 table step 32 bytes per register. On registers of another length they would code
// wrong bytes without a fault, so the length is part of the check. The rows of the table also name NEON
// kernels that hold the ternary XOR of SHA3.
var cpuSVE256 bool

func init() { detectCPU() }
