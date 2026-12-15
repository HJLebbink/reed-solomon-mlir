//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The CPU features the two generated dispatch tables of arm64 are built with. init below runs the
// detection once at package start, and the dispatch reads the variables back.
//
// Advanced SIMD is part of every arm64 CPU that the Go compiler runs on. The table of the kernels
// without the SHA3 extension therefore needs no check of the CPU, and it always runs. Only its
// sibling asks for a feature, because its kernels hold the ternary XOR of the SHA3 extension. A
// kernel that ran eor3 on a CPU without that extension would fault.
//
// Where the detection cannot reach an answer, cpuSHA3 stays false, which is the safe side. The
// encoder then runs the table whose kernels hold plain XORs. Every Advanced SIMD CPU runs a plain
// XOR.

// cpuSHA3 is true where the CPU has the SHA3 extension, which is what lets a kernel use its
// ternary XOR in one instruction.
var cpuSHA3 bool

func init() { detectCPU() }
