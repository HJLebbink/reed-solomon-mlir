//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The CPU features the two generated dispatch tables of arm64 are built with. init below runs the
// detection once at package start, and the dispatch reads the variables back.
//
// Advanced SIMD is part of every arm64 CPU that the Go compiler runs on, so the table of the kernels
// without the SHA3 extension needs no check of the CPU and always runs. Only its sibling, whose
// kernels hold the ternary XOR of the SHA3 extension, asks for a feature: a kernel that ran eor3 on a
// CPU without it would fault.
//
// Where the detection cannot reach the answer, it leaves cpuSHA3 false, which is the safe side: the
// encoder then runs the table whose kernels hold plain XORs, which every Advanced SIMD CPU runs.

// cpuSHA3 is true where the CPU has the SHA3 extension, which is what lets a kernel use its three-way
// XOR of three vector registers in one instruction.
var cpuSHA3 bool

func init() { detectCPU() }
