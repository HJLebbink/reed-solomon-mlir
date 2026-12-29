//go:build !appengine && !noasm && !nogen && !nopshufb && gc && !linux

package reedsolomon

// The stand-in for the read of the CPU features where there is no auxiliary vector to read: every
// operating system but Linux. An arm64 program of such a system runs the dispatch table without SHA3,
// whose kernels hold plain XORs and need no feature beyond Advanced SIMD. Nothing here asks the
// operating system about the CPU, so an encoder never runs an instruction the CPU may not have.

// detectCPU leaves cpuSHA3 and cpuSVE256 false, which is the state the variables start in.
func detectCPU() {}
