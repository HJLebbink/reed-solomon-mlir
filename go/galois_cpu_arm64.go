//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

// cpuISA is the set of instruction sets that the kernels of this package may run on this machine. Advanced SIMD is
// part of every arm64 CPU that the Go compiler runs on. detectCPU adds the sets that only some CPUs have, and it
// adds none where it cannot reach an answer.
//
//   - isaSHA3 is the SHA3 extension, whose ternary XOR would fault on a CPU without it.
//   - isaSVE is SVE with registers of exactly 256 bits. The SVE kernels step 32 bytes per register, so on
//     registers of another length they would code wrong bytes without a fault.
var cpuISA = isaNEON | detectCPU()
