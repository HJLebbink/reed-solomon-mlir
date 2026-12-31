//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

// cpuISA holds the instruction sets that a kernel may use on this machine. NEON is part of every arm64 CPU.
var cpuISA = isaNEON | detectCPU()
