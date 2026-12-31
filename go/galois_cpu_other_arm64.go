//go:build !noasm && !nogen && !nopshufb && gc && !linux

package reedsolomon

// detectCPU finds nothing, because only Linux has a file that names the features. The NEON kernels without SHA3 run.
func detectCPU() isaMask { return 0 }
