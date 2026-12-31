//go:build !noasm && !nogen && !nopshufb && gc && !linux

package reedsolomon

// detectCPU adds no set where there is no auxiliary vector to read. The kernels of the nosha3 table then run.
func detectCPU() isaMask { return 0 }
