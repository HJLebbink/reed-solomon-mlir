//go:build !(amd64 || arm64) || noasm || nogen || nopshufb || !gc

package reedsolomon

// The generated kernels are not built on an architecture that this package holds no kernels for, or in a build that
// turns the assembly off. The list of the tables is then empty, so every call runs the Go loops.
var (
	cpuISA          isaMask
	gf256Dispatches []gf256Dispatch
)
