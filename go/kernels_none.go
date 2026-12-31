//go:build !(amd64 || arm64) || noasm || nogen || nopshufb || !gc

package reedsolomon

// An empty list of tables sends every call to the Go code.
var (
	cpuISA          isaMask
	gf256Dispatches []gf256Dispatch
)
