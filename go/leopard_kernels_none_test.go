//go:build !(amd64 || arm64) || noasm || nogen || nopshufb || !gc

package reedsolomon

// leoExpectedSet answers the empty name. This build installs no set of kernels, so every Leopard codec
// multiplies with the Go loops, whatever the instruction set options named.
func leoExpectedSet(isaMask) string { return "" }
