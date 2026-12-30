//go:build !(amd64 && !appengine && !noasm && !nogen && !nopshufb && gc) && !(arm64 && !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc)

package reedsolomon

// leoExpectedSet answers the empty name. This build installs no set of kernels, so every Leopard codec
// multiplies with the Go loops, whatever the instruction set options named.
func leoExpectedSet(isaMask) string { return "" }
