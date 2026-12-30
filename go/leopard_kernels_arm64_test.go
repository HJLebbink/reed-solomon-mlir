//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc && arm64

package reedsolomon

// leoExpectedSet names the set of kernels that a Leopard codec of either field multiplies with on this
// CPU. The CPU picks between the set that folds three registers with the SHA3 extension and the set of
// the plain binary XOR. No instruction set option changes that choice, as in upstream.
func leoExpectedSet(isaMask) string {
	if cpuSHA3 {
		return "leoNeon"
	}
	return "leoNeonNoSHA3"
}
