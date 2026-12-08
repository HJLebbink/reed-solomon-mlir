package reedsolomon

// The kernel families of an architecture whose generated kernels have no dispatch table wired into this
// package yet, and of a build that leaves those kernels out: there are none, so every benchmark that
// names a table skips with the message of its own and the portable kernel stays the only kernel timed.

// gf256Families returns the dispatch tables of this build, which are none.
func gf256Families() []gf256Family {
	return nil
}

// pin has no table to pin in a build without a dispatch table, so it pins nothing and hands back the
// function that would undo the pinning.
func (f gf256Family) pin() func() {
	return func() {}
}
