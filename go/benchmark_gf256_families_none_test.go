//go:build !(amd64 || arm64) || appengine || noasm || nogen || nopshufb || !gc

package reedsolomon

// The kernel families of an architecture whose generated kernels have no dispatch table wired into
// this package, and of a build that leaves those kernels out. There are none. Every benchmark that
// names a table therefore skips with the message of its own, and the portable kernel stays the only
// kernel timed. The architectures that have their tables wired up name them in
// benchmark_gf256_families_amd64_test.go and benchmark_gf256_families_arm64_test.go.

// gf256Families returns the dispatch tables of this build, which are none.
func gf256Families() []gf256Family {
	return nil
}

// pin has no table to pin in a build without a dispatch table, so it pins nothing and hands back the
// function that would undo the pinning.
func (f gf256Family) pin() func() {
	return func() {}
}
