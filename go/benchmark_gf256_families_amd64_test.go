//go:build amd64 && !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The kernel families of amd64 that the benchmarks of this package time: the four dispatch tables of
// galois_gf256_dispatch_amd64.go, reached through the hook that pins the choice of New. Pinning a table is
// what lets one machine time every table of the architecture, whatever the CPU it runs on has.

// gf256Families returns the dispatch tables of this architecture, in the order the benchmarks run them.
func gf256Families() []gf256Family {
	families := make([]gf256Family, 0, len(gf256Dispatches))
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		families = append(families, gf256Family{
			name:     d.name,
			runnable: d.ready,
			absent:   "the CPU has none of the features of the " + d.name + " kernels",
			table:    gf256PinGfni512 + i,
		})
	}
	return families
}

// pin pins the choice of New to the table of the family and returns the function that leaves the
// choice to the order of preference again. A benchmark defers that function so that the benchmark
// leaves the package as it found it. A benchmark pins a table only after it asked whether this CPU
// can run it.
func (f gf256Family) pin() func() {
	gf256Pinned = f.table
	return func() { gf256Pinned = gf256PinAuto }
}
