//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "testing"

// This file tests the dispatch of the generated GF(2^8) matrix kernels of arm64 that belong to one
// architecture. galois_gf256_dispatch_test.go holds the tests of both architectures. This file reports
// what the CPU detection found, and it holds the relations between the tables.
// The kernels of every table read the coefficient argument in one form.

// gf256NibbleTargets names the three targets of the nibble family of arm64. All of them read a block that
// is built at one vector length.
func gf256NibbleTargets() []gf256NibbleTarget {
	return []gf256NibbleTarget{
		{prefix: "mulSve256", width: gf256NeonVector},
		{prefix: "mulNeon", width: gf256NeonVector},
		{prefix: "mulNeonNoSHA3", width: gf256NeonVector},
	}
}

// TestGf256ReportsTheDetectedFeatures logs the feature the arm64 detection reads and the table that
// choice gives the encoders of this program. The invariant of the test is that a table always serves.
// The table without SHA3 needs no feature beyond the Advanced SIMD that every arm64 CPU that Go runs
// on has. A run that reports no table has therefore lost that table out of the list.
func TestGf256ReportsTheDetectedFeatures(t *testing.T) {
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		t.Logf("%s: %d rows, the CPU can run them: %t", d.name, len(d.rows), d.ready())
	}
	d := gf256Chosen(0)
	if d == nil {
		t.Fatalf("no dispatch table of arm64 serves this CPU, so no generated kernel runs here")
	}
	t.Logf("the CPU reports SHA3: %t, 256-bit SVE: %t; the encoders of this program run the %s table",
		cpuSHA3, cpuSVE256, d.name)
}

// TestGf256Sve256TableCoversTheMinioShapes checks what the rows of the sve256 table hold. Every shape of a
// MinIO erasure set of two or more data shards has an SVE row, so no call of such a set falls back on a
// NEON table kernel. The coefficient-bit rows are the ones of the neon table, and each stands before the
// SVE row of its shape. The lookup takes the first row of a shape that fits.
func TestGf256Sve256TableCoversTheMinioShapes(t *testing.T) {
	type shape struct{ inputs, outputs int }
	table := make(map[shape]bool)
	cbit := make(map[string]bool)
	for i := range gf256Sve256Rows {
		r := &gf256Sve256Rows[i]
		s := shape{r.inputs, r.outputs}
		if r.cbit {
			cbit[r.name] = true
			if table[s] {
				t.Errorf("the coefficient-bit row %s stands behind the SVE row of its shape", r.name)
			}
			continue
		}
		table[s] = true
	}
	for _, s := range benchGridShapes {
		data, parity := s[0], s[1]
		for outputs := 1; outputs <= parity && data > 1; outputs++ {
			if !table[shape{data, outputs}] {
				t.Errorf("the sve256 table holds no SVE row of %dx%d", data, outputs)
			}
		}
	}
	want := 0
	for i := range gf256NeonRows {
		if r := &gf256NeonRows[i]; r.cbit {
			want++
			if !cbit[r.name] {
				t.Errorf("the sve256 table lacks the coefficient-bit row %s of the neon table", r.name)
			}
		}
	}
	if len(cbit) != want {
		t.Errorf("the sve256 table holds %d coefficient-bit rows, and the neon table holds %d", len(cbit), want)
	}
}

// TestGf256Sve256IsTakenAwayByItsOptions checks that a codec without SVE runs a NEON table and that a codec
// without NEON runs no table. The test holds on every CPU, because it asks for the tables that stand.
func TestGf256Sve256IsTakenAwayByItsOptions(t *testing.T) {
	if d := gf256Chosen(isaSVE); d == nil || d == gf256DispatchOfPin(gf256PinSve256) {
		t.Errorf("a codec without SVE runs %+v, want a NEON table", d)
	}
	if d := gf256Chosen(isaNEON); d != nil {
		t.Errorf("a codec without NEON runs the %s table, want the portable kernel", d.name)
	}
}
