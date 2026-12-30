//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "testing"

// This file tests the dispatch of the generated GF(2^8) matrix kernels of arm64 that belong to one
// architecture. galois_gf256_dispatch_test.go holds the tests of both architectures. This file reports
// what the CPU detection found, and it holds the relations between the tables.
// The kernels of every table read the coefficient argument in one form.

// TestGf256Sve256IsTakenAwayByItsOptions checks that a codec without SVE runs a NEON table and that a codec
// without NEON runs no table. The test holds on every CPU, because it asks for the tables that stand.
func TestGf256Sve256IsTakenAwayByItsOptions(t *testing.T) {
	if d := gf256Chosen(isaSVE); d == nil || d == &gf256Dispatches[0] {
		t.Errorf("a codec without SVE runs %+v, want a NEON table", d)
	}
	if d := gf256Chosen(isaNEON); d != nil {
		t.Errorf("a codec without NEON runs the %s table, want the portable kernel", d.name)
	}
}
