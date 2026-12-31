//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import "testing"

// TestLowLevelCallsOnEveryTable also checks that the calls run the kernels of the table and not the Go code.
func TestLowLevelCallsOnEveryTable(t *testing.T) {
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		checkLowLevel(t, LowLevel{})
		if d := lowLevelTableOf(0); tt.d.one != nil && d != tt.d {
			t.Errorf("a call runs the kernels of the table %s, want %s", d.name, tt.d.name)
		}
	})
}
