//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import "testing"

// TestLowLevelCallsOnEveryTable runs the low level calls on every dispatch table, and checks that they reach the
// kernels of that table where it has them.
func TestLowLevelCallsOnEveryTable(t *testing.T) {
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		checkLowLevel(t, LowLevel{})
		if d := lowLevelTableOf(0); tt.d.one != nil && d != tt.d {
			t.Errorf("a call runs the kernels of the table %s, want %s", d.name, tt.d.name)
		}
	})
}
