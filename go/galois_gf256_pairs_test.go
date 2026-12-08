//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"reflect"
	"strings"
	"testing"
)

// Two files decide which kernel a shape runs:
//
//   - the rows of a dispatch table, which a developer writes by hand, each naming the kernel that
//     measured fastest for its shape;
//   - the kernel pairs of the grid, which the lowering writes from the setting each target pins in
//     small_knobs of kernels.rs.
//
// A grouped coding runs the pair of a shape. A call that adds into its outputs runs the add kernel of
// the pair when the row has none. Both must therefore run the kernel of the row. A pair that runs
// another setting still computes correct bytes, so only this test notices the difference.

// TestGf256SmallPairsFollowTheRowsOfTheirShape checks, for every table with kernel pairs, that the pair of
// each shape of the grid runs the kernel of the row of that shape. It skips three kinds of row:
//
//   - a coefficient-bit row, because its kernel reads no coefficients and never serves as a pair;
//   - a row with more than gf256GroupMax inputs or outputs, because the grid holds no pair of its shape;
//   - every row of a table without pairs, such as avx512bw, whose grouped codings run the avx2 pairs.
func TestGf256SmallPairsFollowTheRowsOfTheirShape(t *testing.T) {
	for _, tt := range gf256TestTables() {
		d := tt.d
		t.Run(d.name, func(t *testing.T) {
			if d.small == nil {
				t.Skipf("%s: the table holds no kernel pairs, so its %d rows have none to follow", d.name, len(d.rows))
			}
			checked := 0
			var wide, cbit []string
			for i := range d.rows {
				r := &d.rows[i]
				if r.inputs > gf256GroupMax || r.outputs > gf256GroupMax {
					wide = append(wide, r.name)
					continue
				}
				if r.cbit {
					cbit = append(cbit, r.name)
					continue
				}
				s := gf256SmallOf(d, r.inputs, r.outputs)
				if s == nil {
					t.Errorf("%s: the row %s of %dx%d has no kernel pair", d.name, r.name, r.inputs, r.outputs)
					continue
				}
				gf256CheckPairFollowsRow(t, d, r, s)
				checked++
			}
			t.Logf("%s: checked %d rows; skipped %d rows wider than the grid (%s) and %d coefficient-bit rows (%s)",
				d.name, checked, len(wide), strings.Join(wide, ", "), len(cbit), strings.Join(cbit, ", "))
		})
	}
}

// gf256CheckPairFollowsRow checks that the pair s runs the kernel of the row r:
//
//   - the overwrite kernel of the pair is the kernel of the row;
//   - the add kernel of the pair is the "_xor" build of that kernel, and the add kernel of the row, if
//     the row has one;
//   - one loop iteration of both covers the same bytes.
func gf256CheckPairFollowsRow(t *testing.T, d *gf256Dispatch, r *gf256Row, s *gf256Small) {
	t.Helper()
	kernel := gf256KernelName(r.kernel)
	if gf256KernelCode(r.kernel) != gf256KernelCode(s.kernel) {
		t.Errorf("%s: the row of %dx%d runs %s, but its pair runs %s; pin the setting of the row in small_knobs of kernels.rs",
			d.name, r.inputs, r.outputs, kernel, gf256KernelName(s.kernel))
	}
	if want := kernel + "_xor"; gf256KernelName(s.addKernel) != want {
		t.Errorf("%s: the pair of %dx%d adds with %s, want %s", d.name, s.inputs, s.outputs,
			gf256KernelName(s.addKernel), want)
	}
	if r.addKernel != nil && gf256KernelCode(r.addKernel) != gf256KernelCode(s.addKernel) {
		t.Errorf("%s: the row of %dx%d adds with %s, but its pair adds with %s", d.name, r.inputs, r.outputs,
			gf256KernelName(r.addKernel), gf256KernelName(s.addKernel))
	}
	if r.bytes != s.bytes {
		t.Errorf("%s: the row of %dx%d covers %d bytes per loop iteration, but its pair covers %d",
			d.name, r.inputs, r.outputs, r.bytes, s.bytes)
	}
}

// gf256KernelCode returns the address of the machine code of a kernel. The test compares kernels by
// address, because the address is what a call runs, while a name is only text.
func gf256KernelCode(kernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)) uintptr {
	return reflect.ValueOf(kernel).Pointer()
}
