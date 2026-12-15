//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// Two files decide which kernel a shape runs.
//
//   - the rows of a dispatch table, which a developer writes by hand. Each row names the kernel
//     that measured fastest for its shape.
//   - the kernel pairs of the grid, which the lowering writes from the setting each target pins in
//     small_knobs of kernels.rs.
//
// A grouped coding runs the pair of a shape. A call that adds into its outputs runs the add kernel of
// the pair when the row has none. Both must therefore run the kernel of the row. The setting of a row
// can code more bytes per pass than one piece of the work of upstream holds. The pair then keeps its
// own passes within that piece. In a table that keeps wide builds, the pair names the kernel of the row
// as its wide build. A pair that runs another setting still computes correct bytes, so only this test
// notices the difference.

// TestGf256SmallPairsFollowTheRowsOfTheirShape checks, for every table with kernel pairs, that the pair of
// each shape of the grid runs the kernel of the row of that shape. It skips three kinds of row:
//
//   - a coefficient-bit row, because its kernel reads no coefficients and never serves as a pair.
//   - a row with more than gf256GroupMax inputs or outputs, because the grid holds no pair of its
//     shape.
//   - every row of a table without pairs, such as avx512bw, whose grouped codings run the avx2 pairs.
//
// A row above gf256PairBlock bytes per pass whose pair has no wide build is checked for one fact only:
// its pair codes gf256PairBlock bytes per pass.
func TestGf256SmallPairsFollowTheRowsOfTheirShape(t *testing.T) {
	for _, tt := range gf256TestTables() {
		d := tt.d
		t.Run(d.name, func(t *testing.T) {
			if d.small == nil {
				t.Skipf("%s: the table holds no kernel pairs, so its %d rows have none to follow", d.name, len(d.rows))
			}
			checked := 0
			var wide, cbit, narrowed []string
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
				if r.bytes > gf256PairBlock && s.wideKernel == nil {
					if s.bytes != gf256PairBlock {
						t.Errorf("%s: the row of %dx%d covers %d bytes per loop iteration, and its pair covers %d, want %d",
							d.name, r.inputs, r.outputs, r.bytes, s.bytes, gf256PairBlock)
					}
					narrowed = append(narrowed, r.name)
					continue
				}
				gf256CheckPairFollowsRow(t, d, r, s)
				checked++
			}
			t.Logf("%s: checked %d rows; %d rows above %d bytes per pass have a narrowed pair (%s); skipped %d rows wider than the grid (%s) and %d coefficient-bit rows (%s)",
				d.name, checked, len(narrowed), gf256PairBlock, strings.Join(narrowed, ", "),
				len(wide), strings.Join(wide, ", "), len(cbit), strings.Join(cbit, ", "))
		})
	}
}

// gf256CheckPairFollowsRow checks that the pair s runs the kernel of the row r. The build of the pair
// that carries that kernel is the wide one where the row covers more than gf256PairBlock bytes per loop
// iteration, and the narrow one otherwise. The checks on that build:
//
//   - the kernel of the build is the kernel of the row.
//   - the add build is the "_xor" build of that kernel, and the add kernel of the row, where the
//     row has one.
//   - one loop iteration of the build and of the row covers the same bytes.
func gf256CheckPairFollowsRow(t *testing.T, d *gf256Dispatch, r *gf256Row, s *gf256Small) {
	t.Helper()
	over, add, block := s.kernel, s.addKernel, s.bytes
	if r.bytes > gf256PairBlock {
		over, add, block = s.wideKernel, s.wideAddKernel, s.wideBytes
	}
	kernel := gf256KernelName(over)
	if gf256KernelCode(r.kernel) != gf256KernelCode(over) {
		t.Errorf("%s: the row of %dx%d runs %s, but its pair runs %s of its %d-byte build; pin the setting of the row in small_knobs of kernels.rs",
			d.name, r.inputs, r.outputs, gf256KernelName(r.kernel), kernel, block)
	}
	if want := kernel + "_xor"; gf256KernelName(add) != want {
		t.Errorf("%s: the %d-byte build of the pair of %dx%d adds with %s, want %s", d.name, block,
			s.inputs, s.outputs, gf256KernelName(add), want)
	}
	if r.addKernel != nil && gf256KernelCode(r.addKernel) != gf256KernelCode(add) {
		t.Errorf("%s: the row of %dx%d adds with %s, but the %d-byte build of its pair adds with %s", d.name,
			r.inputs, r.outputs, gf256KernelName(r.addKernel), block, gf256KernelName(add))
	}
	if r.bytes != block {
		t.Errorf("%s: the row of %dx%d covers %d bytes per loop iteration, but the build of its pair that runs %s covers %d",
			d.name, r.inputs, r.outputs, r.bytes, kernel, block)
	}
}

// TestGf256SmallPairsKeepEveryPassWithinUpstreamsPiece checks, for every kernel pair of every table with
// pairs, that one loop iteration of the narrow kernels of the pair stays within gf256PairBlock bytes.
// That count is the bytes upstream hands a kernel for one piece of its work, and the export of the
// package rounds every coding down to it. A pair whose setting of the shape covers more than that names
// a wide build of both forms. The wide pass of that build is above the block, and it is a whole count
// of the narrow pass.
func TestGf256SmallPairsKeepEveryPassWithinUpstreamsPiece(t *testing.T) {
	for _, tt := range gf256TestTables() {
		d := tt.d
		t.Run(d.name, func(t *testing.T) {
			if d.small == nil {
				t.Skipf("%s: the table holds no kernel pairs", d.name)
			}
			var wide []string
			for i := range d.small {
				s := &d.small[i]
				if s.bytes&(s.bytes-1) != 0 || s.bytes > gf256PairBlock {
					t.Errorf("%s: the pair of %dx%d covers %d bytes per loop iteration, above the %d of one piece of work",
						d.name, s.inputs, s.outputs, s.bytes, gf256PairBlock)
					continue
				}
				if s.wideBytes == 0 {
					if s.wideKernel != nil || s.wideAddKernel != nil {
						t.Errorf("%s: the pair of %dx%d names the wide kernels %s and %s of no pass",
							d.name, s.inputs, s.outputs, gf256KernelName(s.wideKernel), gf256KernelName(s.wideAddKernel))
					}
					continue
				}
				if s.wideBytes <= gf256PairBlock || s.wideBytes%s.bytes != 0 || s.wideBytes&(s.wideBytes-1) != 0 {
					t.Errorf("%s: the pair of %dx%d covers %d bytes with its narrow build and %d with its wide one",
						d.name, s.inputs, s.outputs, s.bytes, s.wideBytes)
					continue
				}
				if s.wideKernel == nil || s.wideAddKernel == nil {
					t.Errorf("%s: the pair of %dx%d of %d bytes per wide pass names %s and %s",
						d.name, s.inputs, s.outputs, s.wideBytes, gf256KernelName(s.wideKernel), gf256KernelName(s.wideAddKernel))
					continue
				}
				if want := gf256KernelName(s.wideKernel) + "_xor"; gf256KernelName(s.wideAddKernel) != want {
					t.Errorf("%s: the wide build of the pair of %dx%d adds with %s, want %s", d.name,
						s.inputs, s.outputs, gf256KernelName(s.wideAddKernel), want)
				}
				wide = append(wide, fmt.Sprintf("%dx%d at %d bytes", s.inputs, s.outputs, s.wideBytes))
			}
			t.Logf("%s: checked %d pairs, %d of them with a wide build: %s",
				d.name, len(d.small), len(wide), strings.Join(wide, ", "))
		})
	}
}

// gf256KernelCode returns the address of the machine code of a kernel. The test compares kernels by
// address, because the address is what a call runs, while a name is only text.
func gf256KernelCode(kernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)) uintptr {
	return reflect.ValueOf(kernel).Pointer()
}
