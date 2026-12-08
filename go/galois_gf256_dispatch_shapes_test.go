//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

// The test that the generated kernels of the dispatch tables cover every shape the matrix codec accepts.
//
// A table holds a row for the shapes that measured fastest over the whole shape and the kernel pairs of
// the grid of 1 to gf256GroupMax inputs and 1 to gf256GroupMax outputs. A shape wider than a row is coded
// by the pairs, as a list of groups, so every shape New takes has a generated kernel somewhere on a
// machine of any of the tables: the encoder of a shape no row covers runs the pairs of the table of one of
// the CPU's targets. This file checks that claim by building one encoder per shape per table and comparing
// the bytes it codes with those of the portable kernel, which is also the byte comparison that says a
// grouping adds up to the row of the matrix of its outputs.
//
// A table the CPU of the machine cannot run is skipped with the count it holds, because a pinned table is
// run by New only where its features are there.

// gf256CodecMaxData and gf256CodecMaxParity are the widest counts of data and of parity shards the shape
// test walks: the sets an object store encodes with one to twelve parity shards.
const (
	gf256CodecMaxData   = 24
	gf256CodecMaxParity = 12
)

// gf256CodecWideShapes are the shapes past that grid, which reach past the grid of the kernel pairs in
// both directions and so need groups of inputs as well as groups of outputs.
var gf256CodecWideShapes = [][2]int{{40, 8}, {100, 20}, {200, 56}}

// TestGf256ForcedTablesEncodeEveryShapeWithGeneratedKernels pins the choice of New to each dispatch table
// of the architecture in turn and encodes one block of every shape the matrix codec takes up to
// gf256CodecMaxData by gf256CodecMaxParity, plus the wide shapes of gf256CodecWideShapes. Every encoder
// has to name a generated kernel rather than the portable one, and its parity shards have to be the bytes
// the portable kernel codes. The invariant it guards is that no shape the codec accepts falls back to the
// portable kernel on a machine of any of the tables.
func TestGf256ForcedTablesEncodeEveryShapeWithGeneratedKernels(t *testing.T) {
	// A shard size that is not a whole count of iterations of any kernel, so that the bytes a group
	// leaves below its last whole iteration go through the portable kernel of the coding call.
	const size = 1024 + 5
	for _, tt := range gf256TestTables() {
		d := tt.d
		t.Run(d.name, func(t *testing.T) {
			if !d.ready() {
				t.Skipf("the CPU has no %s, so the encoder of the table cannot run here", d.name)
			}
			gf256Pinned = tt.pin
			defer func() { gf256Pinned = gf256PinAuto }()
			rnd := &xorshift{state: 0x1F123BB6749CD3A5 + uint64(tt.pin)}
			shapes, rowed, grouped := 0, 0, 0
			for data := 1; data <= gf256CodecMaxData; data++ {
				for parity := 1; parity <= gf256CodecMaxParity; parity++ {
					name := gf256CheckEncode(t, d, rnd, data, parity, size)
					if gf256Grouped(name) {
						grouped++
					} else if name != "" {
						rowed++
					}
					shapes++
				}
			}
			for _, sp := range gf256CodecWideShapes {
				name := gf256CheckEncode(t, d, rnd, sp[0], sp[1], size)
				if gf256Grouped(name) {
					grouped++
				} else if name != "" {
					rowed++
				}
				shapes++
				t.Logf("%s: %dx%d runs %s with %d groups", d.name, sp[0], sp[1], name, gf256Groups(t, sp[0], sp[1]))
			}
			t.Logf("%s: %d shapes encoded with generated kernels, %d of them by a row of a table and %d as groups",
				d.name, shapes, rowed, grouped)
		})
	}
}

// gf256Grouped reports whether a kernel name is that of a grouped coding.
func gf256Grouped(name string) bool {
	return strings.HasPrefix(name, "groups of ")
}

// gf256Groups is the count of generated kernel calls the coding of an encoder of a shape runs: the
// count of parts of its grouped coding, or one for the coding that runs the row of the shape.
func gf256Groups(t *testing.T, data, parity int) int {
	t.Helper()
	k, ok := codecOf(t, mustNew(t, data, parity)).kern.(*gf256Kernel)
	if !ok {
		return 0
	}
	if k.plan == nil {
		return 1
	}
	return len(k.plan.parts)
}

// gf256CheckEncode encodes one block of one shape with the encoder of the pinned table and compares its
// parity shards with those the portable kernel codes from the same data and the same coefficients. It
// answers with the name of the kernel the encoder runs, or with the empty string where the encoder fell
// back to the portable kernel, which the test has already reported.
func gf256CheckEncode(t *testing.T, d *gf256Dispatch, rnd *xorshift, data, parity, size int) string {
	t.Helper()
	rs := mustNew(t, data, parity)
	concrete := codecOf(t, rs)
	name := concrete.KernelName()
	if name == "table" {
		t.Errorf("%dx%d runs the portable kernel on the %s table, want a generated kernel", data, parity, d.name)
		return ""
	}
	// A grouped coding names the shape of its encoder, which is the shape its groups cover together.
	if gf256Grouped(name) {
		if want := fmt.Sprintf("groups of %dx%d", data, parity); name != want {
			t.Errorf("%dx%d is named %s by New, want %s", data, parity, name, want)
		}
	}
	shards := block(data, parity, size, rnd)
	if err := rs.Encode(shards); err != nil {
		t.Fatalf("%dx%d: encode: %v", data, parity, err)
	}
	want := portableParity(concrete, shards)
	for o := 0; o < parity; o++ {
		if !bytes.Equal(shards[data+o], want[o]) {
			t.Errorf("%dx%d: parity shard %d differs from the portable kernel at byte %d (kernel %s, %d groups)",
				data, parity, o, firstDiff(shards[data+o], want[o]), name, gf256Groups(t, data, parity))
		}
	}
	return name
}

// TestGf256SmallPairsNameTheirOwnShape checks every kernel pair of the grid of every dispatch table
// against the shape its entry names, which is the one thing a table written by hand states twice: the
// shape in the entry and the shape inside the name of the generated function. The invariant it guards is
// that a group of a coding reads the coefficients of its own corner of the matrix, because the pair of
// another shape would read the same count of arguments and compute another multiply.
func TestGf256SmallPairsNameTheirOwnShape(t *testing.T) {
	for _, tt := range gf256TestTables() {
		d := tt.d
		t.Run(d.name, func(t *testing.T) {
			if d.small == nil {
				t.Skipf("the %s target builds its kernels with an add, a mask and a masked XOR and holds no kernel of the table family, so the table has no pairs", d.name)
			}
			if len(d.small) != gf256GroupMax*gf256GroupMax {
				t.Fatalf("the %s table holds %d kernel pairs, want one per shape of the %d by %d grid",
					d.name, len(d.small), gf256GroupMax, gf256GroupMax)
			}
			seen := make(map[[2]int]string, len(d.small))
			for i := range d.small {
				s := &d.small[i]
				if s.inputs < 1 || s.inputs > gf256GroupMax || s.outputs < 1 || s.outputs > gf256GroupMax {
					t.Fatalf("the %s table holds a pair of %dx%d, outside the grid", d.name, s.inputs, s.outputs)
				}
				if s.bytes <= 0 || s.bytes&(s.bytes-1) != 0 {
					t.Fatalf("the pair of %dx%d of the %s table covers %d bytes per iteration, which a coding cannot round a range down to",
						s.inputs, s.outputs, d.name, s.bytes)
				}
				sp := [2]int{s.inputs, s.outputs}
				overwrite := gf256KernelName(s.kernel)
				if other, ok := seen[sp]; ok {
					t.Fatalf("the %s table holds two overwrite kernels of %dx%d: %s and %s", d.name, s.inputs, s.outputs, other, overwrite)
				}
				seen[sp] = overwrite
				shape := fmt.Sprintf("_%dx%d_", s.inputs, s.outputs)
				if !strings.Contains(overwrite, shape) {
					t.Fatalf("the overwrite kernel of %dx%d of the %s table is %s, which names another shape",
						s.inputs, s.outputs, d.name, overwrite)
				}
				if add := gf256KernelName(s.addKernel); add != overwrite+"_xor" {
					t.Fatalf("the add kernel of %dx%d of the %s table is %s, want the build of %s that binary XORs into its outputs",
						s.inputs, s.outputs, d.name, add, overwrite)
				}
			}
			t.Logf("%s: %d kernel pairs named their own shape", d.name, len(d.small))
		})
	}
}

// gf256KernelName is the name of the generated function a kernel field holds. The generated files build
// that name from the shape, the vector count and the hoisting of the kernel, so it states the shape the
// function was lowered for.
func gf256KernelName(kernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)) string {
	f := runtime.FuncForPC(reflect.ValueOf(kernel).Pointer())
	if f == nil {
		return "<unknown>"
	}
	name := f.Name()
	if i := strings.LastIndexByte(name, '.'); i >= 0 {
		name = name[i+1:]
	}
	return name
}
