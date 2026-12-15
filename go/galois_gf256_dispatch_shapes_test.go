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

// This file checks that the generated kernels of the dispatch tables cover every shape the matrix
// codec accepts.
//
// A table holds a row for the shapes that measured fastest over the whole shape. The table also holds
// the kernel pairs of the grid of 1 to gf256GroupMax inputs and 1 to gf256GroupMax outputs. The pairs
// of the grid code a shape wider than a row, as a list of groups. Every shape New takes therefore has
// a generated kernel on a machine of any of the tables. The encoder of a shape no row covers runs the
// pairs of the table of one of the CPU's targets.
//
// This file builds one encoder per shape per table. The file compares the bytes that the encoder codes
// with those of the portable kernel. The same comparison shows that a grouping adds up to the row of
// the matrix of its outputs.
//
// A table that the CPU of the machine cannot run is skipped by name. New runs a pinned table only where
// the CPU reports the features of the table.

// gf256CodecMaxData and gf256CodecMaxParity are the widest counts of data and of parity shards the shape
// test walks: the sets an object store encodes with one to twelve parity shards.
const (
	gf256CodecMaxData   = 24
	gf256CodecMaxParity = 12
)

// gf256CodecWideShapes are the shapes past that grid. Such a shape reaches past the grid of the kernel
// pairs and needs the groups of a grouped coding: groups of inputs, groups of outputs, or both.
var gf256CodecWideShapes = [][2]int{{40, 8}, {100, 20}, {200, 56}}

// TestGf256ForcedTablesEncodeEveryShapeWithGeneratedKernels pins the choice of New to each dispatch
// table of the architecture in turn. The test encodes one block of every shape the matrix codec takes
// up to gf256CodecMaxData by gf256CodecMaxParity, plus the wide shapes of gf256CodecWideShapes. Every
// encoder has to name a generated kernel rather than the portable one. The parity shards of an encoder
// have to be the bytes the portable kernel codes. The invariant is that no shape the codec accepts
// falls back to the portable kernel on a machine of any of the tables.
func TestGf256ForcedTablesEncodeEveryShapeWithGeneratedKernels(t *testing.T) {
	// The shard size is not a whole count of iterations of any kernel. The bytes a group leaves below
	// its last whole iteration therefore go through the portable kernel of the coding call.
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

// gf256Groups is the count of generated kernel calls the coding of an encoder of a shape runs. That
// count is the count of parts of a grouped coding, or one where the coding runs the row of the shape.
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

// gf256CheckEncode encodes one block of one shape with the encoder of the pinned table. The helper
// compares the parity shards of that encode with those the portable kernel codes from the same data
// and the same coefficients. gf256CheckEncode answers with the name of the kernel the encoder runs.
// Where the encoder fell back to the portable kernel, the helper reports a failure and answers with
// the empty string.
func gf256CheckEncode(t *testing.T, d *gf256Dispatch, rnd *xorshift, data, parity, size int) string {
	t.Helper()
	rs := mustNew(t, data, parity)
	concrete := codecOf(t, rs)
	name := concrete.KernelName()
	if name == "table" {
		t.Errorf("%dx%d runs the portable kernel on the %s table, want a generated kernel", data, parity, d.name)
		return ""
	}
	// A grouped coding names the shape of its encoder. The name is the shape that the groups of the
	// coding cover together.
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
// against the shape that the entry of the pair names. A table written by hand states that shape twice:
// once in the entry and once inside the name of the generated function. The invariant is that a group
// of a coding reads the coefficients of its own corner of the matrix. The pair of another shape would
// read the same count of arguments and compute another multiply.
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

// gf256KernelName is the name of the generated function a kernel field holds. The generator builds the
// name from the prefix of the target, the shape, and a tail that names the family and its knobs. A
// target that asks for the width in a name puts the width of one data vector into the name too. The
// name therefore states the shape the function was lowered for.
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
