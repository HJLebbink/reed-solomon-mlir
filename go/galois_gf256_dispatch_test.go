//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
)

// The tests of the dispatch of the generated GF(2^8) matrix kernels, which the two architectures share.
//
// A row of a dispatch table is checked against the portable kernel of the same coefficients. That
// kernel is the reference these generated kernels are judged on. The row and the portable kernel must
// write the same bytes over the range of the call. The generated kernel must leave every byte outside
// that range alone. The rows come from the
// tables themselves, so a row that does not match its MLIR source fails here instead of in the field.
//
// The kernel pairs of the grid are checked the same way, one form at a time. The overwrite kernel of a
// pair runs with a call that clears its outputs, and the add kernel runs with a call that keeps them.
// Each form is checked over the bytes of a range rounded down to one iteration of the pair. A grouped
// coding calls a pair with exactly that range.
//
// The tables of an architecture stand in one list that the test file of the architecture names. Each
// test of this file reaches all of those tables on a machine that has the features of all of them. A
// test either reads a table directly or pins the choice of New to that table. A machine without the
// features of a table skips that table and says so.
//
// The input shard list a row is called with holds exactly the inputs of the shape, which is what a
// coding call hands the kernel too. A row whose kernel read a header beyond that list would fault or
// write the wrong bytes here.

// gf256Guard is the count of bytes the tests of this file keep on both sides of the range of a call,
// filled with bytes the call has to leave alone.
const gf256Guard = 64

// gf256RowStarts are the offsets inside the shards where the range of a row test begins. One start sits
// at the head of the shards and two sit inside them, so the offset of a call reaches the kernels too.
var gf256RowStarts = []int{0, 7, 63}

// gf256RowLengths returns the byte counts of the range of a row test, given the bytes one iteration of
// that row covers. The list holds one byte, one byte short of an iteration, one iteration and one byte
// past an iteration. The list holds three iterations plus a part of one, and a range past a page.
func gf256RowLengths(bytes int) []int {
	return []int{1, bytes - 1, bytes, bytes + 1, 3*bytes + 17, 4096 + 5}
}

// gf256TestTable is one dispatch table of an architecture, together with the value that pins the choice
// of New to that table.
type gf256TestTable struct {
	d *gf256Dispatch
	// pin is the value of gf256Pinned that selects this table.
	pin int
}

// TestGf256RowsMatchThePortableKernel runs every row of every dispatch table over the ranges of
// gf256RowLengths and compares the bytes with those of the portable kernel over the same range. The
// test guards one invariant: a generated kernel of a table is the portable kernel of its own
// coefficients, whole iterations and all. The generated kernel touches no byte outside the range the
// kernel is given. The kernel pairs of the grid of the table are run over the same ranges, both forms
// of each pair.
func TestGf256RowsMatchThePortableKernel(t *testing.T) {
	for i, tt := range gf256TestTables() {
		d := tt.d
		t.Run(d.name, func(t *testing.T) {
			if !d.ready() {
				t.Skipf("the CPU has no %s, so the %d rows of the table cannot run here", d.name, len(d.rows))
			}
			rnd := &xorshift{state: uint64(0x9E3779B97F4A7C15) + uint64(i)}
			checked := 0
			for j := range d.rows {
				r := &d.rows[j]
				t.Run(r.name, func(t *testing.T) {
					gf256CheckRow(t, d, r, rnd)
				})
				checked++
				if r.tail != nil {
					lengths := gf256RowLengths(r.bytes)
					tails, largest := 0, 0
					for _, n := range lengths {
						if left := n % r.bytes; left != 0 {
							tails++
							largest = max(largest, left)
						}
					}
					t.Logf("row %s: the masked kernel %s wrote the bytes below the last whole iteration of %d of the %d lengths, the largest tail %d bytes",
						r.name, gf256KernelName(r.tail), tails, len(lengths), largest)
				}
			}
			pairs := 0
			for j := range d.small {
				s := &d.small[j]
				t.Run(fmt.Sprintf("grid/%dx%d", s.inputs, s.outputs), func(t *testing.T) {
					gf256CheckPair(t, d, s, false, rnd)
					gf256CheckPair(t, d, s, true, rnd)
				})
				pairs++
			}
			t.Logf("%s: %d rows and %d kernel pairs checked against the portable kernel", d.name, checked, pairs)
		})
	}
}

// gf256CheckRow checks one row of one dispatch table.
//
// The coefficient argument of the row is the one an encoder builds, so the comparison covers the
// builders of the argument as well. A table row is drawn with random coefficients, because the row
// serves any matrix of its shape. A coefficient-bit row takes the parity rows of the default matrix of
// its shape, because those are the only rows the kernel of the row holds.
func gf256CheckRow(t *testing.T, d *gf256Dispatch, r *gf256Row, rnd *xorshift) {
	t.Helper()
	rows, coefs := gf256RowCoefs(t, r, rnd)
	k := &gf256Kernel{
		row: r, coefs: coefs, matrix: gf256Argument(d, r, rows),
		inputs: r.inputs, outputs: r.outputs, bytes: r.bytes,
	}
	gf256CheckCoding(t, r.name, r.inputs, r.outputs, r.bytes, k.code, coefs, true, rnd)
}

// gf256CheckPair checks one kernel pair of the grid of a dispatch table, the overwrite kernel of the
// pair where add is false and its add kernel where add is true.
//
// A pair is called the way a grouped coding calls it. The pair kernel covers a range rounded down to a
// whole count of iterations of the pair. The coefficient argument of the group comes from the same
// builder an encoder uses. The bytes that no whole iteration covers go to the portable kernel.
func gf256CheckPair(t *testing.T, d *gf256Dispatch, s *gf256Small, add bool, rnd *xorshift) {
	t.Helper()
	name := gf256PairName(s, add)
	r := &gf256Row{name: name, inputs: s.inputs, outputs: s.outputs, bytes: s.bytes}
	rows, coefs := gf256RowCoefs(t, r, rnd)
	kernel := s.kernel
	if add {
		kernel = s.addKernel
	}
	matrix := gf256GroupArgument(d, rows, s.inputs, 0, s.outputs, 0)
	coder := func(coefs []byte, inputs, outputs [][]byte, start, stop int, clear bool) {
		// The bytes of the range that no whole iteration of the pair covers go to the portable
		// kernel, as they do in the grouped coding of an encoder.
		n := stop - start
		whole := n &^ (s.bytes - 1)
		if whole == 0 {
			tableKernel{}.code(coefs, inputs, outputs, start, stop, clear)
			return
		}
		kernel(matrix, inputs, outputs, start, whole)
		if whole != n {
			tableKernel{}.code(coefs, inputs, outputs, start+whole, stop, clear)
		}
	}
	gf256CheckCoding(t, name, s.inputs, s.outputs, s.bytes, coder, coefs, !add, rnd)
}

// gf256Coder runs the bytes [start, stop) of a coding of the given shards, which is what the coding call
// of an encoder does.
type gf256Coder func(coefs []byte, inputs, outputs [][]byte, start, stop int, clear bool)

// gf256CheckCoding runs one coder over the ranges of gf256RowLengths and the offsets of gf256RowStarts,
// and compares every case with the portable kernel over the same range.
func gf256CheckCoding(t *testing.T, name string, inputs, outputs, iteration int, coder gf256Coder,
	coefs []byte, clear bool, rnd *xorshift) {
	t.Helper()
	for _, n := range gf256RowLengths(iteration) {
		for _, start := range gf256RowStarts {
			size := start + n + gf256Guard
			in := make([][]byte, inputs)
			out := make([][]byte, outputs)
			for j := range in {
				in[j] = rnd.bytes(size)
			}
			for o := range out {
				out[o] = rnd.bytes(size)
			}
			// The bytes of a shard outside the range are those of the shard the call got. The bytes a
			// want list computes are those of the same shard coded by the portable kernel.
			inputCopy := cloneShards(in)
			outputCopy := cloneShards(out)
			want := cloneShards(out)
			tableKernel{}.code(coefs, in, want, start, start+n, clear)
			coder(coefs, in, out, start, start+n, clear)
			gf256CheckShards(t, name, in, inputCopy, out, outputCopy, want, start, n)
		}
	}
}

// gf256PairName is the name a test gives one form of a kernel pair, for a failure message.
func gf256PairName(s *gf256Small, add bool) string {
	if add {
		return fmt.Sprintf("%dx%d add kernel", s.inputs, s.outputs)
	}
	return fmt.Sprintf("%dx%d overwrite kernel", s.inputs, s.outputs)
}

// gf256CheckShards compares the output shards a kernel wrote with those the portable kernel wrote. The
// check also compares every byte outside the range of the call with the byte that stood there before.
// The inputs are checked the same way as the outputs.
func gf256CheckShards(t *testing.T, name string, inputs, inputCopy, outputs, outputCopy, want [][]byte, start, n int) {
	t.Helper()
	for o := range outputs {
		if !bytes.Equal(outputs[o][start:start+n], want[o][start:start+n]) {
			t.Fatalf("%s: output %d of a range of %d bytes at %d differs from the portable kernel at byte %d",
				name, o, n, start, firstDiff(outputs[o][start:start+n], want[o][start:start+n]))
		}
		if !bytes.Equal(outputs[o][:start], outputCopy[o][:start]) {
			t.Fatalf("%s: output %d changed bytes below the range of a call of %d bytes at %d", name, o, n, start)
		}
		if !bytes.Equal(outputs[o][start+n:], outputCopy[o][start+n:]) {
			t.Fatalf("%s: output %d changed bytes above the range of a call of %d bytes at %d", name, o, n, start)
		}
	}
	for j := range inputs {
		if !bytes.Equal(inputs[j], inputCopy[j]) {
			t.Fatalf("%s: input %d of a call of %d bytes at %d changed", name, j, n, start)
		}
	}
}

// TestGf256GroupedCodingServesBothFormsOfItsOutputs codes a shape that runs groups with the kernel of
// an encoder. The test codes the shape over outputs that already hold bytes. Each form runs once: the
// form that writes the outputs, and the form that keeps what the outputs hold.
//
// The test guards one invariant: the grouped coding of an encoder runs the plan it keeps only for the
// form of the outputs that plan was built for. A call of the other form adds into the bytes that stood
// in the outputs where that plan would have written over them.
//
// 16 inputs do not fit one group of the grid, so both shapes reach the kernel pairs. 16x4 runs two
// groups of inputs over one group of outputs. 16x12 runs two groups of inputs over each of the two
// groups of outputs.
func TestGf256GroupedCodingServesBothFormsOfItsOutputs(t *testing.T) {
	shapes := []struct {
		data, parity, parts int
	}{
		{data: 16, parity: 4, parts: 2},
		{data: 16, parity: 12, parts: 4},
	}
	for _, tt := range gf256TestTables() {
		t.Run(tt.d.name, func(t *testing.T) {
			if !tt.d.ready() {
				t.Skipf("the CPU has no %s, so the encoder of the table cannot run here", tt.d.name)
			}
			gf256Pinned = tt.pin
			defer func() { gf256Pinned = gf256PinAuto }()
			rnd := &xorshift{state: 0x6C6ACD1E5F00D1ED}
			for _, sp := range shapes {
				concrete := codecOf(t, mustNew(t, sp.data, sp.parity))
				k, ok := concrete.kern.(*gf256Kernel)
				if !ok || k.plan == nil {
					t.Fatalf("%dx%d runs %s, want the kernel pairs of the grid",
						sp.data, sp.parity, concrete.KernelName())
				}
				if len(k.plan.parts) != sp.parts {
					t.Fatalf("%dx%d runs %d kernel calls of the grid, want %d, which is the %d inputs and the %d outputs of the shape cut into groups of at most %d",
						sp.data, sp.parity, len(k.plan.parts), sp.parts, sp.data, sp.parity, gf256GroupMax)
				}
				name := fmt.Sprintf("%dx%d groups", sp.data, sp.parity)
				for _, clear := range []bool{true, false} {
					gf256CheckCoding(t, name, sp.data, sp.parity, k.bytes, k.code,
						concrete.parityCoefs, clear, rnd)
				}
				t.Logf("%s: %dx%d coded in both forms of the outputs by %s", tt.d.name, sp.data,
					sp.parity, concrete.KernelName())
			}
		})
	}
}

// TestGf256GroupedCodingRunsNoKernelOfZeroCoefficients plans a grouped coding of a matrix whose tail of
// inputs is all zero, in both forms of its outputs, and codes it over outputs that already hold bytes.
// The test guards one invariant: a group whose coefficients are all zero runs no kernel. The coding of
// the shape therefore runs one kernel per group of outputs alone. The bytes the coding leaves in every
// output are those the portable kernel of the same coefficients leaves there.
func TestGf256GroupedCodingRunsNoKernelOfZeroCoefficients(t *testing.T) {
	const data, parity = 16, 4
	for _, tt := range gf256TestTables() {
		t.Run(tt.d.name, func(t *testing.T) {
			if !tt.d.ready() {
				t.Skipf("the CPU has no %s, so the kernel pairs of the table cannot run here", tt.d.name)
			}
			if tt.d.small == nil {
				t.Skipf("the %s target builds its kernels with an add, a mask and a masked XOR and holds no kernel of the table family, so the table has no pairs", tt.d.name)
			}
			rnd := &xorshift{state: 0x0DD2EA7159C1B3F7}
			// kept is the count of inputs of every row that keep their coefficients. The coefficients of
			// the inputs from kept on are zero for every output, which empties the tail of the groups of
			// inputs out of the plan.
			for _, kept := range []int{10, 0} {
				for _, writes := range []bool{true, false} {
					coefs := rnd.bytes(data * parity)
					for o := 0; o < parity; o++ {
						for j := kept; j < data; j++ {
							coefs[o*data+j] = 0
						}
					}
					rows := make(matrix, parity)
					for o := range rows {
						rows[o] = coefs[o*data : o*data+data]
					}
					p := gf256PlanOfGroups(tt.d, rows, data, parity, coefs, writes)
					if p == nil {
						t.Fatalf("%dx%d with %d coefficients of every row zero has no plan",
							data, parity, data-kept)
					}
					// The group of inputs at the head of an output group runs no kernel either once
					// every coefficient is zero. A coding that keeps what its outputs hold adds
					// nothing to them.
					want := 1
					if kept == 0 && !writes {
						want = 0
					}
					if len(p.parts) != want {
						t.Fatalf("%dx%d with %d coefficients of every row zero and the outputs %s runs %d kernel calls, want %d",
							data, parity, data-kept, formOfClear(writes), len(p.parts), want)
					}
					coder := func(coefs []byte, inputs, outputs [][]byte, start, stop int, clear bool) {
						// A range below one whole iteration of the plan goes to the portable kernel, as
						// it does in the coding call of an encoder.
						if !p.code(inputs, outputs, start, stop) {
							tableKernel{}.code(coefs, inputs, outputs, start, stop, clear)
						}
					}
					gf256CheckCoding(t, fmt.Sprintf("%dx%d of %d inputs", data, parity, kept),
						data, parity, p.bytes, coder, coefs, writes, rnd)
				}
			}
		})
	}
}

// formOfClear is how an output is treated by a coding call, for a failure message.
func formOfClear(clear bool) string {
	if clear {
		return "written"
	}
	return "kept"
}

// gf256RowCoefs returns the coefficient rows a test codes with and the same rows flat and row-major as a
// kernel takes them.
func gf256RowCoefs(t *testing.T, r *gf256Row, rnd *xorshift) (rows [][]byte, coefs []byte) {
	t.Helper()
	if r.cbit {
		rows = gf256CbitTable(r.inputs, r.outputs)
		if rows == nil {
			t.Fatalf("%s is a coefficient-bit row of a shape the generated files hold no table for", r.name)
		}
	} else {
		rows = make([][]byte, r.outputs)
		for i := range rows {
			rows[i] = rnd.bytes(r.inputs)
		}
	}
	coefs = make([]byte, 0, r.inputs*r.outputs)
	for _, row := range rows {
		if len(row) != r.inputs {
			t.Fatalf("a coefficient row of %s holds %d of the %d inputs of the shape", r.name, len(row), r.inputs)
		}
		coefs = append(coefs, row...)
	}
	return rows, coefs
}

// TestGf256ForcedTablesEncodeThePortableBytes builds an encoder of each table of the list on this
// machine and encodes a block with it, which has to give the bytes the portable kernel gives. The test
// guards one invariant. The choice of New and the coefficient argument built at New agree with the
// portable kernel. The rounding of a range and the byte ranges of the goroutines of a call agree with
// the portable kernel too.
func TestGf256ForcedTablesEncodeThePortableBytes(t *testing.T) {
	shapes := [][2]int{{12, 4}, {8, 4}, {4, 4}, {2, 1}, {7, 4}}
	rnd := &xorshift{state: 0x0BADC0DE5EED1234}
	for _, tt := range gf256TestTables() {
		d := tt.d
		t.Run(d.name, func(t *testing.T) {
			if !d.ready() {
				t.Skipf("the CPU has no %s, so the encoder of the table cannot run here", d.name)
			}
			gf256Pinned = tt.pin
			defer func() { gf256Pinned = gf256PinAuto }()
			for _, sp := range shapes {
				for _, goroutines := range []int{1, 4} {
					// A shard size that is not a whole count of iterations of any row. Every case therefore
					// leaves bytes for the tail of the row or for the portable kernel.
					size := 4096 + 5
					rs := mustNew(t, sp[0], sp[1], WithMaxGoroutines(goroutines))
					shards := block(sp[0], sp[1], size, rnd)
					if err := rs.Encode(shards); err != nil {
						t.Fatalf("%dx%d with %d goroutines: encode: %v", sp[0], sp[1], goroutines, err)
					}
					concrete := codecOf(t, rs)
					want := portableParity(concrete, shards)
					for o := 0; o < sp[1]; o++ {
						if !bytes.Equal(shards[sp[0]+o], want[o]) {
							t.Fatalf("%dx%d with %d goroutines: parity shard %d differs from the portable kernel at byte %d (kernel %s)",
								sp[0], sp[1], goroutines, o,
								firstDiff(shards[sp[0]+o], want[o]), concrete.KernelName())
						}
					}
					t.Logf("%s: %dx%d encoded by %s with %d goroutines", d.name, sp[0], sp[1], concrete.KernelName(), goroutines)
				}
			}
		})
	}
}

// TestGf256TablesPickTheRowOfTheShape builds an encoder of every shape a table covers and checks the
// kernel New chose. The kernel has to be the first row of that shape that the matrix of the encoder
// allows, or the groups of the kernel pairs where no row allows it. The test reads the expectation of a
// shape from the tables at or behind the pinned one. The walk of gf256KernelOf reaches a later table
// when the earlier one holds neither a row of the shape nor the pairs that cover the shape. The
// invariant it guards is
// that the order of the rows of a table decides the kernel of an encoder. A coefficient-bit row only
// serves the default matrix the row holds. No row of a table names a kernel that the shape of an encoder
// cannot reach. No shape of a table falls back to the portable kernel. A table without the kernels of
// the table family reaches those of the table behind it.
func TestGf256TablesPickTheRowOfTheShape(t *testing.T) {
	for _, tt := range gf256TestTables() {
		d := tt.d
		t.Run(d.name, func(t *testing.T) {
			if !d.ready() {
				t.Skipf("the CPU has no %s, so New cannot run the rows of the table here", d.name)
			}
			gf256Pinned = tt.pin
			defer func() { gf256Pinned = gf256PinAuto }()
			for _, sp := range gf256TableShapes(d) {
				// The default matrix of the shape is the parity that a coefficient-bit row holds, so
				// that row is the kernel of the encoder.
				cbit := gf256RowOfShape(d, sp, true)
				if cbit != nil {
					concrete := codecOf(t, mustNew(t, sp[0], sp[1]))
					if !gf256FixedParity(concrete.parityCoefs, sp[0], sp[1]) {
						t.Fatalf("%s is a coefficient-bit row of %dx%d and the default parity of the shape is not its matrix", cbit.name, sp[0], sp[1])
					}
					if concrete.KernelName() != cbit.name {
						t.Fatalf("%dx%d with the default matrix runs %s, want %s", sp[0], sp[1], concrete.KernelName(), cbit.name)
					}
				}
				// The Cauchy matrix is no default matrix, so the coefficient-bit rows are out. The
				// kernel of the encoder is the table row of the shape of the first table, at or
				// behind the pinned one, that holds such a row. Where no such table holds a row,
				// the kernel is the name of the grouped coding of the shape. That name comes from
				// the first of those tables that holds the kernel pairs covering the shape. This
				// walk is what gf256KernelOf makes, so a table that answers another kernel of the
				// shape fails here.
				want := wantKernelOfShape(gf256Tables(0), sp)
				if want == "" {
					t.Fatalf("%dx%d: no table at or behind %s holds a row of the shape or the kernel pairs that cover it",
						sp[0], sp[1], d.name)
				}
				concrete := codecOf(t, mustNew(t, sp[0], sp[1], WithCauchyMatrix()))
				if concrete.KernelName() != want {
					t.Fatalf("%dx%d with the Cauchy matrix runs %s, want %s", sp[0], sp[1], concrete.KernelName(), want)
				}
				t.Logf("%s: %dx%d runs %s with the default matrix and %s with the Cauchy matrix",
					d.name, sp[0], sp[1], cbitNameOf(cbit), want)
			}
		})
	}
}

// wantKernelOfShape returns the kernel an encoder of the shape sp with the Cauchy matrix runs. The
// answer is the name of the table row of the shape of the first of the tables that holds such a row.
// Where no table of the walk holds such a row, the answer is the name of the grouped coding of the
// shape. That name comes from the first of those tables that holds the kernel pairs covering the shape.
// The tables are the walk of gf256KernelOf, in its order of preference. The empty string says that no
// table of the walk holds either. The caller reports that answer as a failure, because the shape of a
// row of a table always reaches a generated kernel.
func wantKernelOfShape(tables []*gf256Dispatch, sp [2]int) string {
	for _, d := range tables {
		if r := gf256RowOfShape(d, sp, false); r != nil {
			return r.name
		}
		if gf256PairsCoverShape(d, sp) {
			return fmt.Sprintf("groups of %dx%d", sp[0], sp[1])
		}
	}
	return ""
}

// gf256PairsCoverShape reports whether the table holds the kernel pairs that code the shape of a coding
// that writes its own outputs. Every group of the shape, cut into at most gf256GroupMax inputs and at
// most gf256GroupMax outputs, has a pair. The pair holds the overwrite kernel where the pair is the
// first input group of its output group. The pair holds the kernel that binary XORs into the outputs
// otherwise.
func gf256PairsCoverShape(d *gf256Dispatch, sp [2]int) bool {
	for outFrom := 0; outFrom < sp[1]; outFrom += gf256GroupMax {
		outputs := min(sp[1]-outFrom, gf256GroupMax)
		for inFrom := 0; inFrom < sp[0]; inFrom += gf256GroupMax {
			inputs := min(sp[0]-inFrom, gf256GroupMax)
			s := gf256SmallOf(d, inputs, outputs)
			if s == nil {
				return false
			}
			if inFrom == 0 && s.kernel == nil {
				return false
			}
			if inFrom > 0 && s.addKernel == nil {
				return false
			}
		}
	}
	return true
}

// gf256TableShapes returns the shape of every row of a dispatch table once, in the order of the rows.
func gf256TableShapes(d *gf256Dispatch) [][2]int {
	var shapes [][2]int
	for _, r := range d.rows {
		sp := [2]int{r.inputs, r.outputs}
		found := false
		for _, have := range shapes {
			if have == sp {
				found = true
				break
			}
		}
		if !found {
			shapes = append(shapes, sp)
		}
	}
	return shapes
}

// gf256RowOfShape returns the first row of the table of the shape whose coefficient-bit flag is cbit, or
// nil when the table holds no such row.
func gf256RowOfShape(d *gf256Dispatch, sp [2]int, cbit bool) *gf256Row {
	for i := range d.rows {
		r := &d.rows[i]
		if r.inputs == sp[0] && r.outputs == sp[1] && r.cbit == cbit {
			return r
		}
	}
	return nil
}

// cbitNameOf is the name of a row, or "table" for the absence of one.
func cbitNameOf(r *gf256Row) string {
	if r == nil {
		return "table"
	}
	return r.name
}

// TestGf256ChosenIsTheHeadOfTheOrder compares the table the choice of the package names with the list
// the order of preference of the architecture builds. The test runs the comparison for no instruction
// set taken away, for the set of the first option of the package, and for every set at once.
//
// The invariant the test guards: gf256Chosen answers the table at the head of the order that
// gf256TablesTo builds, and nil where that order holds no table.
func TestGf256ChosenIsTheHeadOfTheOrder(t *testing.T) {
	gf256Pinned = gf256PinAuto
	for _, off := range []isaMask{0, isaOptionCases[0].off, isaAllOff} {
		tables := gf256Tables(off)
		got := gf256Chosen(off)
		if len(tables) == 0 {
			if got != nil {
				t.Errorf("with the instruction sets %#x taken away the choice names the %s table of an empty order",
					off, got.name)
			}
			continue
		}
		if got != tables[0] {
			t.Errorf("with the instruction sets %#x taken away the choice names the %s table, whose head is the %s table",
				off, got.name, tables[0].name)
		}
	}
}

// gf256NibbleTarget is one target of the nibble family of an architecture. The test file of each
// architecture lists them in gf256NibbleTargets.
type gf256NibbleTarget struct {
	// prefix is the start of the names of the kernels of the target, up to the first underscore.
	prefix string
	// width is the byte length of one nibble table in the coefficient block of those kernels.
	width int
}

// TestGf256RowsReadTheirTableNibble checks that every row of a nibble table runs kernels lowered at the
// width of that table. A coefficient block holds the low-nibble table across that width and the
// high-nibble table after it. A kernel of another width reads the tables of the wrong coefficient, and its
// output still looks coded. The test reads kernel names, so it also checks the tables this CPU cannot run.
func TestGf256RowsReadTheirTableNibble(t *testing.T) {
	targets := gf256NibbleTargets()
	nibbleTables := 0
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		if d.nibble == 0 {
			continue
		}
		nibbleTables++
		t.Run(d.name, func(t *testing.T) {
			for j := range d.rows {
				r := &d.rows[j]
				gf256CheckKernelNibble(t, d, targets, "kernel", r.kernel)
				gf256CheckKernelNibble(t, d, targets, "add kernel", r.addKernel)
				gf256CheckKernelNibble(t, d, targets, "masked kernel", r.tail)
			}
		})
	}
	if nibbleTables == 0 {
		t.Errorf("no dispatch table of this architecture builds a nibble coefficient argument, so the check of the widths of its kernels guards nothing")
	}
}

// gf256CheckKernelNibble fails when kernel was lowered at another width than the nibble of the table d,
// or when its name starts with no prefix of targets. A nil kernel passes, because a row may lack the form.
func gf256CheckKernelNibble(t *testing.T, d *gf256Dispatch, targets []gf256NibbleTarget, form string,
	kernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)) {
	if kernel == nil {
		return
	}
	name := gf256KernelName(kernel)
	prefix := name
	if i := strings.IndexByte(prefix, '_'); i >= 0 {
		prefix = prefix[:i]
	}
	for _, target := range targets {
		if target.prefix == prefix {
			if target.width != d.nibble {
				t.Errorf("the %s table builds its coefficient argument at %d bytes, while the %s %s of a row was lowered at %d",
					d.name, d.nibble, form, name, target.width)
			}
			return
		}
	}
	t.Errorf("the %s table holds the %s %s, whose target %s names no nibble width of this architecture",
		d.name, form, name, prefix)
}
