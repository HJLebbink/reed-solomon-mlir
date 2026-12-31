//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"testing"
)

// These tests compare the generated kernels with the Go code. Each runs on every table that the CPU can use.

// place is the index in gf256Dispatches.
type gf256TestTable struct {
	d     *gf256Dispatch
	place int
}

func gf256TestTables() []gf256TestTable {
	tables := make([]gf256TestTable, len(gf256Dispatches))
	for i := range gf256Dispatches {
		tables[i] = gf256TestTable{d: &gf256Dispatches[i], place: i}
	}
	return tables
}

// use hides the instruction sets of the faster tables, so that New picks this one. It skips the test on a CPU that
// cannot run the table.
func (tt gf256TestTable) use(t testing.TB) {
	t.Helper()
	cpu := cpuISA
	if !cpu.runs(tt.d.isa) {
		t.Skipf("the CPU cannot run the kernels of the %s table", tt.d.name)
	}
	var isa isaMask
	for i := range gf256Dispatches[tt.place:] {
		isa |= gf256Dispatches[tt.place+i].isa
	}
	cpuISA &= isa
	t.Cleanup(func() { cpuISA = cpu })
}

func forEachGf256Table(t *testing.T, check func(t *testing.T, tt gf256TestTable)) {
	for _, tt := range gf256TestTables() {
		t.Run(tt.d.name, func(t *testing.T) {
			tt.use(t)
			check(t, tt)
		})
	}
}

// gf256CheckPlan also compares the bytes around the range, and checks that the inputs do not change.
func gf256CheckPlan(t *testing.T, tables []*gf256Dispatch, inputs, outputs int, coefs []byte, clear bool,
	rnd *xorshift, lengths ...int) {
	t.Helper()
	p := gf256CallPlanOf(tables, inputs, outputs, coefs, clear)
	if p == nil {
		t.Fatalf("%dx%d, clear %t: no table gives a plan", inputs, outputs, clear)
	}
	for _, n := range lengths {
		for _, start := range []int{0, 7, 63} {
			in, out := make([][]byte, inputs), make([][]byte, outputs)
			for i := range in {
				in[i] = rnd.bytes(start + n + 64)
			}
			for i := range out {
				out[i] = rnd.bytes(start + n + 64)
			}
			given, want := cloneShards(in), cloneShards(out)
			tableKernel{}.code(coefs, given, want, start, start+n, clear)
			p.code(in, out, start, start+n)
			if !slices.EqualFunc(out, want, bytes.Equal) || !slices.EqualFunc(in, given, bytes.Equal) {
				t.Fatalf("%dx%d, clear %t, %d bytes from %d on: the plan writes other bytes than the portable kernel",
					inputs, outputs, clear, n, start)
			}
		}
	}
}

// gf256PlanLengths returns lengths around one pass, and longer ones with a rest.
func gf256PlanLengths(bytes int) []int {
	return []int{1, bytes - 1, bytes, bytes + 1, 3*bytes + 17, 4096 + 5}
}

// TestGf256KernelsMatchThePortableKernel runs every kernel alone. Otherwise a table could hide a wrong kernel behind
// another one of the same shape.
func TestGf256KernelsMatchThePortableKernel(t *testing.T) {
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		rnd := &xorshift{state: 0x9E3779B97F4A7C15 + uint64(tt.place)}
		check := func(name string, d gf256Dispatch, inputs, outputs, bytes int, coefs []byte, clear bool) {
			t.Run(fmt.Sprintf("%s/clear=%t", name, clear), func(t *testing.T) {
				d.nibble = tt.d.nibble
				if coefs == nil {
					coefs = rnd.bytes(inputs * outputs)
				}
				gf256CheckPlan(t, []*gf256Dispatch{&d}, inputs, outputs, coefs, clear, rnd, gf256PlanLengths(bytes)...)
			})
		}
		for _, r := range tt.d.rows {
			d := gf256Dispatch{rows: []gf256Row{r}}
			check(gf256KernelFuncName(r.kernel), d, r.inputs, r.outputs, r.bytes, r.fixed, true)
			if r.addKernel != nil {
				check(gf256KernelFuncName(r.addKernel), d, r.inputs, r.outputs, r.bytes, nil, false)
			}
		}
		for _, s := range tt.d.small {
			name := fmt.Sprintf("pair %dx%d", s.inputs, s.outputs)
			narrow := s
			narrow.wideKernel, narrow.wideAddKernel = nil, nil
			for _, clear := range []bool{true, false} {
				check(name, gf256Dispatch{small: []gf256Small{s}}, s.inputs, s.outputs, s.bytes, nil, clear)
				if s.wideKernel != nil {
					check(name+" narrow", gf256Dispatch{small: []gf256Small{narrow}}, s.inputs, s.outputs, s.bytes, nil, clear)
				}
			}
		}
	})
}

// TestGf256EveryShapeHasAPlan checks that no shape falls back to the Go code, which is many times slower. The wide
// shapes need several calls in both directions.
func TestGf256EveryShapeHasAPlan(t *testing.T) {
	shapes := [][2]int{{40, 8}, {100, 20}, {200, 56}}
	for inputs := 1; inputs <= 24; inputs++ {
		for outputs := 1; outputs <= 12; outputs++ {
			shapes = append(shapes, [2]int{inputs, outputs})
		}
	}
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		rnd := &xorshift{state: 0x20261206FAF0E69C}
		for _, sp := range shapes {
			for _, clear := range []bool{true, false} {
				gf256CheckPlan(t, gf256Tables(cpuISA), sp[0], sp[1], rnd.bytes(sp[0]*sp[1]), clear, rnd, 512+5)
			}
		}
	})
}

// TestGf256RowsServeTheirShape checks that New runs each row. A row with a built-in matrix runs only when that is the
// default matrix of the shape.
func TestGf256RowsServeTheirShape(t *testing.T) {
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		for _, r := range tt.d.rows {
			opt := WithCauchyMatrix()
			if r.fixed != nil {
				opt = WithInversionCache(true)
			}
			got := codecOf(t, mustNew(t, r.inputs, r.outputs, opt)).KernelName()
			if want := gf256KernelFuncName(r.kernel); got != want {
				t.Errorf("%dx%d runs %s, want its row %s", r.inputs, r.outputs, got, want)
			}
		}
	})
}

func TestMinIOShapeRecordsOnEveryForcedTable(t *testing.T) {
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		minioShapeRecords(t, func(_, data, parity int) Encoder { return mustNew(t, data, parity) })
	})
}

// gf256CountingTables replaces the tables by kernels that write nothing and count their calls.
func gf256CountingTables(t *testing.T) (writes, adds *int) {
	writes, adds = new(int), new(int)
	tables := gf256Dispatches
	pair := gf256Small{bytes: 64,
		kernel:    func([]gf256Matrix, [][]byte, [][]byte, int, int) { *writes++ },
		addKernel: func([]gf256Matrix, [][]byte, [][]byte, int, int) { *adds++ },
	}
	var pairs []gf256Small
	for _, sp := range [][2]int{{1, 1}, {1, 2}, {2, 1}} {
		pair.inputs, pair.outputs = sp[0], sp[1]
		pairs = append(pairs, pair)
	}
	gf256Dispatches = []gf256Dispatch{{small: pairs}}
	clearPlans := func() { clear(gf256PlanTable[:]) }
	clearPlans()
	t.Cleanup(func() {
		gf256Dispatches = tables
		clearPlans()
	})
	return writes, adds
}

// TestGf256CallsRunTheKernelsOfTheirPlan counts calls, because the Go code would write the same bytes and hide a kernel
// that never runs.
func TestGf256CallsRunTheKernelsOfTheirPlan(t *testing.T) {
	writes, adds := gf256CountingTables(t)
	own, other := []byte{2}, []byte{3}
	k := gf256KernelOf(own, 1, 1, 0)
	in, out := [][]byte{make([]byte, 128)}, [][]byte{make([]byte, 128)}
	k.code(own, in, out, 0, 128, true)
	k.code(other, in, out, 0, 128, true)
	k.code(own, in, out, 0, 128, false)
	if *writes != 2 || *adds != 1 {
		t.Errorf("three calls ran the writing kernel %d times and the adding one %d times, want 2 and 1", *writes, *adds)
	}
}

// TestGf256PlansBelongToTheirCoding uses codings that differ in one field. Sharing a plan would write wrong bytes, or
// run an instruction that an option forbids.
func TestGf256PlansBelongToTheirCoding(t *testing.T) {
	gf256CountingTables(t)
	type coding struct {
		isa             isaMask
		inputs, outputs int
		coefs           string
		clear           bool
	}
	seen := map[*gf256Plan]coding{}
	for _, c := range []coding{
		{0, 1, 1, "2", true}, {isaAVX2, 1, 1, "2", true}, {0, 1, 1, "3", true}, {0, 1, 1, "2", false},
		{0, 1, 2, "23", true}, {0, 2, 1, "23", true},
	} {
		plan := func() *gf256Plan { return gf256PlanCached(c.isa, c.inputs, c.outputs, []byte(c.coefs), c.clear) }
		p := plan()
		if of, held := seen[p]; held {
			t.Errorf("%+v got the plan of %+v", c, of)
		}
		if plan() != p {
			t.Errorf("%+v built its plan twice", c)
		}
		seen[p] = c
	}
}

// TestGf256PlanStopsAtAShortShard checks for a panic. The kernel would otherwise write behind the shard, into its spare
// capacity.
func TestGf256PlanStopsAtAShortShard(t *testing.T) {
	gf256CountingTables(t)
	whole, short := [][]byte{make([]byte, 128)}, [][]byte{make([]byte, 64, 128)}
	k := gf256KernelOf([]byte{2}, 1, 1, 0)
	for _, call := range [][2][][]byte{{whole, short}, {short, whole}} {
		if panicMessage(func() { k.code([]byte{2}, call[0], call[1], 0, 128, true) }) == "" {
			t.Error("a call past the end of a shard ran")
		}
	}
}
