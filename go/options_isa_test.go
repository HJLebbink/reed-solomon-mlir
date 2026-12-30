//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"testing"
)

// The tests of the instruction set options of options_isa.go.
//
// An option moves one dispatch table, or several, out of the running of one codec, so the tests name
// the table that the choice of New then reaches. Three invariants hold on every machine:
//
//   - The option leaves the mask of its instruction set in the config of the codec. The mask stays
//     there whichever order the options of a codec came in. The last option that names one instruction
//     set decides that instruction set.
//   - An option takes away a table that is built with the instruction set of the option, so the table is
//     no longer a candidate. Every candidate that is left is a table that the CPU reported the features
//     of. The choice therefore never runs an instruction that the CPU lacks, whatever the options say.
//   - The bytes a codec with options codes are those of the portable kernel, for an encode and for a
//     rebuild alike.
//
// An option of another architecture, and an option of an instruction set that no kernel of this package
// is built with, takes no table away. Their rows of the tables below show that: the kernel name of such
// an option is the name of the codec built without options.

// isaOptionCase is one instruction set option of the package, with the mask its option records when it
// takes that instruction set away.
type isaOptionCase struct {
	// name is the name of the option.
	name string
	// set hands the option that records what enabled asks for this instruction set.
	set func(enabled bool) Option
	// off is the mask the option leaves in the config of a codec when called with false.
	off isaMask
}

// isaOptionCases lists the eight instruction set options of the package.
var isaOptionCases = []isaOptionCase{
	{name: "WithSSE2", set: WithSSE2, off: isaSSE2},
	{name: "WithSSSE3", set: WithSSSE3, off: isaSSSE3},
	{name: "WithAVX2", set: WithAVX2, off: isaAVX2},
	{name: "WithAVX512", set: WithAVX512, off: isaAVX512},
	{name: "WithGFNI", set: WithGFNI, off: isaGFNI512},
	{name: "WithAVXGFNI", set: WithAVXGFNI, off: isaGFNI256},
	{name: "WithNEON", set: WithNEON, off: isaNEON},
	{name: "WithSVE", set: WithSVE, off: isaSVE},
}

// isaAllOff is the mask that takes every instruction set an option names away from a codec, which is
// the state of a codec that codes with the portable kernel alone.
const isaAllOff = isaSSE2 | isaSSSE3 | isaAVX2 | isaAVX512 | isaGFNI512 | isaGFNI256 | isaNEON | isaSVE

// isaOffOptions hands the options that take the instruction sets of off away, each called with false.
func isaOffOptions(off isaMask) []Option {
	var opts []Option
	for _, c := range isaOptionCases {
		if off&c.off != 0 {
			opts = append(opts, c.set(false))
		}
	}
	return opts
}

// isaAllOffOptions hands the eight options of the package each called with false, which builds the
// codec that codes every byte through the portable kernel on any machine.
func isaAllOffOptions() []Option { return isaOffOptions(isaAllOff) }

// isaCombos are the combinations that take more than one instruction set away: the steps that each
// architecture walks down. An architecture ignores the options of the other one, so one list covers both.
var isaCombos = []isaMask{
	isaGFNI512 | isaGFNI256,
	isaAVX512 | isaGFNI512 | isaGFNI256,
	isaAVX512 | isaAVX2,
	isaSSE2 | isaSSSE3,
	isaSVE | isaNEON,
}

// isaShapes are the shapes whose kernel name the tests of this file report. The list holds the two
// shapes of a storage server and the square that every table holds a row of. The list holds the narrow
// shape that a rebuild of one lost shard codes, and the wide shape of a rebuild of three. The list
// holds a shape wider than the grid of kernel pairs. No table holds a row of that shape, so the shape
// runs as groups.
var isaShapes = [][2]int{{8, 4}, {12, 4}, {4, 4}, {2, 1}, {13, 3}, {16, 8}}

// isaSizes are the shard sizes of these tests. The list holds one size below a page and one just past a
// page. No row of any table covers the second size in whole iterations.
var isaSizes = []int{1000, 4096 + 5}

// TestIsaOptionsRecordTheirMask checks what one option leaves in the config of a codec. The invariant is
// that the option sets the bit of its own instruction set and no other. The last option that names one
// instruction set decides that instruction set. False then true leaves the set allowed, and true then
// false takes it away.
func TestIsaOptionsRecordTheirMask(t *testing.T) {
	for _, c := range isaOptionCases {
		for _, step := range []struct {
			calls []bool
			want  isaMask
		}{
			{[]bool{false}, c.off}, {[]bool{true}, 0}, {[]bool{false, true}, 0}, {[]bool{true, false}, c.off},
		} {
			var got config
			for _, enabled := range step.calls {
				c.set(enabled)(&got)
			}
			if got.isaOff != step.want {
				t.Fatalf("%s called with %v recorded %#04x in the config, want %#04x", c.name, step.calls, got.isaOff, step.want)
			}
		}
	}
	// Every bit the options name is distinct, so eight options cannot hide one another.
	if all := isaMask(1) << len(isaOptionCases); all-1 != isaAllOff {
		t.Fatalf("the eight instruction set options fill %#04x of the mask, want %#04x",
			isaAllOff, all-1)
	}
}

// TestIsaOptionsTakeTheirTablesOutOfTheChoice checks the tables that the mask of a codec leaves standing.
// The invariant is that a table is a candidate for a codec only where the codec left every instruction set
// of the table allowed. Every candidate is a table that the CPU reported the features of, so an option
// never makes the package run an instruction the CPU lacks.
func TestIsaOptionsTakeTheirTablesOutOfTheChoice(t *testing.T) {
	gf256Pinned = gf256PinAuto
	all := gf256Tables(0)
	for _, d := range all {
		if !d.ready() {
			t.Fatalf("the %s table stands, whose features the CPU does not report", d.name)
		}
	}
	for _, c := range isaOptionCases {
		// A table built with the set loses its candidacy, and every other table keeps its place.
		want := slices.DeleteFunc(slices.Clone(all), func(d *gf256Dispatch) bool { return d.isa&c.off != 0 })
		if got := gf256Tables(c.off); !slices.Equal(got, want) {
			t.Fatalf("%s(false) leaves the tables %s, want %s", c.name, gf256TableNames(got), gf256TableNames(want))
		}
		if d := gf256Chosen(c.off); d != nil && d.isa&c.off != 0 {
			t.Fatalf("%s(false) still chooses the %s table", c.name, d.name)
		}
	}
	// No table of this architecture is built with an instruction set that no option names. Every
	// instruction set at once therefore leaves the codec no table, and New reaches the portable kernel.
	if left := gf256Tables(isaAllOff); len(left) != 0 {
		t.Fatalf("with every instruction set taken away %d tables still stand, the first of them %s",
			len(left), left[0].name)
	}
	if d := gf256Chosen(isaAllOff); d != nil {
		t.Fatalf("with every instruction set taken away the %s table still stands", d.name)
	}
}

// TestIsaOptionsLeaveTheKernelOfTheCpu builds a codec of every shape of isaShapes with every instruction set
// option set to false and to true, and with the combinations of isaCombos. The invariant is that an option
// only moves the choice of New. The bytes of an encode and of a rebuild stay those of the portable kernel.
// An option called with true asks for the tables of the CPU back, so it leaves the kernel of a codec
// without options. The kernel of a codec that was told to code without every instruction set is the
// portable kernel itself.
func TestIsaOptionsLeaveTheKernelOfTheCpu(t *testing.T) {
	gf256Pinned = gf256PinAuto
	t.Logf("the tables of this CPU are %s", gf256TableNames(gf256Tables(0)))
	var allOn []Option
	for _, c := range isaOptionCases {
		allOn = append(allOn, c.set(true))
	}
	for _, sp := range isaShapes {
		data, parity := sp[0], sp[1]
		plain := codecOf(t, mustNew(t, data, parity, isaAllOffOptions()...))
		if want := (tableKernel{}).name(); plain.KernelName() != want {
			t.Fatalf("%dx%d built without every instruction set runs %s, want the portable kernel",
				data, parity, plain.KernelName())
		}
		base := codecOf(t, mustNew(t, data, parity))
		t.Logf("%dx%d runs %s", data, parity, base.KernelName())
		isaCheckBytes(t, base, plain, data, parity)
		for i, c := range isaOptionCases {
			for _, opts := range [][]Option{allOn[i : i+1], allOn} {
				if got := codecOf(t, mustNew(t, data, parity, opts...)).KernelName(); got != base.KernelName() {
					t.Fatalf("%dx%d with %d options called with true, among them %s, runs %s, want the kernel of the CPU, which is %s",
						data, parity, len(opts), c.name, got, base.KernelName())
				}
			}
			isaCheckBytes(t, codecOf(t, mustNew(t, data, parity, c.set(false))), plain, data, parity)
		}
		for _, off := range isaCombos {
			isaCheckBytes(t, codecOf(t, mustNew(t, data, parity, isaOffOptions(off)...)), plain, data, parity)
		}
	}
}

// isaCheckBytes codes one block of the shape with the codec of the test and with plain, the codec that
// codes through the portable kernel. The invariant is that both codecs write the same parity bytes. Both
// codecs also give back the bytes of the block for a rebuild.
func isaCheckBytes(t *testing.T, got, plain *reedSolomon, data, parity int) {
	t.Helper()
	for _, size := range isaSizes {
		seed := 0x9E3779B97F4A7C15 ^ uint64(size*131+data*17+parity)
		coded := codedBlock(t, got, data, parity, size, seed)
		want := codedBlock(t, plain, data, parity, size, seed)
		for i := range want {
			if !bytes.Equal(coded[i], want[i]) {
				t.Fatalf("%dx%d size %d: %s wrote shard %d differing from the portable kernel at byte %d",
					data, parity, size, got.KernelName(), i, firstDiff(coded[i], want[i]))
			}
		}
		// One data shard and, where the shape can spare it, one parity shard go missing.
		lost := []int{0}
		if parity >= 2 {
			lost = append(lost, data+parity-1)
		}
		for _, codec := range []*reedSolomon{got, plain} {
			if why := rebuildDiffers(codec, want, lost...); why != "" {
				t.Fatalf("%dx%d size %d: %s: %s", data, parity, size, codec.KernelName(), why)
			}
		}
	}
}

// TestIsaOptionsApplyToLowLevelCalls reports the kernel that the low level calls of a value run with every
// instruction set option, false and true. The test compares the bytes of those calls with the bytes of a
// value that was told to code without every instruction set. The invariant is that the options reach the
// low level calls too. No setting of an option changes the product of a coefficient.
func TestIsaOptionsApplyToLowLevelCalls(t *testing.T) {
	gf256Pinned = gf256PinAuto
	const size = 4096 + 7
	rnd := &xorshift{state: 0x13579BDF02468ACE}
	in := rnd.bytes(size)
	var plain LowLevel
	plain.WithOptions(isaAllOffOptions()...)
	for _, c := range isaOptionCases {
		for _, enabled := range []bool{false, true} {
			var l LowLevel
			l.WithOptions(c.set(enabled))
			t.Logf("LowLevel: %s(%t): %s", c.name, enabled, l.KernelName())
			for _, coef := range []byte{0, 1, 2, 0x8d, 0xff} {
				got := make([]byte, size)
				want := make([]byte, size)
				l.GalMulSlice(coef, in, got)
				plain.GalMulSlice(coef, in, want)
				if !bytes.Equal(got, want) {
					t.Fatalf("coefficient %#x with %s(%t): the low level call wrote bytes differing from"+
						" the portable kernel at byte %d", coef, c.name, enabled, firstDiff(got, want))
				}
				gotXor := make([]byte, size)
				wantXor := make([]byte, size)
				copy(gotXor, in)
				copy(wantXor, in)
				l.GalMulSliceXor(coef, in, gotXor)
				plain.GalMulSliceXor(coef, in, wantXor)
				if !bytes.Equal(gotXor, wantXor) {
					t.Fatalf("coefficient %#x with %s(%t): the low level XOR call wrote bytes differing from"+
						" the portable kernel at byte %d", coef, c.name, enabled, firstDiff(gotXor, wantXor))
				}
			}
		}
	}
	// A value that was handed no option at all multiplies with the kernel of the CPU, which is the
	// state the enabling of an option asks for.
	var l LowLevel
	l.WithOptions(isaAllOffOptions()...)
	l.WithOptions()
	if l.KernelName() != (LowLevel{}).KernelName() {
		t.Fatalf("a low level value with no option runs %s, want %s", l.KernelName(), (LowLevel{}).KernelName())
	}
}

// TestIsaOptionsNameTheKernelOfEachTable reports the kernel that New picks for every shape of isaShapes
// with the choice pinned to each table the CPU serves. The test compares the bytes of an encode and of a
// rebuild with those of the portable kernel. The invariant is that every table of this machine really
// codes the shapes of isaShapes. The option that names the instruction sets of a table is what takes that
// table away.
func TestIsaOptionsNameTheKernelOfEachTable(t *testing.T) {
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		d := tt.d
		for _, sp := range isaShapes {
			data, parity := sp[0], sp[1]
			concrete := codecOf(t, mustNew(t, data, parity, WithMaxGoroutines(1)))
			plain := codecOf(t, mustNew(t, data, parity, isaAllOffOptions()...))
			t.Logf("table %-9s %#04x %dx%d: %s", d.name, d.isa, data, parity, concrete.KernelName())
			// Every instruction set of this machine is allowed, so the codec may not be handed to the
			// portable kernel. That would mean that the pinned table refused a shape.
			if concrete.KernelName() == plain.KernelName() {
				t.Fatalf("%dx%d with the %s table pinned runs the portable kernel", data, parity, d.name)
			}
			isaCheckBytes(t, concrete, plain, data, parity)
		}
		// The option that names the sets of this table takes the table out of the choice again, which
		// is the other half of the same rule.
		gf256Pinned = gf256PinAuto
		if got := gf256Chosen(d.isa); got == d {
			t.Fatalf("taking the instruction sets %#04x of the %s table away leaves the table standing",
				d.isa, d.name)
		}
	})
}

// gf256TableNames lists the names of tables, for a report and for a failure message.
func gf256TableNames(tables []*gf256Dispatch) string {
	var names []string
	for _, d := range tables {
		names = append(names, d.name)
	}
	return fmt.Sprint(names)
}
