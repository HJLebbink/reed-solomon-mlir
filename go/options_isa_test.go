//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"runtime"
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
	// arch names the architecture whose tables the option bears on, for the report of the test.
	arch string
}

// isaOptionCases lists the eight instruction set options of the package.
var isaOptionCases = []isaOptionCase{
	{name: "WithSSE2", set: WithSSE2, off: isaSSE2, arch: "amd64"},
	{name: "WithSSSE3", set: WithSSSE3, off: isaSSSE3, arch: "amd64"},
	{name: "WithAVX2", set: WithAVX2, off: isaAVX2, arch: "amd64"},
	{name: "WithAVX512", set: WithAVX512, off: isaAVX512, arch: "amd64"},
	{name: "WithGFNI", set: WithGFNI, off: isaGFNI512, arch: "amd64"},
	{name: "WithAVXGFNI", set: WithAVXGFNI, off: isaGFNI256, arch: "amd64"},
	{name: "WithNEON", set: WithNEON, off: isaNEON, arch: "arm64"},
	{name: "WithSVE", set: WithSVE, off: isaSVE, arch: "arm64"},
}

// isaAllOff is the mask that takes every instruction set an option names away from a codec, which is
// the state of a codec that codes with the portable kernel alone.
const isaAllOff = isaSSE2 | isaSSSE3 | isaAVX2 | isaAVX512 | isaGFNI512 | isaGFNI256 | isaNEON | isaSVE

// isaAllOffOptions hands the eight options of the package each called with false, which builds the
// codec that codes every byte through the portable kernel on any machine.
func isaAllOffOptions() []Option {
	opts := make([]Option, 0, len(isaOptionCases))
	for _, c := range isaOptionCases {
		opts = append(opts, c.set(false))
	}
	return opts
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
		off := config{}
		c.set(false)(&off)
		if off.isaOff != c.off {
			t.Fatalf("%s(false) recorded %#04x in the config, want %#04x", c.name, off.isaOff, c.off)
		}
		allowed := config{}
		c.set(true)(&allowed)
		if allowed.isaOff != 0 {
			t.Fatalf("%s(true) recorded %#04x in the config, want nothing", c.name, allowed.isaOff)
		}
		// The same option twice, in both orders, which is what two callers that hand a codec their
		// own wish have to be able to rely on.
		offTrue := config{}
		c.set(false)(&offTrue)
		c.set(true)(&offTrue)
		if offTrue.isaOff != 0 {
			t.Fatalf("%s(false) and then %s(true) left %#04x in the config, want nothing",
				c.name, c.name, offTrue.isaOff)
		}
		trueOff := config{}
		c.set(true)(&trueOff)
		c.set(false)(&trueOff)
		if trueOff.isaOff != c.off {
			t.Fatalf("%s(true) and then %s(false) left %#04x in the config, want %#04x",
				c.name, c.name, trueOff.isaOff, c.off)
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
// of the table allowed. Every candidate that is left is a table that the CPU reported the features of. The second half is the rule that an option never makes the package run an instruction
// the CPU lacks.
func TestIsaOptionsTakeTheirTablesOutOfTheChoice(t *testing.T) {
	gf256Pinned = gf256PinAuto
	all := gf256Tables(0)
	for _, c := range isaOptionCases {
		standing := gf256Tables(c.off)
		// A table that names the bit loses its candidacy, and every table that keeps it is one the
		// CPU reported the features of.
		for _, s := range standing {
			if s.isa&c.off != 0 {
				t.Fatalf("%s(false) still leaves the %s table standing, which is built with that set",
					c.name, s.name)
			}
			if !s.ready() {
				t.Fatalf("%s(false) leaves the %s table standing, whose features the CPU does not report",
					c.name, s.name)
			}
		}
		for i := range gf256Dispatches {
			d := &gf256Dispatches[i]
			if d.isa&c.off == 0 {
				continue
			}
			if gf256Chosen(c.off) == d {
				t.Fatalf("%s(false) still chooses the %s table", c.name, d.name)
			}
		}
		// A table the CPU has and that the option does not name keeps its place in the list.
		for _, s := range all {
			if s.isa&c.off != 0 {
				continue
			}
			found := false
			for _, kept := range standing {
				if kept == s {
					found = true
				}
			}
			if !found {
				t.Fatalf("%s(false) dropped the %s table, which is not built with that set",
					c.name, s.name)
			}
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

// TestIsaOptionsLeaveTheKernelOfTheCpu reports the kernel that New picks for every shape of isaShapes, for
// every instruction set option set to false and to true. The test compares the bytes of an encode and of a
// rebuild with those of the portable kernel. The invariant is that an option only moves the choice of New.
// The bytes stay those of the portable kernel. The kernel of a codec that was told to code without every
// instruction set is the portable kernel itself.
func TestIsaOptionsLeaveTheKernelOfTheCpu(t *testing.T) {
	gf256Pinned = gf256PinAuto
	portable := tableKernel{}.name()
	t.Logf("machine %s/%s: the tables of this CPU are %s", runtime.GOOS, runtime.GOARCH,
		gf256TableNames(0))
	for _, sp := range isaShapes {
		data, parity := sp[0], sp[1]
		// The kernel of the codec built without any option, which is the reference of the bytes below.
		plain := codecOf(t, mustNew(t, data, parity, isaAllOffOptions()...))
		if plain.KernelName() != portable {
			t.Fatalf("%dx%d built without every instruction set runs %s, want the portable kernel",
				data, parity, plain.KernelName())
		}
		// The kernel of a codec built with no option at all. The enabling of an option asks for the
		// tables of the CPU back and reaches past none of them, so it has to give this name back.
		base := codecOf(t, mustNew(t, data, parity))
		t.Logf("%dx%d: no option: %s; every option false: %s",
			data, parity, base.KernelName(), plain.KernelName())
		for _, c := range isaOptionCases {
			for _, enabled := range []bool{false, true} {
				concrete := codecOf(t, mustNew(t, data, parity, c.set(enabled)))
				if enabled && concrete.KernelName() != base.KernelName() {
					t.Fatalf("%dx%d with %s(true) runs %s, want the kernel of the CPU, which is %s",
						data, parity, c.name, concrete.KernelName(), base.KernelName())
				}
				t.Logf("%dx%d: %s(%t) [%s]: %s", data, parity, c.name, enabled, c.arch,
					concrete.KernelName())
				isaCheckBytes(t, concrete, plain, data, parity)
			}
		}
	}
}

// isaCheckBytes encodes one block of the shape with the codec of the test and with the codec that codes
// through the portable kernel. The helper rebuilds the same lost shards with both. The invariant is that
// both codecs write the same parity bytes. Both codecs also give back the same bytes for a rebuild.
func isaCheckBytes(t *testing.T, got, plain *reedSolomon, data, parity int) {
	t.Helper()
	for _, size := range isaSizes {
		rnd := &xorshift{state: 0x9E3779B97F4A7C15 ^ uint64(size*131+data*17+parity)}
		pristine := block(data, parity, size, rnd)
		original := cloneShards(pristine)
		if err := got.Encode(original); err != nil {
			t.Fatalf("%dx%d size %d: the block does not encode: %v", data, parity, size, err)
		}
		// The parity of the portable kernel over the same data shards is the reference of the encode.
		want := portableParity(got, pristine)
		for p := 0; p < parity; p++ {
			if !bytes.Equal(original[data+p], want[p]) {
				t.Fatalf("%dx%d size %d: %s wrote parity shard %d differing from the portable kernel at byte %d",
					data, parity, size, got.KernelName(), p, firstDiff(original[data+p], want[p]))
			}
		}

		// One data shard and, where the shape can spare it, one parity shard go missing, which is a
		// set both codecs can rebuild. truth holds the block as the codec of the test encoded it, which
		// is what a rebuild of either codec has to give back.
		lost := []int{0}
		if parity >= 2 {
			lost = append(lost, data+parity-1)
		}
		truth := cloneShards(original)
		broken := make([][]byte, data+parity)
		copy(broken, truth)
		ref := cloneShards(pristine)
		if err := plain.Encode(ref); err != nil {
			t.Fatalf("%dx%d size %d: the portable codec does not encode: %v", data, parity, size, err)
		}
		refBroken := make([][]byte, data+parity)
		copy(refBroken, ref)
		for _, index := range lost {
			broken[index] = nil
			refBroken[index] = nil
		}
		if err := got.Reconstruct(broken); err != nil {
			t.Fatalf("%dx%d size %d: reconstruct lost %v: %v", data, parity, size, lost, err)
		}
		if err := plain.Reconstruct(refBroken); err != nil {
			t.Fatalf("%dx%d size %d: the portable codec cannot reconstruct lost %v: %v",
				data, parity, size, lost, err)
		}
		for i, shard := range broken {
			// The bytes the encode left are the truth of a rebuild, and the portable codec has to have
			// rebuilt the same bytes from the same surviving shards.
			if !bytes.Equal(shard, truth[i]) {
				t.Fatalf("%dx%d size %d: %s rebuilt shard %d of the lost set %v differently from the block it came from, first byte %d",
					data, parity, size, got.KernelName(), i, lost, firstDiff(shard, truth[i]))
			}
			if !bytes.Equal(shard, refBroken[i]) {
				t.Fatalf("%dx%d size %d: %s rebuilt shard %d of the lost set %v differently from the portable codec, first byte %d",
					data, parity, size, got.KernelName(), i, lost, firstDiff(shard, refBroken[i]))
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
			t.Logf("LowLevel: %s(%t) [%s]: %s", c.name, enabled, c.arch, l.KernelName())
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
	if l.KernelName() != lowLevelKernelName() {
		t.Fatalf("a low level value with no option runs %s, want %s", l.KernelName(), lowLevelKernelName())
	}
}

// TestIsaOptionsNameTheKernelOfEachTable reports the kernel that New picks for every shape of isaShapes
// with the choice pinned to each table the CPU serves. The test compares the bytes of an encode and of a
// rebuild with those of the portable kernel. The invariant is that every table of this machine really
// codes the shapes of isaShapes. The option that names the instruction sets of a table is what takes that
// table away. One run on one machine therefore names the kernel of every table beside the option that
// reaches for it. A table that the CPU cannot run is reported and skipped, because its kernels hold
// instructions this machine never executes.
func TestIsaOptionsNameTheKernelOfEachTable(t *testing.T) {
	gf256Pinned = gf256PinAuto
	defer func() { gf256Pinned = gf256PinAuto }()
	for _, tt := range gf256TestTables() {
		d := tt.d
		if !d.ready() {
			t.Logf("table %-9s %#04x: the CPU of this run does not have its features", d.name, d.isa)
			continue
		}
		for _, sp := range isaShapes {
			data, parity := sp[0], sp[1]
			gf256Pinned = tt.pin
			concrete := codecOf(t, mustNew(t, data, parity, WithMaxGoroutines(1)))
			gf256Pinned = gf256PinAuto
			plain := codecOf(t, mustNew(t, data, parity, isaAllOffOptions()...))
			t.Logf("table %-9s %#04x %dx%d: %s", d.name, d.isa, data, parity, concrete.KernelName())
			// A table stands and every instruction set of this machine is allowed, so the codec may not
			// be handed to the portable kernel. That would mean that the pinned table refused a shape
			// that the table is listed for.
			if concrete.KernelName() == plain.KernelName() && len(gf256Tables(0)) > 0 {
				t.Fatalf("%dx%d with the %s table pinned runs the portable kernel, although %d tables stand",
					data, parity, d.name, len(gf256Tables(0)))
			}
			isaCheckBytes(t, concrete, plain, data, parity)
		}
		// The option that names the sets of this table takes the table out of the choice again, which
		// is the other half of the same rule.
		if got := gf256Chosen(d.isa); got == d {
			t.Fatalf("taking the instruction sets %#04x of the %s table away leaves the table standing",
				d.isa, d.name)
		}
	}
}

// gf256TableNames lists the dispatch tables that the mask off leaves standing, so that a test report
// names the tables of the machine it runs on.
func gf256TableNames(off isaMask) string {
	names := ""
	for i, d := range gf256Tables(off) {
		if i > 0 {
			names += ", "
		}
		names += d.name
	}
	if names == "" {
		return "none"
	}
	return names
}
