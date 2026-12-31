//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"slices"
	"testing"
)

type isaOptionCase struct {
	name string
	set  func(enabled bool) Option
	off  isaMask
}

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

const isaAllOff = isaSSE2 | isaSSSE3 | isaAVX2 | isaAVX512 | isaGFNI512 | isaGFNI256 | isaNEON | isaSVE

// isaOffOptions returns an option with false for every instruction set of off.
func isaOffOptions(off isaMask) []Option {
	var opts []Option
	for _, c := range isaOptionCases {
		if off&c.off != 0 {
			opts = append(opts, c.set(false))
		}
	}
	return opts
}

// isaCombos leaves the CPU step by step fewer instruction sets. One list serves both architectures, because each
// ignores the options of the other.
var isaCombos = []isaMask{
	isaGFNI512 | isaGFNI256,
	isaAVX512 | isaGFNI512 | isaGFNI256,
	isaAVX512 | isaAVX2,
	isaSSE2 | isaSSSE3,
	isaSVE | isaNEON,
}

// TestIsaOptionsRecordTheirMask checks that each option changes only its own bit, and that the last call wins.
func TestIsaOptionsRecordTheirMask(t *testing.T) {
	var all isaMask
	for _, c := range isaOptionCases {
		if all&c.off != 0 {
			t.Errorf("%s shares its bit with another option", c.name)
		}
		all |= c.off
		var got config
		for _, enabled := range []bool{false, true, false} {
			want := c.off
			if enabled {
				want = 0
			}
			if c.set(enabled)(&got); got.isaOff != want {
				t.Errorf("%s(%t) left the mask %#x, want %#x", c.name, enabled, got.isaOff, want)
			}
		}
	}
	if all != isaAllOff {
		t.Errorf("the options name %#x, want %#x", all, isaAllOff)
	}
}

// TestIsaOptionsDecideTheTablesOfACodec checks that exactly the tables that need a forbidden instruction set are gone,
// and that the codec runs the first of the others.
func TestIsaOptionsDecideTheTablesOfACodec(t *testing.T) {
	masks := append([]isaMask{0, isaAllOff}, isaCombos...)
	for _, c := range isaOptionCases {
		masks = append(masks, c.off)
	}
	for _, off := range masks {
		var want []*gf256Dispatch
		for i := range gf256Dispatches {
			if d := &gf256Dispatches[i]; cpuISA.runs(d.isa) && d.isa&off == 0 {
				want = append(want, d)
			}
		}
		if got := gf256Tables(cpuISA &^ off); !slices.Equal(got, want) {
			t.Errorf("options %#x leave %d tables, want %d", off, len(got), len(want))
		}
		var l LowLevel
		l.WithOptions(isaOffOptions(off)...)
		codec, low := codecOf(t, mustNew(t, 4, 4, isaOffOptions(off)...)).KernelName(), l.KernelName()
		if len(want) == 0 {
			if portable := (tableKernel{}).name(); codec != portable || low != portable {
				t.Errorf("options %#x: a codec runs %s and a low level call %s without a table", off, codec, low)
			}
			continue
		}
		plan := gf256CallPlanOf(want, 4, 4, codecOf(t, mustNew(t, 4, 4)).parityCoefs, true)
		if name := (&gf256Kernel{plan: plan}).name(); codec != name {
			t.Errorf("options %#x: a codec runs %s, want %s", off, codec, name)
		}
		if d := lowLevelTableOf(off); d == nil || d.isa&off != 0 ||
			low != gf256KernelFuncName(gf256SmallOf(d, 1, 1).kernel) {
			t.Errorf("options %#x: a low level call runs %s", off, low)
		}
	}
	if off := (LowLevel{}); off.KernelName() == (tableKernel{}).name() && len(gf256Tables(cpuISA)) > 0 {
		t.Error("a low level value without options runs the portable kernel")
	}
}

// TestTablesNeedTheSetsOfTheirTarget compares the generated tables with a list written by hand. A missing instruction
// set would crash an older CPU.
func TestTablesNeedTheSetsOfTheirTarget(t *testing.T) {
	want := map[string]isaMask{
		"gfni512": isaGFNI512 | isaAVX512 | isaAVX2, "gfni256": isaGFNI256 | isaAVX2,
		"avx512bw": isaAVX512 | isaAVX2, "avx2": isaAVX2,
		"sve256": isaNEON | isaSVE | isaSHA3, "neon": isaNEON | isaSHA3, "nosha3": isaNEON,
	}
	for _, d := range gf256Dispatches {
		if d.isa != want[d.name] {
			t.Errorf("the table %s needs %#x, want %#x", d.name, d.isa, want[d.name])
		}
	}
}
