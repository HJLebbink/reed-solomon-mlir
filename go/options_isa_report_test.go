//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"testing"
)

// This file reports the choice of New that the instruction set options leave standing. The report
// covers the shapes of isaComboShapes and the combinations of the options that reach past one
// instruction set. Each row names the kernel that New picked, so one run on one machine shows the
// ladder the tables of that machine stand in.

// isaComboShapes are the shapes of this report. Two of them are the shapes of a storage server. One
// is the square that every table holds a row of. One is a shape that no table holds a row of, which
// runs as groups.
var isaComboShapes = [][2]int{{8, 4}, {12, 4}, {4, 4}, {16, 8}}

// isaCombo is one combination of the instruction set options of the report.
type isaCombo struct {
	// name says what the combination asks for.
	name string
	// opts are the options that build the codec of the row.
	opts []Option
}

// isaCombos lists the combinations of the report: no option, every instruction set away, and the
// steps each architecture walks down. An architecture walks its steps when its instruction sets are
// taken away one at a time and in batches. The two architectures ignore the options of the other
// one, so one list covers both machines.
func isaCombos() []isaCombo {
	return []isaCombo{
		{name: "no option"},
		{name: "GFNI(false) + AVXGFNI(false)", opts: []Option{WithGFNI(false), WithAVXGFNI(false)}},
		{name: "AVX512(false) + GFNI(false) + AVXGFNI(false)",
			opts: []Option{WithAVX512(false), WithGFNI(false), WithAVXGFNI(false)}},
		{name: "AVX2(false) alone", opts: []Option{WithAVX2(false)}},
		{name: "AVX512(false) + AVX2(false)", opts: []Option{WithAVX512(false), WithAVX2(false)}},
		{name: "NEON(false) alone", opts: []Option{WithNEON(false)}},
		{name: "SSE2(false) + SSSE3(false)", opts: []Option{WithSSE2(false), WithSSSE3(false)}},
		{name: "SVE(false) + NEON(false)", opts: []Option{WithSVE(false), WithNEON(false)}},
		{name: "every option false", opts: isaAllOffOptions()},
		{name: "every option true", opts: []Option{WithSSE2(true), WithSSSE3(true), WithAVX2(true),
			WithAVX512(true), WithGFNI(true), WithAVXGFNI(true), WithNEON(true), WithSVE(true)}},
	}
}

// TestIsaReportTheKernelOfEachCombination reports the kernel that New picks for the shapes of
// isaComboShapes and for each combination of isaCombos. The test checks that the codec of a
// combination codes the same bytes as the codec that codes every byte through the portable kernel.
// The invariant of the test is that a combination of options reaches a lower table and never a wrong
// one. The bytes stay those of the portable kernel at every step of the ladder.
func TestIsaReportTheKernelOfEachCombination(t *testing.T) {
	gf256Pinned = gf256PinAuto
	for _, sp := range isaComboShapes {
		data, parity := sp[0], sp[1]
		plain := codecOf(t, mustNew(t, data, parity, isaAllOffOptions()...))
		t.Logf("shape %dx%d, portable kernel: %s", data, parity, plain.KernelName())
		for _, combo := range isaCombos() {
			opts := append(combo.opts, WithMaxGoroutines(1))
			concrete := codecOf(t, mustNew(t, data, parity, opts...))
			t.Logf("  %-42s %s", combo.name, concrete.KernelName())
			isaCheckBytes(t, concrete, plain, data, parity)
		}
	}
}
