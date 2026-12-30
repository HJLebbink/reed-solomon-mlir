//go:build !noasm && !nogen && !nopshufb && gc

package reedsolomon

import (
	"testing"
)

// The tests of the instruction sets that the four dispatch tables of amd64 name. The sets a table
// names are the sets its kernels are built with, and they decide which option takes the table away from
// a codec.

// gf256Amd64IsaWanted is the instruction set mask each table of amd64 has to name. The table of the
// widest target names GFNI on the 512-bit registers with AVX-512 and AVX2. The table of the narrower
// GFNI target names GFNI on the 256-bit registers with AVX2. The table of AVX-512 without GFNI names
// AVX-512 with AVX2. The table of AVX2 names AVX2 alone.
var gf256Amd64IsaWanted = map[string]isaMask{
	"gfni512":  isaGFNI512 | isaAVX512 | isaAVX2,
	"gfni256":  isaGFNI256 | isaAVX2,
	"avx512bw": isaAVX512 | isaAVX2,
	"avx2":     isaAVX2,
}

// TestGf256Amd64TablesNameTheirInstructionSets checks the instruction sets that every table of amd64
// names. The invariant of the test is the mapping the instruction set options of the package are
// documented by. [WithGFNI] takes the widest table away. [WithAVXGFNI] takes the narrower GFNI
// table. [WithAVX512] takes both tables of that width. [WithAVX2] takes all four, because every
// kernel of the four multiplies on the AVX register file that AVX2 brings.
func TestGf256Amd64TablesNameTheirInstructionSets(t *testing.T) {
	if len(gf256Dispatches) != len(gf256Amd64IsaWanted) {
		t.Fatalf("amd64 holds %d dispatch tables, the test knows %d",
			len(gf256Dispatches), len(gf256Amd64IsaWanted))
	}
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		want, ok := gf256Amd64IsaWanted[d.name]
		if !ok {
			t.Fatalf("the table %s is not one the test knows", d.name)
		}
		if d.isa != want {
			t.Fatalf("the table %s names the instruction sets %#04x, want %#04x", d.name, d.isa, want)
		}
		if !cpuISA.runs(d.isa) {
			t.Logf("%s: the CPU of this run does not report all of the sets %#04x the table names",
				d.name, d.isa)
		}
	}
}
