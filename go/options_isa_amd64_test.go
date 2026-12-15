//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import (
	"testing"
)

// The tests of the instruction sets that the four dispatch tables of amd64 name. The sets a table
// names are the sets its kernels are built with, and they decide which option takes the table away from
// a codec. The readiness of a table asks the CPU for those same sets, so the two lists cannot drift
// apart on their own.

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
		// Every table of this architecture multiplies on the AVX registers, so none of them may be
		// ready where the CPU reports no AVX2.
		if d.ready() && !cpuAvx2 {
			t.Fatalf("the table %s is ready, although the CPU reports no AVX2, which the table names",
				d.name)
		}
		if !d.ready() {
			t.Logf("%s: the CPU of this run does not report all of the sets %#04x the table names",
				d.name, d.isa)
		}
	}
}

// TestGf256Amd64OptionsWalkTheLadder reports the table that the choice of New reaches when the wider
// instruction sets of amd64 are taken away one at a time and in batches. The invariant of the test
// is the order of preference of the four tables. Each step reaches the table behind the one the
// option took away, and never a table that names a taken-away set. The step that takes AVX2 away
// reaches the portable kernel.
func TestGf256Amd64OptionsWalkTheLadder(t *testing.T) {
	if gf256Chosen(0) == nil {
		t.Skip("the CPU of this run reports none of the four tables, so the ladder cannot be walked here")
	}
	gf256Pinned = gf256PinAuto
	portable := tableKernel{}.name()
	steps := []struct {
		name string
		off  isaMask
	}{
		{name: "no option", off: 0},
		{name: "GFNI(false) + AVXGFNI(false)", off: isaGFNI512 | isaGFNI256},
		{name: "AVX512(false) + GFNI(false) + AVXGFNI(false)", off: isaAVX512 | isaGFNI512 | isaGFNI256},
		{name: "AVX2(false)", off: isaAVX2},
	}
	for _, sp := range [][2]int{{8, 4}, {12, 4}} {
		t.Logf("shape %dx%d:", sp[0], sp[1])
		for _, step := range steps {
			concrete := codecOf(t, mustNew(t, sp[0], sp[1], WithMaxGoroutines(1),
				isaOffOption(step.off)))
			d := gf256Chosen(step.off)
			table := "none"
			if d != nil {
				table = d.name
			}
			t.Logf("  %-42s table %-9s kernel %s", step.name, table, concrete.KernelName())
			if d != nil && d.isa&step.off != 0 {
				t.Fatalf("%s still reaches the %s table, which names a taken-away set", step.name, d.name)
			}
			if step.off == isaAVX2 && concrete.KernelName() != portable {
				t.Fatalf("with AVX2 taken away the codec runs %s, want the portable kernel",
					concrete.KernelName())
			}
		}
	}
}

// isaOffOption hands an option that takes the instruction sets of the mask away from a codec. A
// test can name a combination of them with this option, without spelling out every option.
func isaOffOption(off isaMask) Option {
	return func(c *config) {
		c.isaOff |= off
	}
}
