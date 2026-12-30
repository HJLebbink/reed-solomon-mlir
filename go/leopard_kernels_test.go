package reedsolomon

import (
	"bytes"
	"testing"
)

// leoCheckSetsFollowTheOptions builds a codec of the Leopard field that the option field names, through
// New and under every combination of the instruction set options that name a set of Leopard kernels. It
// guards two invariants. Each codec multiplies with the set that leoExpectedSet names for its options.
// Every set codes and rebuilds the same bytes. setOf answers the name of the set of a codec.
func leoCheckSetsFollowTheOptions(t *testing.T, field Option, setOf func(enc Encoder) string) {
	t.Helper()
	const data, parity, size = 12, 4, 4096
	steps := []struct {
		name string
		off  isaMask
		opt  Option
	}{
		{name: "WithGFNI(false)", off: isaGFNI512, opt: WithGFNI(false)},
		{name: "WithAVXGFNI(false)", off: isaGFNI256, opt: WithAVXGFNI(false)},
		{name: "WithAVX2(false)", off: isaAVX2, opt: WithAVX2(false)},
		{name: "WithAVX512(false)", off: isaAVX512, opt: WithAVX512(false)},
		{name: "WithNEON(false)", off: isaNEON, opt: WithNEON(false)},
	}
	var want [][]byte
	for pick := range 1 << len(steps) {
		name := "no option"
		var off isaMask
		opts := []Option{field}
		for i, step := range steps {
			if pick>>i&1 != 0 {
				name += " + " + step.name
				off |= step.off
				opts = append(opts, step.opt)
			}
		}
		enc := mustNew(t, data, parity, opts...)
		if got, want := setOf(enc), leoExpectedSet(off); got != want {
			t.Errorf("%s: the codec runs the kernel set %q, want %q", name, got, want)
		}
		coded := codedBlock(t, enc, data, parity, size, 0x4c6f8ea5ed0000)
		if want == nil {
			want = coded
		}
		for i := range coded {
			if !bytes.Equal(coded[i], want[i]) {
				t.Errorf("%s: shard %d differs from the one the first codec wrote at byte %d",
					name, i, firstDiff(coded[i], want[i]))
			}
		}
		if why := rebuildDiffers(enc, coded, data-1); why != "" {
			t.Errorf("%s: %s", name, why)
		}
	}
}

// TestLeopard16KernelSetsFollowTheOptions guards that the instruction set options of a codec of GF(2^16)
// decide the set of kernels it multiplies with, and change no byte.
func TestLeopard16KernelSetsFollowTheOptions(t *testing.T) {
	leoCheckSetsFollowTheOptions(t, WithLeopardGF16(true), func(enc Encoder) string {
		if set := enc.(*leopardFF16).kernels; set != nil {
			return set.name
		}
		return ""
	})
}

// TestLeopard8KernelSetsFollowTheOptions guards the same two invariants for the codec of GF(2^8).
func TestLeopard8KernelSetsFollowTheOptions(t *testing.T) {
	leoCheckSetsFollowTheOptions(t, WithLeopardGF(true), func(enc Encoder) string {
		if set := enc.(*leopardFF8).kernels; set != nil {
			return set.name
		}
		return ""
	})
}
