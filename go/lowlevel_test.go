package reedsolomon

import (
	"bytes"
	"testing"
)

// TestLowLevelTableLoopsMatchTheFieldTable checks the portable loops of lowlevel.go against the
// field table the loops multiply with. The lengths of the test make the eight-byte steps of the
// loops start and stop.
//
// The invariant is that the bytes the loops wrote are the products of the field. The bytes that a
// step of eight bytes leaves behind the last whole step are multiplied the same way as the bytes
// the step covers.
func TestLowLevelTableLoopsMatchTheFieldTable(t *testing.T) {
	for c := 0; c < 256; c++ {
		for n := 0; n <= 200; n++ {
			in := make([]byte, n)
			refFill(in, refKindMul, c, n)
			want := make([]byte, n)
			for i := range in {
				want[i] = fieldMultiply(byte(c), in[i])
			}
			got := make([]byte, n)
			galMulTable(byte(c), in, got)
			if !bytes.Equal(got, want) {
				t.Fatalf("coefficient %d over %d bytes: the table loop wrote %s, expected %s",
					c, n, recordPreview(got), recordPreview(want))
			}

			// The XOR form adds the same products into the bytes that stood in out.
			base := make([]byte, n)
			refFill(base, refPattern, c, n)
			got = append([]byte(nil), base...)
			galMulTableXor(byte(c), in, got)
			for i := range want {
				if got[i] != base[i]^want[i] {
					t.Fatalf("coefficient %d over %d bytes: the xor loop left byte %d as %02x, expected %02x",
						c, n, i, got[i], base[i]^want[i])
				}
			}
		}
	}
}

// TestLowLevelCallsAllocateNothing checks that the two calls build no value per call.
//
// The invariant is that the calls of a LowLevel run on a buffer of any size without asking the
// allocator for anything. A storage server can therefore make one call for every shard of every
// block it serves. The table of a coefficient is the one value a call builds. That table is built
// once per coefficient, so the calls below pay for it before the counting starts.
//
// testing.AllocsPerRun charges the window between its two readings of the allocator counters to the
// call it measures. A race build charges values of its own to the same window whatever the call
// builds. The count is therefore a claim of the builds without the race detector. Every build
// compares the bytes the calls wrote.
func TestLowLevelCallsAllocateNothing(t *testing.T) {
	const size = 4096
	in := make([]byte, size)
	refFill(in, refKindMul, 9, size)
	out := make([]byte, size)
	var l LowLevel
	l.GalMulSlice(9, in, out)
	for i := range in {
		if want := fieldMultiply(9, in[i]); out[i] != want {
			t.Fatalf("GalMulSlice wrote %02x at %d of out, want %02x", out[i], i, want)
		}
	}
	l.GalMulSliceXor(9, in, out)
	for i := range in {
		if out[i] != 0 {
			t.Fatalf("GalMulSliceXor left %02x at %d of out, want 0: the product was added into the byte that already held it",
				out[i], i)
		}
	}
	for _, call := range []struct {
		name string
		run  func()
	}{
		{"GalMulSlice", func() { l.GalMulSlice(9, in, out) }},
		{"GalMulSliceXor", func() { l.GalMulSliceXor(9, in, out) }},
		{"GalMulSlice of a short in", func() { l.GalMulSlice(9, in[:7], out) }},
	} {
		n := testing.AllocsPerRun(50, call.run)
		if raceDetectorOn {
			t.Logf("%s: %g values per call, which a race build does not hold as a claim of the call",
				call.name, n)
			continue
		}
		if n != 0 {
			t.Errorf("%s allocated %g values per call", call.name, n)
		}
	}
}
