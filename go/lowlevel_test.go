package reedsolomon

import (
	"bytes"
	"testing"
)

// checkLowLevel compares the two calls of a LowLevel with the multiply table of the field. The lengths stand on both
// sides of one pass of every kernel.
func checkLowLevel(t *testing.T, l LowLevel) {
	t.Helper()
	rnd := &xorshift{state: 0x2545F4914F6CDD1D}
	for c := range 256 {
		for _, n := range []int{0, 1, 7, 64, 255, 256, 4096 + 13} {
			in, base := rnd.bytes(n), rnd.bytes(n)
			product, sum := make([]byte, n), make([]byte, n)
			for i, b := range in {
				product[i] = mulTable[c][b]
				sum[i] = base[i] ^ product[i]
			}
			got, gotXor := bytes.Clone(base), bytes.Clone(base)
			l.GalMulSlice(byte(c), in, got)
			l.GalMulSliceXor(byte(c), in, gotXor)
			if !bytes.Equal(got, product) || !bytes.Equal(gotXor, sum) {
				t.Fatalf("coefficient %#x over %d bytes: a call wrote other bytes than the field table", c, n)
			}
		}
	}
}

func TestLowLevelCallsMultiplyByTheFieldTable(t *testing.T) {
	var fastest, portable LowLevel
	portable.WithOptions(WithAVX2(false), WithNEON(false))
	checkLowLevel(t, fastest)
	checkLowLevel(t, portable)
}

// TestGF16MulKnowsZeroAndOne checks the two elements that have no logarithm of their own in the tables of the field.
func TestGF16MulKnowsZeroAndOne(t *testing.T) {
	var l LowLevel
	for _, a := range []uint16{0, 1, 2, 0x8000, 0xFFFF} {
		if l.GF16Mul(a, 0) != 0 || l.GF16Mul(0, a) != 0 || l.GF16Mul(a, 1) != a || l.GF16Mul(1, a) != a {
			t.Errorf("the products of %#x with 0 and 1 are wrong", a)
		}
	}
}

// TestLowLevelCallsAllocateNothing checks that a call builds nothing once the table of its coefficient stands. The race
// detector charges values of its own to a call.
func TestLowLevelCallsAllocateNothing(t *testing.T) {
	if raceDetectorOn {
		t.Skip("the race detector allocates")
	}
	in, out := make([]byte, 4096+7), make([]byte, 4096+7)
	var l LowLevel
	if n := testing.AllocsPerRun(50, func() {
		l.GalMulSlice(9, in, out)
		l.GalMulSliceXor(9, in, out)
	}); n != 0 {
		t.Errorf("the two calls allocated %g values", n)
	}
}
