package reedsolomon

import (
	"bytes"
	"testing"
)

// The three low level calls of GF(2^16) are checked against the field axioms and against the
// multiply rows that the codec of that field reads. The checks cover too the messages that upstream
// answers for the arguments the contract refuses.

// gf16LowFill writes a run of pseudo-random bytes, from a seed that every call of one case repeats.
func gf16LowFill(seed uint64, p []byte) {
	r := splitmix{state: seed | 1}
	for i := range p {
		p[i] = byte(r.next() >> 24)
	}
}

// gf16LowProduct is the product of the element a with the constant whose multiply row is row. The
// product is read from the two byte rows of that table. Each row answers one byte of the element on
// its own. The binary XOR of the two answers is the product.
func gf16LowProduct(row *leoMul16, a uint16) uint16 {
	return uint16(row.Lo[byte(a)] ^ row.Hi[byte(a>>8)])
}

// gf16LowWant is the bytes an accumulation of scalar leaves in out, which the caller hands as the
// bytes out holds before the call. Both slices hold a whole count of units, and the elements are cut
// out of them the way a shard holds them.
func gf16LowWant(scalar uint16, in, out []byte) []byte {
	if scalar == 0 {
		return append([]byte(nil), out...)
	}
	row := &mul16LUTs[logLUT16[ffe16(scalar)]]
	want := append([]byte(nil), out...)
	for base := 0; base < len(in); base += shardUnit16 {
		for j := 0; j < leoSide16; j++ {
			p := gf16LowProduct(row, uint16(in[base+j])|uint16(in[base+leoSide16+j])<<8)
			want[base+j] ^= byte(p)
			want[base+leoSide16+j] ^= byte(p >> 8)
		}
	}
	return want
}

// TestLowLevelGF16MulFollowsTheFieldAxioms checks the product of two elements against the rules the
// field answers by, over every element of a spread of the table.
//
// The invariant the test guards: GF16Mul multiplies in the same field whose exponent and logarithm
// tables the transforms read. The product is commutative and associative. The element 1 leaves an
// element as it was. The element 0 answers 0 whatever it meets. An element times its inverse is the
// element 1.
func TestLowLevelGF16MulFollowsTheFieldAxioms(t *testing.T) {
	initFF16()
	var l LowLevel
	if got := l.GF16Mul(0, 0x1234); got != 0 {
		t.Errorf("GF16Mul(0, 0x1234) = 0x%04x, want 0", got)
	}
	if got := l.GF16Mul(0x1234, 0); got != 0 {
		t.Errorf("GF16Mul(0x1234, 0) = 0x%04x, want 0", got)
	}
	steps := order16 / 61
	for i := 0; i < steps; i++ {
		a := uint16(i * 257)
		if got := l.GF16Mul(a, 1); got != a {
			t.Errorf("GF16Mul(0x%04x, 1) = 0x%04x, want the element unchanged", a, got)
		}
		if got, want := l.GF16Mul(a, 3), l.GF16Mul(3, a); got != want {
			t.Errorf("GF16Mul of 0x%04x and 3 is 0x%04x one way and 0x%04x the other", a, got, want)
		}
		if a == 0 {
			// The zero element has no inverse, and the checks below that ask for one
			// would answer for the sentinel exponent of the table instead.
			continue
		}
		inverse := uint16(expLUT16[subQ16(q16, logLUT16[ffe16(a)])])
		if got := l.GF16Mul(a, inverse); got != 1 {
			t.Errorf("GF16Mul(0x%04x, its inverse 0x%04x) = 0x%04x, want 1", a, inverse, got)
		}
		b, c := uint16(i*7+2), uint16(i*11+5)
		if got, want := l.GF16Mul(l.GF16Mul(a, b), c), l.GF16Mul(a, l.GF16Mul(b, c)); got != want {
			t.Errorf("GF16Mul of 0x%04x, 0x%04x and 0x%04x is 0x%04x one way and 0x%04x the other",
				a, b, c, got, want)
		}
	}
}

// TestLowLevelGF16MulSliceXorAddsTheProduct checks the accumulation of one constant against the multiply
// row of that constant, over shard lengths that hold one, two, and many units.
//
// The invariant the test guards: the call adds the product of every element with the constant into
// the bytes of out, above the bytes they held. The call reads the low byte of an element and its
// high byte from the two halves of their unit. The call touches no byte of out beyond the length of
// in.
func TestLowLevelGF16MulSliceXorAddsTheProduct(t *testing.T) {
	var l LowLevel
	scalars := []uint16{0, 1, 2, 0x1002D & 0xffff, 0xacef, 0xffff}
	for _, units := range []int{1, 2, 65} {
		size := units * shardUnit16
		in := make([]byte, size)
		gf16LowFill(uint64(size), in)
		for _, scalar := range scalars {
			seed := uint64(scalar)*7 + uint64(units)
			head := make([]byte, size)
			gf16LowFill(seed|1, head)
			out := append([]byte(nil), head...)
			l.GF16MulSliceXor(scalar, in, out)
			if want := gf16LowWant(scalar, in, head); !bytes.Equal(out, want) {
				t.Errorf("GF16MulSliceXor of scalar 0x%04x over %d units left other bytes than the row of the constant",
					scalar, units)
			}
		}
	}
}

// TestLowLevelGF16MulSliceXor8MatchesEightAccumulations checks the fused call against eight calls of
// [LowLevel.GF16MulSliceXor] over the same input.
//
// The invariant the test guards: the fused call adds the product of the kth scalar and every element
// of in into the kth slice of outs. A scalar of 0 leaves its slice as it was.
func TestLowLevelGF16MulSliceXor8MatchesEightAccumulations(t *testing.T) {
	var l LowLevel
	const size = 6 * shardUnit16
	in := make([]byte, size)
	gf16LowFill(20261206, in)
	var scalars [8]uint16
	r := splitmix{state: 99}
	for k := range scalars {
		scalars[k] = uint16(r.next())
	}
	scalars[3] = 0

	var outs, single [8][]byte
	head := make([]byte, size)
	gf16LowFill(4242, head)
	for k := range outs {
		outs[k] = append([]byte(nil), head...)
		single[k] = append([]byte(nil), head...)
	}
	l.GF16MulSliceXor8(&scalars, in, &outs)
	for k, scalar := range scalars {
		l.GF16MulSliceXor(scalar, in, single[k])
		if want := gf16LowWant(scalar, in, head); !bytes.Equal(single[k], want) {
			t.Errorf("GF16MulSliceXor of scalar %d, 0x%04x, left other bytes than the row of the constant", k, scalar)
		}
		if !bytes.Equal(outs[k], single[k]) {
			t.Errorf("GF16MulSliceXor8 left other bytes in outs[%d] than GF16MulSliceXor of the same scalar", k)
		}
		if scalar == 0 && !bytes.Equal(outs[k], head) {
			t.Errorf("GF16MulSliceXor8 changed the slice of the zero scalar %d", k)
		}
	}
}

// TestLowLevelGF16SliceCallsRefuseWhatTheyCannotWrite checks the messages of the two slice calls for
// an input or an output of a length the contract refuses. The test covers too the arguments that the
// calls answer without a message at all.
//
// The invariant the test guards: both calls judge their slices by their lengths and name the lengths
// they found. An input that holds no byte, or a scalar of 0, is answered before any length is looked
// at. Neither call therefore panics over a list it never reads.
func TestLowLevelGF16SliceCallsRefuseWhatTheyCannotWrite(t *testing.T) {
	var l LowLevel
	in := make([]byte, 64)
	out := make([]byte, 128)

	got := panicMessage(func() { l.GF16MulSliceXor(3, in[:63], out) })
	if want := "reedsolomon: GF16MulSliceXor: len(in)=63 must be a multiple of 64"; got != want {
		t.Errorf("GF16MulSliceXor of a short in reported %q, expected %q", got, want)
	}
	got = panicMessage(func() { l.GF16MulSliceXor(3, in, out[:32]) })
	if want := "reedsolomon: GF16MulSliceXor: len(out)=32, expected 64"; got != want {
		t.Errorf("GF16MulSliceXor of a short out reported %q, expected %q", got, want)
	}
	got = panicMessage(func() { l.GF16MulSliceXor(3, in, out) })
	if want := "reedsolomon: GF16MulSliceXor: len(out)=128, expected 64"; got != want {
		t.Errorf("GF16MulSliceXor of a long out reported %q, expected %q", got, want)
	}
	got = panicMessage(func() { l.GF16MulSliceXor(0, in[:63], out) })
	if got != "" {
		t.Errorf("GF16MulSliceXor of a zero scalar over a short in reported %q, expected no panic", got)
	}
	got = panicMessage(func() { l.GF16MulSliceXor(3, nil, nil) })
	if got != "" {
		t.Errorf("GF16MulSliceXor of an empty in reported %q, expected no panic", got)
	}

	var scalars [8]uint16
	scalars[0] = 5
	var outs [8][]byte
	for k := range outs {
		outs[k] = make([]byte, 64)
	}
	got = panicMessage(func() { l.GF16MulSliceXor8(&scalars, in[:63], &outs) })
	if want := "reedsolomon: GF16MulSliceXor8: len(in)=63 must be a multiple of 64"; got != want {
		t.Errorf("GF16MulSliceXor8 of a short in reported %q, expected %q", got, want)
	}
	outs[2] = make([]byte, 63)
	got = panicMessage(func() { l.GF16MulSliceXor8(&scalars, in, &outs) })
	if want := "reedsolomon: GF16MulSliceXor8: outs[2] has len 63, expected 64"; got != want {
		t.Errorf("GF16MulSliceXor8 of a short outs reported %q, expected %q", got, want)
	}
	got = panicMessage(func() { l.GF16MulSliceXor8(&scalars, nil, &outs) })
	if got != "" {
		t.Errorf("GF16MulSliceXor8 of an empty in reported %q, expected no panic", got)
	}
}
