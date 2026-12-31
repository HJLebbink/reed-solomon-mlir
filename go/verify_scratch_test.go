package reedsolomon

import (
	"math"
	"testing"
)

// TestVerifyReusesItsScratch checks a block of 1 MiB. In some shapes, the parity takes a little more than 1 MiB after
// rounding. The race detector empties the pool, so the test skips it.
func TestVerifyReusesItsScratch(t *testing.T) {
	if raceDetectorOn {
		t.Skip("the race detector drops what the pool holds")
	}
	for _, shape := range [][2]int{{3, 3}, {5, 5}, {7, 7}, {12, 4}} {
		data, parity := shape[0], shape[1]
		rs := mustNew(t, data, parity, WithMaxGoroutines(1))
		shards := codedBlock(t, rs, data, parity, ceilDiv(1<<20, data), 0x7A6E)
		if n := testing.AllocsPerRun(5, func() {
			if ok, err := rs.Verify(shards); !ok || err != nil {
				t.Errorf("%d+%d: Verify answered %v, %v", data, parity, ok, err)
			}
		}); n != 0 {
			t.Errorf("%d+%d: Verify allocated %g values", data, parity, n)
		}
	}
}

// TestVerifyChecksEveryRange changes a byte at both ends of every range. A shorter block in between leaves its parity
// in the scratch memory, which must not count.
func TestVerifyChecksEveryRange(t *testing.T) {
	const data, parity = 2, 4
	leoRange := leoChunk(math.MaxInt, 2*parity)
	for _, c := range []struct {
		opt  Option
		each int
	}{{WithLeopardGF(false), verifyRange(parity)}, {WithLeopardGF(true), leoRange}, {WithLeopardGF16(true), leoRange}} {
		size := 2*c.each + 64
		rs := mustNew(t, data, parity, c.opt)
		shards := codedBlock(t, rs, data, parity, size, 0x7A6E)
		short := codedBlock(t, rs, data, parity, 1024, 0x5E1F)
		verify := func(block [][]byte, want bool, what string) {
			t.Helper()
			if ok, err := rs.Verify(block); ok != want || err != nil {
				t.Errorf("%T: Verify of %s answered %v, %v", rs, what, ok, err)
			}
		}
		for _, at := range []int{0, c.each - 1, c.each, size - 1} {
			for _, i := range []int{0, data, data + parity - 1} {
				verify(short, true, "the short block")
				verify(shards, true, "the whole block")
				shards[i][at] ^= 1
				verify(shards, false, "a flipped byte")
				shards[i][at] ^= 1
			}
		}
	}
}
