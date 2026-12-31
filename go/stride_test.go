package reedsolomon

import (
	"bytes"
	"fmt"
	"testing"
)

// These tests write the rule for the gaps down a second time, so that a mistake in stride.go does not hide itself.

func layoutPad(shards, stride int) int {
	if shards > 1 && stride >= 16<<10 && stride%4096 == 0 {
		return 4096 + 64
	}
	return 0
}

// TestAllocAlignedLaysTheShardsOfABlockApart also checks that no capacity reaches into the next shard, where an append
// would write.
func TestAllocAlignedLaysTheShardsOfABlockApart(t *testing.T) {
	check := func(got [][]byte, shards, each int) {
		t.Helper()
		capacity := ceilDiv(each, 64) * 64
		stride := capacity + layoutPad(shards, capacity)
		if len(got) != shards {
			t.Fatalf("%d shards of %d bytes: the block holds %d", shards, each, len(got))
		}
		for i, shard := range got {
			if len(shard) != each || cap(shard) != capacity || addressOf(shard)%64 != 0 ||
				i > 0 && int(addressOf(shard)-addressOf(got[i-1])) != stride {
				t.Fatalf("%d shards of %d bytes: shard %d has %d of %d bytes at %#x", shards, each, i, len(shard),
					cap(shard), addressOf(shard))
			}
		}
	}
	for _, each := range []int{0, 1, 63, 64, 65, 1000, 4096, 4160, 8192, 16000, 16384, 16448, 65535, 65536} {
		for _, shards := range []int{1, 2, 4, 12} {
			check(AllocAligned(shards, each), shards, each)
		}
	}
	for _, opt := range []Option{WithLeopardGF(false), WithLeopardGF(true)} {
		check(mustNew(t, 6, 2, opt).(Extensions).AllocAligned(100), 8, 100)
	}
}

// TestSplitLaysTheShardsOfABlockApart uses a buffer with room for the gaps and one without. It checks the order, the
// bytes and the capacities of the shards.
func TestSplitLaysTheShardsOfABlockApart(t *testing.T) {
	const size = 1 << 20
	for _, shape := range [][2]int{{2, 2}, {4, 4}, {4, 3}, {5, 4}, {8, 3}, {8, 4}, {12, 4}} {
		data, parity := shape[0], shape[1]
		total, per := data+parity, ceilDiv(size, data)
		for _, spaced := range []bool{false, true} {
			for _, tight := range []bool{false, true} {
				room := 2*size + 16
				if tight {
					room = total * per
				}
				buf := bytes.Repeat([]byte{0xEE}, room)
				content := (&xorshift{state: 0x9E3779B97F4A7C15}).bytes(size)
				copy(buf, content)
				shards, err := mustNew(t, data, parity, WithSpacedShards(spaced)).Split(buf[:size])
				if err != nil || len(shards) != total {
					t.Fatalf("Split gave %d shards and %v", len(shards), err)
				}

				// Each layout is the distance between data shards, the distance between parity shards, and the gap in
				// front of the parity. The first one that fits is the right one.
				layouts := [][3]int{{per, per, 0}}
				if pad := layoutPad(total, per); pad != 0 {
					layouts = append([][3]int{{per, per + pad, pad}}, layouts...)
					if spaced {
						layouts = append([][3]int{{per + pad, per + pad, pad}}, layouts...)
					}
				} else if per >= 16<<10 && per%64 != 0 {
					gap := -int(addressOf(buf)+uintptr(data*per)) & 63
					layouts = append([][3]int{{per, ceilDiv(per, 64) * 64, gap}}, layouts...)
				}
				starts := func(l [3]int) (at []int) {
					for i := range data {
						at = append(at, i*l[0])
					}
					for i := range parity {
						at = append(at, at[data-1]+per+l[2]+i*l[1])
					}
					return at
				}
				for starts(layouts[0])[total-1]+per > room {
					layouts = layouts[1:]
				}
				for i, want := range starts(layouts[0]) {
					what := fmt.Sprintf("%dx%d, spaced %t, tight %t, shard %d", data, parity, spaced, tight, i)
					held := make([]byte, per)
					if i < data {
						copy(held, content[i*per:])
					}
					if got := int(addressOf(shards[i]) - addressOf(buf)); got != want {
						t.Errorf("%s starts at %d, want %d", what, got, want)
					}
					if !bytes.Equal(shards[i], held) || cap(shards[i]) != per {
						t.Errorf("%s holds other bytes, or a capacity of %d", what, cap(shards[i]))
					}
				}
			}
		}
	}
}

// writeOver also fills the spare capacity.
func writeOver(b []byte, v byte) {
	full := b[:cap(b)]
	for i := range full {
		full[i] = v
	}
}

// firstDiff is the length of the shorter slice when there is no difference.
func firstDiff(a, b []byte) int {
	for i := range a {
		if i >= len(b) || a[i] != b[i] {
			return i
		}
	}
	return len(a)
}
