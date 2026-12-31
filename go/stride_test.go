package reedsolomon

import (
	"bytes"
	"fmt"
	"testing"
)

// The layout of the shards of one block, that of [AllocAligned] and that of [reedSolomon.Split]. The rule of the distance
// is written out again here, so the tests do not lean on stride.go.

// layoutPad is the distance between two shards whose starts are stride bytes apart without it.
func layoutPad(shards, stride int) int {
	if shards > 1 && stride >= 16<<10 && stride%4096 == 0 {
		return 4096 + 64
	}
	return 0
}

// TestAllocAlignedLaysTheShardsOfABlockApart checks that every shard starts on a cache line, that its capacity ends on one,
// and that no capacity reaches the next shard.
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
	// The method of the codec gives one shard per shard of the shape.
	for _, opt := range []Option{WithLeopardGF(false), WithLeopardGF(true)} {
		check(mustNew(t, 6, 2, opt).(Extensions).AllocAligned(100), 8, 100)
	}
}

// TestSplitLaysTheShardsOfABlockApart cuts a block into every layout, in a buffer with room for the gaps and in one that
// ends with the last shard. The shards keep the order of the block, data shards hold its bytes, parity shards come back
// empty, and no capacity reaches the next shard.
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

				// The layouts in the order in which Split tries them: the distance between the data shards, that
				// between the parity shards, and the gap between the two groups.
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

// writeOver writes v over the whole capacity of b, the room behind its length included.
func writeOver(b []byte, v byte) {
	full := b[:cap(b)]
	for i := range full {
		full[i] = v
	}
}

// firstDiff is the index of the first byte where a and b differ, or the length they share.
func firstDiff(a, b []byte) int {
	for i := range a {
		if i >= len(b) || a[i] != b[i] {
			return i
		}
	}
	return len(a)
}
