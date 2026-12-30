package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"testing"
)

// A codec may keep the error locators it has evaluated, because the factors of a rebuild depend on the
// shape and on which shards are missing alone. A cache keyed on part of the loss pattern joins two calls
// that need different factors. A data-only rebuild of one data loss then asks for the entry of an
// earlier data-only rebuild that had also lost parity shards. The call multiplies its inputs by the
// factors of that entry and writes the bytes of a block that lost other shards.
//
// The tests below run such a sequence on one codec. Every rebuild has to give back the bytes the block was
// coded with.

// leo8CacheShapes are shapes of 64 shards or fewer, which are the shapes whose codec keeps locators.
var leo8CacheShapes = [][2]int{{5, 3}, {8, 8}, {16, 16}, {32, 32}}

// leo8CacheSizes are the shard lengths the sequence runs at: one range of a transform and two.
var leo8CacheSizes = []int{64, 4096, leo8Chunk + leo8Unit}

// TestLeopard8DataOnlyRebuildAfterAnotherParityLoss rebuilds the same data shards twice on one codec, the
// first time from a block that had also lost parity shards. A locator cache keyed on the data losses alone
// answers the second call with the factors of the first. The cases lose one data shard, and two, so that a
// key has to carry more than one data loss to separate the calls.
func TestLeopard8DataOnlyRebuildAfterAnotherParityLoss(t *testing.T) {
	for _, shape := range leo8CacheShapes {
		data, parity := shape[0], shape[1]
		for _, size := range leo8CacheSizes {
			block := leo8TestBlock(t, data, parity, size)
			// The calls that fill a cache keyed the wrong way lose the same data shard, and parity
			// shards the last call does not lose.
			enc := leo8Codec(t, data, parity)
			leo8TestRebuild(t, enc, block, data, []int{0, data}, false)
			leo8TestRebuild(t, enc, block, data, []int{0, data, data + 1}, true)
			leo8TestRebuild(t, enc, block, data, []int{0}, false)

			enc = leo8Codec(t, data, parity)
			leo8TestRebuild(t, enc, block, data, []int{0, 1, data}, false)
			leo8TestRebuild(t, enc, block, data, []int{0, 1}, false)
		}
	}
}

// TestLeopard8RebuildAfterASmallerRebuild runs two full rebuilds on one codec, the second losing one
// shard more than the first, at shard lengths of one and of several ranges. The second call must write
// the bytes the block was coded with: nothing the first call leaves in the codec may reach it.
func TestLeopard8RebuildAfterASmallerRebuild(t *testing.T) {
	for _, shape := range [][2]int{{8, 4}, {12, 4}} {
		data, parity := shape[0], shape[1]
		for _, size := range []int{4096, leo8Chunk, 2 * leo8Chunk} {
			block := leo8TestBlock(t, data, parity, size)
			enc := leo8Codec(t, data, parity)
			leo8TestRebuild(t, enc, block, data, []int{0}, true)
			leo8TestRebuild(t, enc, block, data, []int{0, 1}, true)
		}
	}
}

// leo8TestBlock returns the block of a shape: generated data shards and the parity this codec codes for
// them.
func leo8TestBlock(t testing.TB, data, parity, size int) [][]byte {
	t.Helper()
	return leo8Block(t, leo8Codec(t, data, parity), data, parity, size, 7)
}

// leo8TestRebuild rebuilds a copy of block without the shards that lost names, and checks every shard of
// the result against the block. The rebuild runs Reconstruct where all is true. Otherwise it runs
// ReconstructData, which has to leave a lost parity shard the empty shard it was handed.
func leo8TestRebuild(t testing.TB, enc *leopardFF8, block [][]byte, data int, lost []int, all bool) {
	t.Helper()
	shards := cloneShards(block)
	for _, idx := range lost {
		shards[idx] = nil
	}
	name, call := "ReconstructData", enc.ReconstructData
	if all {
		name, call = "Reconstruct", enc.Reconstruct
	}
	name = fmt.Sprintf("%s of %d+%d shards of %d bytes with %v missing", name, data, len(block)-data, len(block[0]), lost)
	if err := call(shards); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	for i, shard := range shards {
		if !all && i >= data && slices.Contains(lost, i) {
			if shard != nil {
				t.Errorf("%s filled the parity shard %d it was not asked for: %d bytes", name, i, len(shard))
			}
			continue
		}
		if !bytes.Equal(shard, block[i]) {
			t.Fatalf("%s leaves shard %d as %s, want %s", name, i, recordPreview(shard), recordPreview(block[i]))
		}
	}
}
