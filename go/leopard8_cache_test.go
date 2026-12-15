package reedsolomon

import (
	"bytes"
	"testing"
)

// A codec may keep the error locators it has evaluated, because the factors of a rebuild depend on the
// shape and on which shards are missing alone. A cache keyed on part of the loss pattern joins two calls
// that need different factors. A data-only rebuild of one data loss then asks for the entry of an
// earlier data-only rebuild that had also lost parity shards. The call multiplies its inputs by the
// factors of that entry and writes the bytes of a block that lost other shards.
//
// The tests below run such a sequence on one codec. The tests compare every rebuilt byte with what a
// codec that never saw the earlier call returns. That byte is also the byte the block was coded with.

// leo8CacheShapes are shapes of 64 shards or fewer, which are the shapes whose codec keeps locators.
var leo8CacheShapes = [][2]int{{5, 3}, {8, 8}, {16, 16}, {32, 32}}

// leo8CacheSizes are the shard lengths the sequence runs at: one range of a transform and two.
var leo8CacheSizes = []int{64, 4096, leo8Chunk + leo8Unit}

// TestLeopard8DataOnlyRebuildAfterAnotherParityLoss rebuilds the same data shard twice on one codec, the
// first time from a block that had also lost parity shards, and checks the bytes of the second call. A
// locator cache keyed on the data losses alone answers the second call with the factors of the first.
func TestLeopard8DataOnlyRebuildAfterAnotherParityLoss(t *testing.T) {
	for _, shape := range leo8CacheShapes {
		data, parity := shape[0], shape[1]
		for _, size := range leo8CacheSizes {
			block := leo8TestBlock(t, data, parity, size)
			shared := leo8Codec(t, data, parity)
			fresh := leo8Codec(t, data, parity)

			// The call that fills a cache keyed the wrong way: the same data shard, and parity shards
			// the call after it does not lose.
			leo8TestRebuild(t, shared, block, data, parity, size, []int{0, data}, false)
			leo8TestRebuild(t, shared, block, data, parity, size, []int{0, data, data + 1}, true)

			lost := []int{0}
			got := leo8TestRebuild(t, shared, block, data, parity, size, lost, false)
			want := leo8TestRebuild(t, fresh, block, data, parity, size, lost, false)
			for _, idx := range lost {
				if !bytes.Equal(got[idx], want[idx]) {
					t.Fatalf("%dx%d size %d: a data-only rebuild after a call that also lost parity shards"+
						" rebuilt shard %d with other bytes than a fresh codec gives\n  shared %x\n  fresh  %x",
						data, parity, size, idx, firstBytes(got[idx]), firstBytes(want[idx]))
				}
				if !bytes.Equal(got[idx], block[idx]) {
					t.Fatalf("%dx%d size %d: rebuilt shard %d is not the bytes the block was coded with\n  got  %x\n  want %x",
						data, parity, size, idx, firstBytes(got[idx]), firstBytes(block[idx]))
				}
			}
		}
	}
}

// TestLeopard8DataOnlyRebuildOfSeveralLosses runs the same hazard with two data shards lost, so that a
// key has to carry more than one data loss to separate the two calls.
func TestLeopard8DataOnlyRebuildOfSeveralLosses(t *testing.T) {
	for _, shape := range leo8CacheShapes {
		data, parity := shape[0], shape[1]
		if parity < 2 {
			continue
		}
		size := 4096
		block := leo8TestBlock(t, data, parity, size)
		shared := leo8Codec(t, data, parity)
		fresh := leo8Codec(t, data, parity)

		leo8TestRebuild(t, shared, block, data, parity, size, []int{0, 1, data}, false)
		lost := []int{0, 1}
		got := leo8TestRebuild(t, shared, block, data, parity, size, lost, false)
		want := leo8TestRebuild(t, fresh, block, data, parity, size, lost, false)
		for _, idx := range lost {
			if !bytes.Equal(got[idx], want[idx]) || !bytes.Equal(got[idx], block[idx]) {
				t.Fatalf("%dx%d: rebuilt shard %d of a second data-only rebuild differs from a fresh codec:\n  got  %x\n  want %x",
					data, parity, idx, firstBytes(got[idx]), firstBytes(block[idx]))
			}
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
			leo8TestRebuild(t, enc, block, data, parity, size, []int{0}, true)
			lost := []int{0, 1}
			got := leo8TestRebuild(t, enc, block, data, parity, size, lost, true)
			for _, idx := range lost {
				if !bytes.Equal(got[idx], block[idx]) {
					t.Fatalf("%dx%d size %d: the second rebuild wrote other bytes into shard %d\n  got  %x\n  want %x",
						data, parity, size, idx, firstBytes(got[idx]), firstBytes(block[idx]))
				}
			}
		}
	}
}

// TestLeopard8DataOnlyRebuildLeavesParityEmpty checks the one thing that tells a data-only rebuild from a
// full one from the outside. A parity shard the call was not asked for stays the empty shard the call
// was handed. The parity shard takes no bytes and no length.
func TestLeopard8DataOnlyRebuildLeavesParityEmpty(t *testing.T) {
	const data, parity = 5, 3
	for _, size := range leo8CacheSizes {
		block := leo8TestBlock(t, data, parity, size)
		enc := leo8Codec(t, data, parity)
		shards := cloneShards(block)
		shards[0] = nil
		shards[data] = nil
		if err := enc.ReconstructData(shards); err != nil {
			t.Fatalf("ReconstructData of %dx%d size %d: %v", data, parity, size, err)
		}
		if shards[data] != nil {
			t.Errorf("ReconstructData of %dx%d size %d filled the parity shard it was not asked for: %d bytes",
				data, parity, size, len(shards[data]))
		}
		if !bytes.Equal(shards[0], block[0]) {
			t.Errorf("ReconstructData of %dx%d size %d rebuilt shard 0 with other bytes", data, parity, size)
		}
	}
}

// leo8TestBlock returns the block of a shape: generated data shards and the parity this codec codes for
// them.
func leo8TestBlock(t testing.TB, data, parity, size int) [][]byte {
	t.Helper()
	return leo8Block(t, leo8Codec(t, data, parity), data, parity, size, 7)
}

// leo8TestRebuild drops the shards lost names from a copy of block. The rebuild runs on enc, with
// Reconstruct where the call takes the parity shards too and ReconstructData where the call leaves the
// parity shards empty. The list leo8TestRebuild returns holds what the call wrote.
func leo8TestRebuild(t testing.TB, enc *leopardFF8, block [][]byte, data, parity, size int, lost []int, all bool) [][]byte {
	t.Helper()
	shards := cloneShards(block)
	for _, idx := range lost {
		if idx >= len(shards) {
			t.Fatalf("the %dx%d block drops shard %d, which the shape does not have", data, parity, idx)
		}
		shards[idx] = nil
	}
	var err error
	name := "ReconstructData"
	if all {
		name = "Reconstruct"
		err = enc.Reconstruct(shards)
	} else {
		err = enc.ReconstructData(shards)
	}
	if err != nil {
		t.Fatalf("%s of %dx%d size %d with %v missing: %v", name, data, parity, size, lost, err)
	}
	return shards
}

// firstBytes is the head of a shard, which is what a failure about a rebuilt shard has to show to say
// which bytes differ.
func firstBytes(shard []byte) []byte {
	return shard[:min(len(shard), 16)]
}
