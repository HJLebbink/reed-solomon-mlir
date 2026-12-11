package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"testing"
)

// Where a reconstruction writes a missing shard. A shard that still holds room for the shard
// length is rebuilt in that memory, which is what lets a caller reuse its shard buffers for every
// block without paying an allocation for a lost shard. A nil shard and a shard without that room
// get memory of their own.

// rebuildShapes lists the shapes of these tests: both lose one data shard and one parity shard and
// keep enough shards for a reconstruction to work from.
var rebuildShapes = [][2]int{{4, 2}, {8, 4}}

// rebuildSizes lists the shard sizes of these tests: one below a page and one at a page.
var rebuildSizes = []int{1000, 4096}

// TestReconstructRebuildsAMissingShardInTheMemoryItWasGiven covers the memory a reconstruction
// writes a missing shard into, for Reconstruct and for ReconstructData. The invariant: a shard that
// comes back holds the bytes of the block, and it holds them in the memory the caller handed over
// where that memory had room for the shard length.
func TestReconstructRebuildsAMissingShardInTheMemoryItWasGiven(t *testing.T) {
	// The ways a caller hands a lost shard, with the memory each one can expect back.
	kinds := []struct {
		// name says how the slot of a lost shard was prepared.
		name string
		// give is the value the caller hands for a shard the block still held.
		give func(shard []byte) []byte
		// inPlace is true where the reconstruction has to write into the memory of that shard.
		inPlace bool
	}{
		{"room", func(shard []byte) []byte { return shard[:0] }, true},
		{"no room", func(shard []byte) []byte { return make([]byte, 0, len(shard)/2) }, false},
		{"nil", func(shard []byte) []byte { return nil }, false},
	}
	for _, sp := range rebuildShapes {
		data, parity := sp[0], sp[1]
		for _, size := range rebuildSizes {
			for _, dataOnly := range []bool{false, true} {
				call := "Reconstruct"
				if dataOnly {
					call = "ReconstructData"
				}
				for _, kind := range kinds {
					// One data shard and one parity shard go missing, which is the most these
					// shapes hand back and covers a rebuilt shard of both kinds.
					lost := []int{0, data}
					where := fmt.Sprintf("%dx%d size %d %s, shard given with %s",
						data, parity, size, call, kind.name)
					rs := mustNew(t, data, parity)
					r := &xorshift{0x5EED1E ^ uint64(size*7+data*31+parity)}
					original := block(data, parity, size, r)
					if err := rs.Encode(original); err != nil {
						t.Fatalf("%s: the block does not encode: %v", where, err)
					}
					shards := cloneShards(original)

					// given holds the whole shard, as the block held it, so that a check can name
					// the memory the caller owned. handed holds what the caller put in the list.
					given := make([][]byte, len(shards))
					handed := make([][]byte, len(shards))
					copy(given, shards)
					for _, index := range lost {
						handed[index] = kind.give(shards[index])
						shards[index] = handed[index]
					}

					var err error
					if dataOnly {
						err = rs.ReconstructData(shards)
					} else {
						err = rs.Reconstruct(shards)
					}
					if err != nil {
						t.Fatalf("%s: lost %v: %v", where, lost, err)
					}

					for _, index := range lost {
						got := shards[index]
						if dataOnly && index >= data {
							// ReconstructData leaves a missing parity shard as it was handed over.
							if len(got) != 0 || cap(got) != cap(handed[index]) {
								t.Fatalf("%s: parity shard %d is not the empty shard the caller gave", where, index)
							}
							if firstByte(got) != firstByte(handed[index]) {
								t.Fatalf("%s: parity shard %d moved out of the memory the caller gave", where, index)
							}
							continue
						}
						if len(got) != size {
							t.Fatalf("%s: shard %d has the wrong length", where, index)
						}
						if !bytes.Equal(got, original[index]) {
							t.Fatalf("%s: shard %d is not what the block held", where, index)
						}
						if inSameMemory := &got[0] == &given[index][0]; inSameMemory != kind.inPlace {
							t.Fatalf("%s: shard %d was rebuilt in the wrong memory", where, index)
						}
					}

					// The shards that were present hold the bytes the block started with, whatever
					// memory a reconstruction used for the missing ones.
					for index, shard := range shards {
						if slices.Contains(lost, index) {
							continue
						}
						if !bytes.Equal(shard, original[index]) {
							t.Fatalf("%s: shard %d changed", where, index)
						}
					}
				}
			}
		}
	}
}

// TestReconstructRefillsAShardOfTheSplitBuffer covers the caller that hands the codec the shard
// list of Split with a lost shard cut to length zero. The invariant: the shard that comes back holds
// the bytes of the block in the room the split buffer gave that shard, because a shard of the buffer
// keeps the capacity of a whole shard.
func TestReconstructRefillsAShardOfTheSplitBuffer(t *testing.T) {
	const data, parity = 8, 4
	per := perShard(benchBlock, data)
	rs := mustNew(t, data, parity)
	buf := filledBuffer()
	full, err := rs.Split(blockOf(buf))
	if err != nil {
		t.Fatalf("split: %v", err)
	}
	if err := rs.Encode(full); err != nil {
		t.Fatalf("encode: %v", err)
	}
	reference := cloneShards(full)

	// One data shard and one parity shard go missing, in the middle of the block.
	lost := []int{1, data + 1}
	given := make([][]byte, len(full))
	copy(given, full)
	for _, index := range lost {
		if cap(full[index]) < per {
			t.Fatalf("shard %d of the split buffer holds no room for a whole shard", index)
		}
		full[index] = full[index][:0]
	}
	if err := rs.Reconstruct(full); err != nil {
		t.Fatalf("reconstruct: %v", err)
	}
	for _, index := range lost {
		got := full[index]
		if len(got) != per {
			t.Fatalf("shard %d has the wrong length: %d, want %d", index, len(got), per)
		}
		if !bytes.Equal(got, reference[index]) {
			t.Fatalf("shard %d is not what the block held", index)
		}
		if &got[0] != &given[index][0] {
			t.Fatalf("shard %d was rebuilt outside the room the split buffer gave it", index)
		}
	}
}

// firstByte is the address of the first byte a slice could be written at, or nil where the slice
// holds no memory at all, which is what a nil slice and a slice without capacity are. Go refuses an
// index of a slice of no length, so the address of the first byte of such a slice cannot be read
// directly. firstByte therefore grows the slice by one byte within its capacity.
func firstByte(shard []byte) *byte {
	if cap(shard) == 0 {
		return nil
	}
	return &shard[:1][0]
}
