package reedsolomon

import (
	"bytes"
	"slices"
	"testing"
)

// TestReconstructUsesTheMemoryOfALostShard loses shards with enough capacity, with too little and with none. A server
// that keeps its buffers relies on the first case to save the allocation.
func TestReconstructUsesTheMemoryOfALostShard(t *testing.T) {
	const data, parity, size = 4, 2, 1000
	rs := mustNew(t, data, parity)
	coded := codedBlock(t, rs, data, parity, size, 0x5EED1E)
	for _, room := range []int{0, size / 2, size} {
		for _, dataOnly := range []bool{false, true} {
			shards := cloneShards(coded)
			given := [2][]byte{make([]byte, 0, room), make([]byte, 0, room)}
			shards[0], shards[data] = given[0], given[1]
			rebuild := rs.Reconstruct
			if dataOnly {
				rebuild = rs.ReconstructData
			}
			if err := rebuild(shards); err != nil {
				t.Fatal(err)
			}
			for i, shard := range shards {
				if dataOnly && i == data {
					if len(shard) != 0 || cap(shard) != room {
						t.Errorf("ReconstructData changed a missing parity shard")
					}
				} else if !bytes.Equal(shard, coded[i]) {
					t.Errorf("room %d, data only %t: shard %d holds other bytes", room, dataOnly, i)
				}
			}
			if same := addressOf(shards[0]) == addressOf(given[0]); same != (room == size) {
				t.Errorf("room %d: the shard was rebuilt in the memory it had: %t", room, same)
			}
		}
	}
}

// TestReconstructSomeFillsOnlyWhatIsRequired asks for each of four lost shards alone.
func TestReconstructSomeFillsOnlyWhatIsRequired(t *testing.T) {
	const data, parity, size = 8, 4, 100
	rs := mustNew(t, data, parity)
	coded := codedBlock(t, rs, data, parity, size, 0x50E)
	lost := []int{0, 3, 7, 9}
	for _, wanted := range lost {
		for _, entries := range []int{data, data + parity} {
			if wanted >= entries {
				continue
			}
			shards, want := cloneShards(coded), cloneShards(coded)
			for _, i := range lost {
				shards[i] = nil
				if i != wanted {
					want[i] = nil
				}
			}
			required := make([]bool, entries)
			required[wanted] = true
			if err := rs.ReconstructSome(shards, required); err != nil {
				t.Fatal(err)
			}
			if !slices.EqualFunc(shards, want, bytes.Equal) {
				t.Errorf("a list of %d entries that names shard %d rebuilt other shards", entries, wanted)
			}
		}
	}
}

// TestThePoolKeepsNoShardOfTheCaller checks that the memory of a call holds no shard after the call.
func TestThePoolKeepsNoShardOfTheCaller(t *testing.T) {
	scratch := gf256ScratchTake(4, 1)
	inputs, outputs := append(scratch.inputs, make([]byte, 8)), append(scratch.outputs, make([]byte, 8))
	scratch.put()
	if inputs[0] != nil || outputs[0] != nil {
		t.Error("the pool holds a shard")
	}
}
