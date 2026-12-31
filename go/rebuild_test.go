package reedsolomon

import (
	"bytes"
	"slices"
	"testing"
)

// TestReconstructUsesTheMemoryOfALostShard rebuilds a data shard and a parity shard that come with room for a whole shard,
// with too little room, and as nil. A shard with room is rebuilt there, so a caller that reuses its buffers pays no
// allocation. ReconstructData leaves the parity shard as it came.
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

// TestReconstructSomeFillsOnlyWhatIsRequired loses four shards and asks for each of them alone, with a list of the whole
// shape and with one of the data shards.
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
