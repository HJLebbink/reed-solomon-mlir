package reedsolomon

import (
	"testing"
)

// TestVerifyOfAReusedSizeAllocatesNothing checks the parity check of Verify called again for the same
// block size, and called for a smaller size beside that.
//
// The invariant the test guards: the output shards of the check come from the pool of the codec. A
// caller that verifies block after block of one reused size therefore allocates nothing after its
// first call, at that size and at every smaller one. The race detector drops what a [sync.Pool]
// holds, so the count of a call is not stable under it and the check is left to the builds without
// it.
func TestVerifyOfAReusedSizeAllocatesNothing(t *testing.T) {
	if raceDetectorOn {
		t.Skip("the race detector drops what the pool holds, so an allocation count is not stable")
	}
	const data, parity = 8, 4
	rs := mustNew(t, data, parity, WithMaxGoroutines(1))
	for _, size := range []int{4096, 1024} {
		shards := block(data, parity, size, &xorshift{state: 0x9E3779B97F4A7C15 ^ uint64(size)})
		if err := rs.Encode(shards); err != nil {
			t.Fatalf("a block of %d byte shards does not encode: %v", size, err)
		}
		if ok, err := rs.Verify(shards); !ok || err != nil {
			t.Fatalf("the parity of a block of %d byte shards does not verify (ok %v, err %v)", size, ok, err)
		}
		if n := testing.AllocsPerRun(50, func() {
			if ok, err := rs.Verify(shards); !ok || err != nil {
				t.Errorf("Verify of a block of %d byte shards answered (ok %v, err %v)", size, ok, err)
			}
		}); n != 0 {
			t.Errorf("Verify of a block of %d byte shards allocated %g values per call", size, n)
		}
	}
}

// TestVerifyPoolKeepsTheParityOfABlockOfEveryShape checks the parity check of a block of 1 MiB. The
// shapes of the test have parity shards that hold a few bytes more than 1 MiB together, because
// Split rounds each shard up.
//
// The invariant the test guards: the pool of a codec keeps the output shards of a block of 1 MiB.
// The kept shapes are those with no more parity shards than data shards. A reader of such blocks
// therefore allocates nothing for the check after its first call. A shape of 3+3 cuts 1 MiB into
// shards of 349526 bytes, and its three parity shards hold two bytes more than 1 MiB.
func TestVerifyPoolKeepsTheParityOfABlockOfEveryShape(t *testing.T) {
	if raceDetectorOn {
		t.Skip("the race detector drops what the pool holds, so an allocation count is not stable")
	}
	for _, shape := range [][2]int{{2, 2}, {3, 3}, {5, 5}, {6, 6}, {7, 7}, {12, 4}} {
		data, parity := shape[0], shape[1]
		rs := mustNew(t, data, parity, WithMaxGoroutines(1))
		size := perShard(1<<20, data)
		shards := block(data, parity, size, &xorshift{state: 0x9E3779B97F4A7C15 ^ uint64(data)})
		if err := rs.Encode(shards); err != nil {
			t.Fatalf("%d+%d: the block does not encode: %v", data, parity, err)
		}
		if ok, err := rs.Verify(shards); !ok || err != nil {
			t.Fatalf("%d+%d: the parity of the block does not verify (ok %v, err %v)", data, parity, ok, err)
		}
		if n := testing.AllocsPerRun(5, func() {
			if ok, err := rs.Verify(shards); !ok || err != nil {
				t.Errorf("%d+%d: Verify answered (ok %v, err %v)", data, parity, ok, err)
			}
		}); n != 0 {
			t.Errorf("%d+%d: Verify of a block of %d byte shards allocated %g values per call", data, parity, size, n)
		}
	}
}

// TestVerifyOfAPooledBufferChecksEveryByte checks that a parity check that took its output shards from
// the pool still compares the bytes of this call against parity computed here.
//
// The invariant the test guards: the memory a pooled check reuses is written anew over the whole of
// its length before it is compared. The check therefore reports a shard that holds the parity of an
// older block.
func TestVerifyOfAPooledBufferChecksEveryByte(t *testing.T) {
	const data, parity, size = 4, 2, 8192
	rs := mustNew(t, data, parity, WithMaxGoroutines(1))
	rnd := &xorshift{state: 0xD1B54A32D192ED03}
	shards := block(data, parity, size, rnd)
	if err := rs.Encode(shards); err != nil {
		t.Fatalf("the block does not encode: %v", err)
	}
	if ok, err := rs.Verify(shards); !ok || err != nil {
		t.Fatalf("the parity of the block does not verify (ok %v, err %v)", ok, err)
	}

	// The check of a shorter block fills the pooled memory first, and the check of the whole block below
	// gets that memory back.
	short := cloneShards(shards)
	for i := range short {
		short[i] = short[i][:size/2]
	}
	if ok, err := rs.Verify(short); !ok || err != nil {
		t.Fatalf("the parity of the half block does not verify (ok %v, err %v)", ok, err)
	}

	// The check has to find a parity byte that does not match its data, whatever the pooled memory
	// held where the computed parity is written.
	got := cloneShards(shards)
	got[data][size/2] ^= 1
	if ok, err := rs.Verify(got); ok || err != nil {
		t.Fatalf("the flipped parity byte of the block passed the check (ok %v, err %v)", ok, err)
	}
	if ok, err := rs.Verify(shards); !ok || err != nil {
		t.Fatalf("the block stopped verifying (ok %v, err %v)", ok, err)
	}
}

// BenchmarkVerifyReusedBlock times the parity check of a codec over one block that stays put, which is
// the call a reader makes for every block of an object it reads back. The check takes its output
// shards from the pool of the codec. The memory of the parity is therefore allocated once, and the
// run reports the allocations of the calls that follow the first.
func BenchmarkVerifyReusedBlock(b *testing.B) {
	const data, parity = 8, 4
	shardSize := benchShardSize(data)
	rs, err := New(data, parity, WithMaxGoroutines(1))
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	shards := block(data, parity, shardSize, &xorshift{state: 0x9E3779B97F4A7C15})
	if err := rs.Encode(shards); err != nil {
		b.Fatalf("the block does not encode: %v", err)
	}
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if ok, err := rs.Verify(shards); !ok || err != nil {
			b.Fatalf("the parity of the block does not verify (ok %v, err %v)", ok, err)
		}
	}
}
