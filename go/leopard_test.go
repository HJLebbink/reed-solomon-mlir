package reedsolomon

import (
	"bytes"
	"sync"
	"testing"
)

// TestLeopardCodecsReadNoOldBytes codes with parity shards and scratch buffers that hold drawn bytes. The shapes have
// groups that the data shards fill and groups that they do not, whose other positions a call has to clear.
func TestLeopardCodecsReadNoOldBytes(t *testing.T) {
	for _, shape := range [][2]int{{32, 32}, {100, 16}, {3, 5}, {5, 5}, {7, 9}, {12, 4}, {17, 33}, {1, 2}, {2, 3}} {
		data, parity := shape[0], shape[1]
		for _, opt := range []Option{WithLeopardGF(true), WithLeopardGF16(true)} {
			want := codedBlock(t, mustNew(t, data, parity, opt), data, parity, 256, 7)
			got := cloneShards(want)
			for _, shard := range got[data:] {
				writeOver(shard, 0x5A)
			}
			enc := mustNew(t, data, parity, opt, WithWorkAllocator(&countingAllocator{}))
			if err := enc.Encode(got); err != nil {
				t.Fatal(err)
			}
			for i := range want {
				if !bytes.Equal(got[i], want[i]) {
					t.Fatalf("%T %d+%d: shard %d depends on old bytes", enc, data, parity, i)
				}
			}
			if why := rebuildDiffers(enc, want, 0, data); why != "" {
				t.Fatalf("%T %d+%d: %s", enc, data, parity, why)
			}
		}
	}
}

// TestCodecsServeManyGoroutines codes and rebuilds on one codec from eight goroutines, for each of the three codecs.
func TestCodecsServeManyGoroutines(t *testing.T) {
	for _, opt := range []Option{WithLeopardGF(false), WithLeopardGF(true), WithLeopardGF16(true)} {
		enc := mustNew(t, 40, 20, opt)
		want := codedBlock(t, enc, 40, 20, 4096, 3)
		var wg sync.WaitGroup
		for worker := range 8 {
			wg.Go(func() {
				for round := range 8 {
					got := cloneShards(want)
					if err := enc.Encode(got); err != nil || !bytes.Equal(got[40], want[40]) {
						t.Errorf("%T: an encode beside others differs, %v", enc, err)
					}
					if why := rebuildDiffers(enc, want, (worker+round)%4, 41); why != "" {
						t.Errorf("%T: %s", enc, why)
					}
				}
			})
		}
		wg.Wait()
	}
}
