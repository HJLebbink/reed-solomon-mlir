package reedsolomon

import (
	"fmt"
	"testing"
)

// Encode of one block with nothing but the address of every shard changed. BenchmarkGF256Block times
// Split together with Encode. The combined call is the path a storage server runs, so its rows hold
// the cost of laying the shards out as well as the cost of coding them. The rows here time Encode
// alone on shards that all come out of the one buffer, as they do for a block. Those rows change
// only the distance between two shard starts. The kernel work is identical in every row of a shape;
// what changes is where the reads and the writes of the kernel land.

// startLayouts are the distances between the shard starts of a block whose shards hold per bytes, given
// the count of data shards that precedes the parity shards. back lays every shard right behind the shard
// before it, which is what Split does for a shard size that the cache line does not divide. parity moves
// the parity shards to starts a cache line begins at and leaves the data shards where the buffer holds
// them, which copies nothing. all moves every shard of the block to such a start, which copies the data
// shards above the first one.
var startLayouts = []struct {
	name string
	// starts gives the distance two data shards get and the distance two parity shards get. It also
	// gives the bytes left between the byte the last data shard ends on and the byte the first
	// parity shard starts at.
	starts func(per, data int) (dataStride, parStride, head int)
}{
	{name: "back", starts: func(per, data int) (int, int, int) { return per, per, 0 }},
	{
		name: "parity",
		starts: func(per, data int) (int, int, int) {
			stride := alignUp(per, alignEach)
			return per, stride, alignUp(data*per, alignEach) - data*per
		},
	},
	{
		name: "all",
		starts: func(per, data int) (int, int, int) {
			stride := alignUp(per, alignEach)
			lastData := (data-1)*stride + per
			return stride, stride, alignUp(lastData, alignEach) - lastData
		},
	},
}

// BenchmarkGF256ShardStart times Encode of a 1 MiB block in each layout of startLayouts, with one
// goroutine and on the table the CPU gets by default. The invariant of the rows is that they differ only
// in the shard starts: the same buffer, the same bytes, the same lengths, and the same kernel.
//
// Each sub-benchmark is named <shape>/<layout>. The bytes counted are those of all the shards of the
// block, as in BenchmarkGF256Block.
func BenchmarkGF256ShardStart(b *testing.B) {
	for _, sp := range benchShapes {
		data, parity := sp[0], sp[1]
		per := perShard(benchBlock, data)
		r, err := New(data, parity, WithMaxGoroutines(1))
		if err != nil {
			b.Fatalf("the shape does not build: %v", err)
		}
		for _, layout := range startLayouts {
			b.Run(fmt.Sprintf("%dx%d/%s", data, parity, layout.name), func(b *testing.B) {
				dataStride, parStride, head := layout.starts(per, data)
				end := (data-1)*dataStride + per + head + parity*parStride
				// One aligned buffer, so that a start that is a whole count of cache lines from
				// its predecessor really begins a cache line.
				buf := AllocAligned(1, end)[0]
				shards := make([][]byte, data+parity)
				for i := range data {
					start := i * dataStride
					shards[i] = buf[start : start+per : start+per]
					fillRandom(shards[i])
				}
				lastData := (data-1)*dataStride + per
				for j := range parity {
					start := lastData + head + j*parStride
					shards[data+j] = buf[start : start+per : start+per]
				}
				if err := r.Encode(shards); err != nil {
					b.Fatalf("encode: %v", err)
				}

				b.SetBytes(int64(per * (data + parity)))
				b.ResetTimer()
				for range b.N {
					if err := r.Encode(shards); err != nil {
						b.Fatalf("encode: %v", err)
					}
				}
			})
		}
	}
}
