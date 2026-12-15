package reedsolomon

import (
	"fmt"
	"testing"
)

// strideSizes are the shard sizes BenchmarkGF256Stride runs at. Every size but storageShardSize
// rounds up to a stride that is a multiple of the page size. That layout puts the shards of a
// block in the same cache sets.
var strideSizes = []int{16 << 10, 64 << 10, storageShardSize, 128 << 10, 256 << 10, 512 << 10, 1 << 20}

// strideGaps are the paddings BenchmarkGF256Stride compares, in bytes. A padding sits between the
// byte one shard of a block ends on and the byte the next starts at. The list holds none and the
// padding that AllocAligned keeps.
var strideGaps = []int{0, shardPad}

// strideShapes are the shard layouts BenchmarkGF256Stride runs, each with one goroutine. The 2x2, 4x4
// and 8x4 layouts are those a 1 MiB block gives 2, 4 and 8 data shards, where shards that follow each
// other lose.
var strideShapes = []struct {
	name         string
	data, parity int
}{
	{name: "12x4", data: 12, parity: 4},
	{name: "4x4", data: 4, parity: 4},
	{name: "8x4", data: 8, parity: 4},
	{name: "2x2", data: 2, parity: 2},
}

// BenchmarkGF256Stride times Encode on shards that all share one allocation, the way AllocAligned lays
// them out, with the distance between two shards set to each candidate. The kernel work is the same in
// every sub-benchmark; only the distance between the shards changes.
//
// Each sub-benchmark is named <shape>/<size>/gap<padding>. The shape is the data x parity shard
// counts, and the size is the shard size in bytes. The padding is the number of bytes between the
// end of one shard and the start of the next.
func BenchmarkGF256Stride(b *testing.B) {
	for _, shape := range strideShapes {
		for _, size := range strideSizes {
			r, err := New(shape.data, shape.parity, WithMaxGoroutines(1))
			if err != nil {
				b.Fatal(err)
			}
			for _, gap := range strideGaps {
				b.Run(fmt.Sprintf("%s/%d/gap%d", shape.name, size, gap), func(b *testing.B) {
					shards := allocAlignedGap(shape.data+shape.parity, size, gap)
					for s := range shape.data {
						fillRandom(shards[s])
					}
					if err := r.Encode(shards); err != nil {
						b.Fatal(err)
					}

					b.SetBytes(int64(size * (shape.data + shape.parity)))
					b.ResetTimer()
					b.ReportAllocs()
					for range b.N {
						if err := r.Encode(shards); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
