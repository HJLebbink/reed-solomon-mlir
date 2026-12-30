package reedsolomon

import (
	"fmt"
	"testing"
)

// strideSizes are the shard sizes BenchmarkGF256Stride runs at. Every size but the shard of a block of
// 12 data shards rounds up to a stride that is a multiple of the page size. That layout puts the
// shards of a block in the same cache sets.
var strideSizes = []int{16 << 10, 64 << 10, benchShardSize(12), 128 << 10, 256 << 10, 512 << 10, 1 << 20}

// strideGaps are the paddings BenchmarkGF256Stride compares, in bytes. A padding sits between the
// byte one shard of a block ends on and the byte the next starts at. The list holds none and the
// padding that AllocAligned keeps.
var strideGaps = []int{0, shardPad}

// strideShapes are the shard layouts BenchmarkGF256Stride runs, each with one goroutine. The 2x2, 4x4
// and 8x4 layouts are those a 1 MiB block gives 2, 4 and 8 data shards, where shards that follow each
// other lose.
var strideShapes = [][2]int{{12, 4}, {4, 4}, {8, 4}, {2, 2}}

// BenchmarkGF256Stride times Encode on shards that all share one allocation, the way AllocAligned lays
// them out, with the distance between two shards set to each candidate. The kernel work is the same in
// every sub-benchmark; only the distance between the shards changes.
//
// Each sub-benchmark is named <shape>/<size>/gap<padding>. The shape is the data x parity shard
// counts, and the size is the shard size in bytes. The padding is the number of bytes between the
// end of one shard and the start of the next.
func BenchmarkGF256Stride(b *testing.B) {
	for _, sp := range strideShapes {
		data, parity := sp[0], sp[1]
		r := mustNew(b, data, parity, WithMaxGoroutines(1))
		for _, size := range strideSizes {
			for _, gap := range strideGaps {
				b.Run(fmt.Sprintf("%dx%d/%d/gap%d", data, parity, size, gap), func(b *testing.B) {
					shards := cutBlock(data+parity, size, alignUp(size, alignEach)+gap)
					for i := range data {
						(&splitmix{state: uint64(i)}).fill(shards[i])
					}
					if err := r.Encode(shards); err != nil {
						b.Fatal(err)
					}

					b.SetBytes(int64(size * (data + parity)))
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
