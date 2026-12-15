package reedsolomon

import (
	"bytes"
	"flag"
	"fmt"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// The benchmark of the path MinIO takes for one block of an object, and of the two low level calls
// that multiply a buffer by one coefficient.
//
// MinIO encodes an object one 1 MiB block at a time. MinIO reads a block into one reused buffer whose
// capacity is 2 MiB + 16. Split cuts the bytes of the block out of that buffer, and Encode writes the
// parity shards into the room the buffer still has. This file times exactly that path, for 8+4, 12+4
// and the two-drive set of 1+1. The rows count the bytes of all shards of the block, as the block
// benchmark of the generated package does.
//
// A shape gets two rows. The row named for the shape alone codes the block on one goroutine. The row
// with the _auto suffix hands the codec the shard size of the block through [WithAutoGoroutines]. That
// row codes the block over the goroutines the tuning picks for that size. The two rows of a shape
// count the same bytes, so the two rows compare with each other. Each row also compares with the row
// of the same name in the other package.
//
// A group of rows stays closest to a running storage server. Those rows time the same shapes again on
// the _auto suffix alone. BenchmarkFreshBlock codes a block that the caller has just written. Each
// iteration first copies the bytes of the next block out of a source buffer of 256 MiB. That buffer is
// bigger than the last level cache of either machine that decides these timings, so no call gets the
// bytes the call before left in a cache. BenchmarkParallelBlock shares one codec between several
// callers, and each caller codes a block of its own. One row of that benchmark has four callers. The
// other row has one caller per logical core of the program. BenchmarkParallelReconstruct times the
// same two caller counts over the read path of BenchmarkReconstruct, because a storage server rebuilds
// many blocks at once as well. The fresh rows time a block of 1 MiB, of 4 MiB and of 16 MiB. The
// parallel rows time a block of 1 MiB.
//
// The two low level calls multiply one buffer by one coefficient. A storage server does the same while
// the storage server repairs a shard. BenchmarkLowLevelCalls times the two calls at the same three
// byte counts a block gives a shard.
//
// The file calls nothing but the exported API that this package shares with upstream. Every helper of
// the file carries a name that upstream does not use. The command `cargo xtask bench --base upstream`
// copies upstream and adds this same file to the copy, so the command times the two packages on one
// benchmark.

// benchBlock is the size of one block of an object, in bytes.
const benchBlock = 1 << 20

// benchBuffer is the capacity of the buffer MinIO reuses for every block, in bytes.
const benchBuffer = 2*benchBlock + 16

// benchShapes lists the shapes that encode and rebuild a block: the two that a storage server uses.
var benchShapes = [][2]int{{8, 4}, {12, 4}}

// benchBlockShapes lists the shapes BenchmarkBlock encodes: those of benchShapes and the set of two
// drives, one data shard and one parity shard, which encodes through the shape 1x1. The set of two
// drives is not a shape of BenchmarkReconstruct, whose heal2 case loses two shards.
var benchBlockShapes = [][2]int{{8, 4}, {12, 4}, {1, 1}}

// benchGrid is the test flag that walks the shapes of a MinIO erasure set instead of the shapes a
// benchmark was written with. [BenchmarkBlock], [BenchmarkReconstruct] and [BenchmarkISA] read the
// flag. Every row of such a run times one goroutine. A run pinned to one core would put all the
// goroutines of an automatic row on that core. The flag is a flag of the test binary and not an
// environment variable, which is the rule of docs/xtask.md.
var benchGrid = flag.Bool("grid", false,
	"walk the 64 shapes of a MinIO erasure set instead of the shapes of a storage server")

// The widest shape of a MinIO erasure set. These limits set the 64 shapes of [benchGridShapes]. A set
// holds 2 to 16 drives. At most half of the drives are parity drives, and at most 15 of the drives
// carry data. See docs/workload.md.
const (
	benchGridMaxData   = 15
	benchGridMaxParity = 8
	benchGridMaxShards = 16
)

// benchGridShapes are the 64 shapes of a MinIO erasure set. A shape has 1 to 15 data shards and 1 to 8
// parity shards. A shape has no more parity shards than data shards, and at most 16 shards in all.
var benchGridShapes = benchMinIOShapes()

// benchMinIOShapes answers [benchGridShapes]: the shapes of [benchGridMaxData] data shards down to one,
// each with the parity shards a set of that many drives holds.
func benchMinIOShapes() [][2]int {
	var shapes [][2]int
	for data := 1; data <= benchGridMaxData; data++ {
		for parity := 1; parity <= min(benchGridMaxParity, min(data, benchGridMaxShards-data)); parity++ {
			shapes = append(shapes, [2]int{data, parity})
		}
	}
	return shapes
}

// benchShapeList answers the shapes a benchmark walks: the 64 shapes of [benchGridShapes] when -grid is
// on, and the list the benchmark names when it is off.
func benchShapeList(shapes [][2]int) [][2]int {
	if *benchGrid {
		return benchGridShapes
	}
	return shapes
}

// benchShapeName is the name of a shape below a benchmark: 8x4 for eight data shards and four parity
// shards, which is what lets a benchmark filter pick one shape out.
func benchShapeName(data, parity int) string {
	return strconv.Itoa(data) + "x" + strconv.Itoa(parity)
}

// benchShardSize is the bytes one shard of a block holds. The result is the block divided by its data
// shards, rounded up. The two packages give every shard of the block this length.
func benchShardSize(dataShards int) int {
	return (benchBlock + dataShards - 1) / dataShards
}

// blockOf is the block of bytes a benchmark encodes: the first benchBlock bytes of the reused buffer.
// The capacity of the reused buffer stays behind the block, and Split takes the parity shards out of
// that room.
func blockOf(buf []byte) []byte {
	return buf[:benchBlock]
}

// BenchmarkBlock times the write path of one block: Split of the block bytes and the Encode of its
// parity. Each shape is timed on one goroutine and on the goroutines the tuning gives a shard of the
// size the block leaves. With -grid the shapes are those of [benchGridShapes] and only the row of one
// goroutine is timed.
func BenchmarkBlock(b *testing.B) {
	for _, sp := range benchShapeList(benchBlockShapes) {
		data, parity := sp[0], sp[1]
		shardSize := benchShardSize(data)
		b.Run(benchShapeName(data, parity), func(b *testing.B) {
			benchmarkBlockWith(b, data, parity, shardSize, WithMaxGoroutines(1))
		})
		if *benchGrid {
			continue
		}
		b.Run(benchShapeName(data, parity)+"_auto", func(b *testing.B) {
			benchmarkBlockWith(b, data, parity, shardSize, WithAutoGoroutines(shardSize))
		})
	}
}

// benchmarkBlockWith encodes one block per measurement with a codec that the options spread over
// goroutines as they ask, and counts the bytes of every shard of the block.
func benchmarkBlockWith(b *testing.B, data, parity, shardSize int, opts ...Option) {
	rs, err := New(data, parity, opts...)
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	buf := filledBuffer()
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		shards, err := rs.Split(blockOf(buf))
		if err != nil {
			b.Fatalf("split: %v", err)
		}
		if err := rs.Encode(shards); err != nil {
			b.Fatalf("encode: %v", err)
		}
	}
}

// benchFreshSizes are the block sizes of BenchmarkFreshBlock: the block of a storage server, a block
// four times as big, and a block sixteen times as big. No cache holds the bytes of the largest block.
var benchFreshSizes = []int{1 << 20, 4 << 20, 16 << 20}

// benchFreshSource is the bytes of the source buffer BenchmarkFreshBlock copies its blocks out of. The
// size is far above the last level cache of either machine this package is timed on. A block that a
// pass over the source buffer left behind is cold again when a later copy of that block asks for it.
const benchFreshSource = 256 << 20

// benchParallelCallers is the caller count of the first row of BenchmarkParallelBlock: the count of
// blocks a storage server of a few drives has in flight at once.
const benchParallelCallers = 4

// benchBlockShardSize is the bytes one shard of a block of blockSize bytes holds. The result is the
// block divided by its data shards, rounded up. The two packages give every shard of the block this
// length.
func benchBlockShardSize(dataShards, blockSize int) int {
	return (blockSize + dataShards - 1) / dataShards
}

// freshBlockSource is the source buffer of BenchmarkFreshBlock: benchFreshSource bytes of a draw of the
// FNV-1a hash, written once. Every page of the buffer is resident and dirty before a benchmark starts, so
// no iteration of a row pays for a page fault while the timer runs.
func freshBlockSource() []byte {
	const unit = 64 << 10
	pattern := make([]byte, unit)
	state := fnv1a("minio-fresh-block-benchmark")
	for i := range pattern {
		state = fnv1aStep(state, byte(i))
		pattern[i] = byte(state >> 56)
	}
	source := make([]byte, benchFreshSource)
	for filled := copy(source, pattern); filled < len(source); filled += copy(source[filled:], source[:filled]) {
	}
	return source
}

// BenchmarkFreshBlock times the write path of a block the caller has just written, which is the block a
// storage server codes after it has read the block from a disk. Every shape of BenchmarkBlock is coded by
// an auto codec at 1 MiB, at 4 MiB and at 16 MiB.
//
// Each iteration copies the next block out of the source buffer of benchFreshSource bytes into the
// reuse buffer and runs Split and Encode over those bytes. The source is too big for the last level
// cache of either machine that decides these timings. The bytes of a block therefore arrive cold, and
// not in the cache the call before left them in. The rows of BenchmarkBlock cannot show that cold
// path.
func BenchmarkFreshBlock(b *testing.B) {
	source := freshBlockSource()
	for _, sp := range benchBlockShapes {
		data, parity := sp[0], sp[1]
		for _, blockSize := range benchFreshSizes {
			shardSize := benchBlockShardSize(data, blockSize)
			b.Run(fmt.Sprintf("%dx%d_%d_auto", data, parity, blockSize), func(b *testing.B) {
				benchmarkFreshWith(b, data, parity, blockSize, shardSize, source)
			})
		}
	}
}

// benchmarkFreshWith copies one block out of the source buffer per measurement and encodes its parity
// with a codec the tuning spread over goroutines for the shard size of that block. The bytes of every
// shard of the block are counted.
func benchmarkFreshWith(b *testing.B, data, parity, blockSize, shardSize int, source []byte) {
	rs, err := New(data, parity, WithAutoGoroutines(shardSize))
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	// The reuse buffer of a storage server holds the block and the parity shards behind it.
	buf := make([]byte, 2*blockSize+16)
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	b.ResetTimer()
	// Each copy reads one block further along the source buffer. The pass starts again at the front
	// of the buffer once the block no longer fits behind the current offset.
	offset := 0
	for i := 0; i < b.N; i++ {
		copy(buf[:blockSize], source[offset:offset+blockSize])
		if offset += blockSize; offset+blockSize > len(source) {
			offset = 0
		}
		shards, err := rs.Split(buf[:blockSize])
		if err != nil {
			b.Fatalf("split: %v", err)
		}
		if err := rs.Encode(shards); err != nil {
			b.Fatalf("encode: %v", err)
		}
	}
}

// BenchmarkParallelBlock times the write path of BenchmarkBlock with several callers at once on one
// codec, the state of a storage server that codes many blocks of one object together. Every shape of
// BenchmarkBlock is timed at the 1 MiB block, once with [benchParallelCallers] callers and once with
// one caller per logical core of the program. The codec of every row is built with
// [WithAutoGoroutines] of the shard size of that block.
//
// Each caller has a reuse buffer of its own and codes a block of its own. The callers of a row hand
// each other no bytes. One row shares the goroutines of the codec between its callers. The bytes per
// second of a row counts the bytes of every caller of the row together.
func BenchmarkParallelBlock(b *testing.B) {
	for _, sp := range benchBlockShapes {
		data, parity := sp[0], sp[1]
		shardSize := benchShardSize(data)
		b.Run(fmt.Sprintf("%dx%d_%d_auto", data, parity, benchParallelCallers), func(b *testing.B) {
			benchmarkBlockCallers(b, data, parity, shardSize, benchParallelCallers)
		})
		b.Run(fmt.Sprintf("%dx%d_procs_auto", data, parity), func(b *testing.B) {
			benchmarkBlockShared(b, data, parity, shardSize)
		})
	}
}

// benchmarkBlockCallers encodes one block per measurement with callers goroutines, each of them coding a
// block of its own on the shared codec. The measurements of the row are shared out over the callers, so
// the bytes per second that the row reports covers every caller of it.
func benchmarkBlockCallers(b *testing.B, data, parity, shardSize, callers int) {
	rs, err := New(data, parity, WithAutoGoroutines(shardSize))
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	// Every caller has the reuse buffer of a storage server of its own, filled before the timer runs.
	blocks := make([][]byte, callers)
	for i := range blocks {
		blocks[i] = filledBuffer()
	}
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	var wg sync.WaitGroup
	var rest atomic.Int64
	rest.Store(int64(b.N))
	b.ResetTimer()
	wg.Add(callers)
	for i := range blocks {
		buf := blocks[i]
		go func() {
			defer wg.Done()
			// A caller takes one measurement off the shared count each time it starts a block, so
			// the row codes b.N blocks in all, whichever caller coded which one of them.
			for rest.Add(-1) >= 0 {
				shards, err := rs.Split(blockOf(buf))
				if err != nil {
					b.Errorf("split: %v", err)
					return
				}
				if err := rs.Encode(shards); err != nil {
					b.Errorf("encode: %v", err)
					return
				}
			}
		}()
	}
	wg.Wait()
}

// benchmarkBlockShared encodes one block per measurement through b.RunParallel, which gives one caller
// per logical core of the program and shares the measurements of the row out over those callers. Each
// caller codes a block of its own on the shared codec, and the bytes per second that the row reports
// covers every caller of it.
func benchmarkBlockShared(b *testing.B, data, parity, shardSize int) {
	rs, err := New(data, parity, WithAutoGoroutines(shardSize))
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		// The reuse buffer of a caller belongs to that caller alone, which is why it is filled here
		// and not in the row above the callers.
		buf := filledBuffer()
		for pb.Next() {
			shards, err := rs.Split(blockOf(buf))
			if err != nil {
				b.Errorf("split: %v", err)
				return
			}
			if err := rs.Encode(shards); err != nil {
				b.Errorf("encode: %v", err)
				return
			}
		}
	})
}

// benchRebuildCase is one lost shard set of [BenchmarkReconstruct]: the name its rows carry, the call
// that rebuilds it, and the shard indices it drops for a shape.
type benchRebuildCase struct {
	// name is the case part of the sub-benchmark name.
	name string
	// lost is the shard indices to drop for a shape with the given count of data shards and
	// parity shards.
	lost func(data, parity int) []int
	// dataOnly is true for ReconstructData and false for Reconstruct.
	dataOnly bool
}

// reconstructCases lists the four lost shard sets of BenchmarkReconstruct, each with the call that
// rebuilds them. A case names the shard indices to drop for a shape, and names whether the call is
// ReconstructData or Reconstruct.
var reconstructCases = []benchRebuildCase{
	// data1 loses one data shard, dataP the data shards below the parity count, heal1 the first
	// parity shard, and heal2 one data shard and that parity shard.
	{"data1", func(data, parity int) []int { return []int{0} }, true},
	{"dataP", func(data, parity int) []int {
		lost := make([]int, parity)
		for i := range lost {
			lost[i] = i
		}
		return lost
	}, true},
	{"heal1", func(data, parity int) []int { return []int{data} }, false},
	{"heal2", func(data, parity int) []int { return []int{0, data} }, false},
}

// benchRebuildCases answers the cases of reconstructCases that a shape codes. A case that loses more
// shards than the shape has parity shards cannot be rebuilt from the shards that remain. A case that
// loses the same shards, with the same call, as a case kept before it is the same measurement twice. A
// shape of one parity shard rebuilds the same shard for data1 and for dataP. benchRebuildCases leaves
// both kinds of case out.
func benchRebuildCases(data, parity int) []benchRebuildCase {
	var cases []benchRebuildCase
	for _, c := range reconstructCases {
		lost := c.lost(data, parity)
		if !benchRebuildFits(data, parity, lost, c.dataOnly) {
			continue
		}
		if benchRebuildRepeat(cases, data, parity, lost, c) {
			continue
		}
		cases = append(cases, c)
	}
	return cases
}

// benchRebuildFits reports whether a shape can rebuild the lost shards of a case. A reader may lose no
// more shards than the shape has parity shards. Every lost index must be a shard of the shape. A call
// that only wants the data of the block names no parity shard.
func benchRebuildFits(data, parity int, lost []int, dataOnly bool) bool {
	if len(lost) > parity {
		return false
	}
	for _, index := range lost {
		if index < 0 || index >= data+parity || (dataOnly && index >= data) {
			return false
		}
	}
	return true
}

// benchRebuildRepeat reports whether one of the cases already kept for the shape loses the same shards,
// through the same call, as the case handed to it. cases holds the cases kept for the shape, in the order
// of reconstructCases.
func benchRebuildRepeat(cases []benchRebuildCase, data, parity int, lost []int, c benchRebuildCase) bool {
	for _, kept := range cases {
		if kept.dataOnly != c.dataOnly {
			continue
		}
		other := kept.lost(data, parity)
		if len(other) != len(lost) {
			continue
		}
		same := true
		for i, index := range lost {
			if other[i] != index {
				same = false
				break
			}
		}
		if same {
			return true
		}
	}
	return false
}

// BenchmarkReconstruct times the read path of one block, the inverse of BenchmarkBlock.
//
// A reader of a block whose data shards are partly lost rebuilds the missing data shards with
// ReconstructData. A reader that wants every shard of the block back rebuilds every missing shard with
// Reconstruct. Each case drops its lost shards from the full shard list of the block. A reader that
// skipped some of the shards of a block hands the codec a list of that form. The rows of the two
// benchmarks count the same bytes: all the shards of the block.
//
// Each shape is timed on one goroutine and on the goroutines the tuning gives a shard of the size the
// block leaves. The two rows carry the same names that BenchmarkBlock uses. With -grid the shapes are those
// of [benchGridShapes] and only the row of one goroutine is timed. [benchRebuildCases] answers the
// cases of every shape.
func BenchmarkReconstruct(b *testing.B) {
	for _, sp := range benchShapeList(benchShapes) {
		data, parity := sp[0], sp[1]
		shardSize := benchShardSize(data)
		cases := benchRebuildCases(data, parity)
		b.Run(benchShapeName(data, parity), func(b *testing.B) {
			benchmarkReconstructWith(b, data, parity, shardSize, cases, WithMaxGoroutines(1))
		})
		if *benchGrid {
			continue
		}
		b.Run(benchShapeName(data, parity)+"_auto", func(b *testing.B) {
			benchmarkReconstructWith(b, data, parity, shardSize, cases, WithAutoGoroutines(shardSize))
		})
	}
}

// benchmarkReconstructWith rebuilds one block per measurement and per case with a codec that the
// options spread over goroutines as they ask. The rows count the bytes of every shard of the block.
// cases are the cases of the shape, as [benchRebuildCases] answers them.
func benchmarkReconstructWith(b *testing.B, data, parity, shardSize int, cases []benchRebuildCase,
	opts ...Option) {
	rs, err := New(data, parity, opts...)
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	buf := filledBuffer()
	full, err := rs.Split(blockOf(buf))
	if err != nil {
		b.Fatalf("split: %v", err)
	}
	if err := rs.Encode(full); err != nil {
		b.Fatalf("encode: %v", err)
	}
	for _, c := range cases {
		b.Run(c.name, func(b *testing.B) {
			lost := c.lost(data, parity)
			shards := make([][]byte, data+parity)
			// The bytes a row counts are those of the whole block, so that the rows of
			// this benchmark and of BenchmarkBlock compare.
			b.SetBytes(int64(shardSize * (data + parity)))
			b.ReportAllocs()
			// One call of each case, below the timer, has to give every shard of the
			// block back, whatever memory the call used for it.
			dropShards(shards, full, lost)
			if err := reconstructCase(rs, shards, c.dataOnly); err != nil {
				b.Fatalf("lost %v: %v", lost, err)
			}
			for i := range full {
				if !bytes.Equal(shards[i], full[i]) {
					b.Fatalf("lost %v: shard %d is not what the block held", lost, i)
				}
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				dropShards(shards, full, lost)
				if err := reconstructCase(rs, shards, c.dataOnly); err != nil {
					b.Fatalf("lost %v: %v", lost, err)
				}
			}
		})
	}
}

// parallelReconstructCase is true for the two cases of reconstructCases that
// BenchmarkParallelReconstruct times: the loss of one data shard and the loss of the data shards below the
// parity count. Those are the two a reader of a block whose drives went silent rebuilds for every block of
// an object.
func parallelReconstructCase(name string) bool {
	return name == "data1" || name == "dataP"
}

// BenchmarkParallelReconstruct times the read path of BenchmarkReconstruct with several callers at once
// on one codec, the state of a storage server that rebuilds many blocks of one object together. The
// rows time the two data shard cases of reconstructCases, data1 and dataP, for the shapes of
// benchShapes. A row runs at the 1 MiB block, once with [benchParallelCallers] callers and once with
// one caller per logical core of the program. The codec of every row is built with
// [WithAutoGoroutines] of the shard size of that block.
//
// Each caller has a reuse buffer of its own and rebuilds a block of its own. The callers of a row hand
// each other no bytes. One row shares the goroutines of the codec between its callers. The bytes per
// second of a row counts the bytes of every caller of the row together. The rows live under a
// benchmark name of their own, so the filter that selects the rows of BenchmarkReconstruct does not
// select them.
//
// The benchmark times one mixed row besides those rows: the 8x4 row whose rebuilder shares the machine
// with encoders; see [benchmarkReconstructMixed].
func BenchmarkParallelReconstruct(b *testing.B) {
	for _, sp := range benchShapes {
		data, parity := sp[0], sp[1]
		shardSize := benchShardSize(data)
		b.Run(fmt.Sprintf("%dx%d_%d_auto", data, parity, benchParallelCallers), func(b *testing.B) {
			for _, c := range reconstructCases {
				if !parallelReconstructCase(c.name) {
					continue
				}
				b.Run(c.name, func(b *testing.B) {
					benchmarkReconstructCallers(b, data, parity, shardSize, c.lost(data, parity), c.dataOnly,
						benchParallelCallers)
				})
			}
		})
		b.Run(fmt.Sprintf("%dx%d_procs_auto", data, parity), func(b *testing.B) {
			for _, c := range reconstructCases {
				if !parallelReconstructCase(c.name) {
					continue
				}
				b.Run(c.name, func(b *testing.B) {
					benchmarkReconstructShared(b, data, parity, shardSize, c.lost(data, parity), c.dataOnly)
				})
			}
		})
	}
	// The mixed row shows what the goroutine rule of a rebuild does to a rebuild that shares the
	// machine with encodes. One goroutine of the row rebuilds 8x4 blocks while the other goroutines
	// of the row encode 8x4 blocks of their own. The case of the rebuild is dataP, the heaviest of
	// the two cases the rows of this benchmark time.
	for _, c := range reconstructCases {
		if c.name != "dataP" {
			continue
		}
		const mixData, mixParity = 8, 4
		b.Run(fmt.Sprintf("%dx%d_mixed_auto", mixData, mixParity), func(b *testing.B) {
			benchmarkReconstructMixed(b, mixData, mixParity, benchShardSize(mixData),
				c.lost(mixData, mixParity), c.dataOnly)
		})
	}
}

// benchmarkReconstructMixed rebuilds and encodes 1 MiB blocks of one codec at the same moment. One
// goroutine rebuilds a block of its own the way [benchmarkReconstructCallers] does. The remaining
// goroutines of the row each encode a block of their own the way [benchmarkBlockCallers] does. The row
// runs the rebuilder plus one encoder per remaining core of the program. The caller count of the row
// equals that of the procs rows, with one of those callers turned into a reader that rebuilds.
// shardSize is the bytes one shard of the block holds. lost names the shard indices the rebuilder
// reports as unread. dataOnly names ReconstructData rather than Reconstruct. Every caller takes its
// measurements off one shared count, so the row codes b.N blocks per caller. The bytes per second that
// the row reports covers every caller of the row.
//
// The row also reports two means in nanoseconds: rebuild-ns/call for one rebuild of the rebuilder, and
// encode-ns/call for one encode of one encoder. A goroutine rule of the rebuild can speed one side and slow
// the other, and the bytes per second shows only the sum. Each caller divides the span of its own loop by
// the calls it made, so no single call is timed.
func benchmarkReconstructMixed(b *testing.B, data, parity, shardSize int, lost []int, dataOnly bool) {
	rs, err := New(data, parity, WithAutoGoroutines(shardSize))
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	checkRebuild(b, rs, lost, dataOnly)
	encoders := runtime.GOMAXPROCS(0) - 1
	if encoders < 1 {
		encoders = 1
	}
	callers := encoders + 1
	// The rebuilder has the coded block of a storage server of its own, made before the timer runs.
	rebuilder, err := newReconstructCaller(rs)
	if err != nil {
		b.Fatalf("split: %v", err)
	}
	// Every encoder has the reuse buffer of a storage server of its own, filled before the timer runs.
	blocks := make([][]byte, encoders)
	for i := range blocks {
		blocks[i] = filledBuffer()
	}
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	var wg sync.WaitGroup
	var rest atomic.Int64
	rest.Store(int64(b.N * callers))
	var rebuildCalls, rebuildNanos, encodeCalls, encodeNanos atomic.Int64
	b.ResetTimer()
	wg.Add(callers)
	go func() {
		defer wg.Done()
		// The rebuilder takes its measurements off the same shared count as the encoders, so
		// whichever caller finished which measurement, the row coded b.N blocks per caller.
		start := time.Now()
		for rest.Add(-1) >= 0 {
			if err := rebuilder.rebuild(rs, lost, dataOnly); err != nil {
				b.Errorf("lost %v: %v", lost, err)
				return
			}
			rebuildCalls.Add(1)
		}
		rebuildNanos.Add(int64(time.Since(start)))
	}()
	for i := range blocks {
		buf := blocks[i]
		go func() {
			defer wg.Done()
			start := time.Now()
			for rest.Add(-1) >= 0 {
				shards, err := rs.Split(blockOf(buf))
				if err != nil {
					b.Errorf("split: %v", err)
					return
				}
				if err := rs.Encode(shards); err != nil {
					b.Errorf("encode: %v", err)
					return
				}
				encodeCalls.Add(1)
			}
			encodeNanos.Add(int64(time.Since(start)))
		}()
	}
	wg.Wait()
	if n := rebuildCalls.Load(); n > 0 {
		b.ReportMetric(float64(rebuildNanos.Load())/float64(n), "rebuild-ns/call")
	}
	if n := encodeCalls.Load(); n > 0 {
		b.ReportMetric(float64(encodeNanos.Load())/float64(n), "encode-ns/call")
	}
}

// reconstructCaller is the block of one caller of BenchmarkParallelReconstruct. A caller keeps the
// reuse buffer that holds the block and the full shard list that a rebuild writes the lost shards back
// into. A caller also keeps the list the caller cuts its lost shards out of before handing the block to
// the call.
type reconstructCaller struct {
	buf    []byte
	full   [][]byte
	shards [][]byte
}

// newReconstructCaller makes the block of one caller of BenchmarkParallelReconstruct. The new caller
// holds the reuse buffer of a storage server, split into the shards of the shape of the codec and
// coded. A second shard list stands beside the first, so a rebuild can cut its lost shards out of the
// second list.
func newReconstructCaller(rs Encoder) (*reconstructCaller, error) {
	buf := filledBuffer()
	full, err := rs.Split(blockOf(buf))
	if err != nil {
		return nil, err
	}
	if err := rs.Encode(full); err != nil {
		return nil, err
	}
	return &reconstructCaller{buf: buf, full: full, shards: make([][]byte, len(full))}, nil
}

// rebuild cuts the lost shards out of the caller's shard list and hands that list to the call of one
// case of BenchmarkParallelReconstruct. The call is ReconstructData when dataOnly says the caller only
// wants the data of the block back.
func (c *reconstructCaller) rebuild(rs Encoder, lost []int, dataOnly bool) error {
	dropShards(c.shards, c.full, lost)
	return reconstructCase(rs, c.shards, dataOnly)
}

// checkRebuild hands one block to the call of one case once and compares every shard of the block with
// what the codec wrote into the block. The two parallel rebuild benchmarks make this check before
// their timer.
func checkRebuild(b *testing.B, rs Encoder, lost []int, dataOnly bool) {
	caller, err := newReconstructCaller(rs)
	if err != nil {
		b.Fatalf("split: %v", err)
	}
	if err := caller.rebuild(rs, lost, dataOnly); err != nil {
		b.Fatalf("lost %v: %v", lost, err)
	}
	for i, shard := range caller.full {
		if !bytes.Equal(caller.shards[i], shard) {
			b.Fatalf("lost %v: shard %d is not what the block held", lost, i)
		}
	}
}

// benchmarkReconstructCallers rebuilds one block per measurement through callers goroutines, each of them
// rebuilding a block of its own on the shared codec. shardSize is the bytes one shard of the block holds,
// lost names the shard indices a caller reports as unread, and dataOnly names ReconstructData rather than
// Reconstruct. The measurements of the row are shared out over the callers, so the bytes per second that the
// row reports covers every caller of it.
func benchmarkReconstructCallers(b *testing.B, data, parity, shardSize int, lost []int, dataOnly bool,
	callers int) {
	rs, err := New(data, parity, WithAutoGoroutines(shardSize))
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	checkRebuild(b, rs, lost, dataOnly)
	// Every caller has the block of a storage server of its own, coded before the timer runs.
	blocks := make([]*reconstructCaller, callers)
	for i := range blocks {
		blocks[i], err = newReconstructCaller(rs)
		if err != nil {
			b.Fatalf("split: %v", err)
		}
	}
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	var wg sync.WaitGroup
	var rest atomic.Int64
	rest.Store(int64(b.N))
	b.ResetTimer()
	wg.Add(callers)
	for _, caller := range blocks {
		go func() {
			defer wg.Done()
			// A caller takes one measurement off the shared count each time it starts a block, so
			// the row rebuilds b.N blocks in all, whichever caller rebuilt which one of them.
			for rest.Add(-1) >= 0 {
				if err := caller.rebuild(rs, lost, dataOnly); err != nil {
					b.Errorf("lost %v: %v", lost, err)
					return
				}
			}
		}()
	}
	wg.Wait()
}

// benchmarkReconstructShared rebuilds one block per measurement through b.RunParallel, which gives one caller
// per logical core of the program and shares the measurements of the row out over those callers. Each caller
// rebuilds a block of its own on the shared codec, and the bytes per second that the row reports covers every
// caller of it.
func benchmarkReconstructShared(b *testing.B, data, parity, shardSize int, lost []int, dataOnly bool) {
	rs, err := New(data, parity, WithAutoGoroutines(shardSize))
	if err != nil {
		b.Fatalf("the shape does not build: %v", err)
	}
	checkRebuild(b, rs, lost, dataOnly)
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		// The block of a caller belongs to that caller alone, which is why it is coded here and not
		// in the row above the callers.
		caller, err := newReconstructCaller(rs)
		if err != nil {
			b.Errorf("split: %v", err)
			return
		}
		for pb.Next() {
			if err := caller.rebuild(rs, lost, dataOnly); err != nil {
				b.Errorf("lost %v: %v", lost, err)
				return
			}
		}
	})
}

// benchServerShard is the bytes one shard of a block of a server of 12 data shards holds. The count is
// rounded down to a whole number of 64 byte cache lines, which is 1365 of them.
const benchServerShard = 87360

// blockLowLevelSizes are the byte counts BenchmarkLowLevelCalls multiplies. The first is a buffer a
// small core keeps in its L1 cache. The second is the shard of a server of 12 data shards. The third
// is the shard of a set of two drives, which is a whole 1 MiB block as one data shard.
var blockLowLevelSizes = []int{4096, benchServerShard, benchBlock}

// blockLowLevelCoef is the coefficient every row of BenchmarkLowLevelCalls multiplies with. A low
// level call answers the coefficient 0 and the coefficient 1 without multiplying by a table, so the
// coefficient is neither of them.
const blockLowLevelCoef = 11

// benchmarkLowLevelRows runs the two timed rows of a low level benchmark for every byte count of
// sizes. The input of a size is the head of one filled buffer, and the output is a new buffer.
func benchmarkLowLevelRows(b *testing.B, sizes []int) {
	buf := filledBuffer()
	var ll LowLevel
	for _, size := range sizes {
		in := buf[:size]
		out := make([]byte, size)
		b.Run("mul/"+strconv.Itoa(size), func(b *testing.B) {
			b.SetBytes(int64(2 * size))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ll.GalMulSlice(blockLowLevelCoef, in, out)
			}
		})
		b.Run("xor/"+strconv.Itoa(size), func(b *testing.B) {
			b.SetBytes(int64(2 * size))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ll.GalMulSliceXor(blockLowLevelCoef, in, out)
			}
		})
	}
}

// BenchmarkLowLevelCalls times the two low level calls of the package on one reused buffer, the way a
// storage server multiplies a buffer by one coefficient while it repairs a shard.
//
// The rows are BenchmarkLowLevelCalls/mul/<bytes> for GalMulSlice, which writes the product, and
// BenchmarkLowLevelCalls/xor/<bytes> for GalMulSliceXor, which binary XORs the product into the bytes
// that stood in the output. A row counts the bytes of the input and the bytes of the output, which is
// the count BenchmarkBlock gives the same work of the shape 1x1.
func BenchmarkLowLevelCalls(b *testing.B) {
	benchmarkLowLevelRows(b, blockLowLevelSizes)
}

// blockLowLevelFixedSizes are the byte counts BenchmarkLowLevelFixedCost multiplies. The first count
// is nothing at all. The second is two iterations of the block loop of the kernel of the shape 1x1 of
// this architecture. The third is a buffer a small core keeps in its L1 cache.
var blockLowLevelFixedSizes = []int{0, 64, 4096}

// BenchmarkLowLevelFixedCost times one low level call of a buffer so small that the bytes it
// multiplies are a part of the run rather than all of it. The small size is what shows the cost a call
// holds above its bytes. The two calls of the package, their checks, the kernel entry they reach and the
// glue of that entry all cost the same whatever the byte count. A call of 0 bytes multiplies nothing at
// all.
//
// The rows are BenchmarkLowLevelFixedCost/mul/<bytes> for GalMulSlice and
// BenchmarkLowLevelFixedCost/xor/<bytes> for GalMulSliceXor, at 0, 64 and 4096 bytes. A row counts
// the bytes of the input and the bytes of the output, as BenchmarkLowLevelCalls does. The ns/op of
// the row of 0 bytes is therefore the cost above the bytes alone.
func BenchmarkLowLevelFixedCost(b *testing.B) {
	benchmarkLowLevelRows(b, blockLowLevelFixedSizes)
}

// dropShards copies the full shard list of a block into the list a benchmark reuses and cuts each
// index of lost to length zero. A reader that did not read a shard reports the shard that way. The cut
// keeps the capacity of the shard the cut replaces, as a caller that reuses its shard buffers for
// every block does.
func dropShards(dst, full [][]byte, lost []int) {
	copy(dst, full)
	for _, index := range lost {
		dst[index] = full[index][:0]
	}
}

// reconstructCase makes the call of one case of BenchmarkReconstruct: ReconstructData where the
// case only wants the data of the block, Reconstruct where it wants every shard.
func reconstructCase(rs Encoder, shards [][]byte, dataOnly bool) error {
	if dataOnly {
		return rs.ReconstructData(shards)
	}
	return rs.Reconstruct(shards)
}

// filledBuffer fills the reuse buffer once with the bytes of a block. Every iteration of a benchmark
// then encodes the same block, and the room after the block holds what the call before left there. The
// bytes are a draw of the FNV-1a hash. No coding call of either package reads a branch from the bytes,
// so two timings are comparable when they hold different bytes.
func filledBuffer() []byte {
	buf := make([]byte, benchBuffer)
	state := fnv1a("minio-block-benchmark")
	for i := range buf[:benchBlock] {
		state = fnv1aStep(state, byte(i))
		buf[i] = byte(state >> 56)
	}
	return buf
}

// The parameters of the 64 bit FNV-1a hash, which is how the buffer of a benchmark and the input
// shards of a record get their bytes.
const (
	fnv1aOffset = uint64(0xcbf29ce484222325)
	fnv1aPrime  = uint64(0x0100000001b3)
)

// fnv1a folds the bytes of text into an FNV-1a seed.
func fnv1a(text string) uint64 {
	state := fnv1aOffset
	for i := 0; i < len(text); i++ {
		state = fnv1aStep(state, text[i])
	}
	return state
}

// fnv1aStep folds one more byte into an FNV-1a seed.
func fnv1aStep(state uint64, b byte) uint64 {
	return (state ^ uint64(b)) * fnv1aPrime
}
