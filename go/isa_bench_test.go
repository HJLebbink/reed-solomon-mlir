package reedsolomon

import (
	"testing"
)

// This file times the block calls of a storage server once per x86 instruction set that the CPU of a
// server can have. The four sets of isaBenchSets name such a CPU.
//   - gfni512 has the affine transform of GFNI on the 512-bit registers.
//   - avx512bw has AVX-512 without GFNI.
//   - avx2 has AVX2 without AVX-512 or GFNI.
//   - gfni256 has GFNI on the 256-bit registers.
//
// Each set names such a CPU with instruction set options that this package and the upstream package of
// Klaus Post both share. The rows of a set therefore measure the code that each of the two packages runs
// on such a CPU.
//
// The calls are the Split and the Encode of a 1 MiB block, the Reconstruct of one lost data shard, and
// the ReconstructData of four lost data shards. The last call is the heal of a server that lost a whole
// set of parity. Every call runs on the two shapes of a storage server, 8x4 and 12x4. Every call also
// runs on the two goroutine settings a server knows: one goroutine, and the goroutines that
// [WithAutoGoroutines] picks for the shard size of the block.
//
// The option set stands at the head of every row name, which is
// BenchmarkISA/<option set>/<call>/<shape>/<goroutines>. A run therefore hands the benchmark filter of
// one process the option set alone. The run then times the whole block path of that CPU in a process of
// its own. No row is the last row of a process that the other package never ran.
//
// Every row counts the bytes of all the shards of the block, as the rows of go/block_test.go do. The
// rows of this file and the rows of that file therefore compare with each other.
//
// The file calls nothing but the exported API that the package of this repository and the upstream
// package of Klaus Post share. Every helper of the file carries a name that upstream does not use.
// `cargo xtask bench --base upstream` therefore adds this same file to a copy of upstream and times the
// two packages on the same rows under [BenchmarkISA].

// isaBenchSet is one CPU of the table this file walks: the name its rows carry and the options that
// leave a codec the code of that CPU.
type isaBenchSet struct {
	// name is the head of the benchmark name of the rows of the set.
	name string
	// opts are the instruction set options the rows hand to New ahead of the goroutine option. Each
	// option names an instruction set that such a CPU lacks. An option that names nothing a CPU of this
	// table has is left out. Leaving an option out is the state of a codec built without that option.
	opts []Option
}

// isaBenchSets are the four CPUs of the table, in the order of that table.
var isaBenchSets = []isaBenchSet{
	{name: "gfni512"},
	{name: "avx512bw", opts: []Option{WithGFNI(false), WithAVXGFNI(false)}},
	{name: "avx2", opts: []Option{WithAVX512(false), WithGFNI(false), WithAVXGFNI(false)}},
	{name: "gfni256", opts: []Option{WithAVX512(false), WithGFNI(false)}},
}

// isaBenchGoroutine is one goroutine setting of a row, named by the part of the row name behind the
// shape.
type isaBenchGoroutine struct {
	// name is the last part of the benchmark name of the rows of the setting.
	name string
	// opt is the option that gives a codec the setting, where the tuning of the row needs the shard
	// size of the block.
	opt func(shardSize int) Option
}

// isaBenchGoroutines are the two goroutine settings of the rows: one goroutine, and the goroutines
// the tuning picks for the shard size a block of 1 MiB leaves.
var isaBenchGoroutines = []isaBenchGoroutine{
	{name: "g1", opt: func(int) Option { return WithMaxGoroutines(1) }},
	{name: "auto", opt: func(shardSize int) Option { return WithAutoGoroutines(shardSize) }},
}

// The call one row of [BenchmarkISA] runs.
const (
	isaBenchSplit = iota
	isaBenchEncode
	isaBenchReconstruct
	isaBenchReconstructData
)

// isaBenchCall is one call of the report: the name its rows carry, the call they run, and how many
// data shards they report as unread.
type isaBenchCall struct {
	// name is the part of the benchmark name behind the option set.
	name string
	// mode is the call of the four constants above that the row runs.
	mode int
	// lost is the count of data shards the row reports as unread, 0 for a call that reads the whole
	// block.
	lost int
}

// isaBenchCalls are the four calls of the report, in the order of their names. The rebuild of one lost
// data shard is the read of a server that lost one drive. The rebuild of four lost data shards is the heal
// of a server that lost a whole set of parity. Four is the parity count of both shapes of benchShapes.
var isaBenchCalls = []isaBenchCall{
	{name: "split", mode: isaBenchSplit},
	{name: "encode", mode: isaBenchEncode},
	{name: "reconstruct", mode: isaBenchReconstruct, lost: 1},
	{name: "reconstructdata", mode: isaBenchReconstructData, lost: 4},
}

// isaBenchGoroutineRows are the goroutine settings of the rows. A normal run takes both settings. With
// -grid, isaBenchGoroutineRows gives the single goroutine setting alone. The run of a grid is pinned to
// one core, and that core would carry all the goroutines of an automatic row.
func isaBenchGoroutineRows() []isaBenchGoroutine {
	if *benchGrid {
		return isaBenchGoroutines[:1]
	}
	return isaBenchGoroutines
}

// isaBenchFits reports whether a call has rows for a shape. A call that reports shards as unread rebuilds
// as many shards as the call names. A shape does not lose more shards than its count of parity shards, and
// the call names no shard that the shape does not have.
func isaBenchFits(call isaBenchCall, data, parity int) bool {
	return call.lost == 0 || (call.lost <= parity && call.lost <= data)
}

// BenchmarkISA times the block calls of a storage server under each CPU of isaBenchSets, one
// sub-benchmark per option set, call, shape and goroutine setting. With -grid the shapes are those of
// [benchGridShapes], only the row of one goroutine is timed, and [isaBenchFits] answers the calls of
// every shape.
func BenchmarkISA(b *testing.B) {
	for _, set := range isaBenchSets {
		b.Run(set.name, func(b *testing.B) {
			for _, call := range isaBenchCalls {
				b.Run(call.name, func(b *testing.B) {
					for _, sp := range benchShapeList(benchShapes) {
						data, parity := sp[0], sp[1]
						if !isaBenchFits(call, data, parity) {
							continue
						}
						b.Run(benchShapeName(data, parity), func(b *testing.B) {
							for _, g := range isaBenchGoroutineRows() {
								b.Run(g.name, func(b *testing.B) {
									isaBenchRow(b, set, call, g, data, parity)
								})
							}
						})
					}
				})
			}
		})
	}
}

// isaBenchCodec builds the codec of a row: the shape of the row with the instruction set options of
// its CPU and the goroutine option of its setting.
func isaBenchCodec(b *testing.B, set isaBenchSet, g isaBenchGoroutine, data, parity, shardSize int) Encoder {
	opts := make([]Option, 0, len(set.opts)+1)
	opts = append(opts, set.opts...)
	opts = append(opts, g.opt(shardSize))
	rs, err := New(data, parity, opts...)
	if err != nil {
		b.Fatalf("the shape %dx%d of the set %s does not build: %v", data, parity, set.name, err)
	}
	return rs
}

// isaBenchPrepare codes the block of a row and checks the answer that a row starts from. The parity of the
// coded block checks out. One rebuild of the lost shards of the row gives back every shard that the block
// held. The checks run before the timer of the row.
func isaBenchPrepare(b *testing.B, rs Encoder, lost []int, dataOnly bool) *reconstructCaller {
	blk, err := newReconstructCaller(rs)
	if err != nil {
		b.Fatalf("split and encode: %v", err)
	}
	ok, err := rs.Verify(blk.full)
	if err != nil {
		b.Fatalf("verify: %v", err)
	}
	if !ok {
		b.Fatal("verify: the parity of the block does not check out")
	}
	if len(lost) > 0 {
		checkRebuild(b, rs, lost, dataOnly)
	}
	return blk
}

// isaBenchRow times one row. The row runs its call on the block of its shape, under the code that the
// options of its CPU leave standing, and on the goroutines of its setting.
func isaBenchRow(b *testing.B, set isaBenchSet, call isaBenchCall, g isaBenchGoroutine, data, parity int) {
	shardSize := benchShardSize(data)
	rs := isaBenchCodec(b, set, g, data, parity, shardSize)
	lost := make([]int, call.lost)
	for i := range lost {
		lost[i] = i
	}
	dataOnly := call.mode == isaBenchReconstructData
	blk := isaBenchPrepare(b, rs, lost, dataOnly)
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	b.ResetTimer()
	switch call.mode {
	case isaBenchSplit:
		for i := 0; i < b.N; i++ {
			if _, err := rs.Split(blockOf(blk.buf)); err != nil {
				b.Fatalf("split: %v", err)
			}
		}
	case isaBenchEncode:
		for i := 0; i < b.N; i++ {
			if err := rs.Encode(blk.full); err != nil {
				b.Fatalf("encode: %v", err)
			}
		}
	case isaBenchReconstruct, isaBenchReconstructData:
		for i := 0; i < b.N; i++ {
			if err := blk.rebuild(rs, lost, dataOnly); err != nil {
				b.Fatalf("lost %v: %v", lost, err)
			}
		}
	}
}
