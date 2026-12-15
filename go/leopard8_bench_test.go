package reedsolomon

import (
	"fmt"
	"testing"
)

// Benchmarks of the GF(2^8) Leopard codec, one shape per line. These benchmarks are the baseline the
// assembly kernels of the family are measured against. The names carry the shape, and the reported
// byte count is the whole block the call moves. That is what makes the two figures comparable.

// leopard8BenchSize is the shard length of a benchmark, in bytes. It is a multiple of the unit the
// codec works in and long enough that a pass covers the work array more than once.
const leopard8BenchSize = 32 << 10

// leopard8BenchShapes are the two shapes measured: a block of 64 shards and a block of 116 shards.
// The block of 64 shards is the largest shape whose codec keeps error locators. The block of 116
// shards is past that limit and shows the cost of evaluating a locator on every rebuild.
var leopard8BenchShapes = [][2]int{{32, 32}, {100, 16}}

// leo8BenchForcing is one row of the two benchmarks. A row names the set of kernels the codec of the
// row multiplies with, or nil for the portable loops. A row also names the mask of instruction sets
// handed to its constructor, so that leoKernelOf8 answers that set on its own where this CPU can.
type leo8BenchForcing struct {
	name string
	set  *leoKernelSet8
	off  isaMask
}

// leo8BenchSettings answers one row for the portable path and one for every set this CPU can run, in the
// order the sets stand, which is the narrowest first.
func leo8BenchSettings() []leo8BenchForcing {
	rows := []leo8BenchForcing{{name: "portable"}}
	for i := range leoKernelSetsOf8 {
		set := &leoKernelSetsOf8[i]
		rows = append(rows, leo8BenchForcing{name: set.name, set: set, off: leo8OffTakingAbove(set)})
	}
	return rows
}

// leo8OffTakingAbove is the mask of instruction sets that leaves a codec the set. The mask covers the
// sets this CPU prefers above the given set. The mask leaves out the sets that the given set itself
// needs, because taking one of those away would leave that set no candidate.
func leo8OffTakingAbove(set *leoKernelSet8) isaMask {
	var off isaMask
	for i := range leoKernelSetsOf8 {
		if &leoKernelSetsOf8[i] == set {
			break
		}
		off |= leoKernelSetsOf8[i].needs
	}
	return off &^ set.needs
}

// leo8BenchCodec builds the codec of one benchmark row, with the set of kernels of that row.
func leo8BenchCodec(b *testing.B, shape [2]int, row leo8BenchForcing) *leopardFF8 {
	b.Helper()
	enc, err := newLeopardFF8(shape[0], shape[1], nil, row.off)
	if err != nil {
		b.Fatalf("a codec of %dx%d refused to build: %v", shape[0], shape[1], err)
	}
	// The row of the portable path names no set to the constructor, so the kernels the constructor
	// picked are taken away here. That leaves the binary XOR kernels of this CPU installed. The row of
	// a set keeps what the mask answered whenever that is the set, and names the set where the mask
	// cannot reach it.
	if row.set == nil || enc.kernels != row.set {
		enc.kernels = row.set
	}
	return enc
}

// BenchmarkLeopard8Encode codes the parity shards of a full block. The byte count is the whole block,
// data and parity together. Beside the row of the set this build picks, the benchmark runs one row per
// set this CPU can run. The benchmark adds one row of the portable loops. Every row codes the same
// block.
func BenchmarkLeopard8Encode(b *testing.B) {
	for _, shape := range leopard8BenchShapes {
		name := fmt.Sprintf("%dx%d", shape[0], shape[1])
		b.Run(name, func(b *testing.B) {
			enc, err := newLeopardFF8(shape[0], shape[1], nil, 0)
			if err != nil {
				b.Fatalf("a codec of %s refused to build: %v", name, err)
			}
			shards := leo8Block(b, enc, shape[0], shape[1], leopard8BenchSize, 0)
			leo8BenchEncode(b, enc, shards, shape)
		})
		for _, row := range leo8BenchSettings() {
			b.Run(row.name+"/"+name, func(b *testing.B) {
				enc := leo8BenchCodec(b, shape, row)
				shards := leo8Block(b, enc, shape[0], shape[1], leopard8BenchSize, 0)
				leo8BenchEncode(b, enc, shards, shape)
			})
		}
	}
}

// leo8BenchEncode is the measured loop of the encode benchmark: the parity of one block, coded again and
// again from the same data shards. The benchmark of the shape runs it, and so does the benchmark that
// forces one way of multiplying, so that the two time the same calls.
func leo8BenchEncode(b *testing.B, enc *leopardFF8, shards [][]byte, shape [2]int) {
	b.SetBytes(int64(leopard8BenchSize) * int64(shape[0]+shape[1]))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		for i := shape[0]; i < len(shards); i++ {
			clear(shards[i])
		}
		if err := enc.Encode(shards); err != nil {
			b.Fatalf("encode of %dx%d: %v", shape[0], shape[1], err)
		}
	}
}

// BenchmarkLeopard8Rebuild rebuilds the lost shards of a block. Half of the parity count of the shape
// goes missing from the data shards, and the rest of the parity count goes missing from the parity
// shards. That is the most a block can lose and still come back. A lost shard is one root of the error
// locator, and there are as many roots as the shape has parity shards. The byte count is the whole
// block. As in [BenchmarkLeopard8Encode], the benchmark runs one row per set this CPU can run. Those
// rows stand beside the row of the set this build picks and the row of the portable loops.
func BenchmarkLeopard8Rebuild(b *testing.B) {
	for _, shape := range leopard8BenchShapes {
		name := fmt.Sprintf("%dx%d", shape[0], shape[1])
		b.Run(name, func(b *testing.B) {
			enc, err := newLeopardFF8(shape[0], shape[1], nil, 0)
			if err != nil {
				b.Fatalf("a codec of %s refused to build: %v", name, err)
			}
			whole := leo8Block(b, enc, shape[0], shape[1], leopard8BenchSize, 0)
			leo8BenchRebuild(b, enc, whole, shape)
		})
		for _, row := range leo8BenchSettings() {
			b.Run(row.name+"/"+name, func(b *testing.B) {
				enc := leo8BenchCodec(b, shape, row)
				whole := leo8Block(b, enc, shape[0], shape[1], leopard8BenchSize, 0)
				leo8BenchRebuild(b, enc, whole, shape)
			})
		}
	}
}

// leo8BenchRebuild is the measured loop of the rebuild benchmark: the shards one block lost, rebuilt
// again and again from the shards that stayed. As in [leo8BenchEncode], the benchmark of the shape and the
// benchmark that forces one way of multiplying both run it.
func leo8BenchRebuild(b *testing.B, enc *leopardFF8, whole [][]byte, shape [2]int) {
	dataLost := shape[1] / 2
	parityLost := shape[1] - dataLost
	lost := make([]int, 0, shape[1])
	for i := range parityLost {
		lost = append(lost, shape[0]+i)
	}
	for i := range dataLost {
		lost = append(lost, shape[0]-1-i)
	}
	b.SetBytes(int64(leopard8BenchSize) * int64(shape[0]+shape[1]))
	benchmarkRebuildLoop(b, enc, whole, lost)
}
