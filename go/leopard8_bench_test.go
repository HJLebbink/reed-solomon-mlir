package reedsolomon

import "testing"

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

// leo8OffTakingAbove is the mask of instruction sets that leaves a codec the set. The mask covers the
// sets this CPU prefers above the given set. The mask leaves out the sets that the given set itself
// needs, because taking one of those away would leave that set no candidate. No set is the portable
// path, which takes nothing away.
func leo8OffTakingAbove(set *leoKernelSet8) isaMask {
	var off isaMask
	if set == nil {
		return off
	}
	for i := range leoKernelSetsOf8 {
		if &leoKernelSetsOf8[i] == set {
			break
		}
		off |= leoKernelSetsOf8[i].needs
	}
	return off &^ set.needs
}

// benchmarkLeopard8 runs loop over a coded block of each shape, once with the set this build picks, once
// with the portable loops, and once per set this CPU can run. A forced set comes with the binary XOR
// kernels that the mask of the set leaves the codec.
func benchmarkLeopard8(b *testing.B, loop func(b *testing.B, enc *leopardFF8, whole [][]byte, shape [2]int)) {
	for _, shape := range leopard8BenchShapes {
		name := benchShapeName(shape[0], shape[1])
		run := func(b *testing.B, off isaMask, force func(enc *leopardFF8)) {
			enc, err := newLeopardFF8(shape[0], shape[1], nil, off)
			if err != nil {
				b.Fatalf("a codec of %s refused to build: %v", name, err)
			}
			force(enc)
			loop(b, enc, leo8Block(b, enc, shape[0], shape[1], leopard8BenchSize, 0), shape)
		}
		b.Run(name, func(b *testing.B) { run(b, 0, func(*leopardFF8) {}) })
		for _, way := range leo8WaysOfMultiplying() {
			b.Run(way.name+"/"+name, func(b *testing.B) {
				run(b, leo8OffTakingAbove(way.set), func(enc *leopardFF8) { enc.kernels = way.set })
			})
		}
	}
}

// BenchmarkLeopard8Encode codes the parity shards of a full block. The byte count is the whole block,
// data and parity together. Every row codes the same block.
func BenchmarkLeopard8Encode(b *testing.B) { benchmarkLeopard8(b, leo8BenchEncode) }

// BenchmarkLeopard8Rebuild rebuilds the lost shards of a block. Half of the parity count of the shape
// goes missing from the data shards, and the rest of the parity count goes missing from the parity
// shards. That is the most a block can lose and still come back. A lost shard is one root of the error
// locator, and there are as many roots as the shape has parity shards. The byte count is the whole
// block.
func BenchmarkLeopard8Rebuild(b *testing.B) { benchmarkLeopard8(b, leo8BenchRebuild) }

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

// benchmarkRebuildLoop is the timed loop of a rebuild benchmark. Every pass copies the shard list of
// the whole block, sets each shard that lost names to nil, and rebuilds the block. The function makes
// the list once before the timer starts, so the loop allocates only what Reconstruct allocates. The
// caller sets the byte count of a pass before the call.
func benchmarkRebuildLoop(b *testing.B, enc Encoder, whole [][]byte, lost []int) {
	shards := make([][]byte, len(whole))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		copy(shards, whole)
		for _, idx := range lost {
			shards[idx] = nil
		}
		if err := enc.Reconstruct(shards); err != nil {
			b.Fatalf("Reconstruct of a block that lost %v: %v", lost, err)
		}
	}
}
