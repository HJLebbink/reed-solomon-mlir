package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"testing"
)

// The layout of the shards of one block: where a shard starts, how far a shard may be written to, and
// that no shard reaches into the memory of another. [AllocAligned] builds such a block of its own
// memory. [reedSolomon.Split] cuts such a block out of the buffer of a caller. Both calls follow the
// rule of strideGap, and these tests check both calls against the rule written out again below.

// layoutSizes are the shard sizes the allocation tests run at. The list holds sizes below the smallest
// one that is padded apart, multiples of the page size, and sizes that 64 does not divide.
var layoutSizes = []int{0, 1, 63, 64, 65, 1000, 4096, 4160, 8192, 16000, 16384, 16448, 65535, 65536}

// layoutCounts are the shard counts the allocation tests run at.
var layoutCounts = []int{1, 2, 4, 12}

// strideOfBlock is the distance between the starts of two shards of a block of shards shards that each
// hold each bytes. The function spells the arithmetic out here so that the tests of the layout do not
// lean on the arithmetic of stride.go. A block is padded apart only where the rule of strideGap asks for
// it, and the distance one shard strides by is its capacity plus that padding.
func strideOfBlock(shards, each int) int {
	stride := (each + alignStart - 1) / alignStart * alignStart
	if shards > 1 && stride >= minPadded && stride&(pageSize-1) == 0 {
		stride += shardPad
	}
	return stride
}

// TestAllocAlignedLaysTheShardsOfABlockApart checks the block AllocAligned hands a caller. The test
// checks the count of shards, the length and capacity of one shard, the alignment of every start where
// the build aligns, and the distance between two starts. The invariant it guards is that a shard of the
// block holds each bytes, can be written to the end of its cache-line-rounded capacity, and never
// further.
func TestAllocAlignedLaysTheShardsOfABlockApart(t *testing.T) {
	for _, each := range layoutSizes {
		for _, shards := range layoutCounts {
			t.Run(fmt.Sprintf("%dx%d", shards, each), func(t *testing.T) {
				checkShardBlock(t, AllocAligned(shards, each), shards, each, strideOfBlock(shards, each))
			})
		}
	}
	// The method of the codec gives the layout of the package function, one shard per shard of the shape.
	for _, opt := range []Option{WithLeopardGF(false), WithLeopardGF(true)} {
		checkShardBlock(t, mustNew(t, 6, 2, opt).(Extensions).AllocAligned(100), 8, 100, strideOfBlock(8, 100))
	}
}

// TestAllocAlignedGapLaysTheShardsApart checks the same block at a padding the caller of cutBlock
// chose, including the paddings AllocAligned itself never picks. The invariant it guards is that the
// builder lays out any padding of whole cache lines the same way the rule does. Every start is aligned
// where the build aligns, and every capacity ends before the next shard.
func TestAllocAlignedGapLaysTheShardsApart(t *testing.T) {
	const shards = 12
	for _, each := range []int{64, 16384, 16448, 65536} {
		for _, gap := range []int{0, 64, 128, pageSize, shardPad} {
			t.Run(fmt.Sprintf("%dx%d/gap%d", shards, each, gap), func(t *testing.T) {
				checkShardBlock(t, cutBlock(shards, each, alignUp(each, alignEach)+gap), shards, each,
					(each+alignStart-1)/alignStart*alignStart+gap)
			})
		}
	}
}

// checkShardBlock checks a block of shards shards of each bytes. The checks cover the count, the
// length and the capacity of a shard, the alignment of every start where the build aligns, and that
// distance itself. The capacity of a shard is each rounded up to a whole cache line and never more
// than the distance to the next shard.
func checkShardBlock(t *testing.T, got [][]byte, shards, each, stride int) {
	t.Helper()
	if len(got) != shards {
		t.Fatalf("the block holds %d shards, want %d", len(got), shards)
	}
	capacity := (each + alignStart - 1) / alignStart * alignStart
	if capacity > stride {
		t.Fatalf("a capacity of %d bytes reaches past the %d bytes to the next shard", capacity, stride)
	}
	for i, shard := range got {
		if len(shard) != each {
			t.Errorf("shard %d holds %d bytes, want %d", i, len(shard), each)
		}
		if cap(shard) != capacity {
			t.Errorf("shard %d has room for %d bytes, want %d", i, cap(shard), capacity)
		}
		if addressOf(shard)%alignStart != 0 {
			t.Errorf("shard %d starts %d bytes off a %d byte boundary", i,
				addressOf(shard)%alignStart, alignStart)
		}
		if i > 0 {
			if got := addressOf(shard) - addressOf(got[i-1]); int(got) != stride {
				t.Errorf("shard %d starts %d bytes after shard %d, want %d", i, got, i-1, stride)
			}
		}
	}
}

// TestAllocAlignedShardsStayInTheirOwnMemory checks that writing a shard to the end of its capacity, and
// past its length, leaves every other shard as it was. The invariant it guards is that the capacity of
// a shard ends before the next shard starts. An append that has no room left copies the shard it grew
// instead of writing over its neighbor.
func TestAllocAlignedShardsStayInTheirOwnMemory(t *testing.T) {
	const shards = 8
	for _, each := range []int{4096, 16000, 16384, 65535, 65536} {
		t.Run(fmt.Sprintf("%dx%d", shards, each), func(t *testing.T) {
			got := AllocAligned(shards, each)
			// marked holds a fresh marking of the block. Shard i and the room behind it carry the
			// value i+1. A write that reaches from one shard into the next shows as a wrong byte.
			marked := make([][]byte, shards)
			mark := func() {
				for i, shard := range got {
					full := shard[:cap(shard)]
					for j := range full {
						full[j] = byte(i + 1)
					}
				}
				copy(marked, got)
			}
			// checkShard verifies that every shard of the index range still carries its own value.
			checkShard := func(from, to int) {
				t.Helper()
				for i := from; i < to; i++ {
					for j, v := range marked[i][:cap(marked[i])] {
						if v != byte(i+1) {
							t.Fatalf("shard %d byte %d of the room holds %d, want %d: another shard wrote through",
								i, j, v, i+1)
						}
					}
				}
			}

			mark()
			writeOver(got[0], 0xee)
			checkShard(1, shards)

			mark()
			writeOver(got[shards-1], 0x77)
			checkShard(0, shards-1)

			mark()
			appended := append(got[3], 0x5d)
			if len(appended) != each+1 || appended[each] != 0x5d {
				t.Fatalf("the append handed back %d bytes ending in %d, want %d bytes ending in 0x5d",
					len(appended), appended[len(appended)-1], each+1)
			}
			for j, v := range marked[3][:each] {
				if v != 4 {
					t.Fatalf("shard 3 byte %d of the data holds %d, want 4: the append wrote into the shard", j, v)
				}
			}
			checkShard(0, 3)
			checkShard(4, shards)
		})
	}
}

// writeOver writes v over the whole capacity of b, the room behind its length included.
func writeOver(b []byte, v byte) {
	full := b[:cap(b)]
	for i := range full {
		full[i] = v
	}
}

// splitShapes are the layouts of a 1 MiB block that the tests of the shard layout run. One set of shapes
// has a shard size that is a multiple of the page size, and there the distance of strideGap matters. The
// other set has a shard size that is not a multiple of the page size, and there the parity shards go to
// starts a cache line begins at. 4x4 stands for the shapes whose block fills the buffer, leaving no room
// a shard could move into.
var splitShapes = []struct {
	name         string
	data, parity int
}{
	{name: "2x2", data: 2, parity: 2},
	{name: "4x4", data: 4, parity: 4},
	{name: "4x3", data: 4, parity: 3},
	{name: "5x4", data: 5, parity: 4},
	{name: "8x3", data: 8, parity: 3},
	{name: "8x4", data: 8, parity: 4},
	{name: "12x4", data: 12, parity: 4},
}

// blockLayouts are the three layouts of the shards of a block, reached through the options of an
// encoder. The back layout lays every shard where the buffer holds it, which only a test asks for. The
// parity layout is the default, and it moves the parity shards alone. The spaced layout moves every
// shard of the block.
var blockLayouts = []struct {
	name    string
	opt     Option
	spacing shardSpacing
}{
	{name: "back", opt: Option(func(c *config) { c.spacing = spaceBack }), spacing: spaceBack},
	{name: "parity", opt: Option(func(c *config) { c.spacing = spaceParity }), spacing: spaceParity},
	{name: "spaced", opt: WithSpacedShards(true), spacing: spaceAll},
}

// TestSplitLaysTheShardsOfABlockApart checks where Split puts the shards of a 1 MiB block inside the
// buffer it is given. The rows cover each of the three layouts, in a buffer with room and in a buffer
// without room. The invariant it guards is that the layout follows the rule of strideGap and the rule
// of linedApart. The shards keep the order of the block. Every data shard holds the bytes of the block
// at its offset, and every parity shard came back empty.
func TestSplitLaysTheShardsOfABlockApart(t *testing.T) {
	const block = 1 << 20
	for _, layout := range blockLayouts {
		for _, shape := range splitShapes {
			for _, tight := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/tight=%t", shape.name, layout.name, tight), func(t *testing.T) {
					per := (block + shape.data - 1) / shape.data
					total := shape.data + shape.parity
					buf := make([]byte, block, 2*block+16)
					if tight {
						buf = make([]byte, block, shape.data*per+shape.parity*per)
					}
					rnd := &xorshift{state: 0x9E3779B97F4A7C15 + uint64(shape.data)*31 + uint64(shape.parity)}
					copy(buf, rnd.bytes(block))
					blockBytes := slices.Clone(buf[:block])

					rs := mustNew(t, shape.data, shape.parity, layout.opt)
					shards, err := rs.Split(buf)
					if err != nil {
						t.Fatalf("split: %v", err)
					}
					if len(shards) != total {
						t.Fatalf("the block came back as %d shards, want %d", len(shards), total)
					}

					// The rule written out again: the padding the block is worth, and the two strides
					// that the layout of this option gives them. Each layout stands or falls on the
					// capacity of the buffer reaching past its last shard. A block whose shard size
					// is a multiple of the page is moved apart by strideGap. A block whose shard
					// size leaves a start off a cache line has only its parity shards moved to line
					// starts, in every layout but the back-to-back one.
					gap := 0
					if total > 1 && per >= minPadded && per&(pageSize-1) == 0 {
						gap = shardPad
					}
					end := func(dataStride, parStride, head int) int {
						lastData := (shape.data-1)*dataStride + per
						firstParity := lastData + head
						return firstParity + (shape.parity-1)*parStride + per
					}
					dataStride, parStride, head := per, per, 0
					switch {
					case layout.spacing == spaceBack || gap == 0 &&
						!(total > 1 && per >= minPadded && per&(alignStart-1) != 0):
					// no shard moves
					case gap != 0 && layout.spacing == spaceAll && end(per+gap, per+gap, gap) <= cap(buf):
						dataStride, parStride, head = per+gap, per+gap, gap
					case gap != 0 && end(per, per+gap, gap) <= cap(buf):
						parStride, head = per+gap, gap
					default:
						stride := ((per + alignStart - 1) / alignStart) * alignStart
						lastData := (shape.data-1)*per + per
						off := (addressOf(buf) + uintptr(lastData)) % alignStart
						pad := int(uintptr(alignStart) - off)
						if off == 0 {
							pad = 0
						}
						if end(per, stride, pad) <= cap(buf) {
							parStride, head = stride, pad
						}
					}

					for i := range shape.data {
						want := i * dataStride
						if got := shardOffset(buf, shards[i]); got != want {
							t.Errorf("data shard %d starts at %d, want %d", i, got, want)
						}
						// The last data shard carries the bytes the block is short of a whole shard as
						// zeros, which Split wrote there.
						held := make([]byte, per)
						copy(held, blockBytes[min(i*per, block):min((i+1)*per, block)])
						if !bytes.Equal(shards[i], held) {
							t.Errorf("data shard %d does not hold the bytes of the block at offset %d", i, i*per)
						}
					}
					parityStart := (shape.data-1)*dataStride + per + head
					for j := range shape.parity {
						want := parityStart + j*parStride
						if got := shardOffset(buf, shards[shape.data+j]); got != want {
							t.Errorf("parity shard %d starts at %d, want %d", j, got, want)
						}
						if left := countNonZero(shards[shape.data+j]); left != 0 {
							t.Errorf("parity shard %d holds %d nonzero bytes, want an empty shard", j, left)
						}
					}
					checkShardsStayApart(t, buf, shards)

					var out bytes.Buffer
					if err := rs.Join(&out, shards, block); err != nil {
						t.Fatalf("join: %v", err)
					}
					if !bytes.Equal(out.Bytes(), blockBytes) {
						t.Error("Join did not write the block back")
					}
				})
			}
		}
	}
}

// TestEveryLayoutEncodesAndRebuildsTheSameBytes encodes and rebuilds one block in each of the three
// layouts and in plain separate slices, and compares the bytes. The invariant it guards is that the
// distance between the shards of a block changes no byte of the parity and no byte of a rebuilt shard.
func TestEveryLayoutEncodesAndRebuildsTheSameBytes(t *testing.T) {
	rnd := &xorshift{state: 0x1234567890ABCDEF}
	for _, layout := range blockLayouts {
		for _, shape := range splitShapes {
			for _, size := range []int{4096, 16384, 65536} {
				t.Run(fmt.Sprintf("%s/%dx%d/%d", layout.name, shape.data, shape.parity, size), func(t *testing.T) {
					rs := mustNew(t, shape.data, shape.parity, layout.opt)
					total := shape.data + shape.parity
					block := rnd.bytes(shape.data * size)

					buf := make([]byte, len(block), 2*len(block)+16)
					copy(buf, block)
					shards, err := rs.Split(buf)
					if err != nil {
						t.Fatalf("split: %v", err)
					}
					separate := make([][]byte, total)
					for i := range separate {
						separate[i] = make([]byte, size)
						if i < shape.data {
							copy(separate[i], block[i*size:])
						}
					}
					if err := rs.Encode(shards); err != nil {
						t.Fatalf("encode: %v", err)
					}
					if err := rs.Encode(separate); err != nil {
						t.Fatalf("encode of the separate slices: %v", err)
					}
					for i, shard := range shards {
						if !bytes.Equal(shard, separate[i]) {
							t.Errorf("shard %d of the layout differs from the separate slices at byte %d",
								i, firstDiff(shard, separate[i]))
						}
					}
					ok, err := rs.Verify(shards)
					if err != nil || !ok {
						t.Fatalf("the parity of the layout does not verify: %v (%t)", err, ok)
					}

					lost := []int{0, shape.data / 2}
					for _, list := range [2][][]byte{shards, separate} {
						for _, index := range lost {
							list[index] = nil
						}
						if err := rs.Reconstruct(list); err != nil {
							t.Fatalf("reconstruct: %v", err)
						}
					}
					for i, shard := range shards {
						if !bytes.Equal(shard, separate[i]) {
							t.Errorf("rebuilt shard %d of the layout differs from the separate slices at byte %d",
								i, firstDiff(shard, separate[i]))
						}
					}
				})
			}
		}
	}
}

// checkShardsStayApart checks that the shards Split handed out of one buffer never reach into each
// other. The shards follow each other in the order of the list. The room of one shard ends at or before
// the start of the next shard. An append to one shard leaves every other shard as it was.
func checkShardsStayApart(t *testing.T, buf []byte, shards [][]byte) {
	t.Helper()
	wide := buf[:cap(buf)]
	starts := make([]int, len(shards))
	for i, shard := range shards {
		starts[i] = shardOffset(buf, shard)
	}
	for i := range shards[:len(shards)-1] {
		if starts[i]+len(shards[i]) > starts[i+1] {
			t.Errorf("shard %d ends at %d, which is past the start %d of shard %d",
				i, starts[i]+len(shards[i]), starts[i+1], i+1)
		}
		if starts[i]+cap(shards[i]) > starts[i+1] {
			t.Errorf("the room of shard %d reaches %d, past the start %d of shard %d",
				i, starts[i]+cap(shards[i]), starts[i+1], i+1)
		}
		if starts[i]+cap(shards[i]) > len(wide) {
			t.Errorf("the room of shard %d reaches %d, past the %d bytes of the buffer",
				i, starts[i]+cap(shards[i]), len(wide))
		}
	}
	// An append past the length of a shard has no room behind it, so it copies the shard, and no other
	// shard changes. A shard whose room reaches into a neighbor would not copy and would show here.
	room := make([][]byte, len(shards))
	for i, shard := range shards {
		room[i] = slices.Clone(shard[:cap(shard)])
	}
	for i := range shards {
		appended := append(shards[i], 0x5d)
		if len(appended) != len(shards[i])+1 || appended[len(appended)-1] != 0x5d {
			t.Fatalf("shard %d: the appended byte did not reach a copy of the shard", i)
		}
		for j := range shards {
			if j == i {
				continue
			}
			if !slices.Equal(room[j], shards[j][:cap(shards[j])]) {
				t.Errorf("appending past the length of shard %d changed shard %d", i, j)
			}
		}
	}
}

// shardOffset is the index of the first byte of shard within the capacity of buf. A shard that is not
// there at all fails the test that asked for it, which is where a shard the call allocated for itself
// shows up too.
func shardOffset(buf, shard []byte) int {
	if cap(shard) == 0 {
		return -1
	}
	base, where := addressOf(buf[:1]), addressOf(shard)
	if where < base || where-base >= uintptr(cap(buf)) {
		return -1
	}
	return int(where - base)
}

// countNonZero is the number of bytes of b that hold something other than zero.
func countNonZero(b []byte) int {
	n := 0
	for _, v := range b {
		if v != 0 {
			n++
		}
	}
	return n
}

// firstDiff is the index of the first byte where a and b differ, or the length they share.
func firstDiff(a, b []byte) int {
	for i := range a {
		if i >= len(b) || a[i] != b[i] {
			return i
		}
	}
	return len(a)
}
