package reedsolomon

import (
	"bytes"
	"errors"
	"math/bits"
	"slices"
	"testing"
)

// TestLeoChunkIsAWholeCountOfUnits walks every shard size up to the largest chunk and every count of work
// buffers. The transforms read and write whole units of 64 bytes, so a chunk that ends inside a unit
// makes them reach past it.
func TestLeoChunkIsAWholeCountOfUnits(t *testing.T) {
	for buffers := 2; buffers <= 1<<17; buffers *= 2 {
		for size := leoUnit; size <= leoChunkMax+2*leoUnit; size += leoUnit {
			chunk := leoChunk(size, buffers)
			if chunk <= 0 || chunk > size || chunk%leoUnit != 0 {
				t.Fatalf("a shard of %d bytes with %d buffers is coded %d bytes at a time", size, buffers, chunk)
			}
		}
	}
}

// TestLeopard16CodesAPrefixOfAShard compares the parity of long shards with the parity of the same shards
// cut short. The code works on units of 64 bytes, so the short parity is the start of the long one. The
// short size is an odd count of units, and the shape needs so many buffers that the codec halves its
// chunk. A rebuild at that size has to give the shards back.
func TestLeopard16CodesAPrefixOfAShard(t *testing.T) {
	const data, parity, long = 520, 260, 1 << 16
	const short = long - leoUnit
	enc := mustNew(t, data, parity)
	shards := codedBlock(t, enc, data, parity, long, 0x9E3779B97F4A7C15)
	cut := AllocAligned(data+parity, short)
	for i := range data {
		copy(cut[i], shards[i])
	}
	if err := enc.Encode(cut); err != nil {
		t.Fatal(err)
	}
	for i := range cut {
		if !bytes.Equal(cut[i], shards[i][:short]) {
			t.Fatalf("shard %d of %d bytes is not the start of the shard of %d bytes", i, short, long)
		}
	}
	lost := make([]int, parity)
	for i := range lost {
		lost[i] = 3 * i
	}
	if why := rebuildDiffers(enc, cut, lost...); why != "" {
		t.Fatal(why)
	}
}

// failingAllocator answers a call with no buffers while fail is set.
type failingAllocator struct {
	defaultWorkAllocator
	fail bool
}

func (a *failingAllocator) Get(n, size int) [][]byte {
	if a.fail {
		return nil
	}
	return a.defaultWorkAllocator.Get(n, size)
}

// TestLeopardFailedRebuildLeavesTheListAlone checks that a rebuild whose allocator fails leaves a missing
// shard missing. A shard of zeros in the list would make the next call believe that nothing is lost.
func TestLeopardFailedRebuildLeavesTheListAlone(t *testing.T) {
	for name, opt := range map[string]Option{"leopard 8": WithLeopardGF(true), "leopard 16": WithLeopardGF16(true)} {
		alloc := &failingAllocator{}
		enc := mustNew(t, 4, 2, opt, WithWorkAllocator(alloc))
		shards := codedBlock(t, enc, 4, 2, 128, 1)
		want := shards[0]
		shards[0] = nil
		alloc.fail = true
		if err := enc.Reconstruct(shards); !errors.Is(err, ErrInvalidInput) || shards[0] != nil {
			t.Fatalf("%s: a rebuild without buffers answers %v and leaves a shard of %d bytes", name, err, len(shards[0]))
		}
		alloc.fail = false
		if err := enc.Reconstruct(shards); err != nil || !bytes.Equal(shards[0], want) {
			t.Fatalf("%s: the rebuild behind the failed one answers %v", name, err)
		}
	}
}

// TestLeopardLocatorCache rebuilds every loss pattern of a shape on one codec, first the data shards alone and then
// all shards. The factors of a rebuild depend on every lost shard, also on a parity shard that a call leaves missing. A
// lost shard whose memory holds just one shard keeps that memory.
// The cache may not grow past its bound, and the option turns it off.
func TestLeopardLocatorCache(t *testing.T) {
	testLeoLocators[uint8](t, WithLeopardGF(true))
	testLeoLocators[uint16](t, WithLeopardGF16(true))
}

func testLeoLocators[E leoElement](t *testing.T, field Option) {
	const data, parity = 7, 5
	if mustNew(t, data, parity, field, WithInversionCache(false)).(*leopard[E]).locators != nil {
		t.Error("a codec without the cache holds one")
	}
	enc := mustNew(t, data, parity, field)
	coded := codedBlock(t, enc, data, parity, leoUnit, 1)
	for pattern := range 1 << (data + parity) {
		if bits.OnesCount(uint(pattern)) > parity {
			continue
		}
		var lost []int
		shards := cloneShards(coded)
		memory := slices.Clone(shards)
		for i := range shards {
			if pattern>>i&1 == 1 {
				lost = append(lost, i)
				shards[i] = shards[i][:0:leoUnit]
			}
		}
		if err := enc.ReconstructData(shards); err != nil || !slices.EqualFunc(shards[:data], coded[:data], bytes.Equal) {
			t.Fatalf("the data rebuild of %v answers %v or leaves other bytes", lost, err)
		}
		for _, i := range lost {
			if i >= data && len(shards[i]) != 0 {
				t.Fatalf("the data rebuild of %v fills the parity shard %d", lost, i)
			}
			if i < data && &shards[i][0] != &memory[i][0] {
				t.Fatalf("the data rebuild of %v leaves the memory of shard %d", lost, i)
			}
		}
		if why := rebuildDiffers(enc, coded, lost...); why != "" {
			t.Fatal(why)
		}
		if held := len(enc.(*leopard[E]).locators.entries); held > maxCachePatterns {
			t.Fatalf("the cache holds %d patterns, and its bound is %d", held, maxCachePatterns)
		}
	}
}

// TestLeopardWalksEveryChunk codes blocks of several chunks from parity shards that hold other bytes. No byte that
// the caller left there may reach the parity, and Verify finds a wrong byte in every chunk.
func TestLeopardWalksEveryChunk(t *testing.T) {
	const data, parity = 9, 3
	for name, opt := range map[string]Option{"leopard 8": WithLeopardGF(true), "leopard 16": WithLeopardGF16(true)} {
		enc := mustNew(t, data, parity, opt)
		for _, size := range []int{leoChunk8 + leoUnit, 2 * leoChunkMax, 3*leoChunkMax + 5*leoUnit} {
			shards := codedBlock(t, enc, data, parity, size, 1)
			want := cloneShards(shards)
			for _, shard := range shards[data:] {
				writeOver(shard, 0x5A)
			}
			if err := enc.Encode(shards); err != nil || !slices.EqualFunc(shards, want, bytes.Equal) {
				t.Fatalf("%s, %d bytes: an encode into used parity shards answers %v or writes other bytes", name, size, err)
			}
			for _, at := range []int{-1, 0, leoChunk8, size - 1} {
				if at >= 0 {
					shards[data+parity-1][at] ^= 1
				}
				if ok, err := enc.Verify(shards); ok != (at < 0) || err != nil {
					t.Errorf("%s, %d bytes: Verify with parity byte %d changed answers %v, %v", name, size, at, ok, err)
				}
				if at >= 0 {
					shards[data+parity-1][at] ^= 1
				}
			}
		}
	}
}
