package reedsolomon

import (
	"bytes"
	"errors"
	"testing"
)

// TestLeoChunkIsAWholeCountOfUnits walks every shard size up to the largest chunk and every count of work
// buffers. The transforms read and write whole units of 64 bytes, so a chunk that ends inside a unit
// makes them reach past it.
func TestLeoChunkIsAWholeCountOfUnits(t *testing.T) {
	for buffers := 2; buffers <= 2*order16; buffers *= 2 {
		for size := shardUnit16; size <= leoChunkMax+2*shardUnit16; size += shardUnit16 {
			chunk := leoChunk(size, buffers)
			if chunk <= 0 || chunk > size || chunk%shardUnit16 != 0 {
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
	const short = long - shardUnit16
	enc, err := New(data, parity)
	if err != nil {
		t.Fatal(err)
	}
	rnd := &xorshift{state: 0x9E3779B97F4A7C15}
	shards := make([][]byte, data+parity)
	for i := range shards {
		shards[i] = make([]byte, long)
		if i < data {
			copy(shards[i], rnd.bytes(long))
		}
	}
	if err := enc.Encode(shards); err != nil {
		t.Fatal(err)
	}
	cut := make([][]byte, len(shards))
	for i := range cut {
		cut[i] = make([]byte, short)
		if i < data {
			copy(cut[i], shards[i])
		}
	}
	if err := enc.Encode(cut); err != nil {
		t.Fatal(err)
	}
	for i := range cut {
		if !bytes.Equal(cut[i], shards[i][:short]) {
			t.Fatalf("shard %d of %d bytes is not the start of the shard of %d bytes", i, short, long)
		}
	}
	for i := 0; i < parity; i++ {
		cut[3*i] = nil
	}
	if err := enc.Reconstruct(cut); err != nil {
		t.Fatal(err)
	}
	for i := range cut {
		if !bytes.Equal(cut[i], shards[i][:short]) {
			t.Fatalf("shard %d came back wrong", i)
		}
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
		enc, err := New(4, 2, opt, WithWorkAllocator(alloc))
		if err != nil {
			t.Fatal(err)
		}
		shards := make([][]byte, 6)
		for i := range shards {
			shards[i] = bytes.Repeat([]byte{byte(i + 1)}, 128)
		}
		if err := enc.Encode(shards); err != nil {
			t.Fatal(err)
		}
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

// TestLeopard8LocatorCacheIsBounded rebuilds more loss patterns than the cache may hold, and checks that
// the option turns the cache off.
func TestLeopard8LocatorCacheIsBounded(t *testing.T) {
	const data, parity = 12, 8
	for _, on := range []bool{true, false} {
		enc, err := New(data, parity, WithLeopardGF(true), WithInversionCache(on))
		if err != nil {
			t.Fatal(err)
		}
		codec := enc.(*leopardFF8)
		if !on {
			if codec.locators != nil {
				t.Fatal("a codec without the cache holds one")
			}
			continue
		}
		block := make([][]byte, data+parity)
		for i := range block {
			block[i] = bytes.Repeat([]byte{byte(7*i + 1)}, 64)
		}
		if err := enc.Encode(block); err != nil {
			t.Fatal(err)
		}
		for pattern := 1; pattern < 1<<data; pattern++ {
			shards := append([][]byte(nil), block...)
			lost := 0
			for i := range data {
				if pattern>>i&1 == 1 {
					shards[i] = nil
					lost++
				}
			}
			if lost > parity {
				continue
			}
			if err := enc.Reconstruct(shards); err != nil {
				t.Fatal(err)
			}
			for i := range shards {
				if !bytes.Equal(shards[i], block[i]) {
					t.Fatalf("pattern %#x: shard %d came back wrong", pattern, i)
				}
			}
			if held := len(codec.locators.byPattern); held > maxCachePatterns {
				t.Fatalf("the cache holds %d patterns, and its bound is %d", held, maxCachePatterns)
			}
		}
	}
}
