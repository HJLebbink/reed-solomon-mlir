package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"testing"
)

// xorshift is xorshift64star, for random bytes that no other program has to repeat. The records use splitmix.
type xorshift struct {
	state uint64
}

func (r *xorshift) nextU64() uint64 {
	r.state ^= r.state >> 12
	r.state ^= r.state << 25
	r.state ^= r.state >> 27
	return r.state * 0x2545F4914F6CDD1D
}

func (r *xorshift) bytes(n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte(r.nextU64())
	}
	return out
}

// block returns random data shards and parity shards of zeros.
func block(data, parity, size int, r *xorshift) [][]byte {
	shards := make([][]byte, 0, data+parity)
	for i := 0; i < data; i++ {
		shards = append(shards, r.bytes(size))
	}
	for i := 0; i < parity; i++ {
		shards = append(shards, make([]byte, size))
	}
	return shards
}

func cloneShards(shards [][]byte) [][]byte {
	out := make([][]byte, len(shards))
	for i, shard := range shards {
		if shard == nil {
			continue
		}
		out[i] = slices.Clone(shard)
	}
	return out
}

// codedBlock returns a block with its parity. seed must not be 0.
func codedBlock(t testing.TB, enc Encoder, data, parity, size int, seed uint64) [][]byte {
	t.Helper()
	shards := block(data, parity, size, &xorshift{seed})
	if err := enc.Encode(shards); err != nil {
		t.Fatalf("%dx%d size %d: the block does not encode: %v", data, parity, size, err)
	}
	return shards
}

// rebuildDiffers rebuilds the shards lost and describes the first difference, or returns an empty string.
func rebuildDiffers(enc Encoder, coded [][]byte, lost ...int) string {
	shards := cloneShards(coded)
	for _, index := range lost {
		shards[index] = nil
	}
	if err := enc.Reconstruct(shards); err != nil {
		return fmt.Sprintf("the rebuild of %v: %v", lost, err)
	}
	for i := range coded {
		if !bytes.Equal(shards[i], coded[i]) {
			return fmt.Sprintf("the rebuild of %v leaves shard %d with other bytes from byte %d on",
				lost, i, firstDiff(shards[i], coded[i]))
		}
	}
	return ""
}

func mustNew(t testing.TB, dataShards, parityShards int, opts ...Option) Encoder {
	t.Helper()
	rs, err := New(dataShards, parityShards, opts...)
	if err != nil {
		t.Fatalf("the shape %dx%d does not build: %v", dataShards, parityShards, err)
	}
	return rs
}

// codecOf returns the matrix codec behind the interface.
func codecOf(t testing.TB, rs Encoder) *reedSolomon {
	t.Helper()
	c, ok := rs.(*reedSolomon)
	if !ok {
		t.Fatal("New did not return the codec")
	}
	return c
}
