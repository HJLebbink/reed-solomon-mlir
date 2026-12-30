package reedsolomon

import (
	"io"
	"math/bits"
)

// The part of the two Leopard codecs that does not depend on their field: the shape of a block, the sizes
// of the transforms, and every call that only looks at the shard list.
//
// A shape of p parity shards transforms in buffers of m, the least power of two at or above p. It covers
// the data shards in groups of m. A rebuild transforms in buffers of n, the least power of two at or above
// m plus the count of data shards.

// leoUnit is the count of bytes that the length of a shard of both codecs is a multiple of.
const leoUnit = 64

// leoTotalLimit is the largest count of data and parity shards together that a constructor looks at, past
// which the shape belongs to neither codec.
const leoTotalLimit = 65536

// leoShape is the shape of one codec with what its calls share.
type leoShape struct {
	dataShards, parityShards, totalShards int
	// m is the transform size of an encode, and groups the count of data groups an encode transforms.
	m, groups int
	// n is the transform size of a rebuild.
	n int
	// workAlloc hands out the buffers that the transforms of a call work in.
	workAlloc WorkAllocator
	// xors is the set of generated kernels the binary XOR of a call runs, or nil, which is the sign to
	// add two buffers with the loop of xor_kernel.go.
	xors *xorKernelSet
	// rebuild is the rebuild of the codec: it fills the missing shards of a list below index last.
	rebuild func(shards [][]byte, last int) error
}

// newLeoShape returns the shape of a codec whose field has order elements, or the error that says why the
// codec cannot walk it. alloc is nil for the default allocator, and off names the instruction sets that the
// options took away.
//
// A count of zero or less is [ErrInvShardNum], and a pair that together goes past [leoTotalLimit] is
// [ErrMaxShardNum]. Every group reads its skew entries from a window of its own, and the parity positions
// take a window too. A pair whose windows go past the field is [ErrInvShardCombo].
func newLeoShape(data, parity, order int, alloc WorkAllocator, off isaMask) (leoShape, error) {
	if data <= 0 || parity <= 0 {
		return leoShape{}, ErrInvShardNum
	}
	if data > leoTotalLimit-parity {
		return leoShape{}, ErrMaxShardNum
	}
	m := ceilPow2(parity)
	if data > order-m {
		return leoShape{}, ErrInvShardCombo
	}
	if alloc == nil {
		alloc = new(defaultWorkAllocator)
	}
	return leoShape{
		dataShards: data, parityShards: parity, totalShards: data + parity,
		m: m, groups: ceilDiv(data, m), n: ceilPow2(m + data),
		workAlloc: alloc, xors: xorKernelOf(off),
	}, nil
}

// ceilPow2 is v rounded up to a power of two, for a v of at least one.
func ceilPow2(v int) int {
	return 1 << bits.Len(uint(v-1))
}

// groupCount is the count of data shards of group g. The last group may hold fewer than m.
func (s *leoShape) groupCount(g int) int {
	return min(s.dataShards-g*s.m, s.m)
}

// DataShards is the number of data shards of the shape.
func (s *leoShape) DataShards() int { return s.dataShards }

// ParityShards is the number of parity shards of the shape.
func (s *leoShape) ParityShards() int { return s.parityShards }

// TotalShards is the number of data and parity shards together.
func (s *leoShape) TotalShards() int { return s.totalShards }

// ShardSizeMultiple is the count of bytes a shard length has to be a multiple of.
func (s *leoShape) ShardSizeMultiple() int { return leoUnit }

// AllocAligned allocates the shards of one block of the shape, every shard holding each bytes, with the
// layout of the package function [AllocAligned].
func (s *leoShape) AllocAligned(each int) [][]byte {
	return AllocAligned(s.totalShards, each)
}

// blockSize is the shard length of a block to encode or to verify, or the error that says why the list is
// not such a block: [ErrTooFewShards] for a list of another count, [ErrShardNoData] for a list without a
// byte, [ErrShardSize] for shards of different lengths, and [ErrInvalidShardSize] for a length that is not a
// multiple of [leoUnit].
func (s *leoShape) blockSize(shards [][]byte) (int, error) {
	if len(shards) != s.totalShards {
		return 0, ErrTooFewShards
	}
	if err := checkShards(shards, false); err != nil {
		return 0, err
	}
	size := len(shards[0])
	if size%leoUnit != 0 {
		return 0, ErrInvalidShardSize
	}
	return size, nil
}

// Reconstruct rebuilds every shard of shards that is missing, data shards and parity shards both. A shard is
// missing where it holds no byte. A shard the call rebuilds keeps the memory it already has when that
// reaches a whole shard, and takes new memory otherwise. The shards that are present do not change, and
// their bytes are not checked.
//
// Reconstruct reports [ErrTooFewShards] when the list does not hold the shards of the shape or holds fewer
// present shards than data shards. The other errors are those of Encode. A block that lost nothing is
// answered with no error and no write.
func (s *leoShape) Reconstruct(shards [][]byte) error {
	return s.rebuild(shards, s.totalShards)
}

// ReconstructData rebuilds the missing data shards of shards and leaves a missing parity shard empty. It
// reports the errors of Reconstruct.
func (s *leoShape) ReconstructData(shards [][]byte) error {
	return s.rebuild(shards, s.dataShards)
}

// ReconstructSome looks only at the length of required. A list as long as the shape behaves as Reconstruct
// and one of any other length as ReconstructData, because the transforms reach the shards of a block
// together.
func (s *leoShape) ReconstructSome(shards [][]byte, required []bool) error {
	if len(required) == s.totalShards {
		return s.rebuild(shards, s.totalShards)
	}
	return s.rebuild(shards, s.dataShards)
}

// Split cuts data into the data shards of the shape and returns them followed by the parity shards. Every
// shard has one length: the bytes of data over the data shards, rounded up to a multiple of [leoUnit]. Every
// parity shard comes back zeroed.
//
// Where the capacity of data reaches, the shards behind the block are cut out of that room, which copies
// nothing, and every byte past the block is cleared. [AllocAligned] gives memory of its own to the shards
// the room does not reach. The bytes of a block that is short of a whole shard go into the first of those
// shards. The data shards alias data, so the caller must keep data unchanged.
//
// Split reports [ErrShortData] when data holds no byte.
func (s *leoShape) Split(data []byte) ([][]byte, error) {
	if len(data) == 0 {
		return nil, ErrShortData
	}
	return cutBuffer(data, s.totalShards, alignUp(perShard(len(data), s.dataShards), leoUnit)), nil
}

// Join writes the block that the data shards of shards hold to dst, outSize bytes, and is the inverse of
// Split. It reports the errors of the Join of the matrix codec.
func (s *leoShape) Join(dst io.Writer, shards [][]byte, outSize int) error {
	return joinShards(dst, shards, s.dataShards, outSize)
}

// EncodeIdx reports [ErrNotSupported]. A transform codes the parity of a whole block at once, so the codec
// cannot add the parity of one data shard. Update and DecodeIdx report the same.
func (s *leoShape) EncodeIdx(dataShard []byte, idx int, parity [][]byte) error {
	return ErrNotSupported
}

// Update reports [ErrNotSupported].
func (s *leoShape) Update(shards [][]byte, newDatashards [][]byte) error {
	return ErrNotSupported
}

// DecodeIdx reports [ErrNotSupported].
func (s *leoShape) DecodeIdx(dst [][]byte, expectInput []bool, input [][]byte) error {
	return ErrNotSupported
}
