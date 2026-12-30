package reedsolomon

import "reflect"

// The alignment and the capacity AllocAligned gives the shards it hands out.
//
// alignEach is the granularity of the capacity of a shard and alignStart is the alignment every
// shard start gets, both in bytes. The capacity is rounded up so that a
// shard written past its length copies itself instead of writing into its neighbor. The starts are on a
// cache line, so that the kernels of the package read and write whole lines. The distance two shards of
// one block are laid apart is a whole count of cache lines too. That distance is what keeps every start
// aligned once the padding is in (see stride.go).

const (
	alignEach  = 64
	alignStart = 64
)

// AllocAligned allocates shards slices of each bytes each, in one block. Every shard starts on an
// address that is a multiple of [alignStart] bytes. The shards of the block are
// as far apart as the rule of [strideGap] asks. That spacing keeps a block whose shard size is a multiple of
// the page size out of its own cache sets. The capacity of a shard is each rounded up to a multiple of
// [alignEach] bytes and never reaches into the next shard. Writing past the length of a shard therefore
// copies the shard instead of writing into the shard that follows it.
func AllocAligned(shards, each int) [][]byte {
	return cutBlock(shards, each, shardStride(shards, each))
}

// cutBlock allocates the buffer of a block of shards shards of each bytes, stride bytes apart, and
// cuts the shards out of it. The spare bytes are the room to skip forward to the first address of the
// buffer that a shard may start at.
func cutBlock(shards, each, stride int) [][]byte {
	block := make([]byte, shards*stride+alignStart-1)
	return cutShards(block[alignedHead(block, 0):], shards, each, stride)
}

// alignedHead is the count of bytes to leave between the byte of data at offset at and the byte the
// next shard starts at. That leaves the next shard on an address that is a multiple of [alignStart]
// bytes. The bytes left behind belong to the caller, and no shard of the block reaches them.
func alignedHead(data []byte, at int) int {
	return int(-(reflect.ValueOf(data).Pointer() + uintptr(at)) % alignStart)
}

// alignUp is n rounded up to a multiple of align, which is a power of two.
func alignUp(n, align int) int {
	return (n + align - 1) &^ (align - 1)
}

// cutShards cuts shards slices of each bytes from block, one every stride bytes from its start. The
// capacity of a shard is each rounded up to [alignEach] bytes, which is never more than the distance to
// the next shard. A shard written past its length therefore copies itself instead of writing into the
// shard that follows it. block holds the last shard at its stride: (shards-1) times stride bytes and the
// capacity of one shard.
func cutShards(block []byte, shards, each, stride int) [][]byte {
	capacity := alignUp(each, alignEach)
	res := make([][]byte, shards)
	for i := range res {
		start := i * stride
		res[i] = block[start : start+each : start+capacity]
	}
	return res
}
