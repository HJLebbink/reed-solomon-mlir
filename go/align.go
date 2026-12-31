package reedsolomon

import "reflect"

// AllocAligned allocates shards slices of each bytes each, in one block. Every shard starts on a cache line, where the
// kernels read and write whole lines, and the shards are as far apart as the rule of [strideGap] asks. The capacity
// of a shard is each rounded up to a multiple of 64 bytes and never reaches into the next shard. Writing past the
// length of a shard therefore copies the shard instead of writing into the shard that follows it.
func AllocAligned(shards, each int) [][]byte {
	capacity := alignUp(each, cacheLine)
	stride := capacity + strideGap(capacity, shards)
	// The spare bytes are the room to skip forward to the first cache line of the block.
	block := make([]byte, shards*stride+cacheLine-1)
	block = block[alignedHead(block, 0):]
	res := make([][]byte, shards)
	for i := range res {
		res[i] = block[i*stride:][:each:capacity]
	}
	return res
}

// alignedHead is the count of bytes from the byte of data at offset at to the next start of a cache line. at may be the
// end of data, because no byte there is read.
func alignedHead(data []byte, at int) int {
	return int(-(reflect.ValueOf(data).Pointer() + uintptr(at)) % cacheLine)
}

// alignUp is n rounded up to a multiple of align, which is a power of two.
func alignUp(n, align int) int {
	return (n + align - 1) &^ (align - 1)
}
