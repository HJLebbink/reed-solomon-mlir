package reedsolomon

import "reflect"

// AllocAligned allocates shards in one block, each of the given length. Every shard starts on a multiple of 64 bytes,
// where the kernels are fastest. Large shards get gaps between them, so that they do not compete for the same cache
// sets.
//
// Appending to a shard never writes into the next one.
func AllocAligned(shards, each int) [][]byte {
	capacity := alignUp(each, cacheLine)
	stride := capacity + strideGap(capacity, shards)
	// The block has room to move its start to a cache line.
	block := make([]byte, shards*stride+cacheLine-1)
	block = block[alignedHead(block, 0):]
	res := make([][]byte, shards)
	for i := range res {
		res[i] = block[i*stride:][:each:capacity]
	}
	return res
}

// alignedHead is the count of bytes from data[at] to the next cache line. data is not empty, and at may be len(data).
func alignedHead(data []byte, at int) int {
	return int(-(reflect.ValueOf(&data[0]).Pointer() + uintptr(at)) % cacheLine)
}

// alignUp rounds n up to a multiple of align, a power of two.
func alignUp(n, align int) int {
	return (n + align - 1) &^ (align - 1)
}
