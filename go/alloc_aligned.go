//go:build !nounsafe && !gccgo && !appengine

package reedsolomon

import "unsafe"

// alignsStart says whether this build puts the start of a shard on an aligned address, which the
// tests of the layout check only where it does.
const alignsStart = true

// AllocAligned allocates shards slices of each bytes each, in one block. Every shard starts on an
// address that is a multiple of [alignStart] bytes. The shards of the block are as far apart as the rule
// of [strideGap] asks. That spacing keeps a block whose shard size is a multiple of the page size out of
// its own cache sets. The capacity of a shard is each rounded up to a multiple of [alignEach] bytes and
// never reaches into the next shard. Writing past the length of a shard therefore copies the shard
// instead of writing into the shard that follows it.
func AllocAligned(shards, each int) [][]byte {
	return allocAlignedGap(shards, each, shardGap(shards, each))
}

// allocAlignedGap lays shards slices of each bytes out in one buffer, gap bytes between the bytes one
// shard ends on and the byte the next starts at. Every shard keeps length each. The capacity of a shard
// is each rounded up to [alignEach] bytes, which is never more than the distance to the next shard.
// Appending past the length of a shard therefore copies the shard instead of writing into its neighbor.
// The gap has to be a multiple of [alignStart] bytes, which is what keeps every shard start aligned.
func allocAlignedGap(shards, each, gap int) [][]byte {
	return cutBlock(shards, each, alignUp(each, alignEach)+gap)
}

// cutBlock allocates the buffer of a block of shards shards of each bytes, stride bytes apart, and
// cuts the shards out of it. The spare bytes at the head of the allocation are the room to skip forward
// to the first address of the buffer that a shard may start at.
func cutBlock(shards, each, stride int) [][]byte {
	block := make([]byte, shards*stride+alignStart-1)
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(block)))
	return cutShards(block[(alignStart-int(addr%alignStart))%alignStart:], shards, each, stride)
}

// alignedHead is the count of bytes to leave between the byte of data at offset at and the byte the
// next shard starts at. That leaves the next shard on an address that is a multiple of [alignStart]
// bytes. The bytes left behind belong to the caller, and no shard of the block reaches them.
func alignedHead(data []byte, at int) int {
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(data))) + uintptr(at)
	if r := addr % uintptr(alignStart); r != 0 {
		return int(uintptr(alignStart) - r)
	}
	return 0
}
