//go:build nounsafe || gccgo || appengine

package reedsolomon

// alignsStart says whether this build puts the start of a shard on an aligned address, which the
// tests of the layout check only where it does. This build carries the "nounsafe" tag, so it cannot read
// the address of a slice and the shards get the alignment the allocator happened to give them.
const alignsStart = false

// AllocAligned allocates shards slices of each bytes each, in one block, as the build that reads
// the address of a slice does. Every shard keeps length each. The capacity of a shard is each
// rounded up to a multiple of [alignEach] bytes and never reaches into the next shard. The shards
// are as far apart as the rule of [strideGap] asks. This build moves no start onto an aligned
// address, because the build cannot read an address to line one up.
func AllocAligned(shards, each int) [][]byte {
	return allocAlignedGap(shards, each, shardGap(shards, each))
}

// allocAlignedGap lays shards slices of each bytes out in one buffer, gap bytes between the bytes
// one shard ends on and the byte the next starts at. The layout is the one of the build that aligns
// its shards. Every shard keeps length each. The capacity of a shard is each rounded up to
// [alignEach] bytes, which is never more than the distance to the next shard. Appending past the
// length of a shard therefore copies the shard instead of writing into its neighbor.
func allocAlignedGap(shards, each, gap int) [][]byte {
	return cutBlock(shards, each, alignUp(each, alignEach)+gap)
}

// cutBlock allocates the buffer of a block of shards shards of each bytes, stride bytes apart, and cuts
// the shards out of it. The allocation is the size the build that aligns needs, so both builds hand out
// the same layout; only the alignment of its head is beyond this build.
func cutBlock(shards, each, stride int) [][]byte {
	block := make([]byte, shards*stride+alignStart-1)
	return cutShards(block, shards, each, stride)
}

// alignedHead is the count of bytes to leave between the byte of data at offset at and the byte the
// next shard starts at. The count is meant to put the next shard on an aligned address. This build
// cannot read the address of a slice, so it promises no address, and the answer is none: every
// shard keeps the position the buffer gives it. The layout that asks for the answer,
// [reedSolomon.Split] laying a block of shards apart, is the same layout this build leaves out for
// that reason.
func alignedHead(data []byte, at int) int {
	return 0
}
