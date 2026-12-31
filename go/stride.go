package reedsolomon

// The distance the shards of one block are laid apart in memory.
//
// Encoding reads the shards of a block together. Where the bytes one shard holds are a multiple of the page size,
// the same byte of every shard sits in the same sets of every cache, and the shards compete for those sets.
// [strideGap] gives the distance that takes such shards apart, wherever a block is laid out.
//
// A shard that starts in the middle of a cache line makes a kernel touch that line twice. [linedApart] says which
// blocks have such shards. Only [reedSolomon.Split] acts on it, because the shards it moves are the parity
// shards, which hold no byte of the caller yet.

const (
	// pageSize is the shard size at which every shard of a block starts at the same offset in a page.
	pageSize = 4096

	// minPadded is the smallest shard size that gets padding. Shards of a smaller size fit into the
	// small caches together, so the sets they share cost nothing worth paying for.
	minPadded = 16 << 10

	// shardPad is the distance strideGap puts between two shards that share their cache sets. One page
	// takes the shards apart in the large caches and one cache line takes them apart in the small ones.
	// shardPad is a whole count of cache lines, so it leaves every shard start as aligned as the
	// allocation made it.
	shardPad = pageSize + cacheLine
)

// strideGap is the number of bytes of padding to lay between two of the given count of shards, whose starts are stride
// bytes apart without it.
func strideGap(stride, shards int) int {
	if shards < 2 || stride < minPadded || stride&(pageSize-1) != 0 {
		return 0
	}
	return shardPad
}

// linedApart says whether the shards of a block of per bytes each gain a start that a cache line begins at from being
// laid apart. The shards of a multiple of the page size have such a start from [strideGap].
func linedApart(per, shards int) bool {
	return shards > 1 && per >= minPadded && per&(cacheLine-1) != 0
}
