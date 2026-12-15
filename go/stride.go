package reedsolomon

// The distance the shards of one block are laid apart in memory.
//
// The shards of a block are equal-length views of one buffer. Where the bytes one shard holds are a
// multiple of the page size, the same byte of every shard sits at the same offset in a page. That offset
// puts the byte in the same sets of every cache. Encoding reads the shards of a block together, so those
// shards compete for the sets they share, and a block pays for it. Moving such shards apart by a page
// and a cache line takes them out of each other's sets for less than the competition costs.
//
// One rule, strideGap, gives the distance wherever a block is laid out. [reedSolomon.Split] cuts the
// buffer of a caller into the shards of a block, and [AllocAligned] allocates the shards of a block in a
// buffer of its own. Both ask strideGap for the same block and get the same answer in every build.
//
// The layouts of a block differ in which shards strideGap moves apart. [reedSolomon.Split] puts the
// distance in front of every parity shard and copies nothing. [WithSpacedShards] puts the distance in
// front of every data shard above the first one too, which copies those data shards. The layouts without
// any padding serve the tests, which time all three of them in one binary beside each other.
//
// A shard size that the cache line does not divide leaves a second reason to lay a block apart. That
// reason has nothing to do with the sets of a cache. A shard that starts in the middle of a cache line
// makes the kernel read and write that line twice. [linedApart] asks for that layout and
// [lineShardStride] gives its distance. Only [reedSolomon.Split] lays a block out this way, because the
// shards it moves are the parity shards, which hold no byte of the caller until the coding call fills
// them.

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
	shardPad = pageSize + alignStart
)

// strideGap is the number of bytes of padding to lay between two shards of one block whose starts are
// stride bytes apart.
//
// Only a block of more than one shard, whose shard size reaches minPadded and is a multiple of the page
// size, is padded apart. A single shard has no other shard to collide with. A size below minPadded leaves
// the shards small enough to share the small caches. A size that is not a multiple of the page size
// already puts the shards in different sets.
func strideGap(stride, shards int) int {
	if shards < 2 || stride < minPadded || stride&(pageSize-1) != 0 {
		return 0
	}
	return shardPad
}

// shardGap is the number of bytes of padding to lay between two shards of a block of shards shards,
// where every shard holds each bytes. The distance follows the size the block strides by. The stride is
// the capacity of a shard, therefore each rounded up to [alignEach] bytes. A shard size that is not a
// multiple of that granularity is rounded before the rule of [strideGap] reads it.
func shardGap(shards, each int) int {
	return strideGap(alignUp(each, alignEach), shards)
}

// shardStride is the distance between the starts of two shards of the block that [AllocAligned] lays out
// in a buffer of its own. The distance is the capacity of a shard and the padding in front of that shard.
func shardStride(shards, each int) int {
	return alignUp(each, alignEach) + shardGap(shards, each)
}

// linedApart says whether the shards of a block gain a start that a cache line begins at from being laid
// apart by [lineShardStride]. The block has shards shards of per bytes each. The block needs more than
// one shard. The shards need to be past the size that the small caches hold together. The shard size
// needs to leave a start off a cache line. A size that the cache line divides already starts every shard
// where a line begins. A size that is a multiple of the page is moved apart by [strideGap], and
// [strideGap] reaches the same alignment on the way. A build that cannot read the address of a slice has
// the answer false, because the build can promise no start at an address it cannot look at.
func linedApart(per, shards int) bool {
	return alignsStart && shards > 1 && per >= minPadded && per&(alignStart-1) != 0
}

// lineShardStride is the distance between the starts of two shards that [linedApart] lays apart: the
// bytes one shard holds rounded up to [alignEach]. The distance is a whole count of cache lines, so a
// start that begins a line leaves the next shard beginning one too. The distance is never less than the
// capacity a shard of the block needs.
func lineShardStride(each int) int {
	return alignUp(each, alignEach)
}
