package reedsolomon

// An encode reads the same offset of every shard at the same time. When the distance between two shards is a multiple
// of the page size, those bytes fall into the same cache sets and evict each other. A gap of one page and one cache
// line between the shards prevents that. docs/workload.md holds the measured cost.

const (
	// pageSize is the distance at which two addresses share their sets in the first level cache.
	pageSize = 4096

	// minPadded is the least shard length that gets a gap. All shards of a smaller block fit the cache together.
	minPadded = 16 << 10

	// shardPad moves the next shard by a page for the large caches and by a line for the first level cache.
	shardPad = pageSize + cacheLine
)

// strideGap is the gap to put between shards that would otherwise start stride bytes apart, or 0 where none helps.
func strideGap(stride, shards int) int {
	if shards < 2 || stride < minPadded || stride&(pageSize-1) != 0 {
		return 0
	}
	return shardPad
}

// linedApart reports whether moving the parity shards to cache lines is worth it: the shards are long, and their length
// is no multiple of a line.
func linedApart(per, shards int) bool {
	return shards > 1 && per >= minPadded && per&(cacheLine-1) != 0
}
