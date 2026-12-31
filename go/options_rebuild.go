package reedsolomon

import (
	"cmp"
	"runtime"
)

// The options here decide the work of a call. [WithInversionCache] decides what a rebuild keeps of the
// matrices it made. [WithMaxGoroutines] and [WithAutoGoroutines] decide how many goroutines one coding
// call starts, and [WithMinSplitSize] decides how small a byte range one goroutine codes.

// defaultMaxGoroutines is the count of goroutines one coding call may start where no option asks for a
// count. It sits far above the count of cores of any machine the package runs on, so the kernel family and
// the split of the bytes decide how many goroutines a call starts.
const defaultMaxGoroutines = 384

const (
	// cacheLine is the bytes of one line of a cache. The byte range of a coding call is rounded up to
	// a whole count of these, so that a range begins and ends on a line.
	cacheLine = 64

	// minRoundBytes is the smallest count of bytes one round of a coding covers. The bound keeps the
	// tuning of a call on a range that is worth a round of a kernel.
	minRoundBytes = 1 << 10

	// minSplitFloor is the smallest byte range one goroutine codes where no option asks for a minimum
	// and the cache of the core leaves room for a smaller one.
	minSplitFloor = 1 << 10

	// autoBlockFloor is the least count of bytes of the whole block that a goroutine of a codec built
	// with [WithAutoGoroutines] codes. One core codes a block that fits the caches of that core faster than
	// several cores each coding a slice of the block.
	autoBlockFloor = 1 << 20
)

// WithInversionCache asks that a rebuild keep the matrices it inverted, so that a shape losing the same
// shards again is rebuilt without another inversion. The cache of one codec holds at most
// [maxCachePatterns] lost shard patterns. The cache holds at most [maxCacheBytes] of coefficient bytes,
// which is 1 MiB. The cache drops the pattern it has kept longest when a new pattern would pass either
// bound. Disabled, a rebuild keeps nothing and inverts every time it is called. The cache is enabled
// unless this option turns it off, and the cache is per codec, because its entries are inverses of that
// codec's matrix.
//
// A Leopard codec inverts no matrix. A codec of at most [maxShards] shards keeps the error locators of its
// rebuilds instead, within the same two bounds, and this option turns that cache off too.
func WithInversionCache(enabled bool) Option {
	return func(c *config) {
		c.inversionCache = enabled
	}
}

// WithMaxGoroutines asks that one coding call use at most n goroutines. The bytes of a call are cut
// into at most that many ranges. A range is never smaller than the byte minimum of the codec, which
// [WithMinSplitSize] sets, so a call over a short block runs on fewer than n goroutines. Keep n well
// above the count of cores of the machine for scheduling room, which the default
// [defaultMaxGoroutines] does. A count of zero or below is ignored, which leaves the default.
func WithMaxGoroutines(n int) Option {
	return func(c *config) {
		if n > 0 {
			c.maxGoroutines = n
		}
	}
}

// WithAutoGoroutines adjusts the count of goroutines of the coding calls for the speed of a shard of
// shardSize bytes. A caller passes in the shard size it expects. Other shard sizes work too, but not at
// the speed this option aims at. The count divides the shard size by the bytes one round of a coding
// covers. The level two cache of a core and the shape of the codec set that byte count. The option
// rounds the answer up to a whole count of the cores of the program. [WithMaxGoroutines] tells how a
// call shares its bytes out over that count. The count stays below the whole block of the codec divided
// by [autoBlockFloor], where the whole block is the two shard counts times shardSize. The bound leaves
// every goroutine of a call a block floor of bytes of the block to code. A 1 MiB block of the shapes 8x4
// and 12x4 codes on one goroutine, and a 1 MiB block of the shape 1x1 codes on two. Both counts hold on
// every machine. A block of 16 MiB keeps the count that the rule above answers. Naming a byte minimum
// with [WithMinSplitSize] turns that bound off and leaves the ranges to the minimum. The option
// overwrites [WithMaxGoroutines]. A shard size of zero or below is ignored, which leaves the default.
//
// A streaming encoder built with the same options reads and writes one block of shardSize bytes per
// shard, where [WithStreamBlockSize] did not name another count.
func WithAutoGoroutines(shardSize int) Option {
	return func(c *config) {
		c.shardSize = shardSize
	}
}

// WithMinSplitSize asks that the byte range one goroutine codes be at least n bytes. The minimum cuts a
// coding call into fewer and longer ranges than the goroutine count of the call alone would give it.
// Where no option asks for a minimum, the range follows from the level one data cache of a core and the
// count of parity shards of the shape. A range and the parity bytes of that range have to stay in that
// cache between the rounds of one goroutine. A count of zero or below is ignored, which leaves that
// rule. A range never reaches past the bytes of the call, so a minimum longer than the block leaves the
// whole call to one goroutine. Naming a count also lifts the bound of [autoBlockFloor] off a codec built
// with [WithAutoGoroutines]. The minimum the caller named then rules the width of a range on its own.
func WithMinSplitSize(n int) Option {
	return func(c *config) {
		if n > 0 {
			c.minSplitSize = n
		}
	}
}

// defaultConfig is the configuration a codec starts from, before an option says anything about it.
func defaultConfig() config {
	return config{maxGoroutines: defaultMaxGoroutines, inversionCache: true}
}

// tune sets how the coding calls of the codec share their bytes out, from the options in cfg, the numbers of
// the machine that [topology] holds, and the kernel that codes the blocks.
func (rs *reedSolomon) tune(cfg *config) {
	goroutines := cfg.maxGoroutines
	spread := rs.kern.spread()
	rs.roundBytes = spread.roundBytes
	round := max(topology.l2, fallbackL2)
	divide := rs.parityShards + 1

	// A shape wider than one call of the generated kernels reads its bytes once per call. The bytes therefore
	// go to the smaller cache of the core rather than staying in the bigger one.
	if spread.goroutineLimit > 0 && (rs.dataShards > gf256GroupMax || rs.parityShards > gf256GroupMax) {
		round = max(topology.l1Data, fallbackL1Data)
		divide = min(rs.dataShards, gf256GroupMax) + min(rs.parityShards, gf256GroupMax)
	}

	// Where the threads of a core share its caches, the ranges of a call have to leave each thread bytes
	// of its own. One round therefore shrinks to the share of one thread before the divide.
	if topology.threadsPerCore > 1 && goroutines > topology.physicalCores {
		round /= topology.threadsPerCore
	}
	round = alignUp(max(round/divide, minRoundBytes), cacheLine)

	rs.minSplitSize = cfg.minSplitSize
	if rs.minSplitSize == 0 {
		// The smallest range is as large as it can be and still leave the bytes of that range of one input
		// and of every parity shard in the data cache of the core.
		rs.minSplitSize = max(cmp.Or(topology.l1Data, fallbackL1Data)/(rs.parityShards+1), minSplitFloor)
	}

	// A caller that names a shard size gets the count of goroutines that codes a shard of that size, one
	// round each, rounded up to a whole count of the cores of the program.
	if cfg.shardSize > 0 {
		cores := runtime.GOMAXPROCS(0)
		if cores == 1 || cfg.shardSize <= rs.minSplitSize*2 {
			// One core runs the call itself, and a shard that fills fewer than two ranges is not
			// worth sharing out at all.
			goroutines = 1
		} else {
			goroutines = cfg.shardSize / round
			if goroutines < cores*2 && round > rs.minSplitSize*2 {
				// The rounds are long enough to be cut in half, which gives every core of the
				// program two goroutines instead of one.
				goroutines = cores * 2
				round /= 2
			}
			goroutines = ceilDiv(goroutines, cores) * cores
			if cfg.minSplitSize == 0 {
				goroutines = min(goroutines, max(1, rs.totalShards*cfg.shardSize/autoBlockFloor))
			}
		}
	}
	if spread.goroutineLimit > 0 {
		goroutines = min(goroutines, spread.goroutineLimit)
	}
	rs.maxGoroutines = goroutines
	rs.codeRound = round
}

// splitUpdate is the count of bytes one goroutine codes when an update works on shards of size bytes. The
// answer reaches size where the call is not worth sharing out. The count is at least the byte minimum of the
// codec, and [codingCall.spread] gives the bytes behind the whole ranges a goroutine of their own.
func (rs *reedSolomon) splitUpdate(size int) int {
	if rs.maxGoroutines <= 1 || size <= rs.minSplitSize {
		return size
	}
	return max(size/rs.maxGoroutines, rs.minSplitSize)
}

// splitRange is the count of [reedSolomon.splitUpdate] rounded up to a whole count of the rounds of the
// kernel, so that a goroutine leaves no bytes to the loops behind the last iteration.
func (rs *reedSolomon) splitRange(size int) int {
	return alignUp(rs.splitUpdate(size), rs.roundBytes)
}

// splitIndex is the rule EncodeIdx cuts its bytes by. It shares out only where generated kernels code a shape
// of at least [indexParityMin] parity shards, over at least one round of a coding.
func (rs *reedSolomon) splitIndex(size int) int {
	if rs.kern.spread().goroutineLimit == 0 || rs.parityShards < indexParityMin || size < rs.codeRound {
		return size
	}
	return rs.splitRange(size)
}

// indexParityMin is the count of parity shards from which the generated kernels of the dispatch tables
// code the parity of one data shard from a goroutine of their own.
const indexParityMin = 3
