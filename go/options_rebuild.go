package reedsolomon

import "runtime"

// The options of the work of a call: what a rebuild keeps of the matrices it made, how many goroutines
// one coding call starts, and how small a byte range one goroutine codes.

// defaultMaxGoroutines is the count of goroutines one coding call may start where no option asks for a
// count, before the cap of the kernel family the codec runs narrows it; see [WithMaxGoroutines]. The
// count is far above the count of cores of any machine the package runs on, because the split of the
// bytes decides how many of them a call starts.
const defaultMaxGoroutines = 384

const (
	// cacheLine is the bytes of one line of a cache. The byte range of a coding call is rounded up to
	// a whole count of these, so that a range begins and ends on a line.
	cacheLine = 64

	// minRoundBytes is the smallest count of bytes one round of a coding covers, which keeps the tuning
	// of a call on a range that is worth a round of a kernel.
	minRoundBytes = 1 << 10

	// minSplitFloor is the smallest byte range one goroutine codes where no option asks for a minimum
	// and the cache of the core leaves room for a smaller one.
	minSplitFloor = 1 << 10

	// autoBlockFloor is the least count of bytes of the whole block that a goroutine of a codec built
	// with [WithAutoGoroutines] has to have to code. A coding call is worth sharing out only where every
	// goroutine gets that many bytes of the block, because a goroutine that codes a slice of a block
	// rather than the block works on bytes the core of its own does not hold, and one core codes a block
	// that fits its caches faster than several cores each coding a slice of it. The count of goroutines
	// of an auto codec is capped so that no goroutine is left below this count of block bytes.
	autoBlockFloor = 1 << 20
)

// WithInversionCache asks that a rebuild keep the matrices it inverted, so that a shape losing the same
// shards again is rebuilt without another inversion. The cache of one codec holds at most
// [maxCachePatterns] lost shard patterns and at most [maxCacheBytes] of coefficient bytes, which is 1
// MiB, and drops the pattern it has kept longest when a new one would pass either bound. Disabled, a
// rebuild keeps nothing and inverts every time it is called. The cache is enabled unless this option
// turns it off, and it is per codec, because its entries are inverses of that codec's matrix.
func WithInversionCache(enabled bool) Option {
	return func(c *config) {
		c.inversionCache = enabled
	}
}

// WithMaxGoroutines asks that one coding call use at most n goroutines. The bytes of a call are cut
// into that many ranges at the most, and a range is never smaller than the byte minimum of the codec,
// which [WithMinSplitSize] sets, so a call over a short block runs on fewer than n goroutines. Keep n
// well above the count of cores of the machine for scheduling room, which is what the default of
// [defaultMaxGoroutines] does. A count of zero or below is ignored, which leaves the default.
func WithMaxGoroutines(n int) Option {
	return func(c *config) {
		if n > 0 {
			c.maxGoroutines = n
		}
	}
}

// WithAutoGoroutines adjusts the count of goroutines of the coding calls for the speed of a shard of
// shardSize bytes, which a caller passes in as the shard size it expects. Other shard sizes work too,
// but not at the speed this option aims at. The count divides the shard size by the bytes one round of
// a coding covers, which the level two cache of a core and the shape of the codec set, and rounds the
// answer up to a whole count of the cores of the program; see [WithMaxGoroutines] on how a call shares
// its bytes out over the count. The count stays below the whole block of the codec, the two shard counts
// times shardSize, divided by [autoBlockFloor], so that every goroutine of a call has a block floor of
// bytes of the block to code: a 1 MiB block of the shapes 8x4 and 12x4 then codes on one goroutine and a
// 1 MiB block of the shape 1x1 on two, on every machine, while a block of 16 MiB keeps the count that the
// rule above answers. Naming a byte minimum with [WithMinSplitSize] turns that bound off and leaves the
// ranges to the minimum. The option overwrites [WithMaxGoroutines], and a shard size of zero or below is
// ignored, which leaves the default.
//
// A streaming encoder built with the same options reads and writes one block of shardSize bytes per
// shard, where [WithStreamBlockSize] did not name another count.
func WithAutoGoroutines(shardSize int) Option {
	return func(c *config) {
		c.shardSize = shardSize
	}
}

// WithMinSplitSize asks that the byte range one goroutine codes be at least n bytes, which cuts a
// coding call into fewer and longer ranges than its goroutine count alone would give it. Where no
// option asks for a minimum, the range follows from the level one data cache of a core and the count of
// parity shards of the shape, because a range and the parity bytes it codes have to stay in that cache
// between the rounds of one goroutine. A count of zero or below is ignored, which leaves that rule. A
// range never reaches past the bytes of the call, so a minimum longer than the block leaves the whole
// call to one goroutine. Naming a count also lifts the bound of [autoBlockFloor] off a codec built with
// [WithAutoGoroutines]: the minimum the caller named then rules the width of a range on its own.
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

// tune sets the largest count of goroutines one coding call of the codec starts and the smallest byte
// range one goroutine codes. The tuning follows the numbers of the machine that [topology] holds and
// the kernel that codes the blocks of the codec, so [New] calls it once, after it chose that kernel and
// before it hands the codec out. cfg is what the options left in the configuration of the codec. Where
// cfg names a shard size, the count of goroutines follows that shard size and stays below the whole block
// of the codec divided by [autoBlockFloor], which leaves every goroutine of a coding call a block floor of
// its bytes to code. Where cfg also names a byte minimum, that minimum rules the width of a range, and the
// bound of [autoBlockFloor] stays out of the tuning.
func (rs *reedSolomon) tune(cfg *config) {
	goroutines := cfg.maxGoroutines
	spread := rs.kern.spread()
	rs.roundBytes = spread.roundBytes
	round := max(topology.l2, fallbackL2)
	divide := rs.parityShards + 1

	// The kernel family of the machine codes a multiply of at most groupMax inputs and groupMax
	// outputs in one call, so a wider shape codes the same bytes with several of them. Those bytes are
	// then read once per call of the shape and go to the smaller cache of the core rather than staying
	// in the bigger one.
	if spread.goroutineLimit > 0 &&
		(rs.dataShards > spread.groupMax || rs.parityShards > spread.groupMax) {
		round = max(topology.l1Data, fallbackL1Data)
		divide = min(rs.dataShards, spread.groupMax) + min(rs.parityShards, spread.groupMax)
	}

	// Where the threads of a core share its caches, the ranges of a call have to leave each thread
	// bytes of its own, so one round shrinks to the share of one thread before it is divided.
	if topology.threadsPerCore > 1 && goroutines > topology.physicalCores {
		round /= topology.threadsPerCore
	}
	round = max(round/divide, minRoundBytes)
	round = alignUp(round, cacheLine)

	if minSplit := cfg.minSplitSize; minSplit <= 0 {
		// The smallest range is as large as it can be and still leave a shard of the bytes one
		// goroutine codes, together with the parity bytes of every parity shard of the shape, in the
		// data cache of the core.
		cacheSize := topology.l1Data
		if cacheSize <= 0 {
			cacheSize = fallbackL1Data
		}
		rs.minSplitSize = max(cacheSize/(rs.parityShards+1), minSplitFloor)
	} else {
		rs.minSplitSize = minSplit
	}

	// A caller that names the shard size it expects gets the count of goroutines that codes a shard of
	// that size, one round each, rounded up to a whole count of the cores of the program, and never above
	// the count that leaves every goroutine a block floor of the whole block to code. Where the caller
	// named a byte minimum with [WithMinSplitSize], that minimum rules the ranges on its own and the block
	// floor stays out of it.
	if cfg.shardSize > 0 {
		cores := runtime.GOMAXPROCS(0)
		switch {
		case cores == 1 || cfg.shardSize <= rs.minSplitSize*2:
			// One core runs the call itself, and a shard that fills fewer than two ranges is not
			// worth sharing out at all.
			goroutines = 1
		default:
			n := cfg.shardSize / round
			if n < cores*2 && round > rs.minSplitSize*2 {
				// The rounds are long enough to be cut in half, which gives every core of the
				// program two goroutines instead of one.
				n = cores * 2
				round /= 2
			}
			n += cores - 1
			n -= n % cores
			goroutines = n
			if cfg.minSplitSize <= 0 {
				// The whole block of the codec, the two shard counts times the shard size, holds the
				// bytes the call shares out, so a count above this one leaves a goroutine below a
				// block floor of those bytes.
				block := rs.totalShards * cfg.shardSize
				goroutines = min(goroutines, max(1, block/autoBlockFloor))
			}
		}
	}

	// The kernels of a family cap the count of calls that code blocks at their own count.
	if spread.goroutineLimit > 0 && goroutines > spread.goroutineLimit {
		goroutines = spread.goroutineLimit
	}
	rs.maxGoroutines = goroutines
	rs.codeRound = round
}

// splitRange is the byte range one goroutine codes when a coding call works on shards that hold size
// bytes, and whether the call is worth sharing out at all. The range is at least the byte minimum of
// the codec and is rounded up to a whole count of the rounds of the kernel of the codec, so that a
// goroutine codes whole iterations of its kernel and no bytes beside them.
func (rs *reedSolomon) splitRange(size int) (chunk int, split bool) {
	return rs.splitBytes(size, true)
}

// splitUpdate is the rule the parity of an update is cut by: the same goroutine count and the same byte
// minimum as [reedSolomon.splitRange], but a range keeps the bytes the divide left it rather than the
// bytes of a whole count of kernel rounds, so where the bytes of the block do not fill a whole last
// range, a goroutine of its own codes the bytes behind the whole ranges.
func (rs *reedSolomon) splitUpdate(size int) (chunk int, split bool) {
	return rs.splitBytes(size, false)
}

// splitIndex is the rule EncodeIdx cuts its bytes by. The call codes one data shard into the parity
// shards with the generated kernel of the shape, and it does that from goroutines of its own wherever
// the codec may start more than one, a shape those kernels code, and a block as long as one round of a
// coding. A block shorter than a round of a coding leaves the calling goroutine, and a block longer
// than the byte minimum of the codec still starts one goroutine, because a range of its own is a whole
// call of that kernel.
func (rs *reedSolomon) splitIndex(size int) (chunk int, split bool) {
	if rs.maxGoroutines <= 1 || rs.kern.spread().goroutineLimit == 0 ||
		rs.parityShards < indexParityMin || size < rs.codeRound {
		return 0, false
	}
	chunk = size / rs.maxGoroutines
	if chunk < rs.minSplitSize {
		chunk = rs.minSplitSize
	}
	if rs.roundBytes > 1 {
		chunk = alignUp(chunk, rs.roundBytes)
	}
	return chunk, true
}

// indexParityMin is the count of parity shards from which the generated kernels of the dispatch tables
// code the parity of one data shard from a goroutine of their own.
const indexParityMin = 3

// splitBytes is the byte range one goroutine codes for a call over size bytes at the goroutine count
// and the byte minimum of the codec, and whether that leaves a call to share out at all. A range is
// rounded up to a whole count of the rounds of the kernel where align asks for it.
func (rs *reedSolomon) splitBytes(size int, align bool) (chunk int, split bool) {
	if rs.maxGoroutines <= 1 || size <= rs.minSplitSize {
		return 0, false
	}
	chunk = size / rs.maxGoroutines
	if chunk < rs.minSplitSize {
		chunk = rs.minSplitSize
	}
	if align && rs.roundBytes > 1 {
		chunk = alignUp(chunk, rs.roundBytes)
	}
	return chunk, true
}
