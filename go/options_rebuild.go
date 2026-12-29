package reedsolomon

import "runtime"

// The options here decide the work of a call. [WithInversionCache] decides what a rebuild keeps of the
// matrices it made. [WithMaxGoroutines] and [WithAutoGoroutines] decide how many goroutines one coding
// call starts, and [WithMinSplitSize] decides how small a byte range one goroutine codes.

// defaultMaxGoroutines is the count of goroutines one coding call may start where no option asks for a
// count. The cap of the kernel family the codec runs narrows that count; see [WithMaxGoroutines].
// defaultMaxGoroutines sits far above the count of cores of any machine the package runs on. The split
// of the bytes decides how many goroutines a call starts.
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
	// with [WithAutoGoroutines] has to have to code. A coding call is worth sharing out only where every
	// goroutine gets that many bytes of the block. A goroutine that codes a slice of a block rather than
	// the whole block works on bytes the core of its own does not hold. One core codes a block that fits
	// the caches of that core faster than several cores each coding a slice of the block. The count of
	// goroutines of an auto codec is capped so no goroutine is left below this count of block bytes.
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
// The Leopard codec of GF(2^8) inverts no matrix. It keeps the error locators of at most
// [maxCachePatterns] lost shard patterns instead, and this option turns that cache off too.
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

// tune sets the largest count of goroutines one coding call of the codec starts and the smallest byte
// range one goroutine codes. The tuning follows the numbers of the machine that [topology] holds and
// the kernel that codes the blocks of the codec. [New] calls tune once, after [New] chose that kernel
// and before [New] hands the codec out. cfg is what the options left in the configuration of the
// codec. Where cfg names a shard size, the count of goroutines follows that shard size. The count stays
// below the whole block of the codec divided by [autoBlockFloor]. That bound leaves every goroutine of
// a coding call a block floor of its bytes to code. Where cfg also names a byte minimum, that minimum
// rules the width of a range and the bound of [autoBlockFloor] stays out of the tuning.
func (rs *reedSolomon) tune(cfg *config) {
	goroutines := cfg.maxGoroutines
	spread := rs.kern.spread()
	rs.roundBytes = spread.roundBytes
	round := max(topology.l2, fallbackL2)
	divide := rs.parityShards + 1

	// A kernel of the machine codes a multiply of at most groupMax inputs and groupMax outputs in one
	// call. A wider shape codes the same bytes with several of those calls. The bytes of the shape are
	// then read once per call and go to the smaller cache of the core rather than staying in the bigger
	// one.
	if spread.goroutineLimit > 0 &&
		(rs.dataShards > spread.groupMax || rs.parityShards > spread.groupMax) {
		round = max(topology.l1Data, fallbackL1Data)
		divide = min(rs.dataShards, spread.groupMax) + min(rs.parityShards, spread.groupMax)
	}

	// Where the threads of a core share its caches, the ranges of a call have to leave each thread bytes
	// of its own. One round therefore shrinks to the share of one thread before the divide.
	if topology.threadsPerCore > 1 && goroutines > topology.physicalCores {
		round /= topology.threadsPerCore
	}
	round = max(round/divide, minRoundBytes)
	round = alignUp(round, cacheLine)

	if minSplit := cfg.minSplitSize; minSplit <= 0 {
		// The smallest range is as large as it can be and still leave a shard of the bytes one
		// goroutine codes in the data cache of the core. The parity bytes of every parity shard of the
		// shape have to stay in that cache too.
		cacheSize := topology.l1Data
		if cacheSize <= 0 {
			cacheSize = fallbackL1Data
		}
		rs.minSplitSize = max(cacheSize/(rs.parityShards+1), minSplitFloor)
	} else {
		rs.minSplitSize = minSplit
	}

	// A caller that names a shard size gets the count of goroutines that codes a shard of that size, one
	// round each. The count is rounded up to a whole count of the cores of the program. The count never
	// goes above the count that leaves every goroutine a block floor of the whole block to code. Where
	// the caller named a byte minimum with [WithMinSplitSize], that minimum rules the ranges on its own
	// and the block floor stays out of it.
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
				// The whole block of the codec holds the bytes the call shares out. The whole block is
				// the two shard counts times the shard size, so a goroutine count above this one leaves
				// a goroutine below a block floor of those bytes.
				block := rs.totalShards * cfg.shardSize
				goroutines = min(goroutines, max(1, block/autoBlockFloor))
			}
		}
	}

	// A kernel family caps the goroutine count of a coding call at the count of the family.
	if spread.goroutineLimit > 0 && goroutines > spread.goroutineLimit {
		goroutines = spread.goroutineLimit
	}
	rs.maxGoroutines = goroutines
	rs.codeRound = round
}

// splitRange is the byte range one goroutine codes when a coding call works on shards that hold size
// bytes, and whether the call is worth sharing out at all. The range is at least the byte minimum of
// the codec. The range is rounded up to a whole count of the rounds of the kernel of the codec. A
// goroutine therefore codes whole iterations of its kernel and no bytes beside those iterations.
func (rs *reedSolomon) splitRange(size int) (chunk int, split bool) {
	return rs.splitBytes(size, true)
}

// splitUpdate is the rule the parity of an update is cut by. splitUpdate uses the same goroutine count
// and the same byte minimum as [reedSolomon.splitRange]. A range of splitUpdate keeps the bytes the
// divide left it rather than the bytes of a whole count of kernel rounds. Where the bytes of the block
// do not fill a whole last range, a goroutine of its own codes the bytes behind the whole ranges.
func (rs *reedSolomon) splitUpdate(size int) (chunk int, split bool) {
	return rs.splitBytes(size, false)
}

// splitIndex is the rule EncodeIdx cuts its bytes by. The call codes one data shard into the parity
// shards with the generated kernel of the shape. The call runs from goroutines of its own only where
// four conditions hold:
//
//   - The codec may start more than one goroutine.
//   - The codec codes with generated kernels.
//   - The shape has at least [indexParityMin] parity shards.
//   - The block is as long as one round of a coding.
//
// A block no longer than the byte minimum of the codec goes to one goroutine, because a range of its own
// is a whole call of that kernel.
func (rs *reedSolomon) splitIndex(size int) (chunk int, split bool) {
	if rs.maxGoroutines <= 1 || rs.kern.spread().goroutineLimit == 0 ||
		rs.parityShards < indexParityMin || size < rs.codeRound {
		return 0, false
	}
	// A range never passes the block, so the rounding below stays inside an int.
	chunk = min(max(size/rs.maxGoroutines, rs.minSplitSize), size)
	if rs.roundBytes > 1 {
		chunk = alignUp(chunk, rs.roundBytes)
	}
	return chunk, true
}

// indexParityMin is the count of parity shards from which the generated kernels of the dispatch tables
// code the parity of one data shard from a goroutine of their own.
const indexParityMin = 3

// splitBytes is the byte range one goroutine codes for a call over size bytes, and whether that leaves
// a call to share out at all. The range follows the goroutine count and the byte minimum of the codec.
// A range is rounded up to a whole count of the rounds of the kernel where align asks for it.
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
