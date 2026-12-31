package reedsolomon

import (
	"cmp"
	"runtime"
)

// defaultMaxGoroutines is far above the count of cores, so that by default the length of the shards decides.
const defaultMaxGoroutines = 384

const (
	cacheLine = 64

	// minRoundBytes keeps the goroutines busy enough to be worth their start on a CPU with a small cache.
	minRoundBytes = 1 << 10

	// minSplitFloor is the least default of [WithMinSplitSize].
	minSplitFloor = 1 << 10

	// autoBlockFloor is the least count of bytes of a block, over all its shards, per goroutine of
	// [WithAutoGoroutines]. Below it, one core that finds the block in its own cache is faster than several.
	autoBlockFloor = 1 << 20
)

// WithInversionCache decides whether a codec keeps the matrices that it inverted for a rebuild. The next rebuild after
// the same loss is then faster. A codec keeps at most 1024 matrices and about 1 MiB, and drops the oldest first. A
// Leopard codec of at most 256 shards keeps its own tables in the same way. The cache is on by default.
func WithInversionCache(enabled bool) Option {
	return func(c *config) {
		c.inversionCache = enabled
	}
}

// WithMaxGoroutines limits the goroutines of one call to n. Short shards use fewer; see [WithMinSplitSize]. The default
// is 384, which leaves the choice to the length of the shards. An n below 1 is ignored.
func WithMaxGoroutines(n int) Option {
	return func(c *config) {
		if n > 0 {
			c.maxGoroutines = n
		}
	}
}

// WithAutoGoroutines chooses the count of goroutines for shards of shardSize bytes, from the caches and the cores of the
// machine. It replaces [WithMaxGoroutines]. The codec also takes shards of other lengths, but the count does not change
// with them.
//
// A block needs at least 1 MiB per goroutine, unless [WithMinSplitSize] is set. A stream encoder reads shardSize bytes
// per shard at a time, unless [WithStreamBlockSize] is set. A shardSize below 1 turns this option off.
func WithAutoGoroutines(shardSize int) Option {
	return func(c *config) {
		c.shardSize = shardSize
	}
}

// WithMinSplitSize sets the least count of bytes per shard that one goroutine codes. The default lets this part of one
// data shard and of all parity shards fit the first level cache of a core. An n below 1 is ignored.
func WithMinSplitSize(n int) Option {
	return func(c *config) {
		if n > 0 {
			c.minSplitSize = n
		}
	}
}

func defaultConfig() config {
	return config{maxGoroutines: defaultMaxGoroutines, inversionCache: true}
}

// tune decides how a call is cut into goroutines. It follows upstream, so that both packages start the same goroutines
// on the same machine, except below autoBlockFloor.
//
// A round is the count of bytes per shard whose inputs and parity fit the cache of one core together.
func (rs *reedSolomon) tune(cfg *config) {
	goroutines := cfg.maxGoroutines
	spread := rs.kern.spread()
	rs.roundBytes = spread.roundBytes
	round := max(topology.l2, fallbackL2)
	divide := rs.parityShards + 1

	// A shape that needs several kernel calls reads its shards once per call, so a round has to fit the first level
	// cache.
	if spread.goroutineLimit > 0 && (rs.dataShards > gf256GroupMax || rs.parityShards > gf256GroupMax) {
		round = max(topology.l1Data, fallbackL1Data)
		divide = min(rs.dataShards, gf256GroupMax) + min(rs.parityShards, gf256GroupMax)
	}

	// The threads of a core share its caches.
	if topology.threadsPerCore > 1 && goroutines > topology.physicalCores {
		round /= topology.threadsPerCore
	}
	round = alignUp(max(round/divide, minRoundBytes), cacheLine)

	rs.minSplitSize = cfg.minSplitSize
	if rs.minSplitSize == 0 {
		// One data shard and all parity shards of a range fit the first level cache together.
		rs.minSplitSize = max(cmp.Or(topology.l1Data, fallbackL1Data)/(rs.parityShards+1), minSplitFloor)
	}

	// The codec takes one goroutine per round of a shard, as a multiple of the cores.
	if cfg.shardSize > 0 {
		cores := runtime.GOMAXPROCS(0)
		if cores == 1 || cfg.shardSize <= rs.minSplitSize*2 {
			goroutines = 1
		} else {
			goroutines = cfg.shardSize / round
			if goroutines < cores*2 && round > rs.minSplitSize*2 {
				// Half a round is still long enough, and gives every core two goroutines.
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

// splitUpdate is the count of bytes per goroutine for shards of size bytes.
func (rs *reedSolomon) splitUpdate(size int) int {
	if rs.maxGoroutines <= 1 || size <= rs.minSplitSize {
		return size
	}
	return max(ceilDiv(size, rs.maxGoroutines), rs.minSplitSize)
}

// splitRange is splitUpdate in whole passes of the kernel, so that only the last goroutine has a tail.
func (rs *reedSolomon) splitRange(size int) int {
	return alignUp(rs.splitUpdate(size), rs.roundBytes)
}

// splitIndex is the count of bytes per goroutine for EncodeIdx. One data shard is little work, so only long shards with
// several parity shards are split.
func (rs *reedSolomon) splitIndex(size int) int {
	if rs.kern.spread().goroutineLimit == 0 || rs.parityShards < indexParityMin || size < rs.codeRound {
		return size
	}
	return rs.splitRange(size)
}

// indexParityMin is the least count of parity shards for which EncodeIdx starts goroutines.
const indexParityMin = 3
