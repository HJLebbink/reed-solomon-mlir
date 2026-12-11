package reedsolomon

// The numbers of the machine that the tuning of a coding call reads: the size of the two caches a
// core owns of its own and the shape of the cores. [reedSolomon.tune] turns them into the byte range
// one goroutine codes and the count of goroutines one call may start, the way the upstream package
// of Klaus Post does, so a caller that moves between the two packages cuts a block into the same
// ranges.
//
// The agreement of the two packages covers these answers and every coding call whose caller named no
// shard size. A codec built with [WithAutoGoroutines] cuts a block into fewer and longer ranges than the
// upstream package does, because [autoBlockFloor] caps the count of goroutines of such a codec below the
// count that these answers alone would give it.
//
// Where nothing reaches an answer, a number is [unknownCache], and the tuning of the call that reads
// it falls back to the fixed size it holds for an unknown cache. The two answers have to agree with
// what the upstream package sees on the same machine, because the ranges of a block follow from them.

// unknownCache is the answer of a probe that cannot reach the size it was asked for. A probe that reads
// the CPUID instruction of an x86 CPU can also answer zero for a cache, which is what a CPU whose cache
// entries describe a level without naming a size for it produces. Every call that reads one of the two
// sizes works with its fixed fallback size on either answer.
const unknownCache = -1

const (
	// fallbackL1Data is the size the tuning works with where the level one data cache of a core is
	// unknown, which is the size of the core that reaches the smallest byte range.
	fallbackL1Data = 32 << 10

	// fallbackL2 is the size the tuning works with where the level two cache of a core is unknown. It
	// is the size that leaves a shard of a small block in one range.
	fallbackL2 = 128 << 10
)

// cpuTopology holds what the probe of a machine answers about it.
type cpuTopology struct {
	// l1Data is the bytes of the level one data cache of one core, or [unknownCache].
	l1Data int

	// l2 is the bytes of the level two cache of one core, or [unknownCache].
	l2 int

	// threadsPerCore is the count of hardware threads that share one core, at least one.
	threadsPerCore int

	// physicalCores is the count of cores of the machine, which is what a count of goroutines is
	// compared with before the bytes of a call are shared out over the threads.
	physicalCores int
}

// topology is the size of the caches and the shape of the cores of the machine this program
// runs on, which the probe of the build reads once.
var topology = probeTopology()
