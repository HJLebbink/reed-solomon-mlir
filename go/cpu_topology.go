package reedsolomon

// The numbers of the machine that [reedSolomon.tune] turns into the byte range one goroutine codes and the
// count of goroutines one call may start. They are the numbers upstream reads on the same machine, so a caller
// that moves between the two packages cuts a block into the same ranges. Only a codec built with
// [WithAutoGoroutines] cuts it into fewer and longer ranges than upstream; see [autoBlockFloor].

// unknownCache is the answer of a probe that cannot reach the size it was asked for. The tuning of a call then
// works with a fixed size.
const unknownCache = 0

const (
	// fallbackL1Data is the size the tuning works with where the level one data cache of a core is
	// unknown. That is the size of the core that reaches the smallest byte range.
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

	// physicalCores is the count of cores of the machine. The tuning compares a count of goroutines with
	// that count before it shares the bytes of a call out over the threads.
	physicalCores int
}

// topology is the size of the caches and the shape of the cores of the machine this program
// runs on, which the probe of the build reads once.
var topology = probeTopology()
