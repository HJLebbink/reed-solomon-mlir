package reedsolomon

// The caches and cores of the machine, from which [reedSolomon.tune] derives the goroutines of a call. Every probe
// reads the same numbers as upstream.

// unknownCache stands for a cache size that the machine does not tell.
const unknownCache = 0

const (
	// fallbackL1Data and fallbackL2 stand in for unknown cache sizes. They are small, so that the work fits any
	// machine.
	fallbackL1Data = 32 << 10
	fallbackL2     = 128 << 10
)

type cpuTopology struct {
	// The bytes of the first level data cache and of the second level cache of one core, or unknownCache.
	l1Data, l2 int

	// threadsPerCore is at least 1.
	threadsPerCore int
	physicalCores  int
}

var topology = probeTopology()
