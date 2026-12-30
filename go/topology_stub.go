//go:build (!(amd64 || 386) || appengine || noasm || nogen || nopshufb || !gc) && !(darwin && arm64)

package reedsolomon

import "runtime"

// The stand-in for the probe of the caches and the cores, for every target whose program cannot run the
// CPUID instruction that [topology_x86.go] reads its numbers from.
//
// The answers are those of the upstream probe on the same target. A coding call whose caller named no shard
// size therefore cuts a block into the same ranges in the two packages. The one exception is the count of
// cores, which upstream leaves at zero outside arm64. A coding call reads that count only where a core has
// more than one hardware thread.

// probeTopology answers the two cache sizes unknown, one hardware thread per core, and one core per
// logical core of the program.
func probeTopology() cpuTopology {
	return cpuTopology{
		l1Data:         unknownCache,
		l2:             unknownCache,
		threadsPerCore: 1,
		physicalCores:  runtime.NumCPU(),
	}
}
