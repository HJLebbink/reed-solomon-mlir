//go:build (!(amd64 || 386) || noasm || nogen || nopshufb || !gc) && !(darwin && arm64)

package reedsolomon

import "runtime"

// probeTopology answers unknown caches and one hardware thread per core, for every target that cannot run CPUID. Upstream
// answers the same.
func probeTopology() cpuTopology {
	return cpuTopology{threadsPerCore: 1, physicalCores: runtime.NumCPU()}
}
