//go:build (!(amd64 || 386) || noasm || nogen || nopshufb || !gc) && !(darwin && arm64)

package reedsolomon

import "runtime"

// probeTopology serves the machines without CPUID, such as arm64 Linux. Upstream answers the same there.
func probeTopology() cpuTopology {
	return cpuTopology{threadsPerCore: 1, physicalCores: runtime.NumCPU()}
}
