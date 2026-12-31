//go:build (amd64 || 386) && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// probeTopology asks the CPU and not the files of the system, because a container can hide those.
func probeTopology() cpuTopology {
	return topologyFromCPUID(cpuID)
}
