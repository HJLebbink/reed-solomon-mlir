//go:build (amd64 || 386) && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// probeTopology reads the numbers of this machine from CPUID, on every system that runs x86 code. A container that hides
// the files of sysfs therefore does not hide them.
func probeTopology() cpuTopology {
	return topologyFromCPUID(cpuID)
}
