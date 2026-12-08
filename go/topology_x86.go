//go:build (amd64 || 386) && !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The probe of the caches and the cores of an x86 machine. The CPUID instruction answers the two caches
// of a core and the shape of its threads on every system that runs x86 code, so Windows, macOS, the
// BSDs and Linux all take this route, and the numbers are the ones the upstream package of Klaus Post
// reads with the same instruction on the same processor.
//
// The instruction is the one source for these numbers on this architecture: the probe reads no file, so
// a machine whose sysfs entries are hidden from the program, as they are inside a container that mounts
// no sysfs, still answers the sizes of its own caches.
//
// [topology_cpuid.go] holds the reading of the leaves, which takes the instruction as an argument and
// needs no build tag of its own. Where the assembly of the package is turned off, [topology_stub.go]
// answers instead.

// probeTopology answers the two cache sizes and the shape of the cores of this machine from the CPUID
// leaves that [cpuID] reads.
func probeTopology() cpuTopology {
	return topologyFromCPUID(cpuID)
}
