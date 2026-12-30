//go:build darwin && arm64

package reedsolomon

import (
	"encoding/binary"
	"runtime"
	"syscall"
)

// The probe of the caches and the cores of a macOS machine on ARM64. The CPUID instruction that
// [topology_x86.go] reads its numbers from is an x86 instruction. A program on this target asks the
// kernel instead. The kernel answers the two cache sizes of a core and the shape of its cores from
// the entries a machine reports about itself. The upstream probe asks the same entries. The four
// numbers are therefore the same on the same machine, and a coding call cuts a block into the same
// ranges in the two packages.
//
// The kernel answers nothing for a machine that names no entry. A size then stays [unknownCache],
// and the tuning of a coding call works with the fixed size it holds for an unknown cache. A count
// of threads or cores then falls back to the count named below.

const (
	// sysctlL1Data is the kernel entry that names the bytes of the level one data cache of a core.
	sysctlL1Data = "hw.l1dcachesize"

	// sysctlL2 is the kernel entry that names the bytes of the level two cache of a core.
	sysctlL2 = "hw.l2cachesize"

	// sysctlPhysicalCores is the kernel entry that counts the cores of the machine.
	sysctlPhysicalCores = "hw.physicalcpu"

	// sysctlThreadCount and sysctlNumThreads are the two kernel entries that count the hardware threads
	// of the machine, the second of them read where a machine answers the first with nothing.
	sysctlThreadCount = "machdep.cpu.thread_count"
	sysctlNumThreads  = "kern.num_threads"
)

// probeTopology answers the two cache sizes and the shape of the cores of this machine from the kernel
// entries of this file.
func probeTopology() cpuTopology {
	cores := sysctlCount(sysctlPhysicalCores)
	threads := sysctlCount(sysctlThreadCount)
	if threads == 0 {
		threads = sysctlCount(sysctlNumThreads)
	}
	if threads == 0 {
		threads = 1
	}
	// The hardware threads of the machine spread over its cores, which is the share that one core runs
	// on. A machine that names no count of cores divides by one, which leaves every core a thread of its
	// own. For such a machine the probe reports the count of logical cores of the program.
	share := cores
	if share == 0 {
		share = 1
	}
	physical := cores
	if physical == 0 {
		physical = runtime.NumCPU()
	}
	return cpuTopology{
		l1Data:         sysctlCacheBytes(sysctlL1Data),
		l2:             sysctlCacheBytes(sysctlL2),
		threadsPerCore: threads / share,
		physicalCores:  physical,
	}
}

// sysctlCount is the count that the kernel entry names, or zero where the machine answers nothing for it
// or answers it with zero.
func sysctlCount(entry string) int {
	value, err := syscall.SysctlUint32(entry)
	if err != nil {
		return 0
	}
	return int(value)
}

// sysctlCacheBytes is the bytes that the kernel entry of a cache names, or [unknownCache] where the
// machine answers nothing for the entry or answers it with zero. The answer is also [unknownCache] where
// the entry answers in a width that is not the eight bytes of such a count.
func sysctlCacheBytes(entry string) int {
	raw, err := syscall.Sysctl(entry)
	// Sysctl reads every entry as text and drops one zero byte from the end of the answer. The high byte
	// of a cache size is zero, so the eight bytes of the count arrive as seven.
	if err != nil || len(raw) < 7 || len(raw) > 8 {
		return unknownCache
	}
	var count [8]byte
	copy(count[:], raw)
	size := binary.LittleEndian.Uint64(count[:])
	if size == 0 {
		return unknownCache
	}
	return int(size)
}
