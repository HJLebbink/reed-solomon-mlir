//go:build darwin && arm64

package reedsolomon

import (
	"cmp"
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
// The kernel answers nothing for a machine that names no entry. A size is then zero,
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
	threads := sysctlInt(sysctlThreadCount)
	if threads == 0 {
		threads = sysctlInt(sysctlNumThreads)
	}
	// The hardware threads of the machine spread over its cores. A machine that names no count of cores gives every
	// core one thread, and the probe then reports the count of logical cores of the program.
	cores := sysctlInt(sysctlPhysicalCores)
	return cpuTopology{
		l1Data:         sysctlInt(sysctlL1Data),
		l2:             sysctlInt(sysctlL2),
		threadsPerCore: max(threads, 1) / max(cores, 1),
		physicalCores:  cmp.Or(cores, runtime.NumCPU()),
	}
}

// sysctlInt is the number that a kernel entry holds, or zero where the machine answers nothing for it. Sysctl reads
// an entry as text and drops one zero byte from the end. The number is little endian, so that byte is its high byte.
func sysctlInt(entry string) int {
	raw, err := syscall.Sysctl(entry)
	var number [8]byte
	if err != nil || copy(number[:], raw) < len(raw) {
		return 0
	}
	return int(binary.LittleEndian.Uint64(number[:]))
}
