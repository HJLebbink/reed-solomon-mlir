//go:build darwin && arm64

package reedsolomon

import (
	"cmp"
	"encoding/binary"
	"runtime"
	"syscall"
)

// macOS answers these numbers by name through sysctl.

const (
	sysctlL1Data        = "hw.l1dcachesize"
	sysctlL2            = "hw.l2cachesize"
	sysctlPhysicalCores = "hw.physicalcpu"
	sysctlLogicalCores  = "hw.logicalcpu"
)

func probeTopology() cpuTopology {
	cores := cmp.Or(sysctlInt(sysctlPhysicalCores), runtime.NumCPU())
	return cpuTopology{
		l1Data:         sysctlInt(sysctlL1Data),
		l2:             sysctlInt(sysctlL2),
		threadsPerCore: max(sysctlInt(sysctlLogicalCores)/cores, 1),
		physicalCores:  cores,
	}
}

// sysctlInt returns the number of an entry, or 0 without an answer. The number is little endian. Sysctl takes it for
// text and drops its last byte when that is 0, so raw can be a byte short.
func sysctlInt(entry string) int {
	raw, err := syscall.Sysctl(entry)
	var number [8]byte
	if err != nil || copy(number[:], raw) < len(raw) {
		return 0
	}
	return int(binary.LittleEndian.Uint64(number[:]))
}
