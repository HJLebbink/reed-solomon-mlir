//go:build !appengine && !noasm && !nogen && !nopshufb && gc && linux

package reedsolomon

import (
	"encoding/binary"
	"os"
)

// The read of the SHA3 bit on Linux. The kernel writes the auxiliary vector of a program into the head
// of its stack and copies it into /proc/self/auxv, where a program that took no argument from the
// loader can still read it. The entry that matters is AT_HWCAP, whose value holds one bit per feature
// the kernel found while it set the program up.

// auxvPath is the file the auxiliary vector of this program is read from.
const auxvPath = "/proc/self/auxv"

// The keys of the auxiliary vector entries this file walks, and the feature bit it reads.
const (
	// auxvNull ends the vector.
	auxvNull = 0

	// auxvHWCAP keys the entry that holds the hardware capabilities of the CPU.
	auxvHWCAP = 16

	// hwcapSHA3 is the bit of AT_HWCAP that reports the SHA3 extension. The number comes from
	// asm/hwcap.h of the Linux kernel headers of this machine, where it is (1 << 17).
	hwcapSHA3 = 1 << 17

	// auxvEntry is the size of one entry of the vector: its key and its value, one 64-bit word
	// each, which is the word size of every arm64 program Go builds.
	auxvEntry = 16
)

// detectCPU fills cpuSHA3 from the hardware-capability entry of the auxiliary vector. A vector that
// cannot be read, that ends before that entry, or that is not a whole count of entries leaves
// cpuSHA3 false, and the encoder runs the table whose kernels need no SHA3.
func detectCPU() {
	auxv, err := os.ReadFile(auxvPath)
	if err != nil {
		return
	}
	for len(auxv) >= auxvEntry {
		key := binary.LittleEndian.Uint64(auxv[:8])
		value := binary.LittleEndian.Uint64(auxv[8:auxvEntry])
		if key == auxvNull {
			return
		}
		if key == auxvHWCAP {
			cpuSHA3 = value&hwcapSHA3 != 0
			return
		}
		auxv = auxv[auxvEntry:]
	}
}
