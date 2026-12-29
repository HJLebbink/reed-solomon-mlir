//go:build !appengine && !noasm && !nogen && !nopshufb && gc && linux

package reedsolomon

import (
	"encoding/binary"
	"os"
	"syscall"
)

// The read of the SHA3 and SVE features on Linux. The kernel writes the auxiliary vector of a
// program at the head of the program stack, and the kernel copies the vector into /proc/self/auxv.
// A program that took no argument from the loader can still read the vector there. The entry that
// matters is AT_HWCAP. The value of that entry holds one bit per feature the kernel found while
// setting up the program.

// auxvPath is the file the auxiliary vector of this program is read from.
const auxvPath = "/proc/self/auxv"

// The keys of the auxiliary vector entries this file walks, and the feature bit the file reads.
const (
	// auxvNull ends the vector.
	auxvNull = 0

	// auxvHWCAP keys the entry that holds the hardware capabilities of the CPU.
	auxvHWCAP = 16

	// hwcapSHA3 is the bit of AT_HWCAP that reports the SHA3 extension. The number comes from
	// asm/hwcap.h of the Linux kernel headers of this machine, where it is (1 << 17).
	hwcapSHA3 = 1 << 17

	// hwcapSVE is the bit of AT_HWCAP that reports SVE, (1 << 22) in the same header.
	hwcapSVE = 1 << 22

	// auxvEntry is the size of one entry of the vector: its key and its value, one 64-bit word
	// each, which is the word size of every arm64 program Go builds.
	auxvEntry = 16
)

// The call that reports the length of the SVE registers, from linux/prctl.h.
const (
	// prSVEGetVL is PR_SVE_GET_VL, the operation of prctl that answers the length for the calling thread.
	prSVEGetVL = 51

	// prSVEVLMask is PR_SVE_VL_LEN_MASK, the bits of the answer that hold the length in bytes.
	prSVEVLMask = 0xffff
)

// sveBytes returns the count of bytes an SVE register of this program holds, or 0 where the system does
// not say. Linux keeps the length per thread, and a new thread takes the length of the thread that
// started it. No code of the Go runtime changes the length, so one answer holds for every goroutine.
func sveBytes() int {
	vl, _, errno := syscall.RawSyscall(syscall.SYS_PRCTL, prSVEGetVL, 0, 0)
	if errno != 0 {
		return 0
	}
	return int(vl & prSVEVLMask)
}

// detectCPU fills cpuSHA3 and cpuSVE256 from the hardware-capability entry of the auxiliary vector.
// detectCPU leaves both false when the vector cannot be read, ends before the capability entry, or is
// not a whole count of entries. The encoder then runs the table whose kernels need neither feature.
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
			cpuSVE256 = cpuSHA3 && value&hwcapSVE != 0 && sveBytes() == 32
			return
		}
		auxv = auxv[auxvEntry:]
	}
}
