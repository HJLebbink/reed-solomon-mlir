//go:build !noasm && !nogen && !nopshufb && gc && linux

package reedsolomon

import (
	"encoding/binary"
	"os"
	"syscall"
)

// Linux names the features of the CPU in the auxiliary vector of every program: a list of pairs of a key and a value.

const auxvPath = "/proc/self/auxv"

const (
	// auxvNull is the key that ends the list.
	auxvNull = 0

	// auxvHWCAP is the key of the feature bits.
	auxvHWCAP = 16

	// The bits of the value of auxvHWCAP, from asm/hwcap.h of Linux.
	hwcapSHA3 = 1 << 17
	hwcapSVE  = 1 << 22

	// auxvEntry is the count of bytes of one pair.
	auxvEntry = 16
)

// From linux/prctl.h.
const (
	// prSVEGetVL is PR_SVE_GET_VL.
	prSVEGetVL = 51

	// prSVEVLMask is PR_SVE_VL_LEN_MASK.
	prSVEVLMask = 0xffff
)

// sveBytes is the length of an SVE register, or 0 when the system does not tell it. Linux keeps the length per thread
// and new threads inherit it, so one answer holds for the whole program.
func sveBytes() int {
	vl, _, errno := syscall.RawSyscall(syscall.SYS_PRCTL, prSVEGetVL, 0, 0)
	if errno != 0 {
		return 0
	}
	return int(vl & prSVEVLMask)
}

// detectCPU reports SVE only for registers of 256 bits. The SVE kernels are built for that length and would write wrong
// bytes at any other.
func detectCPU() (cpu isaMask) {
	auxv, err := os.ReadFile(auxvPath)
	if err != nil {
		return cpu
	}
	for len(auxv) >= auxvEntry {
		key := binary.LittleEndian.Uint64(auxv[:8])
		value := binary.LittleEndian.Uint64(auxv[8:auxvEntry])
		if key == auxvNull {
			return cpu
		}
		if key == auxvHWCAP {
			if value&hwcapSHA3 != 0 {
				cpu |= isaSHA3
			}
			if value&hwcapSVE != 0 && sveBytes() == 32 {
				cpu |= isaSVE
			}
			return cpu
		}
		auxv = auxv[auxvEntry:]
	}
	return cpu
}
