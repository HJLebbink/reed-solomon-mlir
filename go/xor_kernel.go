package reedsolomon

import "encoding/binary"

// xorKernel adds one buffer to another.
type xorKernel struct {
	// group is the pass, a power of two.
	group int
	// into adds src to dst. Their length is a multiple of the pass.
	into func(dst, src []byte)
}

// xorKernelOf returns the fastest kernel that the options allow, or nil. [WithNEON] does not switch it off, as in
// upstream.
func xorKernelOf(off isaMask) *xorKernel {
	if d := gf256TableOf(off&^isaNEON, func(d *gf256Dispatch) bool { return d.xor != nil }); d != nil {
		return d.xor
	}
	return nil
}

// xorSlices adds src to dst, up to the end of the shorter one. A nil kernel leaves all of it to Go code.
//
// subtle.XORBytes cannot replace the loop. It panics when the two buffers overlap in part, which a caller of
// [LowLevel.GalMulSliceXor] may do.
func xorSlices(kernel *xorKernel, dst, src []byte) {
	n := min(len(dst), len(src))
	dst, src = dst[:n], src[:n]
	if kernel != nil {
		if whole := n &^ (kernel.group - 1); whole > 0 {
			kernel.into(dst[:whole], src[:whole])
			dst, src = dst[whole:], src[whole:]
		}
	}
	for ; len(dst) >= 8 && len(src) >= 8; dst, src = dst[8:], src[8:] {
		binary.LittleEndian.PutUint64(dst, binary.LittleEndian.Uint64(dst)^binary.LittleEndian.Uint64(src))
	}
	for i, b := range src {
		dst[i] ^= b
	}
}
