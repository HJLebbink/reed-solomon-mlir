package reedsolomon

import "encoding/binary"

// The binary XOR of two buffers. An update, the merge of two partial rebuilds, the transforms of the Leopard codecs,
// and the low level calls with the coefficient 1 run it.

// xorKernel is the kernel of one target that adds a buffer into another one.
type xorKernel struct {
	// group is the count of bytes that one pass covers, a power of two.
	group int
	// into adds src into dst. Their length is a whole count of passes.
	into func(dst, src []byte)
}

// xorKernelOf returns the kernel of the first dispatch table that holds one and needs no instruction set of off, or
// nil where none is left. On arm64 no option takes the kernel away.
func xorKernelOf(off isaMask) *xorKernel {
	if d := gf256TableOf(off&^isaNEON, func(d *gf256Dispatch) bool { return d.xor != nil }); d != nil {
		return d.xor
	}
	return nil
}

// xorSlices adds the bytes of src into those of dst, over the shorter of the two. The kernel codes its whole passes,
// and the loops below it the bytes behind them. A nil kernel leaves every byte to the loops.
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
