package reedsolomon

import (
	"bytes"
	"slices"
	"testing"
)

// TestXorKernelsFollowTheDefinition compares every kernel of this CPU, and the call without one, with the XOR of single
// bytes. The buffers start at every offset within a cache line. The guard bytes around them and the source stay as
// they are.
func TestXorKernelsFollowTheDefinition(t *testing.T) {
	const guard = 64
	names, ways := []string{"the loops"}, []*xorKernel{nil}
	for _, d := range tablesWith(func(d *gf256Dispatch) bool { return d.xor != nil }) {
		names, ways = append(names, d.name), append(ways, d.xor)
	}
	r := &xorshift{1}
	for way, kernel := range ways {
		for n := range 3*128 + 1 {
			at := guard + n%64
			dst, src := r.bytes(at+n+guard), r.bytes(at+n+guard)
			want, source := bytes.Clone(dst), bytes.Clone(src)
			for i := at; i < at+n; i++ {
				want[i] ^= src[i]
			}
			// The call covers the shorter of the two buffers.
			if n%2 == 0 {
				xorSlices(kernel, dst[at:at+n], src[at:])
			} else {
				xorSlices(kernel, dst[at:], src[at:at+n])
			}
			if !bytes.Equal(dst, want) || !bytes.Equal(src, source) {
				t.Fatalf("%s: a call over %d bytes at offset %d leaves byte %d wrong", names[way], n, at%64, firstDiff(dst, want)-at)
			}
		}
	}
}

// TestXorKernelFollowsTheOptions guards that a codec adds two buffers with the first kernel of the CPU that needs no
// instruction set its options took away.
func TestXorKernelFollowsTheOptions(t *testing.T) {
	for _, c := range []struct {
		off  isaMask
		opts []Option
	}{{0, nil}, {isaAVX512, []Option{WithAVX512(false)}}, {isaAVX2, []Option{WithAVX2(false)}}} {
		var want *xorKernel
		for _, d := range slices.Backward(tablesWith(func(d *gf256Dispatch) bool { return d.xor != nil })) {
			if d.isa&c.off == 0 {
				want = d.xor
			}
		}
		matrix := codecOf(t, mustNew(t, 7, 3, c.opts...)).xors
		transform := mustNew(t, 7, 3, append(c.opts, WithLeopardGF16(true))...).(*leopard[uint16]).xors
		if matrix != want || transform != want {
			t.Errorf("without %#x the matrix codec runs %v and the Leopard codec %v, want %v", c.off, matrix, transform, want)
		}
	}
}
