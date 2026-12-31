package reedsolomon

import "fmt"

// These methods always use the fastest kernels of the CPU. The options of [LowLevel.WithOptions] do not reach them.

// GF16Mul returns the product of two elements of GF(2^16), in the representation of the Leopard codec.
func (l LowLevel) GF16Mul(a, b uint16) uint16 {
	leo16.build()
	if b == 0 {
		return 0
	}
	return leo16.product(a, leo16.log[b])
}

// GF16MulSliceXor adds scalar * in[i] to out[i] in GF(2^16), for every element.
//
// The slices hold the elements as a shard of the Leopard codec does: units of 64 bytes, first the low bytes of 32
// elements and then their high bytes. The slices must have the same length, a multiple of 64. Otherwise the method
// panics.
func (l LowLevel) GF16MulSliceXor(scalar uint16, in []byte, out []byte) {
	if len(in) == 0 {
		return
	}
	if scalar == 0 {
		return
	}
	if len(in)%leoUnit != 0 {
		panic(fmt.Sprintf("reedsolomon: GF16MulSliceXor: len(in)=%d must be a multiple of 64", len(in)))
	}
	if len(out) != len(in) {
		panic(fmt.Sprintf("reedsolomon: GF16MulSliceXor: len(out)=%d, expected %d", len(out), len(in)))
	}
	code := leoCodeOf(&leo16, 0)
	code.pair(leoMulAdd, out, in, leo16.log[scalar])
}

// GF16MulSliceXor8 does eight calls of [LowLevel.GF16MulSliceXor] with the same input: it adds scalars[k] * in to
// outs[k].
func (l LowLevel) GF16MulSliceXor8(scalars *[8]uint16, in []byte, outs *[8][]byte) {
	if len(in) == 0 {
		return
	}
	if len(in)%leoUnit != 0 {
		panic(fmt.Sprintf("reedsolomon: GF16MulSliceXor8: len(in)=%d must be a multiple of 64", len(in)))
	}
	for k := range outs {
		if len(outs[k]) != len(in) {
			panic(fmt.Sprintf("reedsolomon: GF16MulSliceXor8: outs[%d] has len %d, expected %d",
				k, len(outs[k]), len(in)))
		}
	}
	code := leoCodeOf(&leo16, 0)
	for k, scalar := range *scalars {
		if scalar != 0 {
			code.pair(leoMulAdd, outs[k], in, leo16.log[scalar])
		}
	}
}
