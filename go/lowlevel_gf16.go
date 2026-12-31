package reedsolomon

import "fmt"

// The low level view of the field of the GF(2^16) codec. Two of the three calls multiply whole units of [leoUnit]
// bytes, in which the low bytes of 32 elements stand before their high bytes. They run the fastest kernels of the CPU,
// whatever the options say.

// GF16Mul multiplies two elements of GF(2^16), the field that the Leopard codec of leopard.go transforms in.
func (l LowLevel) GF16Mul(a, b uint16) uint16 {
	leo16.build()
	if b == 0 {
		return 0
	}
	return leo16.product(a, leo16.log[b])
}

// GF16MulSliceXor multiplies each element of in by scalar and adds the product into out. The rule is:
//
//	out[i] ^= scalar * in[i]
//
// The bytes of the two slices hold the elements as the codecs of GF(2^16) hold them. The two slices
// are as long as each other, and their length is a whole count of the units of [leoUnit] the
// field deals in. An empty in changes nothing. A scalar of 0 changes nothing, because the product
// of every element and the zero element is the zero element.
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

// GF16MulSliceXor8 fuses eight accumulations of the kind [LowLevel.GF16MulSliceXor] does. The eight
// accumulations share the one input. The rule is:
//
//	out_k[i] ^= scalars[k] * in[i]   for k in [0, 8)
//
// The bytes of in hold the elements as the codecs of GF(2^16) hold them. The length of in is a
// whole count of the units of [leoUnit], and every slice of outs has the length of in. An empty
// in changes nothing. A scalar of 0 contributes nothing to the slice of its own number, because the
// product of every element and the zero element is the zero element. A caller therefore does not
// have to filter the zeros out of its scalars before the call.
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
