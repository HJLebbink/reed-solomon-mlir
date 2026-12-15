package reedsolomon

import "fmt"

// The low level view of the field of sixteen bits holds three calls. One call multiplies two
// elements. The other two multiply a whole shard's worth of elements by one constant and add the
// product into bytes the caller already holds. A shard of the GF(2^16) codec holds its elements
// split. Of a unit of 32 elements, the low bytes of those elements come first and their high bytes
// above them. The smallest run of bytes one of these calls deals with is therefore one unit of
// [shardUnit16].
//
// The three calls read the multiply tables of the GF(2^16) codec. Where the build carries one, a
// call also reads the kernel of the fastest set this CPU runs. That kernel is the code the
// transforms of the GF(2^16) codec multiply with. No option of the package decides what they
// multiply with: a call takes the fastest of the two that the machine runs. A constant that names
// the zero element leaves the multiply of a butterfly nothing to do. The binary XOR that is left
// then runs on the kernel of the fastest XOR set of the CPU, as it does for a codec. Neither table
// nor kernel is built per call. The first call that needs the tables of the field builds them, and
// every call after that reads them.

// GF16Mul multiplies two elements of GF(2^16), the field that the Leopard codec of leopard16.go
// transforms in, and answers their product. The product of the zero element and any element is the zero
// element, which the call answers when either side is 0. The tables of the field are built on the first
// call of the three of this file.
func (l LowLevel) GF16Mul(a, b uint16) uint16 {
	initFF16()
	if a == 0 || b == 0 {
		return 0
	}
	return uint16(expLUT16[addQ16(logLUT16[ffe16(a)], logLUT16[ffe16(b)])])
}

// GF16MulSliceXor multiplies each element of in by scalar and adds the product into out. The rule is:
//
//	out[i] ^= scalar * in[i]
//
// The bytes of the two slices hold the elements as the codecs of GF(2^16) hold them. The two slices
// are as long as each other, and their length is a whole count of the units of [shardUnit16] the
// field deals in. An empty in changes nothing. A scalar of 0 changes nothing, because the product
// of every element and the zero element is the zero element.
func (l LowLevel) GF16MulSliceXor(scalar uint16, in []byte, out []byte) {
	if len(in) == 0 {
		return
	}
	if scalar == 0 {
		return
	}
	if len(in)%shardUnit16 != 0 {
		panic(fmt.Sprintf("reedsolomon: GF16MulSliceXor: len(in)=%d must be a multiple of 64", len(in)))
	}
	if len(out) != len(in) {
		panic(fmt.Sprintf("reedsolomon: GF16MulSliceXor: len(out)=%d, expected %d", len(out), len(in)))
	}
	initFF16()
	leoMul16Xor(leoKernelOf16(0), xorKernelOf(0), out, in, logLUT16[ffe16(scalar)], len(in))
}

// GF16MulSliceXor8 fuses eight accumulations of the kind [LowLevel.GF16MulSliceXor] does. The eight
// accumulations share the one input. The rule is:
//
//	out_k[i] ^= scalars[k] * in[i]   for k in [0, 8)
//
// The bytes of in hold the elements as the codecs of GF(2^16) hold them. The length of in is a
// whole count of the units of [shardUnit16], and every slice of outs has the length of in. An empty
// in changes nothing. A scalar of 0 contributes nothing to the slice of its own number, because the
// product of every element and the zero element is the zero element. A caller therefore does not
// have to filter the zeros out of its scalars before the call.
func (l LowLevel) GF16MulSliceXor8(scalars *[8]uint16, in []byte, outs *[8][]byte) {
	if len(in) == 0 {
		return
	}
	if len(in)%shardUnit16 != 0 {
		panic(fmt.Sprintf("reedsolomon: GF16MulSliceXor8: len(in)=%d must be a multiple of 64", len(in)))
	}
	for k := range outs {
		if len(outs[k]) != len(in) {
			panic(fmt.Sprintf("reedsolomon: GF16MulSliceXor8: outs[%d] has len %d, expected %d",
				k, len(outs[k]), len(in)))
		}
	}
	initFF16()
	kernels := leoKernelOf16(0)
	xs := xorKernelOf(0)
	width := len(in)
	for k, scalar := range *scalars {
		if scalar == 0 {
			continue
		}
		leoMul16Xor(kernels, xs, outs[k], in, logLUT16[ffe16(scalar)], width)
	}
}
