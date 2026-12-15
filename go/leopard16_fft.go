package reedsolomon

import (
	"math/bits"
)

// The transforms the GF(2^16) Leopard codec runs over a shard. This file holds the butterfly that
// carries a pair of buffers through one layer. It holds the two layer orders that make up an inverse
// and a forward transform. It holds the formal derivative between the two halves of a rebuild.
//
// Every call here works on one chunk of a shard and takes the buffers whole. A unit of 64 bytes is
// dealt with on its own. The bytes one unit writes are a function of the bytes of that unit alone.
// The width of a chunk is therefore always a whole count of units, and a pass over one chunk reaches
// no byte of the next.
//
// The four operations that multiply take the set of kernels the caller codes with. A set covers whole
// blocks of a shard. The Go loop of the same operation runs the bytes a block does not reach. A codec
// with a set and a codec without one therefore write the same bytes.

// leoIFFT16 is one butterfly of an inverse transform, over the bytes [0, width) of the pair. y takes
// the binary XOR of the pair above the bytes it held. x takes what the multiply of the y it just wrote
// leaves. What the multiply leaves is the product of every element of that y with the constant of
// exponent s, added in above the bytes x held.
//
// A skew entry of q16 names the zero element. The term of the zero element drops out of the butterfly
// and leaves the plain binary XOR of the pair, so no multiplier table is read for such a layer. Where
// kernels names a set, its kernel takes the butterfly over the whole blocks of the width after that
// early return. The loop below finishes the unit the last block left behind. It is what a codec
// without a set runs over the whole width. Where xs names a set, its kernel adds a pair of buffers
// over the whole groups of the width. The loop of that file finishes the bytes the last group left
// behind.
func leoIFFT16(kernels *leoKernelSet16, xs *xorKernelSet, x, y []byte, s ffe16, width int) {
	if s == q16 {
		xorSlices(xs, y[:width], x[:width])
		return
	}
	if kernels != nil {
		n := kernels.wholeBlocks(width)
		kernels.ifft(x[:n], y[:n], kernels.tab(s))
		x, y = x[n:], y[n:]
		width -= n
	}
	lo, hi := &mul16LUTs[s].Lo, &mul16LUTs[s].Hi
	for base := 0; base < width; base += shardUnit16 {
		xLo := x[base : base+leoSide16]
		xHi := x[base+leoSide16 : base+shardUnit16]
		yLo := y[base : base+leoSide16]
		yHi := y[base+leoSide16 : base+shardUnit16]
		for j := range xLo {
			low := uint32(xLo[j]) ^ uint32(yLo[j])
			high := uint32(xHi[j]) ^ uint32(yHi[j])
			yLo[j] = byte(low)
			yHi[j] = byte(high)
			p := lo[low] ^ hi[high]
			xLo[j] ^= byte(p)
			xHi[j] ^= byte(p >> 8)
		}
	}
}

// leoFFT16 is one butterfly of a forward transform, over the bytes [0, width) of the pair. leoFFT16
// is the inverse of leoIFFT16. x becomes x XOR (y times the multiplier s names), and y then becomes y
// XOR the new x. A skew entry of q16 leaves the plain binary XOR, as in the inverse butterfly. The
// kernel of the set named by kernels takes the layer after it, over the whole blocks of the width.
func leoFFT16(kernels *leoKernelSet16, xs *xorKernelSet, x, y []byte, s ffe16, width int) {
	if s == q16 {
		xorSlices(xs, y[:width], x[:width])
		return
	}
	if kernels != nil {
		n := kernels.wholeBlocks(width)
		kernels.fft(x[:n], y[:n], kernels.tab(s))
		x, y = x[n:], y[n:]
		width -= n
	}
	lo, hi := &mul16LUTs[s].Lo, &mul16LUTs[s].Hi
	for base := 0; base < width; base += shardUnit16 {
		xLo := x[base : base+leoSide16]
		xHi := x[base+leoSide16 : base+shardUnit16]
		yLo := y[base : base+leoSide16]
		yHi := y[base+leoSide16 : base+shardUnit16]
		for j := range xLo {
			p := lo[yLo[j]] ^ hi[yHi[j]]
			low := xLo[j] ^ byte(p)
			high := xHi[j] ^ byte(p>>8)
			xLo[j] = low
			xHi[j] = high
			yLo[j] ^= low
			yHi[j] ^= high
		}
	}
}

// leoMul16To writes the products of the elements src holds with the constant of exponent s over the
// bytes [0, width), replacing the bytes dst held. The rows of entry 0 and of entry q16 are the row of
// the multiplier 1, and copying is all such a call has left to do. Where kernels names a set, its
// kernel multiplies the whole blocks of the width and the loop below the bytes the last block left
// behind.
func leoMul16To(kernels *leoKernelSet16, dst, src []byte, s ffe16, width int) {
	if s == 0 || s == q16 {
		copy(dst[:width], src[:width])
		return
	}
	if kernels != nil {
		n := kernels.wholeBlocks(width)
		kernels.mul(dst[:n], src[:n], kernels.tab(s))
		dst, src = dst[n:], src[n:]
		width -= n
	}
	lo, hi := &mul16LUTs[s].Lo, &mul16LUTs[s].Hi
	for base := 0; base < width; base += shardUnit16 {
		dLo := dst[base : base+leoSide16]
		dHi := dst[base+leoSide16 : base+shardUnit16]
		sLo := src[base : base+leoSide16]
		sHi := src[base+leoSide16 : base+shardUnit16]
		for j := range dLo {
			p := lo[sLo[j]] ^ hi[sHi[j]]
			dLo[j] = byte(p)
			dHi[j] = byte(p >> 8)
		}
	}
}

// leoMul16Xor adds the products of the elements src holds with the constant of exponent s into the
// bytes [0, width) of dst, above the bytes dst held. The two buffers are as wide as the call and the
// width is a whole count of units. The rows of entry 0 and of entry q16 are again the row of the
// multiplier 1, so such a call is the plain binary XOR of the two buffers. Where kernels names a set,
// its kernel adds the product of the whole blocks of the width into the bytes dst held.
//
// A multiply that adds into what it writes has no early return for the zero element. An exponent is
// never the zero element. A caller that holds the element 0 as its multiplier answers for it itself,
// because the exponent table has no entry for it.
func leoMul16Xor(kernels *leoKernelSet16, xs *xorKernelSet, dst, src []byte, s ffe16, width int) {
	if s == 0 || s == q16 {
		xorSlices(xs, dst[:width], src[:width])
		return
	}
	if kernels != nil {
		n := kernels.wholeBlocks(width)
		kernels.mulxor(dst[:n], src[:n], kernels.tab(s))
		dst, src = dst[n:], src[n:]
		width -= n
	}
	lo, hi := &mul16LUTs[s].Lo, &mul16LUTs[s].Hi
	for base := 0; base < width; base += shardUnit16 {
		dLo := dst[base : base+leoSide16]
		dHi := dst[base+leoSide16 : base+shardUnit16]
		sLo := src[base : base+leoSide16]
		sHi := src[base+leoSide16 : base+shardUnit16]
		for j := range dLo {
			p := lo[sLo[j]] ^ hi[sHi[j]]
			dLo[j] ^= byte(p)
			dHi[j] ^= byte(p >> 8)
		}
	}
}

// leoInverse16 runs the inverse transform of size over the buffers a call holds, on the bytes [0,
// width) of each, with the butterfly strides growing from 1. Two layers go through a block at a time:
// the layer of stride d and the layer of stride twice d, which read the same three skew entries. The
// butterflies multiply with the kernels of set.
//
// Where the set holds the kernel of four buffers for a group's three skew entries, that kernel takes
// the pair of layers over the four buffers in one pass. One pass reads and writes each of the four
// buffers once instead of twice. The butterflies of two buffers then finish the bytes the last block
// of the kernel left behind. A group whose entries have no kernel of its own runs the four butterflies
// over the whole width. The same holds for every group of a set that installs no kernel of four
// buffers.
//
// Blocks whose start is not before limit are left alone. This is exact because the buffers of such a
// block hold zeros for the whole transform whenever the caller's limit leaves a block out. The window
// names where the skew entries of the transform start. The groups of one encode therefore read
// windows that do not overlap. The transforms of a rebuild read the front of the table.
func leoInverse16(kernels *leoKernelSet16, xs *xorKernelSet, bufs [][]byte, limit, size, window, width int) {
	// fours is whether the set installs the kernels of four buffers at all, so that a set without them
	// asks no group for one.
	fours := kernels != nil && kernels.ifft4 != nil
	d := 1
	for ; d*4 <= size; d *= 4 {
		gap := d * 4
		for r := 0; r < limit; r += gap {
			s1 := fftSkew16[window+r+d-1]
			s2 := fftSkew16[window+r+2*d-1]
			s3 := fftSkew16[window+r+3*d-1]
			if fours {
				if group := leoGroupKernel16(kernels, s1, s2, s3, true); group != nil {
					leoGroup16(kernels, xs, bufs, r, d, s1, s2, s3, width, group, true)
					continue
				}
			}
			for i := r; i < r+d; i++ {
				leoIFFT16(kernels, xs, bufs[i], bufs[i+d], s1, width)
				leoIFFT16(kernels, xs, bufs[i+2*d], bufs[i+3*d], s3, width)
				leoIFFT16(kernels, xs, bufs[i], bufs[i+2*d], s2, width)
				leoIFFT16(kernels, xs, bufs[i+d], bufs[i+3*d], s2, width)
			}
		}
	}
	if d < size {
		// The layers came out in pairs, so one of stride size/2 is left over for a size that is not
		// a power of four.
		s := fftSkew16[window+d-1]
		for i := 0; i < d; i++ {
			leoIFFT16(kernels, xs, bufs[i], bufs[i+d], s, width)
		}
	}
}

// leoForward16 runs the forward transform of size over the buffers a call holds, on the bytes [0,
// width) of each, with the butterfly strides shrinking. leoForward16 runs the layers of the inverse
// transform in the opposite order. The butterflies multiply with the kernels of set. A group of four
// buffers whose three skew entries have a kernel of their own takes that pair of layers through the
// kernel of four buffers, as leoInverse16 describes. Blocks whose start is not before limit are left
// alone, because nothing a later step reads comes out of them. The window names where the skew
// entries of the transform start.
func leoForward16(kernels *leoKernelSet16, xs *xorKernelSet, bufs [][]byte, limit, size, window, width int) {
	// fours is whether the set installs the kernels of four buffers at all; see leoInverse16.
	fours := kernels != nil && kernels.fft4 != nil
	for d := size / 4; d >= 1; d /= 4 {
		gap := d * 4
		for r := 0; r < limit; r += gap {
			s1 := fftSkew16[window+r+d-1]
			s2 := fftSkew16[window+r+2*d-1]
			s3 := fftSkew16[window+r+3*d-1]
			if fours {
				if group := leoGroupKernel16(kernels, s1, s2, s3, false); group != nil {
					leoGroup16(kernels, xs, bufs, r, d, s1, s2, s3, width, group, false)
					continue
				}
			}
			for i := r; i < r+d; i++ {
				leoFFT16(kernels, xs, bufs[i], bufs[i+2*d], s2, width)
				leoFFT16(kernels, xs, bufs[i+d], bufs[i+3*d], s2, width)
				leoFFT16(kernels, xs, bufs[i], bufs[i+d], s1, width)
				leoFFT16(kernels, xs, bufs[i+2*d], bufs[i+3*d], s3, width)
			}
		}
	}
	if (bits.Len(uint(size))-1)&1 == 1 {
		// For a size that is not a power of four the pairs of layers leave the stride of one
		// behind. That stride is the first layer of the inverse transform and so the last of this
		// one.
		for r := 0; r < limit; r += 2 {
			leoFFT16(kernels, xs, bufs[r], bufs[r+1], fftSkew16[window+r], width)
		}
	}
}

// leoGroup16 takes the pair of layers of the group of four buffers that begins at r through the
// kernel of four buffers. The strides of the two layers name the distance between the four buffers of
// the group. The four buffers of position i are bufs[i], bufs[i+d], bufs[i+2d] and bufs[i+3d]. The
// layer of stride d multiplies the pairs of the first two and of the last two with s1 and s3. The
// layer of stride twice d multiplies the two results with s2. The kernel covers the whole blocks of
// the width of each buffer. The four butterflies of two buffers finish the unit the last block left
// behind. That unit is nothing where the width is a whole count of blocks. inverse names which of the
// two transforms the group belongs to.
//
// The kernel reads the four buffers out of the slice headers of a block the caller fills. The
// registers of the calling convention hold no more arguments than the count of buffers of the pair of
// layers. The kernel reads the three constants of the group out of one block that consts4 fills.
func leoGroup16(kernels *leoKernelSet16, xs *xorKernelSet, bufs [][]byte, r, d int, s1, s2, s3 ffe16, width int, group func(shards [][]byte, n int, consts *leoTab416), inverse bool) {
	n := kernels.wholeBlocks(width)
	tail := width - n
	var shards [4][]byte
	var consts leoTab416
	kernels.consts4(&consts, s1, s2, s3)
	for i := r; i < r+d; i++ {
		shards[0] = bufs[i][:n]
		shards[1] = bufs[i+d][:n]
		shards[2] = bufs[i+2*d][:n]
		shards[3] = bufs[i+3*d][:n]
		group(shards[:], n, &consts)
		if tail == 0 {
			continue
		}
		if inverse {
			leoIFFT16(kernels, xs, bufs[i][n:], bufs[i+d][n:], s1, tail)
			leoIFFT16(kernels, xs, bufs[i+2*d][n:], bufs[i+3*d][n:], s3, tail)
			leoIFFT16(kernels, xs, bufs[i][n:], bufs[i+2*d][n:], s2, tail)
			leoIFFT16(kernels, xs, bufs[i+d][n:], bufs[i+3*d][n:], s2, tail)
			continue
		}
		leoFFT16(kernels, xs, bufs[i][n:], bufs[i+2*d][n:], s2, tail)
		leoFFT16(kernels, xs, bufs[i+d][n:], bufs[i+3*d][n:], s2, tail)
		leoFFT16(kernels, xs, bufs[i][n:], bufs[i+d][n:], s1, tail)
		leoFFT16(kernels, xs, bufs[i+2*d][n:], bufs[i+3*d][n:], s3, tail)
	}
}

// leoDerivative is the formal derivative of the polynomial whose coefficients the buffers hold,
// position by position, over the bytes [0, width) of each. One block of buffers has the length of the
// lowest set bit of i and ends where position i begins. That block takes the binary XOR of the block
// of the same length that starts at i. The codecs of GF(2^8) and of GF(2^16) both run it. The
// derivative only adds buffers. Adding is the binary XOR in either field.
func leoDerivative(xs *xorKernelSet, bufs [][]byte, size, width int) {
	for i := 1; i < size; i++ {
		span := i & -i
		for j := 0; j < span; j++ {
			xorSlices(xs, bufs[i-span+j][:width], bufs[i+j][:width])
		}
	}
}

// leoLocator16 fills a with the error locator of a loss pattern. The locator is built in three steps.
// The first step is the Walsh-Hadamard transform of the pattern. The second step is the product of
// every entry of that transform with the entry of the Walsh transform of the logarithms. The third
// step is the Walsh-Hadamard transform of that product. a holds the exponent of every position of the
// block afterwards, which is the row of the multiply table a position multiplies with.
//
// The caller has cleared a and set the entries of the positions that are missing, the padding past
// the parity shards among them. live is how many entries from the front of the pattern the pattern
// can reach.
func leoLocator16(a []ffe16, live int) {
	walshTransform16(a, live)
	for i, h := range a {
		a[i] = ffe16(uint32(h) * uint32(logWalsh16[i]) % q16)
	}
	walshTransform16(a, len(a))
}
