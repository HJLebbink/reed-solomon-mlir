package reedsolomon

import (
	"math/bits"
	"sync"
)

// The butterflies and the layer loops of the transforms of the GF(2^8) Leopard codec.
//
// One transform of size m holds m buffers and runs its layers two at a time. A butterfly of a layer
// adds one buffer into another, and adds the second multiplied by the layer's skew entry back into the
// first. The order of the two additions tells the inverse transform from the forward one. The strides
// of the inverse transform grow and those of the forward one shrink. The two transforms are exact
// inverses of one another.
//
// The skew entry [leo8Cycle] stands for the field element zero. The multiplied term of a butterfly
// with that entry is zero, so the butterfly is a plain binary XOR of the pair. [leo8Row] hands out no
// row for that entry, and every butterfly below reads the missing row as the sign to skip the multiply.
//
// Every pass covers whole buffers of one byte range of a shard. The bytes one buffer writes depend on
// the bytes of the same range of the other buffer only. Any split of a shard into ranges therefore gives
// the same bytes as one pass over the whole shard.

const (
	// leo8Chunk is the byte count one pass of a transform covers, with the last pass of a shard cut to
	// whatever the shard holds left of it.
	leo8Chunk = 32 << 10

	// leo8Unit is the byte count a shard length has to be a multiple of, and the alignment every
	// buffer of a call starts at.
	leo8Unit = 64
)

// leo8ZeroOnce makes the buffer of zeros the first time a partial group needs one, so that a build
// that never codes a partial group never allocates it. Nothing writes the buffer afterwards.
var leo8ZeroOnce = sync.OnceValue(func() []byte { return make([]byte, leo8Chunk) })

// leo8Zeros is the bytes of a position the group of a transform does not have.
func leo8Zeros() []byte { return leo8ZeroOnce() }

// leo8ClearStart is the position a group of a coding call starts being cleared at. The fused load of
// the first layer writes every position below it. The layers above it read every position from it on,
// so the positions from here on have to hold zeros before the transform runs.
func leo8ClearStart(count, m int) int { return min((count+3)/4*4, m) }

// leo8Row is the multiplier of one skew entry, in the form a butterfly takes it. The form is the
// multiply row the portable path reads and the two tables of the constant that the kernels of the call
// read. The entry that is the sentinel of the multiplier zero has no row, which is the sign a butterfly
// reads as a plain binary XOR of its pair.
func leo8Row(kernels *leoKernelSet8, exponent byte) leo8Coef {
	if exponent == leo8Cycle {
		return leo8Coef{}
	}
	return leo8CoefOf(kernels, exponent)
}

// leo8MulXor adds the product of src under row into dst.
func leo8MulXor(dst, src []byte, row *[leo8Elements]byte) {
	n := min(len(dst), len(src))
	d, s := dst[:n], src[:n]
	for i := 0; i < n; i++ {
		d[i] ^= row[s[i]]
	}
}

// leo8MulSet writes the product of src under coef into dst, where the two buffers do not overlap.
// Where the codec runs a set of kernels, the multiply kernel of that set takes the products the whole
// passes of it reach. The loop below takes the bytes the last pass leaves.
func leo8MulSet(kernels *leoKernelSet8, dst, src []byte, coef leo8Coef) {
	n := min(len(dst), len(src))
	if done := leo8MulKernel(kernels, dst[:n], src[:n], coef); done > 0 {
		dst, src, n = dst[done:], src[done:], n-done
	}
	d, s := dst[:n], src[:n]
	for i := 0; i < n; i++ {
		d[i] = coef.row[s[i]]
	}
}

// leo8MulKernel hands the multiply of the two buffers to the multiply kernel of the set.
// leo8MulKernel returns the count of bytes the kernel wrote, and the count is a whole count of the
// passes of the kernel. Without a set, without the kernel of one, or over a range shorter than one
// pass, leo8MulKernel writes nothing and answers 0. The caller then takes every byte of the multiply
// itself. The kernel reads its two buffers as the lists of one entry each, which the slice entry of the
// kernel builds out of its own arguments.
func leo8MulKernel(kernels *leoKernelSet8, dst, src []byte, coef leo8Coef) int {
	if kernels == nil || kernels.mul == nil || kernels.mulStep == 0 {
		return 0
	}
	step := kernels.mulStep
	whole := len(dst) / step * step
	if whole == 0 {
		return 0
	}
	kernels.mul(coef.arg, src[:whole], dst[:whole], whole)
	return whole
}

// leo8MulXorTo writes left plus the product of right under row into dst. Any two of the three buffers
// may be the same buffer, which is what lets a butterfly write one of its own inputs.
func leo8MulXorTo(dst, left, right []byte, row *[leo8Elements]byte) {
	n := min(len(dst), min(len(left), len(right)))
	d, l, r := dst[:n], left[:n], right[:n]
	for i := 0; i < n; i++ {
		d[i] = l[i] ^ row[r[i]]
	}
}

// leo8InvButterfly is the butterfly of the inverse transform: the higher buffer takes the lower one,
// and the lower one then takes the new higher one multiplied. The bytes one unit of [leo8Unit] bytes
// writes depend on the bytes of that unit alone. Where the codec runs a set of kernels, the butterfly
// kernel of that set takes the whole passes of the pair. The two calls below take the bytes the last
// pass leaves. Where xs names a set, the kernel of that set adds the two buffers over the whole groups
// of the range before the multiply. The loop of that file takes the bytes the last group leaves.
func leo8InvButterfly(kernels *leoKernelSet8, xs *xorKernelSet, lower, higher []byte, coef leo8Coef) {
	if coef.row == nil {
		xorSlices(xs, higher, lower)
		return
	}
	n := min(len(lower), len(higher))
	if kernels != nil {
		if whole := n &^ (kernels.block - 1); whole > 0 {
			kernels.ifft(lower[:whole], higher[:whole], coef.tab)
			lower, higher = lower[whole:], higher[whole:]
			n -= whole
		}
	}
	xorSlices(xs, higher[:n], lower[:n])
	leo8MulXor(lower[:n], higher[:n], coef.row)
}

// leo8FwdButterfly is the butterfly of the forward transform: the lower buffer takes the higher one
// multiplied, and the higher one then takes the new lower one. As in [leo8InvButterfly], the butterfly
// kernel of the set of kernels the codec runs takes the whole passes of the pair. The two calls below
// take the rest. xs names the set the binary XOR of the pair runs on.
func leo8FwdButterfly(kernels *leoKernelSet8, xs *xorKernelSet, lower, higher []byte, coef leo8Coef) {
	if coef.row == nil {
		xorSlices(xs, higher, lower)
		return
	}
	n := min(len(lower), len(higher))
	if kernels != nil {
		if whole := n &^ (kernels.block - 1); whole > 0 {
			kernels.fft(lower[:whole], higher[:whole], coef.tab)
			lower, higher = lower[whole:], higher[whole:]
			n -= whole
		}
	}
	leo8MulXor(lower[:n], higher[:n], coef.row)
	xorSlices(xs, higher[:n], lower[:n])
}

// leo8InvLoad is the butterfly of the first layer of a group. The two inputs are the bytes of the
// block and the two outputs are work buffers, which keeps a group out of a copy of its own shards. The
// lower position keeps the bytes it came with when the butterfly does not multiply. The set xs names
// writes the sum of the two inputs into the higher output, and where it names none the loop of
// xor_kernel.go writes it.
//
// That layout lets the multiply of the lower output run as the multiply of one buffer by one constant.
// The kernel of the set writes the product of the higher output into the lower output. The sum of that
// product with the lower input then runs as the binary XOR of two buffers. The loop of the three
// operands below takes the bytes past the last pass of the two kernels. That loop also takes every byte
// of the multiply where the codec runs no set.
func leo8InvLoad(kernels *leoKernelSet8, xs *xorKernelSet, lowerOut, higherOut, lowerIn, higherIn []byte, coef leo8Coef) {
	xorSlicesTo(xs, higherOut, lowerIn, higherIn)
	n := min(len(lowerOut), min(len(higherOut), len(lowerIn)))
	if coef.row == nil {
		copy(lowerOut[:n], lowerIn[:n])
		return
	}
	if done := leo8MulKernel(kernels, lowerOut[:n], higherOut[:n], coef); done > 0 {
		xorSlices(xs, lowerOut[:done], lowerIn[:done])
		leo8MulXorTo(lowerOut[done:n], lowerIn[done:n], higherOut[done:n], coef.row)
		return
	}
	leo8MulXorTo(lowerOut[:n], lowerIn[:n], higherOut[:n], coef.row)
}

// leo8Inverse runs the inverse transform of size size over buf, whose strides grow from one. Blocks
// are visited while their start stays below limit, and the three skew entries of a block at r and
// stride d sit at base+r+d, base+r+2d and base+r+3d.
//
// The layers of a block are taken two at a time: the layer of stride d and the layer of stride twice d
// read the same three skew entries. Where the set holds the kernel of four buffers for the three
// entries of a block, that kernel takes the pair of layers over the four buffers in one pass. One pass
// reads and writes each of the four buffers once instead of twice. The butterflies of two buffers then
// finish the bytes the last block of the kernel left behind. A pair of entries that has no kernel of its
// own runs the four butterflies over the whole length of the buffers. The same holds for every block of
// a set that installs no kernel of four buffers.
//
// With sources, the lowest layer reads the bytes of the block instead of buf, which is how the data
// shards of a group enter the work buffers. The caller has put zeros in every buffer past the blocks
// that layer reaches. A layer reads a whole buffer whether or not the group has a shard for that
// position. The fused load of leo8InvLoad writes that layer from the bytes of the block. The kernel of
// four buffers never takes the layer of the fused load, because its four inputs would have to stand
// where its four outputs do not.
func leo8Inverse(kernels *leoKernelSet8, xs *xorKernelSet, buf, sources [][]byte, size, limit, base int) {
	if size <= 1 {
		if sources != nil {
			copy(buf[0], sources[0])
		}
		return
	}
	if sources != nil && size == 2 {
		// A fused load writes the pairs of a four buffer block. A transform of two buffers therefore
		// takes the copy that layer would have done and runs its one layer in place.
		copy(buf[0], sources[0])
		copy(buf[1], sources[1])
		sources = nil
	}
	// fours is whether the set installs the kernels of four buffers at all, so that a set without them
	// asks no block for one.
	fours := kernels != nil && kernels.ifft4 != nil
	for d := 1; 4*d <= size; d *= 4 {
		for r := 0; r < limit; r += 4 * d {
			e1 := leopard8Skew[base+r+d]
			e2 := leopard8Skew[base+r+2*d]
			e3 := leopard8Skew[base+r+3*d]
			if fours && (sources == nil || d > 1) {
				if group := leoGroupKernel8(kernels, e1, e2, e3, true); group != nil {
					leo8Group8(kernels, xs, buf, r, d, e1, e2, e3, group, true)
					continue
				}
			}
			lower := leo8Row(kernels, e1)
			middle := leo8Row(kernels, e2)
			upper := leo8Row(kernels, e3)
			if sources != nil && d == 1 {
				leo8InvLoad(kernels, xs, buf[r], buf[r+1], sources[r], sources[r+1], lower)
				leo8InvLoad(kernels, xs, buf[r+2], buf[r+3], sources[r+2], sources[r+3], upper)
				leo8InvButterfly(kernels, xs, buf[r], buf[r+2], middle)
				leo8InvButterfly(kernels, xs, buf[r+1], buf[r+3], middle)
				continue
			}
			for i := r; i < r+d; i++ {
				leo8InvButterfly(kernels, xs, buf[i], buf[i+d], lower)
				leo8InvButterfly(kernels, xs, buf[i+2*d], buf[i+3*d], upper)
				leo8InvButterfly(kernels, xs, buf[i], buf[i+2*d], middle)
				leo8InvButterfly(kernels, xs, buf[i+d], buf[i+3*d], middle)
			}
		}
	}
	if size >= 2 && !leo8PowerOfFour(size) {
		stride := size / 2
		row := leo8Row(kernels, leopard8Skew[base+stride])
		for i := 0; i < stride; i++ {
			leo8InvButterfly(kernels, xs, buf[i], buf[i+stride], row)
		}
	}
}

// leo8Forward runs the forward transform of size size over buf. The strides of the transform shrink
// from size/4, and the transform visits its blocks while their start stays below limit. Each layer
// reads the same skew window a layer of the inverse transform reads. The layers of a block go two at a
// time through the kernel of four buffers where the set holds one for the three skew entries of that
// block. Else the four butterflies of two buffers carry the pair of layers, as leo8Inverse describes.
// Where the strides leave a layer of stride one, that layer pairs the buffers two by two up to limit.
func leo8Forward(kernels *leoKernelSet8, xs *xorKernelSet, buf [][]byte, size, limit, base int) {
	if size <= 1 {
		return
	}
	// fours is whether the set installs the kernels of four buffers at all; see leo8Inverse.
	fours := kernels != nil && kernels.fft4 != nil
	for d := size / 4; d >= 1; d /= 4 {
		for r := 0; r < limit; r += 4 * d {
			e1 := leopard8Skew[base+r+d]
			e2 := leopard8Skew[base+r+2*d]
			e3 := leopard8Skew[base+r+3*d]
			if fours {
				if group := leoGroupKernel8(kernels, e1, e2, e3, false); group != nil {
					leo8Group8(kernels, xs, buf, r, d, e1, e2, e3, group, false)
					continue
				}
			}
			lower := leo8Row(kernels, e1)
			middle := leo8Row(kernels, e2)
			upper := leo8Row(kernels, e3)
			for i := r; i < r+d; i++ {
				leo8FwdButterfly(kernels, xs, buf[i], buf[i+2*d], middle)
				leo8FwdButterfly(kernels, xs, buf[i+d], buf[i+3*d], middle)
				leo8FwdButterfly(kernels, xs, buf[i], buf[i+d], lower)
				leo8FwdButterfly(kernels, xs, buf[i+2*d], buf[i+3*d], upper)
			}
		}
	}
	if size >= 2 && !leo8PowerOfFour(size) {
		for r := 0; r < limit; r += 2 {
			leo8FwdButterfly(kernels, xs, buf[r], buf[r+1], leo8Row(kernels, leopard8Skew[base+r+1]))
		}
	}
}

// leo8Group8 takes the pair of layers of the block of four buffers that begins at r through the kernel
// of four buffers. The four buffers of the block are buf[r], buf[r+d], buf[r+2d] and buf[r+3d]. The
// layer of stride d multiplies the pairs of the first two buffers and of the last two with the entries
// e1 and e3. The layer of stride twice d multiplies the two results with e2. The kernel covers the whole
// blocks of the length of each buffer. The four butterflies of two buffers finish the bytes the last
// block left behind, which is nothing where the length is a whole count of blocks. inverse names which
// of the two transforms the block belongs to.
//
// The kernel reads the four buffers out of the slice headers of a block the caller fills. The registers
// of the calling convention hold no more arguments than the count of buffers of the pair of layers. The
// kernel reads the three skew entries of the block out of one block that consts4 fills.
func leo8Group8(kernels *leoKernelSet8, xs *xorKernelSet, buf [][]byte, r, d int, e1, e2, e3 byte, group func(shards [][]byte, n int, consts *leoTab48), inverse bool) {
	n := len(buf[r]) &^ (kernels.block - 1)
	tail := len(buf[r]) - n
	var shards [4][]byte
	var consts leoTab48
	if n > 0 {
		kernels.consts4(&consts, e1, e2, e3)
	}
	var lower, middle, upper leo8Coef
	if tail > 0 {
		lower = leo8Row(kernels, e1)
		middle = leo8Row(kernels, e2)
		upper = leo8Row(kernels, e3)
	}
	for i := r; i < r+d; i++ {
		if n > 0 {
			shards[0] = buf[i][:n]
			shards[1] = buf[i+d][:n]
			shards[2] = buf[i+2*d][:n]
			shards[3] = buf[i+3*d][:n]
			group(shards[:], n, &consts)
		}
		if tail == 0 {
			continue
		}
		leo8GroupButterflies(kernels, xs, buf[i][n:], buf[i+d][n:], buf[i+2*d][n:], buf[i+3*d][n:], lower, middle, upper, inverse)
	}
}

// leo8GroupButterflies runs the four butterflies of two buffers that carry one group through its pair
// of layers. The four buffers of the group stand in their order. The layer of stride d combines the
// first buffer with the second under the entry named by lower. The same layer combines the third buffer
// with the fourth under the entry named by upper. The layer of stride twice d combines the two results
// under the entry named by middle. inverse names which of the two transforms the group belongs to. The
// two calls of the layer of stride twice d share that entry, which is the same three multipliers the
// kernel of four buffers of the group reads.
//
// The tail of a group runs the four butterflies over the bytes the last whole block of the kernel left
// behind. The check that names a kernel of four buffers for a group runs the butterflies over a whole
// buffer, as the reading the kernel has to answer to. The two transforms call the four butterflies in
// their own loop instead, because the compiler does not inline this call. The loop of a build without
// kernels must hold no call above the butterflies.
func leo8GroupButterflies(kernels *leoKernelSet8, xs *xorKernelSet, first, second, third, fourth []byte, lower, middle, upper leo8Coef, inverse bool) {
	if inverse {
		leo8InvButterfly(kernels, xs, first, second, lower)
		leo8InvButterfly(kernels, xs, third, fourth, upper)
		leo8InvButterfly(kernels, xs, first, third, middle)
		leo8InvButterfly(kernels, xs, second, fourth, middle)
		return
	}
	leo8FwdButterfly(kernels, xs, first, third, middle)
	leo8FwdButterfly(kernels, xs, second, fourth, middle)
	leo8FwdButterfly(kernels, xs, first, second, lower)
	leo8FwdButterfly(kernels, xs, third, fourth, upper)
}

// leo8PowerOfFour reports whether v is a power of four. A transform of a size that is a power of four
// runs its layers in pairs of two. Such a transform needs no layer of its own at the top.
func leo8PowerOfFour(v int) bool {
	return v > 0 && v&(v-1) == 0 && bits.Len(uint(v))&1 == 1
}
