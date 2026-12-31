package reedsolomon

import (
	"math/bits"
	"slices"
	"sync"
)

// The operations of a Leopard codec on buffers, and the transforms that they make up.
//
// The buffers of a call have one length, a multiple of [leoUnit]. The generated kernels take any such length. The Go
// loops do the work in a build without kernels, and on a CPU that none of them fits.
//
// The bytes that one unit writes depend only on the same unit of the other buffers. A codec may therefore cut a shard
// into any ranges of whole units.

// The kernels of a transform, which are the index into [leoKernels.layers]. The first two also name the transform. A step
// with a constant c on two buffers x and y is a butterfly.
const (
	// leoIfft runs two layers of the inverse transform, whose butterfly is y ^= x, then x ^= c*y.
	leoIfft = iota
	// leoFft runs two layers of the forward transform, whose butterfly is x ^= c*y, then y ^= x.
	leoFft
	// leoIfftAdd computes leoIfft and adds the result to the target.
	leoIfftAdd
	// leoOne runs one layer of the inverse transform, and leoOne+leoFft one of the forward transform.
	leoOne
)

// leoLayersFunc runs layers of a transform over the first n bytes of stride groups of buffers. The buffers of a group are
// stride entries apart. It reads them from src and writes them to dst, which may be the same list. constants holds one
// constant for one layer, and the three constants of [leoCode.layers] for two.
type leoLayersFunc = func(dst, src [][]byte, stride, n int, constants []uint64)

// leoKernels holds the kernels of one instruction set for one field.
type leoKernels struct {
	layers [5]leoLayersFunc
	// zero holds leoIfft and leoFft for a block whose first two constants are 0, or nil where they would not be faster.
	zero [2]leoLayersFunc
	// mul holds x = c*y and x ^= c*y. The kernels of [gf256Dispatch.one] do that in GF(2^8), because a multiply by one
	// constant is linear over the bits of a byte.
	mul [2]gf256SliceFunc

	once sync.Once
	// constants holds the constants of all exponents, with words entries each.
	constants []uint64
	words     int
}

// leoWordsMax is the size of the largest constant: eight tables of 16 bytes.
const leoWordsMax = 16

type leoCode[E leoElement] struct {
	*leoField[E]
	// kernels is nil when the Go loops do the work.
	kernels *leoKernels
	xors    *xorKernel
}

// leoCall is the memory of one call. It is pooled, because everything that a call hands to a kernel would otherwise
// move to the heap at every step.
type leoCall struct {
	constants [3 * leoWordsMax]uint64
	// bufs holds the buffers of the transforms, and src the shards that a step reads.
	bufs, src [][]byte
	wanted    []int
	// block is the memory of the buffers of a codec without a [WorkAllocator]. Otherwise, work is what the allocator
	// gave.
	block []byte
	alloc WorkAllocator
	work  [][]byte
}

var leoCalls = sync.Pool{New: func() any { return new(leoCall) }}

// leoCallTake returns a call with lists of the given lengths. All their entries are nil.
func leoCallTake(bufs, src int) *leoCall {
	call := leoCalls.Get().(*leoCall)
	call.bufs = slices.Grow(call.bufs, bufs)[:bufs]
	call.src = slices.Grow(call.src, src)[:src]
	call.wanted = call.wanted[:0]
	return call
}

// put hands the work memory back. It clears the lists, because the shards belong to the caller.
func (call *leoCall) put() {
	if call.work != nil {
		call.alloc.Put(call.work)
		call.alloc, call.work = nil, nil
	}
	clear(call.bufs)
	clear(call.src)
	call.bufs, call.src = call.bufs[:0], call.src[:0]
	leoCalls.Put(call)
}

// cut gives every buffer from the index first on size bytes of the block, a multiple of a cache line.
func (call *leoCall) cut(first, size int) {
	if need := (len(call.bufs) - first) * size; len(call.block) < need {
		call.block = AllocAligned(1, need)[0]
	}
	for i := range call.bufs[first:] {
		call.bufs[first+i] = call.block[i*size:][:size:size]
	}
}

// constant returns the element with this exponent as the kernels read it.
func (c *leoCode[E]) constant(exponent E) []uint64 {
	set := c.kernels
	return set.constants[int(exponent)*set.words:][:set.words]
}

// leoCodeOf picks the fastest kernels for f that the options allow.
func leoCodeOf[E leoElement](f *leoField[E], off isaMask) leoCode[E] {
	f.build()
	code := leoCode[E]{leoField: f, xors: xorKernelOf(off)}
	if first := gf256TableOf(off, func(d *gf256Dispatch) bool { return f.kernelsOf(d) != nil }); first != nil {
		code.kernels = f.kernelsOf(first)
		f.buildConstants(code.kernels, first.nibble != 0)
	}
	return code
}

// buildConstants fills the constants of set on the first call. A kernel reads the multiply from one byte to another as
// a bit matrix of one word, or as two nibble tables of two words each. A constant of GF(2^16) has four such parts,
// because its elements have two bytes. In GF(2^8) the kernels read each nibble table twice.
func (f *leoField[E]) buildConstants(set *leoKernels, nibbles bool) {
	set.once.Do(func() {
		width := f.bits / 8
		fill, part := gf256AffineBlock, 1
		if nibbles {
			fill, part = gf256NibbleBlock, 8/width
		}
		set.words = width * width * part
		set.constants = make([]uint64, len(f.exp)*set.words)
		// row holds only the products of the single nibbles, because fill reads no others.
		var row [256]byte
		for exponent := range f.exp {
			for input := range width {
				products := f.products(E(exponent), input)
				for output := range width {
					for nibble := range 16 {
						row[nibble] = byte(products[nibble] >> (8 * output))
						row[nibble<<4] = byte(products[nibble<<4] >> (8 * output))
					}
					fill(&row, set.constants[exponent*set.words+(output*width+input)*part:][:part])
				}
			}
		}
	})
}

// mul overwrites x with the product of y and the element of exponent, or with add adds the product to x. The order of
// the field names the element 1, as the exponent 0 does.
func (c *leoCode[E]) mul(x, y []byte, exponent E, add bool) {
	switch {
	case c.kernels == nil:
		if !add {
			clear(x)
		}
		c.mulAdd(x, y, exponent)
	case add:
		c.kernels.mul[1](c.constant(exponent), y, x, len(x))
	default:
		c.kernels.mul[0](c.constant(exponent), y, x, len(x))
	}
}

// inverse runs the inverse transform. It reads the buffers src and writes bufs, which may be the same list. Their count
// is a power of two. The buffers from limit on hold zeros. The blocks of a step that start there stay as they are in bufs,
// so the caller clears them. window is the index where the skew entries of the transform start.
//
// With a sum, the call adds the result to it, and bufs holds no result.
func (c *leoCode[E]) inverse(call *leoCall, bufs, src [][]byte, limit, window int, sum [][]byte) {
	size, stride := len(bufs), 1
	if size == 1 && sum == nil {
		copy(bufs[0], src[0])
	}
	// A count of layers that is odd leaves a single layer, which pairs the neighbors.
	if bits.TrailingZeros(uint(size))%2 == 1 {
		for at := 0; at < limit; at += 2 {
			c.layer(call, leoIfft, bufs[at:at+2], src[at:at+2], c.skew[window+at])
		}
		src, stride = bufs, 2
	}
	for ; stride < size; stride *= 4 {
		into, op := bufs, leoIfft
		if 4*stride == size && sum != nil && c.kernels != nil {
			into, op, sum = sum, leoIfftAdd, nil
		}
		for at := 0; at < limit; at += 4 * stride {
			c.layers(call, op, into[at:at+4*stride], src[at:at+4*stride], c.skew[window+at:])
		}
		src = bufs
	}
	for i, buf := range sum {
		xorSlices(c.xors, buf, src[i])
	}
}

// forward runs the forward transform over bufs, whose count is a power of two. Only the buffers at the indices wanted
// hold their result afterwards. wanted ascends. A block without a wanted buffer changes no other block, so it is left
// out.
func (c *leoCode[E]) forward(call *leoCall, bufs [][]byte, wanted []int) {
	for span := len(bufs); span > 1; span /= 4 {
		next := 0
		for _, at := range wanted {
			if at < next {
				continue
			}
			start := at &^ (span - 1)
			next = start + span
			block := bufs[start:next]
			// The single layer of inverse comes last here.
			if span == 2 {
				c.layer(call, leoFft, block, block, c.skew[start])
			} else {
				c.layers(call, leoFft, block, block, c.skew[start:])
			}
		}
	}
}

// derivative replaces the polynomial whose coefficients bufs holds by its formal derivative.
func (c *leoCode[E]) derivative(bufs [][]byte) {
	for i := 1; i < len(bufs); i++ {
		span := i & -i
		for j := range span {
			xorSlices(c.xors, bufs[i-span+j], bufs[i+j])
		}
	}
}

// constants returns the constants of the exponents as the kernels read them. An entry of the skew table names the element
// 0 by the order of the field.
func (c *leoCode[E]) constants(call *leoCall, exponents ...E) []uint64 {
	words := c.kernels.words
	for i, exponent := range exponents {
		constant := call.constants[i*words:][:words]
		if exponent == c.order {
			clear(constant)
		} else {
			copy(constant, c.constant(exponent))
		}
	}
	return call.constants[:]
}

// layer runs one layer of the transform op over one block, whose buffers are two strides, from src to dst.
func (c *leoCode[E]) layer(call *leoCall, op int, dst, src [][]byte, exponent E) {
	stride := len(dst) / 2
	if c.kernels != nil {
		c.kernels.layers[leoOne+op](dst, src, stride, len(dst[0]), c.constants(call, exponent))
		return
	}
	for i := range stride {
		x, y := dst[i], dst[i+stride]
		if &x[0] != &src[i][0] {
			copy(x, src[i])
			copy(y, src[i+stride])
		}
		if op == leoIfft {
			xorSlices(c.xors, y, x)
		}
		if exponent != c.order {
			c.mulAdd(x, y, exponent)
		}
		if op == leoFft {
			xorSlices(c.xors, y, x)
		}
	}
}

// layers runs the kernel op of two layers over one block, whose buffers are four strides, from src to dst. skew holds the
// entries of the block. The entry at one stride belongs to the pairs of the first half, the one at three strides to
// those of the second half, and the one at two strides to the pairs across the halves.
//
// In every block of a transform, the first two entries are both the element 0 or neither is, and the third never is.
// The kernels for zeros need that. No block with an addition has them.
func (c *leoCode[E]) layers(call *leoCall, op int, dst, src [][]byte, skew []E) {
	stride := len(dst) / 4
	first, across, second := skew[stride-1], skew[2*stride-1], skew[3*stride-1]
	if c.kernels != nil {
		kernel := c.kernels.layers[op]
		if first == c.order && c.kernels.zero[op] != nil {
			kernel = c.kernels.zero[op]
		}
		kernel(dst, src, stride, len(dst[0]), c.constants(call, first, across, second))
		return
	}
	if op == leoFft {
		c.layer(call, op, dst, src, across)
		src = dst
	}
	c.layer(call, op, dst[:2*stride], src[:2*stride], first)
	c.layer(call, op, dst[2*stride:], src[2*stride:], second)
	if op == leoIfft {
		c.layer(call, op, dst, dst, across)
	}
}
