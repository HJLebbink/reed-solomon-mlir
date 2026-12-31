package reedsolomon

import (
	"math/bits"
	"slices"
	"sync"
)

// The operations of a Leopard codec on buffers, and the transforms that they make up.
//
// A set of generated kernels codes whole passes of a buffer. A second set, whose passes are shorter, codes the bytes
// that the first one leaves. The Go loops code what no set reaches, which is everything in a build without kernels.
//
// The buffers of a call have one length, a multiple of [leoUnit]. The bytes that one unit writes depend only on the
// same unit of the other buffers. A codec may therefore cut a shard into any ranges of whole units.

// The operations on two buffers x and y with a constant c. They are the index into [leoKernels.pair].
const (
	// leoIfft is a butterfly of the inverse transform: y ^= x, then x ^= c*y.
	leoIfft = iota
	// leoFft is a butterfly of the forward transform: x ^= c*y, then y ^= x.
	leoFft
	// leoMul is x = c*y.
	leoMul
	// leoMulAdd is x ^= c*y.
	leoMulAdd
)

type (
	leoPairFunc = func(x, y []byte, constant []uint64)

	// leoFourFunc runs two layers of a transform over the first n bytes of four buffers. constants holds three
	// constants end to end.
	leoFourFunc = func(shards [][]byte, n int, constants *[3 * 16]uint64)
)

// leoKernels holds the kernels of one instruction set for one field.
type leoKernels struct {
	// block is the pass, a power of two.
	block int
	pair  [4]leoPairFunc
	// four holds the kernels of four buffers, or nil where pairs are faster. The first two are leoIfft and leoFft. The
	// next two are the same for a block whose first two constants are 0, which is less work.
	four [4]leoFourFunc

	once sync.Once
	// constants holds the constants of all exponents, with words entries each.
	constants []uint64
	words     int
}

type leoCode[E leoElement] struct {
	*leoField[E]
	// kernels holds the fastest kernels, and behind them those with a shorter pass for the rest. nil ends the list.
	// Both read the constants of the first.
	kernels [2]*leoKernels
	xors    *xorKernel
}

// constant returns the element with this exponent as the kernels read it.
func (c *leoCode[E]) constant(exponent E) []uint64 {
	set := c.kernels[0]
	return set.constants[int(exponent)*set.words:][:set.words]
}

// leoCodeOf picks the fastest kernels for f that the options allow.
func leoCodeOf[E leoElement](f *leoField[E], off isaMask) leoCode[E] {
	f.build()
	code := leoCode[E]{leoField: f, xors: xorKernelOf(off)}
	first := gf256TableOf(off, func(d *gf256Dispatch) bool { return f.kernelsOf(d) != nil })
	if first == nil {
		return code
	}
	set := f.kernelsOf(first)
	f.buildConstants(set, first.nibble != 0)
	code.kernels[0] = set
	second := gf256TableOf(off, func(d *gf256Dispatch) bool {
		next := f.kernelsOf(d)
		return next != nil && next.block < set.block && d.nibble == first.nibble
	})
	if second != nil {
		code.kernels[1] = f.kernelsOf(second)
	}
	return code
}

// buildConstants fills the constants of set on the first call. A kernel reads the multiply from one byte to another as
// a bit matrix of one word, or as two nibble tables of two words each. A constant of GF(2^16) has four such parts,
// because its elements have two bytes.
func (f *leoField[E]) buildConstants(set *leoKernels, nibbles bool) {
	set.once.Do(func() {
		fill, part := gf256AffineBlock, 1
		if nibbles {
			fill, part = gf256NibbleBlock, 4
		}
		width := f.bits / 8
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

// leoPairOf makes a kernel of two buffers out of one of the kernel pair [gf256Dispatch.one]. A multiply by one constant
// is linear over the bits of a byte, so that pair also multiplies in the GF(2^8) of Leopard. It reads two copies of
// each nibble table.
func leoPairOf(kernel gf256SliceFunc) leoPairFunc {
	return func(x, y []byte, constant []uint64) {
		if len(constant) == 4 {
			low, high := constant[:2], constant[2:]
			constant = slices.Concat(low, low, high, high)
		}
		kernel(constant, y, x, len(x))
	}
}

// pair runs the operation op on x and y with the constant of exponent. In a butterfly the order of the field names the
// element 0. In a multiply it names the element 1, as the exponent 0 does.
func (c *leoCode[E]) pair(op int, x, y []byte, exponent E) {
	if exponent == c.order && op < leoMul {
		xorSlices(c.xors, y, x)
		return
	}
	for _, set := range c.kernels {
		if set == nil {
			break
		}
		if n := len(x) &^ (set.block - 1); n > 0 {
			set.pair[op](x[:n], y[:n], c.constant(exponent))
			x, y = x[n:], y[n:]
		}
	}
	if len(x) == 0 {
		return
	}
	switch op {
	case leoIfft:
		xorSlices(c.xors, y, x)
	case leoMul:
		clear(x)
	}
	c.mulAdd(x, y, exponent)
	if op == leoFft {
		xorSlices(c.xors, y, x)
	}
}

// inverse runs the inverse transform over bufs, whose count is a power of two. The buffers from limit on hold zeros,
// and the blocks that start there stay zero. window is the index where the skew entries of the transform start.
func (c *leoCode[E]) inverse(bufs [][]byte, limit, window int) {
	stride := 1
	for ; 4*stride <= len(bufs); stride *= 4 {
		for start := 0; start < limit; start += 4 * stride {
			c.layers(leoIfft, bufs[start:start+4*stride], c.skew[window+start:])
		}
	}
	if stride < len(bufs) {
		for i := range stride {
			c.pair(leoIfft, bufs[i], bufs[i+stride], c.skew[window+stride-1])
		}
	}
}

// forward runs the forward transform over bufs, whose count is a power of two. Only the buffers below limit hold their
// result afterwards.
func (c *leoCode[E]) forward(bufs [][]byte, limit int) {
	for stride := len(bufs) / 4; stride >= 1; stride /= 4 {
		for start := 0; start < limit; start += 4 * stride {
			c.layers(leoFft, bufs[start:start+4*stride], c.skew[start:])
		}
	}
	if bits.TrailingZeros(uint(len(bufs)))%2 == 1 {
		for i := 0; i < limit; i += 2 {
			c.pair(leoFft, bufs[i], bufs[i+1], c.skew[i])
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

// layers runs two layers of a transform over one block, whose buffers are four strides. op names the butterfly, and
// skew holds the entries of the block. The entry at one stride belongs to the pairs of the first half, the one at three
// strides to those of the second half, and the one at two strides to the pairs across the halves.
//
// In every block of a transform, the first two entries are both the element 0 or neither is, and the third never is.
// The kernels of four buffers need that.
func (c *leoCode[E]) layers(op int, block [][]byte, skew []E) {
	stride := len(block) / 4
	first, across, second := skew[stride-1], skew[2*stride-1], skew[3*stride-1]
	done := 0
	if set := c.kernels[0]; set != nil && set.four[op] != nil {
		done = len(block[0]) &^ (set.block - 1)
	}
	if done > 0 {
		set := c.kernels[0]
		kernel := set.four[op]
		if first == c.order {
			kernel = set.four[op+2]
		}
		var constants [3 * 16]uint64
		for i, exponent := range [3]E{first, across, second} {
			copy(constants[i*set.words:], c.constant(exponent))
		}
		var four [4][]byte
		for i := range stride {
			for j := range four {
				four[j] = block[i+j*stride]
			}
			kernel(four[:], done, &constants)
		}
	}
	if done == len(block[0]) {
		return
	}
	for i := range stride {
		w, x, y, z := block[i][done:], block[i+stride][done:], block[i+2*stride][done:], block[i+3*stride][done:]
		if op == leoIfft {
			c.pair(op, w, x, first)
			c.pair(op, y, z, second)
		}
		c.pair(op, w, y, across)
		c.pair(op, x, z, across)
		if op == leoFft {
			c.pair(op, w, x, first)
			c.pair(op, y, z, second)
		}
	}
}
