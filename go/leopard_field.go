package reedsolomon

import "sync"

// The two fields of the Leopard codecs, and the tables that the transforms read.
//
// An element is the value of one unsigned integer, and adding two elements is the binary XOR. The nonzero elements
// are the powers of the element x. The product of two of them is therefore the sum of their exponents, modulo the
// count of nonzero elements, which is the order of the field.
//
// A shard holds an element by its coordinates in the Cantor basis of the field: bit i says whether the element holds
// basis element i. The transforms need that basis. Every table is indexed by coordinates or by exponents.
//
// An exponent runs from 0 to the order, and both ends name the element 1. The logarithm table and the skew table use
// the order as the mark of the element 0, which is no power of x.

// leoElement is the integer type that holds one element of a field, or one exponent.
type leoElement interface{ uint8 | uint16 }

// leoField is one field with its tables. The method build fills the tables.
type leoField[E leoElement] struct {
	// bits is the width of an element, and order the count of nonzero elements.
	bits  int
	order E
	// polynomial reduces a product. It holds its highest bit.
	polynomial int
	basis      []E
	// kernelsOf returns the generated kernels of a dispatch table that multiply in the field, or nil.
	kernelsOf func(d *gf256Dispatch) *leoKernels

	once sync.Once
	// exp holds the element of every exponent, and log the exponent of every element.
	exp, log []E
	// skew holds the exponent that each butterfly of a transform multiplies with. The mark of the element 0 stands at
	// the indices that are a power of two minus one.
	skew []E
	// logWalsh is the Walsh-Hadamard transform of log, whose entry 0 counts as 0 there.
	logWalsh []E
}

// leo8 and leo16 are the fields GF(2^8) and GF(2^16).
var (
	leo8 = leoField[uint8]{
		bits: 8, order: 1<<8 - 1, polynomial: polynomial,
		kernelsOf: func(d *gf256Dispatch) *leoKernels { return d.leo8 },
		basis:     []uint8{0x01, 0xd6, 0x98, 0x92, 0x56, 0xc8, 0x58, 0xe6},
	}
	leo16 = leoField[uint16]{
		bits: 16, order: 1<<16 - 1, polynomial: 0x1002D,
		kernelsOf: func(d *gf256Dispatch) *leoKernels { return d.leo16 },
		basis: []uint16{
			0x0001, 0xACCA, 0x3C0E, 0x163E, 0xC582, 0xED2E, 0x914C, 0x4012,
			0x6C98, 0x10D8, 0x6A72, 0xB900, 0xFDB8, 0xFB34, 0xFF38, 0x991E,
		},
	}
)

// build fills the tables on the first call.
func (f *leoField[E]) build() {
	f.once.Do(func() {
		f.buildLogarithms()
		f.buildSkew()
		f.logWalsh = append(f.logWalsh, f.log...)
		f.logWalsh[0] = 0
		f.walsh(f.logWalsh)
	})
}

// buildLogarithms fills exp and log.
func (f *leoField[E]) buildLogarithms() {
	count := 1 << f.bits
	// The walk over the powers of x meets every nonzero element once.
	exponents := make([]E, count)
	exponents[0] = f.order
	power := 1
	for exponent := range count - 1 {
		exponents[power] = E(exponent)
		power <<= 1
		if power >= count {
			power ^= f.polynomial
		}
	}
	f.exp, f.log = make([]E, count), make([]E, count)
	for coordinates := range f.log {
		var element E
		for bit, held := range f.basis {
			if coordinates>>bit&1 == 1 {
				element ^= held
			}
		}
		f.log[coordinates] = exponents[element]
		f.exp[exponents[element]] = E(coordinates)
	}
	f.exp[f.order] = f.exp[0]
}

// buildSkew fills skew, one layer of the transform after the other. The layers add elements, so the table holds
// elements until the last step turns each of them into its exponent.
func (f *leoField[E]) buildSkew() {
	// Step i starts as the element with only coordinate i+1. Each layer prepares the steps behind it for the next one.
	steps := make([]E, f.bits-1)
	for i := range steps {
		steps[i] = 1 << (i + 1)
	}
	f.skew = make([]E, f.order)
	for layer, own := range steps {
		first := 1<<layer - 1
		for i, step := range steps[layer:] {
			half := 1 << (layer + i + 1)
			for j := first; j < half; j += 2 << layer {
				f.skew[j+half] = f.skew[j] ^ step
			}
		}
		scale := f.order - f.log[f.product(own, f.log[own^1])]
		for i := layer + 1; i < len(steps); i++ {
			steps[i] = f.product(steps[i], f.sum(f.log[steps[i]^1], scale))
		}
	}
	for i, element := range f.skew {
		f.skew[i] = f.log[element]
	}
}

// product is the product of element and the element of exponent.
func (f *leoField[E]) product(element, exponent E) E {
	if element == 0 {
		return 0
	}
	return f.exp[f.sum(f.log[element], exponent)]
}

// sum is the sum of two exponents modulo the order. A sum of 0 may come out as the order.
func (f *leoField[E]) sum(a, b E) E {
	s := uint32(a) + uint32(b)
	return E(s + s>>f.bits)
}

// difference is the difference of two exponents modulo the order. A negative difference wraps around, and its high
// bits then take one away.
func (f *leoField[E]) difference(a, b E) E {
	d := uint32(a) - uint32(b)
	return E(d + d>>f.bits)
}

// walsh replaces the exponents of a by their Walsh-Hadamard transform. The length of a is a power of two.
func (f *leoField[E]) walsh(a []E) {
	for distance := 1; distance < len(a); distance *= 2 {
		for start := 0; start < len(a); start += 2 * distance {
			lower, upper := a[start:start+distance], a[start+distance:start+2*distance]
			for i, x := range lower {
				y := upper[i]
				lower[i], upper[i] = f.sum(x, y), f.difference(x, y)
			}
		}
	}
}

// locator turns lost into the error locator of a rebuild: the exponent of the factor of every position. lost holds 1
// at the positions without a shard and 0 at the others, and its length is a power of two.
//
// The locator is a Walsh-Hadamard transform over the whole field: transform the pattern, multiply it with logWalsh,
// and transform it back. No position behind lost is missing, so the first transform repeats every len(lost) entries,
// and a rebuild reads only the first len(lost) factors. The entries of logWalsh that meet the same value therefore add
// up first, which leaves two transforms of len(lost) entries.
func (f *leoField[E]) locator(lost []E) {
	f.walsh(lost)
	for i, value := range lost {
		var factor E
		for j := i; j < len(f.logWalsh); j += len(lost) {
			factor = f.sum(factor, f.logWalsh[j])
		}
		lost[i] = E(uint32(value) * uint32(factor) % uint32(f.order))
	}
	f.walsh(lost)
}

// products returns the products of the element of exponent with the elements that hold only their byte at the index
// input, by the value of that byte. The entry of 0 is 0.
func (f *leoField[E]) products(exponent E, input int) (row [256]uint16) {
	for b := 1; b < 256; b++ {
		if low := b & -b; low == b {
			row[b] = uint16(f.product(E(b<<(8*input)), exponent))
		} else {
			row[b] = row[low] ^ row[b^low]
		}
	}
	return row
}

// mulAdd adds the products of y with the element of exponent into x, in plain Go. The unit of [leoUnit] bytes of a
// shard of GF(2^16) holds the low bytes of its 32 elements first, and their high bytes behind them.
func (f *leoField[E]) mulAdd(x, y []byte, exponent E) {
	var rows [2][256]uint16
	for i := range f.bits / 8 {
		rows[i] = f.products(exponent, i)
	}
	if f.bits == 8 {
		for i, b := range y {
			x[i] ^= byte(rows[0][b])
		}
		return
	}
	for ; len(y) >= leoUnit; x, y = x[leoUnit:], y[leoUnit:] {
		low, high := x[:leoUnit/2], x[leoUnit/2:leoUnit]
		for i := range low {
			product := rows[0][y[i]] ^ rows[1][y[leoUnit/2+i]]
			low[i] ^= byte(product)
			high[i] ^= byte(product >> 8)
		}
	}
}
