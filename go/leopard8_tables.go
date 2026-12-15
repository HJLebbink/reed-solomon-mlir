package reedsolomon

import "sync"

// The field GF(2^8), the two tables that name an element, and the three tables a transform
// multiplies with.
//
// Elements are the 256 byte values, added by the bitwise exclusive-or and multiplied modulo the
// reduction polynomial [polynomial]. The non-zero elements form a cyclic group of 255 of them. A
// product of two elements is therefore a sum of their exponents taken modulo 255. Every exponent here
// lives in [0, 255], and 255 stands where a result of 0 modulo 255 falls.
//
// The exponent and logarithm tables are indexed by the elements of the Cantor basis. That basis is the
// one the multipliers of the transform are written in. The tables are therefore built from
// [leo8Cantor], not from the byte value of an element read as a polynomial.
//
// A transform reads three tables:
//
//   - [leopard8Skew], the multiplier of each butterfly of each layer
//   - [leopard8LogWalsh], the Walsh-Hadamard transform of the logarithm
//   - [leopard8Products], the multiply table of 256 rows of 256 bytes
//
// The error locator of a rebuild multiplies the loss pattern with [leopard8LogWalsh]. Nothing here is
// built before the first codec of the family is asked for. A package user who codes with the matrix
// codec never touches a byte of these 64 KiB.

const (
	// leo8Elements is the count of elements of GF(2^8), the count of rows of the multiply table,
	// and the count of positions of an error locator.
	leo8Elements = 256

	// leo8Cycle is the order of the multiplicative group, the modulus of every exponent, and the
	// sentinel a butterfly reads as the multiplier zero.
	leo8Cycle = leo8Elements - 1

	// leo8Layers is the count of butterfly layers of a transform of the widest shape, and the count
	// of helper values the skew vector is built from.
	leo8Layers = 8
)

// leo8Cantor holds the element of every coordinate of the Cantor basis: leo8Cantor[i] is the element
// that carries coordinate i.
var leo8Cantor = [8]byte{0x01, 0xd6, 0x98, 0x92, 0x56, 0xc8, 0x58, 0xe6}

var (
	// leopard8Exp[exponent] is the element of that exponent, for every exponent of the group. The
	// entry of index [leo8Cycle] repeats the entry of index 0, so an exponent the arithmetic left at
	// the cycle length names the multiplier 1.
	leopard8Exp [leo8Elements]byte

	// leopard8Log[element] is the exponent of that element. Index 0 holds [leo8Cycle], which is how
	// the transform spots the multiplier zero.
	leopard8Log [leo8Elements]byte

	// leopard8Skew[i] is the exponent a butterfly at table position i multiplies with. The entries at
	// the positions 2^c-1 hold [leo8Cycle] and mark a butterfly that is a plain binary exclusive-or.
	leopard8Skew [leo8Cycle]byte

	// leopard8LogWalsh[i] is the Walsh-Hadamard transform of [leopard8Log], which is what the error
	// locator of a rebuild multiplies the loss pattern with.
	leopard8LogWalsh [leo8Elements]byte

	// leopard8Products[row] is the row of the multiply table of exponent row:
	// leopard8Products[row][e] is the element e times the element of exponent row. Rows 0 and
	// [leo8Cycle] both hold the identity, because both exponents name the multiplier 1.
	leopard8Products [leo8Elements][leo8Elements]byte
)

// leopard8Once keeps the table build to the first caller, which is also what makes a second call to
// [leopard8InitConstants] do nothing.
var leopard8Once sync.Once

// leopard8InitConstants builds every table of the codec, unless an earlier call already built them.
// A call that reads a table, directly or through a codec, runs it first.
func leopard8InitConstants() {
	leopard8Once.Do(buildLeo8Tables)
}

// buildLeo8Tables fills the five tables. The exponent and logarithm tables come first, because the skew
// vector, the Walsh table and the multiply table all read them. The multiplier tables of the butterflies
// and of the multiply are only worth their memory where a kernel of an installed set will read them.
func buildLeo8Tables() {
	buildLeo8Exponent()
	buildLeo8Skew()
	buildLeo8Walsh()
	buildLeo8Products()
	if len(leoKernelSetsOf8) > 0 {
		leo8EnsureTabs()
	}
}

// buildLeo8Exponent fills [leopard8Exp] and [leopard8Log]. The build first walks the generator over the
// elements, so that the walk number of every element is at hand. The build then reads the element of
// each set of Cantor coordinates. The build finally inverts what the walk read, so that an exponent
// gives its element.
func buildLeo8Exponent() {
	var walk [leo8Elements]byte
	walker := byte(1)
	for exponent := range leo8Cycle {
		walk[walker] = byte(exponent)
		walker = leo8TimesX(walker)
	}
	walk[0] = leo8Cycle

	for v := range leo8Elements {
		leopard8Log[v] = walk[leo8BasisXor(v)]
	}
	for v, exponent := range leopard8Log {
		leopard8Exp[exponent] = byte(v)
	}
	// The cycle length and zero name the same exponent, so the last row of every exponent read is
	// the entry of index 0.
	leopard8Exp[leo8Cycle] = leopard8Exp[0]
}

// leo8TimesX returns v times the element x of the polynomial basis, which is the shift by one bit
// reduced by the field polynomial.
func leo8TimesX(v byte) byte {
	shifted := uint(v) << 1
	if shifted&0x100 != 0 {
		shifted ^= polynomial
	}
	return byte(shifted)
}

// leo8BasisXor is the element whose Cantor coordinates are the bits of v: the exclusive-or of the
// coordinates the bit names, and zero for no bit at all.
func leo8BasisXor(v int) byte {
	var element byte
	for bit, coordinate := range leo8Cantor {
		if v&(1<<bit) != 0 {
			element ^= coordinate
		}
	}
	return element
}

// leo8AddQ is a plus b modulo the cycle length, with [leo8Cycle] standing for a result of zero. Both
// operands are already exponents in [0, leo8Cycle].
func leo8AddQ(a, b uint32) uint32 {
	sum := a + b
	return (sum + (sum >> 8)) & (leo8Elements - 1)
}

// leo8SubQ is a minus b modulo the cycle length, with [leo8Cycle] standing for a result of zero. The
// difference is taken as an unsigned machine difference first, which is what makes the fold below a
// reduction modulo the cycle length and not modulo 256.
func leo8SubQ(a, b uint32) uint32 {
	difference := a - b
	return (difference + (difference >> 8)) & (leo8Elements - 1)
}

// leo8MulExp is the element a times the element of exponent exponent, and zero for a zero element,
// which has no exponent of its own.
func leo8MulExp(element byte, exponent uint32) byte {
	if element == 0 {
		return 0
	}
	return leopard8Exp[leo8AddQ(uint32(leopard8Log[element]), exponent)]
}

// buildLeo8Skew fills [leopard8Skew]. The vector is laid out as the butterfly layers of a transform
// want it. Each layer copies the entries of the layer before it to the far half of its own block and
// XORs one helper element into those copies. Each layer then turns the helper it used into the value
// the next layer needs.
func buildLeo8Skew() {
	var helper [leo8Layers - 1]byte
	for i := range helper {
		helper[i] = byte(1 << (i + 1))
	}
	for layer := range len(helper) {
		stride := 1 << (layer + 1)
		leopard8Skew[(1<<layer)-1] = 0
		for i := layer; i < len(helper); i++ {
			half := 1 << (i + 1)
			for j := (1 << layer) - 1; j < half; j += stride {
				leopard8Skew[j+half] = leopard8Skew[j] ^ helper[i]
			}
		}
		helper[layer] = leo8Cycle - leopard8Log[leo8MulExp(helper[layer], uint32(leopard8Log[helper[layer]^1]))]
		for i := layer + 1; i < len(helper); i++ {
			mix := leo8AddQ(uint32(leopard8Log[helper[i]^1]), uint32(helper[layer]))
			helper[i] = leo8MulExp(helper[i], mix)
		}
	}
	for i := range leopard8Skew {
		leopard8Skew[i] = leopard8Log[leopard8Skew[i]]
	}
}

// buildLeo8Walsh fills [leopard8LogWalsh] with the Walsh-Hadamard transform of the logarithm. The
// entry of index zero is put at zero before the transform, which is what makes the transform of the
// whole table answer the multiplier of the zero element.
func buildLeo8Walsh() {
	leopard8LogWalsh = leopard8Log
	leopard8LogWalsh[0] = 0
	leo8WalshTransform(leopard8LogWalsh[:], leo8Elements)
}

// leo8WalshTransform transforms the front live entries of a in place, four entries at a time, at
// distances 1, 4, 16 and onward. Every entry behind live is zero, so a block that starts before live
// reads only zeros past it.
func leo8WalshTransform(a []byte, live int) {
	for distance := 1; distance <= len(a)/4; distance <<= 2 {
		block := 4 * distance
		for start := 0; start < live; start += block {
			for i := start; i < start+distance; i++ {
				near := i + distance
				far := i + 2*distance
				last := i + 3*distance
				front := leo8AddQ(uint32(a[i]), uint32(a[near]))
				back := leo8SubQ(uint32(a[i]), uint32(a[near]))
				odd := leo8AddQ(uint32(a[far]), uint32(a[last]))
				even := leo8SubQ(uint32(a[far]), uint32(a[last]))
				a[i] = byte(leo8AddQ(front, odd))
				a[near] = byte(leo8AddQ(back, even))
				a[far] = byte(leo8SubQ(front, odd))
				a[last] = byte(leo8SubQ(back, even))
			}
		}
	}
}

// buildLeo8Products fills the multiply table. One row holds the products of all 256 elements with one
// constant. The row builds each product from the two nibble halves of an element, the only two nibble
// positions an eight bit element reaches.
func buildLeo8Products() {
	for row := range leopard8Products {
		var low, high [16]byte
		for nibble := range low {
			low[nibble] = leo8MulExp(byte(nibble), uint32(row))
			high[nibble] = leo8MulExp(byte(nibble<<4), uint32(row))
		}
		for element := range leopard8Products[row] {
			leopard8Products[row][element] = low[element&15] ^ high[element>>4]
		}
	}
}
