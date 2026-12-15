package reedsolomon

import (
	"math/bits"
	"sync"
)

// The field GF(2^16) that the Leopard codec of leopard16.go works in, the tables its transforms
// read, and the table its multiplies come from.
//
// The elements are the 16 bit values. Adding two of them is the binary XOR, so every element is its
// own negative. Multiplying them multiplies the polynomials over GF(2) and reduces the result by
// reduce16. The non-zero elements are a cyclic group under multiplication. The group holds q16
// elements, counted as powers of the element x. The product of two non-zero elements is therefore a
// sum of exponents modulo q16.
//
// A shard holds its elements as bytes, the low byte of an element first. The product of an element
// with a constant is read from the two bytes of that element in mul16LUTs. The row of the constant
// has one table for the low byte of an element and one for its high byte. The product is the binary
// XOR of the two entries they name.
//
// The exponents the transforms multiply with are the entries of expLUT16 and logLUT16. Those tables
// are written in the Cantor basis of cantor16. Entry v of those tables speaks of the element whose
// coordinates in that basis are the bits of v. It does not speak of the element v read as a value.

// ffe16 is one element of GF(2^16).
type ffe16 uint16

const (
	// order16 is the count of elements of GF(2^16), which is 2^16.
	order16 = 1 << 16

	// q16 is order16 minus one: the order of the multiplicative group, the modulus of every
	// exponent, and the count of entries of the skew table.
	q16 = order16 - 1

	// reduce16 is the reduction polynomial x^16 + x^5 + x^3 + x^2 + 1 with its x^16 term kept. One
	// XOR of it clears the bit a shift left has just carried into position 16.
	reduce16 = 0x1002D

	// shardUnit16 is the count of bytes a shard is dealt in. One unit holds 32 elements. The low
	// byte of the element at coordinate j sits at offset j of the unit, and its high byte at offset
	// 32 + j. Every stride of the transforms and every chunk of a shard is a multiple of it.
	shardUnit16 = 64

	// leoSide16 is the count of bytes of one half of a unit, which is where the high bytes of the
	// elements of the unit start.
	leoSide16 = shardUnit16 / 2
)

// cantor16 is the Cantor basis the tables of the field are indexed in. cantor16[i] is the element
// that carries coordinate i. The element an index stands for is the binary XOR of the elements whose
// coordinate the index has set.
var cantor16 = [16]ffe16{
	0x0001, 0xACCA, 0x3C0E, 0x163E, 0xC582, 0xED2E, 0x914C, 0x4012,
	0x6C98, 0x10D8, 0x6A72, 0xB900, 0xFDB8, 0xFB34, 0xFF38, 0x991E,
}

// The tables of the field. They are built once, by initFF16, and read-only afterwards, so every
// transform of every codec reads the same copies.
var (
	// expLUT16 maps an exponent to the element that carries it. Entry q16 names the same multiplier
	// as entry 0, which is the element 1. An exponent that comes out 0 modulo q16 is therefore a
	// legal row of the multiply table.
	expLUT16 [order16]ffe16

	// logLUT16 maps an index in the Cantor basis to the exponent of the element it stands for. The
	// zero element carries the sentinel exponent q16, which is how a transform tells a multiplier of
	// zero from every other one.
	logLUT16 [order16]ffe16

	// fftSkew16 is the skew vector of the transform layers: one exponent per butterfly group, held
	// for every index of [0, q16). The entries of the zero element sit at the indices 2^c minus one
	// and read as q16, which is the signal that a butterfly is a plain binary XOR.
	fftSkew16 [q16]ffe16

	// logWalsh16 is the Walsh-Hadamard transform of logLUT16, the table the error locator of a
	// rebuild multiplies with.
	logWalsh16 [order16]ffe16

	// mul16LUTs holds one row per exponent of [0, q16], the row of the multiplier 1 twice over at
	// entry 0 and at entry q16.
	mul16LUTs [order16]leoMul16
)

// leoMul16 is the multiply table of one field constant. Lo takes the low byte of an element and Hi
// its high byte. The product of the element with the constant is the binary XOR of the two entries
// those bytes name.
type leoMul16 struct {
	Lo [256]ffe16
	Hi [256]ffe16
}

// leoFF16Once guards the one build of the tables, so that a second call of initFF16 leaves the
// tables every reader already holds alone.
var leoFF16Once sync.Once

// initFF16 builds the tables of GF(2^16): the exponent table, the logarithm table, the skew vector
// of the transform layers, the Walsh-Hadamard transform of the logarithms, and the multiply tables.
// It is safe to call from several goroutines and safe to call again, which leaves the tables as they
// were.
func initFF16() { leoFF16Once.Do(buildFF16) }

// buildFF16 fills every table of the field. The exponent and logarithm tables come first, because
// the skew vector, the Walsh transform and the multiply rows all read those two. The multiplier tables
// of the kernels are not among them. The file that installs a set builds the table of that set on the
// first request for it.
func buildFF16() {
	buildExpLog16()
	buildSkew16()
	buildWalsh16()
	buildMul16()
}

// buildExpLog16 fills the exponent table and the logarithm table. The two are built in this order.
// The second half of the exponent table is read out of the logarithm table. The logarithm table is
// read out of the first half of the exponent table.
func buildExpLog16() {
	// The walk of the generator writes the power of x that an element is, and it visits every
	// non-zero element exactly once. The zero element is written afterwards, with the sentinel.
	walker := ffe16(1)
	for e := ffe16(0); e < q16; e++ {
		expLUT16[walker] = e
		walker = timesX16(walker)
	}
	expLUT16[0] = q16

	// An index names the element whose Cantor coordinates are its bits, so the exponent of an index
	// is the walk number of the element that carries those coordinates.
	for v := 0; v < order16; v++ {
		logLUT16[v] = expLUT16[basis16(v)]
	}

	// The inverse of the logarithm table is the exponent table the codec multiplies with. Entry q16
	// is closed last, because the entry of index 0 lands on it and the element 1 has to sit there.
	for v := 0; v < order16; v++ {
		expLUT16[logLUT16[v]] = ffe16(v)
	}
	expLUT16[q16] = expLUT16[0]
}

// buildSkew16 fills the skew vector one layer of the transform at a time. The vector is built as
// field elements. The last step turns them into exponents. This lets the layers XOR elements into one
// another before any of them is read as an exponent.
func buildSkew16() {
	// helper holds the elements the layers mix: helper[i] starts as x^(i+1), and the layer that
	// passes an index turns it into the exponent the next layer mixes with.
	var helper [15]ffe16
	element := ffe16(1)
	for i := range helper {
		element = timesX16(element)
		helper[i] = element
	}
	clear(fftSkew16[:])

	for layer := 0; layer < 15; layer++ {
		gap := 1 << (layer + 1)
		first := (1 << layer) - 1
		fftSkew16[first] = 0
		for i := layer; i < len(helper); i++ {
			s := 1 << (i + 1)
			for j := first; j < s; j += gap {
				fftSkew16[j+s] = fftSkew16[j] ^ helper[i]
			}
		}
		// Every read of helper above happens before these two loops, so the layers see the
		// elements. The tail those two loops leave behind is the exponents the next layer mixes
		// with.
		helper[layer] = q16 - logLUT16[mulExp16(helper[layer], logLUT16[helper[layer]^1])]
		for i := layer + 1; i < len(helper); i++ {
			helper[i] = mulExp16(helper[i], addQ16(logLUT16[helper[i]^1], helper[layer]))
		}
	}
	for i, e := range fftSkew16 {
		fftSkew16[i] = logLUT16[e]
	}
}

// buildWalsh16 fills the Walsh-Hadamard transform of the logarithm table. The entry of index 0 is
// cleared of the sentinel before the transform, so the transform of the whole table starts from the
// logarithm of the element 1 there.
func buildWalsh16() {
	copy(logWalsh16[:], logLUT16[:])
	logWalsh16[0] = 0
	walshTransform16(logWalsh16[:], order16)
}

// buildMul16 fills the multiply tables, one row per exponent. Each row is laid out from the four
// nibbles of an element. A nibble position and a nibble value give the product of the element that
// holds nothing but that nibble. The two bytes of an element are read back out of the nibble pairs
// that make them.
func buildMul16() {
	var nib [4][16]ffe16
	for l := 0; l <= q16; l++ {
		constant := ffe16(l)
		for q := range nib {
			shift := 4 * q
			for x := range nib[q] {
				nib[q][x] = mulExp16(ffe16(x<<shift), constant)
			}
		}
		row := &mul16LUTs[l]
		for v := 0; v < 256; v++ {
			low, high := v&15, v>>4
			row.Lo[v] = nib[0][low] ^ nib[1][high]
			row.Hi[v] = nib[2][low] ^ nib[3][high]
		}
	}
}

// timesX16 is v multiplied by the generator x of the group. The product is the value shifted up one
// place, with the reduction polynomial added in where the shift carried a bit out of the field.
func timesX16(v ffe16) ffe16 {
	u := uint32(v) << 1
	if u&0x10000 != 0 {
		u ^= reduce16
	}
	return ffe16(u)
}

// basis16 is the element whose Cantor coordinates are the bits of v, which is the binary XOR of the
// basis elements whose coordinate v has set.
func basis16(v int) ffe16 {
	var e ffe16
	for v != 0 {
		i := bits.TrailingZeros(uint(v))
		e ^= cantor16[i]
		v &= v - 1
	}
	return e
}

// addQ16 is the sum of two exponents modulo q16, and subQ16 their difference. Both fold the high
// half of the unsigned result into the low half. Where a result is 0 modulo q16 it can come out as
// q16 or as 0. Every reader takes the two for the same exponent, because it only ever feeds
// arithmetic modulo q16.
func addQ16(a, b ffe16) ffe16 {
	s := uint32(a) + uint32(b)
	return ffe16(s + (s >> 16))
}

// subQ16 is the difference of two exponents modulo q16. The difference is taken as an unsigned
// value, so a negative one wraps. The fold of its high half is what brings the result back into the
// group.
func subQ16(a, b ffe16) ffe16 {
	d := uint32(a) - uint32(b)
	return ffe16(d + (d >> 16))
}

// mulExp16 is the product of the element a with the element whose exponent is l. The answer is 0 for
// the zero element, which has no exponent of its own. Otherwise mulExp16 answers the element of the
// summed exponents.
func mulExp16(a, l ffe16) ffe16 {
	if a == 0 {
		return 0
	}
	return expLUT16[addQ16(logLUT16[a], l)]
}

// walshTransform16 replaces the entries a holds by their Walsh-Hadamard transform over the exponents
// modulo q16. The transform visits the blocks of four quarters whose start lies before live. live is
// how many entries from the front of a may be non-zero. A block wholly behind live holds nothing that
// a later layer can read and is left as it was.
func walshTransform16(a []ffe16, live int) {
	for dist := 1; dist <= len(a)/4; dist *= 4 {
		end := live
		if end > len(a) {
			end = len(a)
		}
		for r := 0; r < end; r += 4 * dist {
			b := a[r : r+4*dist]
			for i := 0; i < dist; i++ {
				a0, a1 := b[i], b[i+dist]
				a2, a3 := b[i+2*dist], b[i+3*dist]
				t0 := addQ16(a0, a1)
				t1 := subQ16(a0, a1)
				t2 := addQ16(a2, a3)
				t3 := subQ16(a2, a3)
				b[i] = addQ16(t0, t2)
				b[i+dist] = addQ16(t1, t3)
				b[i+2*dist] = subQ16(t0, t2)
				b[i+3*dist] = subQ16(t1, t3)
			}
		}
	}
}
