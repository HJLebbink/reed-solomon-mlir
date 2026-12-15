package reedsolomon

// The arithmetic of GF(2^8) that the codec multiplies with.
//
// The field has 256 elements and comes from the polynomial 0x11d, which is x^8 + x^4 + x^3 + x^2 +
// 1. Every table here is built at package start from that polynomial. The test in vectors_test.go
// compares each table against the table in the vector file of upstream.

// fieldSize is the number of elements in the field, and the largest number of data and parity
// shards.
const fieldSize = 256

// polynomial is the reduction polynomial of the field, high bit x^8 included. The build of the
// tables below uses the value as an exclusive-or mask on a shifted element.
const polynomial = 0x11d

var (
	// expTable[i] is 2 to the power of i. The last entry repeats the first one, because 2 has
	// order 255 in this field, so an index of 255 reads the same byte as index 0.
	expTable [fieldSize]byte

	// logTable[e] is the exponent that gives the element e. Index 0 is never used, because 0 has
	// no logarithm, and it holds 0.
	logTable [fieldSize]byte

	// invTable[e] is the element that gives 1 when multiplied with e. Index 0 holds 0.
	invTable [fieldSize]byte

	// mulTable[c][b] is the product of c and b, which is the table method of the codec: a
	// 256-entry table per coefficient.
	mulTable [fieldSize][fieldSize]byte
)

func init() {
	buildFieldTables()
}

// buildFieldTables fills the four tables of the field from its polynomial.
func buildFieldTables() {
	var x uint16 = 1
	for i := 0; i < fieldSize-1; i++ {
		expTable[i] = byte(x)
		x <<= 1
		if x&0x100 != 0 {
			x ^= polynomial
		}
	}
	expTable[fieldSize-1] = expTable[0]
	for i := 0; i < fieldSize-1; i++ {
		logTable[expTable[i]] = byte(i)
	}
	for e := 1; e < fieldSize; e++ {
		// The logarithm of the inverse is 255 minus the logarithm, which is what an exclusive-or
		// with 255 gives for a value below 255.
		invTable[e] = expTable[logTable[e]^255]
	}
	for a := 1; a < fieldSize; a++ {
		for b := 1; b < fieldSize; b++ {
			// The two logarithms add to at most 508, and 2 to the power of 255 is 1 again, so the
			// sum reduces modulo 255.
			mulTable[a][b] = expTable[(int(logTable[a])+int(logTable[b]))%(fieldSize-1)]
		}
	}
}

// fieldInv is the element that gives 1 when multiplied with e. The caller never asks for the
// inverse of 0, which has none, and the table answers 0 for that input.
func fieldInv(e byte) byte {
	return invTable[e]
}

// fieldMultiply is the product of two field elements.
func fieldMultiply(a, b byte) byte {
	return mulTable[a][b]
}
