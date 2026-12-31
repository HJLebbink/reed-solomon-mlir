package reedsolomon

// The arithmetic of GF(2^8), the field with 256 elements. Adding is the XOR. The element 2 generates all others, so a
// product is a sum of logarithms.

const fieldSize = 256

// polynomial is x^8 + x^4 + x^3 + x^2 + 1. Another polynomial would give other parity bytes.
const polynomial = 0x11d

var (
	// expTable[i] is 2^i. Entry 255 repeats entry 0, because the powers of 2 repeat after 255 steps.
	expTable [fieldSize]byte

	// logTable[e] is the exponent of e. The element 0 has none, and its entry is 0.
	logTable [fieldSize]byte

	// invTable[e] is 1/e. Entry 0 is 0.
	invTable [fieldSize]byte

	// mulTable[a][b] is the product of a and b.
	mulTable [fieldSize][fieldSize]byte
)

func init() {
	buildFieldTables()
}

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
		// The exponent of the inverse is 255 minus that of e. For a value below 256, ^255 computes that.
		invTable[e] = expTable[logTable[e]^255]
	}
	for a := 1; a < fieldSize; a++ {
		for b := 1; b < fieldSize; b++ {
			mulTable[a][b] = expTable[(int(logTable[a])+int(logTable[b]))%(fieldSize-1)]
		}
	}
}

func fieldInv(e byte) byte {
	return invTable[e]
}

func fieldMultiply(a, b byte) byte {
	return mulTable[a][b]
}
