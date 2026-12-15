package reedsolomon

import (
	"encoding/binary"
	"testing"
)

// TestLowLevelMul16TableHoldsTheProductsOfTheByteTable compares the two-byte table of every coefficient
// with the byte table of the same coefficient, entry by entry.
//
// The invariant the test guards: the entry of an index holds two products. The high byte of the
// entry holds the product of the index's high byte, and its low byte holds the product of the
// index's low byte. One read of the table therefore answers the pair of bytes the index names. The
// build of the table carries the product of the high byte across the 256 entries that share it. A
// wrong copy among those entries is invisible to a check of one entry, so the loop above compares
// every entry.
func TestLowLevelMul16TableHoldsTheProductsOfTheByteTable(t *testing.T) {
	for c := range fieldSize {
		table := lowLevelMul16For(byte(c))
		row := &mulTable[c]
		for x := range table {
			want := uint16(row[x>>8])<<8 | uint16(row[x&0xff])
			if got := table[x]; got != want {
				t.Fatalf("the two-byte table of the coefficient %#x holds %#04x at %d, expected %#04x",
					c, got, x, want)
			}
		}
	}
}

// TestGalMulWordProductsEightBytes compares the product of a word of eight bytes with the byte table of
// the coefficient, byte by byte.
//
// The invariant the test guards: galMulWord answers the eight products of the eight bytes of its
// word and the coefficient, each in the byte position its input byte holds. That word is what both
// table loops of a low level call store. The helper lives in one place because the loops differ only
// in whether they add the old output word before the store. The compiler inlines the helper into
// both of them, which "go build -gcflags=-m ./..." of lowlevel.go shows.
func TestGalMulWordProductsEightBytes(t *testing.T) {
	rnd := &xorshift{state: 0x243F6A8885A308D3}
	for _, c := range []byte{0, 1, 2, 0x0d, 0x53, 0x87, 0xfe, 0xff} {
		table := lowLevelMul16For(c)
		row := &mulTable[c]
		for round := 0; round < 64; round++ {
			in := rnd.bytes(8)
			product := galMulWord(table, binary.LittleEndian.Uint64(in))
			for i, b := range in {
				if got := byte(product >> (8 * i)); got != row[b] {
					t.Fatalf("the product of the coefficient %#x and the byte %#x at %d of a word is %#x, expected %#x",
						c, b, i, got, row[b])
				}
			}
		}
	}
}
