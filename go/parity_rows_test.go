package reedsolomon

import (
	"bytes"
	"testing"
)

// TestNewLaysTheParityRowsOutOfTheCodingMatrix compares the parity rows of a codec with the coding matrix
// of the same codec, for every shape the property tests run.
//
// The invariant the test guards: the parity rows of a codec are the rows of its coding matrix below
// the identity and not a copy of them. The flat coefficients of the codec hold those rows one
// behind the other. The rows the codec codes with and the matrix the codec carries cannot say
// different bytes. A shape without a parity shard carries no row, and the flat form of no row is
// empty.
func TestNewLaysTheParityRowsOutOfTheCodingMatrix(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		rs := codecOf(t, mustNew(t, data, parity))
		if len(rs.parity) != parity {
			t.Fatalf("%dx%d: the codec holds %d parity rows", data, parity, len(rs.parity))
		}
		for p, row := range rs.parity {
			if len(row) != data || &row[0] != &rs.m[data+p][0] {
				t.Errorf("%dx%d: parity row %d is not the row of the coding matrix below the identity",
					data, parity, p)
			}
		}
		if want := flatRows(rs.m[data:]); !bytes.Equal(rs.parityCoefs, want) {
			t.Errorf("%dx%d: the flat parity coefficients are not the parity rows laid out flat",
				data, parity)
		}
		if len(rs.parityCoefs) != parity*data {
			t.Errorf("%dx%d: the flat parity coefficients hold %d bytes", data, parity, len(rs.parityCoefs))
		}
	}
	rs := codecOf(t, mustNew(t, 3, 0))
	if len(rs.parity) != 0 || len(rs.parityCoefs) != 0 {
		t.Errorf("3x0: a shape without a parity shard holds %d rows and %d coefficients",
			len(rs.parity), len(rs.parityCoefs))
	}
	if got := flatRows(nil); len(got) != 0 {
		t.Errorf("flatRows of no rows holds %d bytes", len(got))
	}
}
