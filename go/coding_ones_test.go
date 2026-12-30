package reedsolomon

import (
	"bytes"
	"testing"
)

// The coding of a matrix whose every coefficient is 1 is a copy instead of a multiply; see coding_ones.go. The test
// here holds the boundary of that path. The property tests and the record files cover the bytes the copy writes.

// portableParity returns the parity shards the portable kernel of the codec writes for the data shards of
// shards. The multiply runs over the parity rows of the codec, byte by byte through the table of each
// coefficient.
func portableParity(rs *reedSolomon, shards [][]byte) [][]byte {
	size := len(shards[0])
	out := AllocAligned(rs.parityShards, size)
	tableKernel{}.code(rs.parityCoefs, shards[:rs.dataShards], out, 0, size, true)
	return out
}

// TestOnesCodingGuard checks the answer [onesCoding] gives for every shape of coefficients, input and
// output that bounds the fast path. The test also checks the range that a coding of ones keeps itself to.
func TestOnesCodingGuard(t *testing.T) {
	one := [][]byte{make([]byte, 8)}
	two := [][]byte{make([]byte, 8), make([]byte, 8)}
	outs := [][]byte{make([]byte, 8)}
	for _, test := range []struct {
		name    string
		coefs   []byte
		inputs  [][]byte
		outputs [][]byte
		clear   bool
		want    bool
	}{
		{"one input, ones", []byte{1}, one, outs, true, true},
		{"one input, several outputs, ones", []byte{1, 1, 1}, one, [][]byte{make([]byte, 8), make([]byte, 8), make([]byte, 8)}, true, true},
		{"one input, ones, no clear", []byte{1}, one, outs, false, false},
		{"two inputs, ones", []byte{1, 1}, two, outs, true, false},
		{"a zero coefficient", []byte{1, 0}, one, [][]byte{make([]byte, 8), make([]byte, 8)}, true, false},
		{"another coefficient", []byte{1, 2}, one, [][]byte{make([]byte, 8), make([]byte, 8)}, true, false},
		{"too few coefficients", []byte{}, one, outs, true, false},
		{"too many coefficients", []byte{1, 1}, one, outs, true, false},
		{"no input", []byte{}, nil, outs, true, false},
		{"no output", []byte{}, one, nil, true, false},
	} {
		if got := onesCoding(test.coefs, test.inputs, test.outputs, test.clear); got != test.want {
			t.Errorf("%s: onesCoding answered %t, want %t", test.name, got, test.want)
		}
	}

	// A coding of ones writes no byte outside the range. The copy stops where the shorter of the input and
	// the output stops. The portable kernel stops at the same place.
	rnd := &xorshift{state: 0xC0FFEE}
	input := rnd.bytes(32)
	output := bytes.Repeat([]byte{0xA5}, 32)
	codeOnes([][]byte{input}, [][]byte{output}, 4, 12)
	if !bytes.Equal(output[4:12], input[4:12]) {
		t.Errorf("the range of the copy holds %v, want %v", output[4:12], input[4:12])
	}
	for i, b := range output {
		if (i < 4 || i >= 12) && b != 0xA5 {
			t.Fatalf("byte %d of the output changed outside the range of the call", i)
		}
	}
	// An input shorter than the output copies only the bytes that the two of them share. The portable
	// kernel stops at the same place.
	short := rnd.bytes(6)
	output = bytes.Repeat([]byte{0xA5}, 32)
	codeOnes([][]byte{short}, [][]byte{output}, 0, 32)
	if !bytes.Equal(output[:len(short)], short) {
		t.Fatalf("the copy of a short input holds %v, want %v", output[:len(short)], short)
	}
	if !bytes.Equal(output[len(short):], bytes.Repeat([]byte{0xA5}, 32-len(short))) {
		t.Fatalf("a copy of a short input wrote past the input: %v", output[len(short):])
	}
	// Several outputs of one call all become the input, which is the coding of a shape of one data
	// shard and several parity shards.
	many := [][]byte{make([]byte, 32), make([]byte, 32)}
	codeOnes([][]byte{input}, many, 0, 32)
	for i, output := range many {
		if !bytes.Equal(output, input) {
			t.Fatalf("output %d of a coding of three shards is not the input", i)
		}
	}
}
