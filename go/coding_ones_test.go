package reedsolomon

import (
	"bytes"
	"testing"
)

// TestOnesCodingGuard checks which codings the copy of coding_ones.go serves: those of one input, whose coefficients are
// all 1, into outputs that the call clears.
func TestOnesCodingGuard(t *testing.T) {
	one, two := make([][]byte, 1), make([][]byte, 2)
	for _, test := range []struct {
		name   string
		coefs  []byte
		inputs [][]byte
		clear  bool
		want   bool
	}{
		{"ones", []byte{1, 1, 1}, one, true, true},
		{"ones that keep their outputs", []byte{1}, one, false, false},
		{"two inputs", []byte{1, 1}, two, true, false},
		{"a zero", []byte{1, 0}, one, true, false},
		{"another coefficient", []byte{2, 1}, one, true, false},
	} {
		if got := onesCoding(test.coefs, test.inputs, test.clear); got != test.want {
			t.Errorf("%s: onesCoding answered %t, want %t", test.name, got, test.want)
		}
	}
	input, output := []byte("the bytes of a shard"), bytes.Repeat([]byte{0xA5}, 20)
	codeOnes(input, [][]byte{output}, 4, 9)
	if want := "bytes"; string(output[4:9]) != want || bytes.Count(output, []byte{0xA5}) != 15 {
		t.Errorf("a copy of the range [4, 9) left %q", output)
	}
}
