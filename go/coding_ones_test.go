package reedsolomon

import (
	"bytes"
	"fmt"
	"slices"
	"strconv"
	"testing"
)

// The coding of a matrix whose every coefficient is 1 is a copy instead of a multiply; see
// coding_ones.go. These tests hold that to two things: the bytes are those the portable kernel of the
// same matrix writes, which is what the tests here check, and the calls reach that copy rather than a
// kernel, which is what TestOnesCodingRunsNoMultiplyKernel of coding_ones_kernel_test.go checks. The
// same file holds the other side, that a coding the copy does not answer runs its kernel, so that the
// boundary of the fast path is fixed by tests and not by the shape of the code.
//
// The bytes are compared with the portable kernel rather than with another codec of the package,
// because the copy sits above the kernel, in the coding call, so a second codec would take the same
// fast path and agree with the first whatever it wrote.

// onesShape is one shape and set of options, named, for the tables of the cases below.
type onesShape struct {
	// data and parity are the shard counts of the shape.
	data, parity int
	// opts are the options New takes beyond the goroutine settings of the case.
	opts []Option
	// name is the case part of the sub-test name.
	name string
}

// onesShapes are the shapes whose coding multiplies with nothing but the coefficient 1: every shape of
// one data shard, whose parity rows are the coefficient [1] and whose rebuild inverts to [1], and the
// one-parity shapes of [WithFastOneParityMatrix], whose parity row is a coefficient of one per data
// shard. The two shapes of the matrices that build that row themselves, PAR1 and Jerasure, are beside
// them, because a caller gets the same coding from those options without asking for the fast one.
var onesShapes = buildOnesShapes()

func buildOnesShapes() []onesShape {
	var out []onesShape
	for parity := 1; parity <= 8; parity++ {
		out = append(out, onesShape{
			data: 1, parity: parity,
			name: fmt.Sprintf("one-data-%dx%d", 1, parity),
		})
	}
	for _, m := range []struct {
		name string
		opt  Option
	}{
		{"par1", WithPAR1Matrix()},
		{"jerasure", WithJerasureMatrix()},
	} {
		out = append(out, onesShape{
			data: 1, parity: 4, opts: []Option{m.opt},
			name: fmt.Sprintf("%s-%dx%d", m.name, 1, 4),
		})
	}
	// The row of [WithFastOneParityMatrix] of one data shard is the coefficient [1] as well, so a codec
	// built with that option reaches the copy of one input too.
	for data := 1; data <= 15; data++ {
		out = append(out, onesShape{
			data: data, parity: 1, opts: []Option{WithFastOneParityMatrix()},
			name: fmt.Sprintf("fast-one-%dx%d", data, 1),
		})
	}
	return out
}

// copyShapes are the shapes of onesShapes whose coding is the plain copy of one shard, which is what
// [onesCoding] answers true for: one input, a coefficient of one per output, and outputs the call
// clears.
var copyShapes = buildCopyShapes()

func buildCopyShapes() []onesShape {
	var out []onesShape
	for _, sh := range onesShapes {
		if sh.data == 1 {
			out = append(out, sh)
		}
	}
	return out
}

// kernelShapes are the shapes a coding of which the copy is not the answer, where the kernel of the
// shape has to run: a matrix that is not all ones, and a matrix of ones that several inputs share.
// Several coefficients of one add every input into one output, and that coding is what the vector
// multiply-add of a kernel is the answer to. The first parity row of the PAR1 and Jerasure matrices is
// all ones and the rows under it are not, and the Cauchy matrix makes the shape of one data shard
// something other than ones.
var kernelShapes = []onesShape{
	{data: 3, parity: 1, name: "default-3x1"},
	{data: 5, parity: 1, opts: []Option{WithFastOneParityMatrix()}, name: "fast-one-5x1"},
	{data: 12, parity: 1, opts: []Option{WithFastOneParityMatrix()}, name: "fast-one-12x1"},
	{data: 15, parity: 1, opts: []Option{WithFastOneParityMatrix()}, name: "fast-one-15x1"},
	{data: 5, parity: 1, opts: []Option{WithPAR1Matrix()}, name: "par1-5x1"},
	{data: 5, parity: 1, opts: []Option{WithJerasureMatrix()}, name: "jerasure-5x1"},
	{data: 12, parity: 4, opts: []Option{WithPAR1Matrix()}, name: "par1-12x4"},
	{data: 12, parity: 4, opts: []Option{WithJerasureMatrix()}, name: "jerasure-12x4"},
	{data: 10, parity: 4, name: "default-10x4"},
	{data: 1, parity: 3, opts: []Option{WithCauchyMatrix()}, name: "cauchy-1x3"},
	{data: 1, parity: 8, opts: []Option{WithCauchyMatrix()}, name: "cauchy-1x8"},
}

// onesSizes are the shard lengths the codings are checked at: bytes below one iteration of a kernel,
// bytes around a cache line, and the shard a small core keeps in its first level cache.
var onesSizes = []int{1, 17, 63, 64, 1000, 4096}

// TestOnesCodingWritesPortableKernelBytes codes, checks, rebuilds and updates every shape whose coding
// is a copy, at every size of onesSizes and both on one goroutine and on several. The invariant it
// guards is that the bytes are those the portable kernel writes for the same matrix over the same
// shards, whether the call ran a generated kernel or not.
func TestOnesCodingWritesPortableKernelBytes(t *testing.T) {
	for _, sh := range onesShapes {
		t.Run(sh.name, func(t *testing.T) {
			for _, size := range onesSizes {
				t.Run(strconv.Itoa(size), func(t *testing.T) {
					onesCheck(t, sh, size, false)
					onesCheck(t, sh, size, true)
				})
			}
		})
	}
}

// onesCheck runs every coding call of one shape at one shard length, with the bytes of the block shared
// out over goroutines where parallel asks for it.
func onesCheck(t *testing.T, sh onesShape, size int, parallel bool) {
	t.Helper()
	opts := slices.Clone(sh.opts)
	if parallel {
		// A range is shared out only where the codec may start more than one goroutine and the bytes
		// of a call pass the byte minimum of the codec, so both are named here.
		opts = append(opts, WithMaxGoroutines(4), WithMinSplitSize(64))
	} else {
		opts = append(opts, WithMaxGoroutines(1))
	}
	rs := codecOf(t, mustNew(t, sh.data, sh.parity, opts...))
	port := codecOf(t, mustNew(t, sh.data, sh.parity,
		append(slices.Clone(opts), WithAVX2(false), WithNEON(false))...))
	rnd := &xorshift{state: uint64(size)*0x9E3779B9 + uint64(sh.data*16+sh.parity)}

	shards := block(sh.data, sh.parity, size, rnd)
	want := portableParity(rs, shards)

	// Encode fills the parity shards of a block.
	if err := rs.Encode(shards); err != nil {
		t.Fatalf("encode: %v", err)
	}
	onesCompare(t, "Encode", size, shards[sh.data:], want)

	// The same call of the codec that codes with the portable kernel writes the same bytes.
	other := make([][]byte, sh.data+sh.parity)
	copy(other, shards[:sh.data])
	for i := range other[sh.data:] {
		other[sh.data+i] = make([]byte, size)
	}
	if err := port.Encode(other); err != nil {
		t.Fatalf("encode of the portable codec: %v", err)
	}
	onesCompare(t, "Encode of the portable codec", size, other[sh.data:], want)

	// Verify answers that the parity of the block is its parity.
	ok, err := rs.Verify(shards)
	if err != nil || !ok {
		t.Fatalf("verify: %v, ok %t", err, ok)
	}

	// A rebuild of the parity shards of a block codes every one of them from the data shards again.
	dropped := cloneShards(shards)
	for i := range dropped[sh.data:] {
		dropped[sh.data+i] = nil
	}
	if err := rs.Reconstruct(dropped); err != nil {
		t.Fatalf("reconstruct the parity shards: %v", err)
	}
	onesCompare(t, "Reconstruct of the parity shards", size, dropped[sh.data:], want)

	// EncodeIdx adds the parity of one data shard at a time into zeroed parity shards.
	indexed := make([][]byte, sh.parity)
	for i := range indexed {
		indexed[i] = make([]byte, size)
	}
	for i := range sh.data {
		if err := rs.EncodeIdx(shards[i], i, indexed); err != nil {
			t.Fatalf("encodeidx of data shard %d: %v", i, err)
		}
	}
	onesCompare(t, "EncodeIdx", size, indexed, want)

	// Update takes the parity of the block from the old bytes of one data shard to the new ones. For a
	// coding of ones the new parity is the old parity with the difference of the two versions of that
	// shard added.
	changed := 0
	// Only the shard the call changed is handed to it; the rest stand in the list empty, which is how a
	// caller reports a data shard that did not change.
	newData := make([][]byte, sh.data)
	newData[changed] = rnd.bytes(size)
	diff := newData[changed]
	updated := cloneShards(shards)
	wantUpdated := make([][]byte, sh.parity)
	for o := range wantUpdated {
		wantUpdated[o] = make([]byte, size)
		for i := range wantUpdated[o] {
			wantUpdated[o][i] = want[o][i] ^ shards[changed][i] ^ diff[i]
		}
	}
	if err := rs.Update(updated, newData); err != nil {
		t.Fatalf("update: %v", err)
	}
	onesCompare(t, "Update", size, updated[sh.data:], wantUpdated)

	// The rebuild of the single data shard of a shape codes it from one parity shard, which is the copy
	// the parity of that shape is.
	if sh.data == 1 {
		rebuilt := cloneShards(shards)
		rebuilt[0] = nil
		if err := rs.ReconstructData(rebuilt); err != nil {
			t.Fatalf("reconstruct the data shard: %v", err)
		}
		if !bytes.Equal(rebuilt[0], shards[0]) {
			t.Fatalf("ReconstructData of %dx%d: the data shard is not what the block held", sh.data, sh.parity)
		}
	}
}

// portableParity returns the parity shards the portable kernel of the codec writes for the data shards
// of shards: the multiply of the parity rows of the codec, byte by byte through the table of each
// coefficient.
func portableParity(rs *reedSolomon, shards [][]byte) [][]byte {
	size := len(shards[0])
	out := make([][]byte, rs.parityShards)
	for i := range out {
		out[i] = make([]byte, size)
	}
	tableKernel{}.code(rs.parityCoefs, shards[:rs.dataShards], out, 0, size, true)
	return out
}

// onesCompare compares the bytes of every shard of got with the shard of want at the same index and
// fails the test on the first byte that differs.
func onesCompare(t *testing.T, what string, size int, got, want [][]byte) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d shards came back, want %d", what, len(got), len(want))
	}
	for i := range got {
		if got[i] == nil {
			t.Fatalf("%s: shard %d came back empty", what, i)
		}
		if len(got[i]) != size {
			t.Fatalf("%s: shard %d holds %d bytes, want %d", what, i, len(got[i]), size)
		}
		if !bytes.Equal(got[i], want[i]) {
			t.Fatalf("%s: shard %d differs from the portable kernel at byte %d",
				what, i, firstDiff(got[i], want[i]))
		}
	}
}

// TestOnesCodingGuard checks the answer [onesCoding] gives for every shape of coefficients, input and
// output that the fast path is bounded by, and the range a coding of ones keeps itself to.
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

	// A coding of ones writes no byte outside the range and stops where the shorter of the input and
	// the output it copies stops, which is where the portable kernel stops.
	input := make([]byte, 32)
	rnd := &xorshift{state: 0xC0FFEE}
	for i := range input {
		input[i] = byte(rnd.nextU64())
	}
	output := make([]byte, 32)
	for i := range output {
		output[i] = 0xA5
	}
	codeOnes([][]byte{input}, [][]byte{output}, 4, 12)
	if !bytes.Equal(output[4:12], input[4:12]) {
		t.Errorf("the range of the copy holds %v, want %v", output[4:12], input[4:12])
	}
	for i, b := range output {
		if (i < 4 || i >= 12) && b != 0xA5 {
			t.Fatalf("byte %d of the output changed outside the range of the call", i)
		}
	}
	// An input shorter than the output copies only the bytes the two of them share, which is where the
	// portable kernel stops too.
	short := make([]byte, 6)
	for i := range short {
		short[i] = byte(rnd.nextU64())
	}
	for i := range output {
		output[i] = 0xA5
	}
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
