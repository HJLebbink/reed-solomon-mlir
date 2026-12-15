package reedsolomon

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"runtime"
	"slices"
	"testing"
)

// Property tests of the codec: what must hold for every shape, size and lost shard set, whatever
// the bytes are. The vectors of vectors_test.go pin the exact bytes; these tests cover the round
// trips and the errors that go with them.

// shapes lists the shapes the property tests run over.
var shapes = [][2]int{
	{1, 1},
	{1, 4},
	{2, 1},
	{3, 2},
	{4, 4},
	{5, 3},
	{6, 2},
	{7, 6},
	{8, 4},
	{10, 3},
	{12, 10},
	{17, 3},
}

// sizes lists the shard sizes the property tests run over.
var sizes = []int{1, 63, 64, 4096}

// xorshift is xorshift64star, which fills the blocks of these tests with bytes that never change.
// The generator of vectors_test.go has to agree with the reference codec, and this one only has to
// be reproducible.
type xorshift struct {
	state uint64
}

func (r *xorshift) nextU64() uint64 {
	r.state ^= r.state >> 12
	r.state ^= r.state << 25
	r.state ^= r.state >> 27
	return r.state * 0x2545F4914F6CDD1D
}

// bytes draws n bytes, one byte per draw.
func (r *xorshift) bytes(n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte(r.nextU64())
	}
	return out
}

// block builds the shard list of a block: the data shards filled by r, the parity shards empty and
// ready for Encode.
func block(data, parity, size int, r *xorshift) [][]byte {
	shards := make([][]byte, 0, data+parity)
	for i := 0; i < data; i++ {
		shards = append(shards, r.bytes(size))
	}
	for i := 0; i < parity; i++ {
		shards = append(shards, make([]byte, size))
	}
	return shards
}

// cloneShards is a deep copy of a shard list, so that a reconstruction can empty shards without
// touching the original.
func cloneShards(shards [][]byte) [][]byte {
	out := make([][]byte, len(shards))
	for i, shard := range shards {
		if shard == nil {
			continue
		}
		out[i] = slices.Clone(shard)
	}
	return out
}

// mustNew builds an encoder or ends the test.
func mustNew(t testing.TB, dataShards, parityShards int, opts ...Option) Encoder {
	t.Helper()
	rs, err := New(dataShards, parityShards, opts...)
	if err != nil {
		t.Fatalf("the shape %dx%d does not build: %v", dataShards, parityShards, err)
	}
	return rs
}

// codecOf returns the concrete codec behind an Encoder, which carries the length a split buffer
// needs and the fields that the two interfaces do not name.
func codecOf(t testing.TB, rs Encoder) *reedSolomon {
	t.Helper()
	c, ok := rs.(*reedSolomon)
	if !ok {
		t.Fatal("New did not return the codec")
	}
	return c
}

// optionsFor picks the Cauchy option when the test runs that matrix kind.
func optionsFor(cauchy bool) []Option {
	if cauchy {
		return []Option{WithCauchyMatrix()}
	}
	return nil
}

// shardName says the shape, size, matrix kind and lost set of a case in a failure message.
func shardName(data, parity, size int, cauchy bool, lost []int) string {
	kind := "vandermonde"
	if cauchy {
		kind = "cauchy"
	}
	return fmt.Sprintf("%dx%d %s size %d lost %v", data, parity, kind, size, lost)
}

// TestEncodeThenLoseShardsThenReconstructGivesTheOriginal rebuilds a block that lost shards. One
// shard of the block goes missing at a time, then a random set of parity shards, and finally
// parity + 1 shards, which no shape can recover. Every shard that comes back has to hold the
// bytes the block started with.
func TestEncodeThenLoseShardsThenReconstructGivesTheOriginal(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		for _, size := range sizes {
			for _, cauchy := range []bool{false, true} {
				rs := mustNew(t, data, parity, optionsFor(cauchy)...)
				r := &xorshift{0x9E3779B97F4A7C15 ^ uint64(size*131+data*17+parity)}
				original := block(data, parity, size, r)
				if err := rs.Encode(original); err != nil {
					t.Fatalf("%s: the block does not encode: %v", shardName(data, parity, size, cauchy, nil), err)
				}
				total := data + parity

				// One lost shard at a time, which covers a data shard and a parity shard of
				// every shape, and needs nothing but the shards the block still has.
				for lostIndex := 0; lostIndex < total; lostIndex++ {
					missing := cloneShards(original)
					missing[lostIndex] = nil
					if err := rs.Reconstruct(missing); err != nil {
						t.Fatalf("%s: %v", shardName(data, parity, size, cauchy, []int{lostIndex}), err)
					}
					assertShardsBack(t, missing, original, data, parity, size, cauchy, []int{lostIndex})
				}

				// A random set of the most shards the shape can lose.
				lost := lostSet(data, parity, r, parity)
				missing := cloneShards(original)
				for _, index := range lost {
					missing[index] = nil
				}
				if err := rs.Reconstruct(missing); err != nil {
					t.Fatalf("%s: %v", shardName(data, parity, size, cauchy, lost), err)
				}
				assertShardsBack(t, missing, original, data, parity, size, cauchy, lost)
				ok, err := rs.Verify(missing)
				if err != nil || !ok {
					t.Fatalf("%s did not verify after reconstruction (err %v)", shardName(data, parity, size, cauchy, lost), err)
				}

				tooMany := lostSet(data, parity, r, parity+1)
				broken := cloneShards(original)
				for _, index := range tooMany {
					broken[index] = nil
				}
				// A block that lost every shard holds no byte to work on, which the size check of
				// the call reports before it counts the shards.
				wantErr := error(ErrTooFewShards)
				if len(tooMany) == total {
					wantErr = ErrShardNoData
				}
				if err := rs.Reconstruct(broken); !errors.Is(err, wantErr) {
					t.Fatalf("%s recovered, which is more shards than the shape can lose (err %v, want %v)",
						shardName(data, parity, size, cauchy, tooMany), err, wantErr)
				}
			}
		}
	}
}

// lostSet is count different shard indices of a block of data + parity shards, drawn by r.
func lostSet(data, parity int, r *xorshift, count int) []int {
	total := data + parity
	if count > total {
		count = total
	}
	lost := make([]int, 0, count)
	for len(lost) < count {
		candidate := int(r.nextU64() % uint64(total))
		if !slices.Contains(lost, candidate) {
			lost = append(lost, candidate)
		}
	}
	return lost
}

// assertShardsBack checks that every shard of a reconstruction is there and holds the bytes the
// block started with.
func assertShardsBack(t testing.TB, missing, original [][]byte, data, parity, size int, cauchy bool, lost []int) {
	t.Helper()
	for index, shard := range missing {
		if shard == nil {
			t.Fatalf("%s: shard %d stayed missing", shardName(data, parity, size, cauchy, lost), index)
		}
		if len(shard) != size {
			t.Fatalf("%s: shard %d has the wrong length", shardName(data, parity, size, cauchy, lost), index)
		}
		if !bytes.Equal(shard, original[index]) {
			t.Fatalf("%s: shard %d is not what the block held", shardName(data, parity, size, cauchy, lost), index)
		}
	}
}

// TestEncodeThenLoseParityShardsThenReconstructGivesTheOriginal encodes a block, loses exactly
// parity shards, and requires the data shards back. Losing that many shards is the most a shape
// can take.
func TestEncodeThenLoseParityShardsThenReconstructGivesTheOriginal(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		for _, size := range sizes {
			rs := mustNew(t, data, parity)
			r := &xorshift{0x2545F4914F6CDD1D ^ uint64(size*31+data*7+parity)}
			original := block(data, parity, size, r)
			shards := cloneShards(original)
			if err := rs.Encode(shards); err != nil {
				t.Fatalf("%dx%d size %d: encode: %v", data, parity, size, err)
			}
			for index := data; index < data+parity; index++ {
				shards[index] = nil
			}
			if err := rs.Reconstruct(shards); err != nil {
				t.Fatalf("%dx%d size %d: reconstruct: %v", data, parity, size, err)
			}
			for index := 0; index < data; index++ {
				if !bytes.Equal(shards[index], original[index]) {
					t.Fatalf("%dx%d size %d changed data shard %d", data, parity, size, index)
				}
			}
			for index := data; index < data+parity; index++ {
				if len(shards[index]) != size {
					t.Fatalf("%dx%d size %d did not rebuild parity shard %d", data, parity, size, index)
				}
			}
		}
	}
}

// TestVerifyIsFalseAfterAFlippedByte encodes a block and flips one byte at a time, in a data shard
// and in a parity shard. Verify has to refuse every block that is not its own.
func TestVerifyIsFalseAfterAFlippedByte(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		for _, size := range sizes {
			rs := mustNew(t, data, parity)
			r := &xorshift{0x123456789ABCDEF0 ^ uint64(size*7+data+parity*13)}
			shards := block(data, parity, size, r)
			if err := rs.Encode(shards); err != nil {
				t.Fatalf("%dx%d size %d: encode: %v", data, parity, size, err)
			}
			ok, err := rs.Verify(shards)
			if err != nil || !ok {
				t.Fatalf("%dx%d size %d refused its own block (err %v)", data, parity, size, err)
			}
			for index := 0; index < data+parity; index++ {
				shards[index][size-1] ^= 1
				ok, err := rs.Verify(shards)
				if err != nil || ok {
					t.Fatalf("%dx%d size %d accepted a block with byte %d of shard %d flipped (err %v)",
						data, parity, size, size, index, err)
				}
				shards[index][size-1] ^= 1
				ok, err = rs.Verify(shards)
				if err != nil || !ok {
					t.Fatalf("%dx%d size %d refused the block after the byte was put back (err %v)", data, parity, size, err)
				}
			}
		}
	}
}

// TestReconstructDataFillsTheDataShardsOnly checks that ReconstructData brings the data shards
// back and leaves the missing parity shards empty.
func TestReconstructDataFillsTheDataShardsOnly(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		rs := mustNew(t, data, parity)
		size := 512
		r := &xorshift{0xFACEB00C ^ uint64(data*256+parity)}
		original := block(data, parity, size, r)
		shards := cloneShards(original)
		if err := rs.Encode(shards); err != nil {
			t.Fatalf("%dx%d: encode: %v", data, parity, err)
		}
		// One data shard and one parity shard, which any shape of this list can recover. A
		// shape with one parity shard only loses that shard.
		lost := []int{data}
		if parity > 1 {
			lost = append(lost, 0)
		}
		for _, index := range lost {
			shards[index] = nil
		}
		if err := rs.ReconstructData(shards); err != nil {
			t.Fatalf("%dx%d lost %v: %v", data, parity, lost, err)
		}
		for index := 0; index < data; index++ {
			if !bytes.Equal(shards[index], original[index]) {
				t.Fatalf("%dx%d did not rebuild data shard %d", data, parity, index)
			}
		}
		for _, index := range lost {
			if index < data {
				continue
			}
			if len(shards[index]) != 0 {
				t.Fatalf("%dx%d rebuilt the missing parity shard %d, which ReconstructData leaves empty", data, parity, index)
			}
		}
	}
}

// TestSplitKeepsTheBlockInTheBufferItIsGiven checks the layout of Split where the capacity of the
// buffer reaches past the block. Every shard of the shape is a view into the buffer the caller gave,
// the parity shards included. The shards follow each other in that buffer. The call writes no byte
// outside the shards.
func TestSplitKeepsTheBlockInTheBufferItIsGiven(t *testing.T) {
	type splitCase struct {
		data, parity, blockLen int
	}
	for _, c := range []splitCase{{8, 4, 1 << 20}, {12, 4, 1 << 20}, {5, 3, 10000}} {
		data, parity, blockLen := c.data, c.parity, c.blockLen
		rs := mustNew(t, data, parity)
		r := &xorshift{0xB10C ^ uint64(data*256+parity)}
		payload := r.bytes(blockLen)

		per := perShard(blockLen, data)
		buf := make([]byte, (data+parity)*per)
		copy(buf, payload)
		before := append([]byte(nil), buf...)

		shards, err := rs.Split(buf[:blockLen])
		if err != nil {
			t.Fatalf("%dx%d block %d: split: %v", data, parity, blockLen, err)
		}
		if len(shards) != data+parity {
			t.Fatalf("%dx%d shard count %d", data, parity, len(shards))
		}
		for _, shard := range shards {
			if len(shard) != per {
				t.Fatalf("%dx%d shard length %d", data, parity, len(shard))
			}
		}
		// Mark every shard with its own byte, so that the buffer shows where each one really is.
		for index, shard := range shards {
			marker := byte(0x10 + index)
			if &shard[0] != &buf[index*per] {
				t.Fatalf("%dx%d block %d: shard %d is not the buffer at its offset", data, parity, blockLen, index)
			}
			for i := range shard {
				shard[i] = marker
			}
		}

		// Every byte of the buffer carries the mark of the shard that covers it. The shards of the
		// shape cover the whole buffer, because the buffer holds exactly blockRoom bytes.
		expect := append([]byte(nil), before...)
		for index := range shards {
			marker := byte(0x10 + index)
			for i := index * per; i < (index+1)*per; i++ {
				if buf[i] != marker {
					t.Fatalf("%dx%d block %d: shard %d is not where its offset says", data, parity, blockLen, index)
				}
				expect[i] = marker
			}
		}
		if !bytes.Equal(buf, expect) {
			t.Fatalf("%dx%d block %d wrote outside its shards", data, parity, blockLen)
		}
	}
}

// blockRoom is the room a buffer needs to hold a block of blockLen bytes and every shard of the shape
// behind it. A buffer of that room lets Split take all its shards from the caller's memory.
func blockRoom(data, parity, blockLen int) int {
	return (data + parity) * perShard(blockLen, data)
}

// TestSplitZeroesTheTailAndEncodeKeepsTheDataShards checks three claims about a block that is short of
// a full last data shard. The bytes the block is short by are zeroed. Every parity shard starts empty.
// Encode leaves the data shards alone.
func TestSplitZeroesTheTailAndEncodeKeepsTheDataShards(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		blockLen := data*300 + 1
		rs := mustNew(t, data, parity)
		r := &xorshift{0x0DD1 ^ uint64(data*256+parity)}
		payload := r.bytes(blockLen)

		buf := make([]byte, blockRoom(data, parity, blockLen))
		for i := range buf {
			buf[i] = 0xA5
		}
		copy(buf, payload)
		per := perShard(blockLen, data)
		shards, err := rs.Split(buf[:blockLen])
		if err != nil {
			t.Fatalf("%dx%d: split: %v", data, parity, err)
		}
		if len(shards) != data+parity {
			t.Fatalf("%dx%d shard count %d", data, parity, len(shards))
		}
		dataShards := make([][]byte, data)
		for i := 0; i < data; i++ {
			dataShards[i] = append([]byte(nil), shards[i]...)
		}
		for i := data; i < data+parity; i++ {
			for _, b := range shards[i] {
				if b != 0 {
					t.Fatalf("%dx%d handed out a parity shard that is not zeroed", data, parity)
				}
			}
		}

		if err := rs.Encode(shards); err != nil {
			t.Fatalf("%dx%d: encode: %v", data, parity, err)
		}
		for index := 0; index < data; index++ {
			if !bytes.Equal(shards[index], dataShards[index]) {
				t.Fatalf("%dx%d changed data shard %d while encoding", data, parity, index)
			}
		}
		// The views are the buffer, in the order of the layout.
		for index := 0; index < data; index++ {
			if !bytes.Equal(shards[index], buf[index*per:index*per+per]) {
				t.Fatalf("%dx%d data shard %d is not the buffer at its offset", data, parity, index)
			}
		}
		for _, b := range buf[blockLen : data*per] {
			if b != 0 {
				t.Fatalf("%dx%d did not zero the bytes its last data shard is short of the block", data, parity)
			}
		}
	}
}

// TestJoinReturnsTheBlockAndReportsShortInput checks how Join returns a block and how it reports short
// input. Join writes the data shards back in order. Join stops inside the shard that carries the last
// bytes of the block. Join names what is missing when it cannot write the bytes it was asked for.
func TestJoinReturnsTheBlockAndReportsShortInput(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		blockLen := data*129 + 7
		rs := mustNew(t, data, parity)
		r := &xorshift{0x1010 ^ uint64(data*256+parity)}
		payload := r.bytes(blockLen)

		buf := make([]byte, blockRoom(data, parity, blockLen))
		copy(buf, payload)
		shards, err := rs.Split(buf[:blockLen])
		if err != nil {
			t.Fatalf("%dx%d: split: %v", data, parity, err)
		}

		joined, err := joinTo(t, rs, shards, blockLen)
		if err != nil || !bytes.Equal(joined, payload) {
			t.Fatalf("%dx%d did not join back (err %v)", data, parity, err)
		}

		// The call may ask for fewer bytes than the block holds, and stops inside a shard.
		half := blockLen / 2
		joined, err = joinTo(t, rs, shards, half)
		if err != nil || !bytes.Equal(joined, payload[:half]) {
			t.Fatalf("%dx%d: a join of %d bytes wrote the wrong bytes (err %v)", data, parity, half, err)
		}

		// Fewer shards than the shape has data shards is too few.
		if err := rs.Join(io.Discard, shards[:data-1], blockLen); !errors.Is(err, ErrTooFewShards) {
			t.Fatalf("%dx%d: fewer shards than the shape (err %v)", data, parity, err)
		}
		// A data shard the reader lost holds nothing at all, which is what ReconstructData is for.
		gone := cloneShards(shards)
		gone[0] = nil
		if err := rs.Join(io.Discard, gone, blockLen); !errors.Is(err, ErrReconstructRequired) {
			t.Fatalf("%dx%d: a data shard the reader lost (err %v)", data, parity, err)
		}
		// A data shard that is there but holds no byte adds nothing, so the block stays short.
		empty := cloneShards(shards)
		empty[0] = []byte{}
		if err := rs.Join(io.Discard, empty, blockLen); !errors.Is(err, ErrShortData) {
			t.Fatalf("%dx%d: a data shard without a byte (err %v)", data, parity, err)
		}
		// More bytes than the data shards hold between them is short data. The shards are each one
		// length, and the block ends inside the last of them, so the room they add up to is more
		// than the block itself holds.
		if err := rs.Join(io.Discard, shards, len(shards[0])*data+1); !errors.Is(err, ErrShortData) {
			t.Fatalf("%dx%d: more bytes than the shards hold (err %v)", data, parity, err)
		}
		// The error of the writer on the write it could not take is the error of the call.
		if err := rs.Join(&failWriter{keeps: half, err: errWriter}, shards, blockLen); !errors.Is(err, errWriter) {
			t.Fatalf("%dx%d: the error of the writer did not reach the caller (err %v)", data, parity, err)
		}
	}
}

// joinTo hands Join a buffer as its writer and returns the bytes that buffer collected.
func joinTo(t testing.TB, rs Encoder, shards [][]byte, outSize int) ([]byte, error) {
	t.Helper()
	var out bytes.Buffer
	err := rs.Join(&out, shards, outSize)
	return out.Bytes(), err
}

// errWriter is the error that failWriter reports for a write it does not take.
var errWriter = errors.New("the writer took back the shard")

// failWriter is a writer that takes keeps bytes in all and reports errWriter for the rest.
type failWriter struct {
	keeps int
	err   error
}

func (w *failWriter) Write(p []byte) (int, error) {
	if w.keeps >= len(p) {
		w.keeps -= len(p)
		return len(p), nil
	}
	n := w.keeps
	w.keeps = 0
	return n, w.err
}

// TestCallsReportAShardListThatDoesNotFit checks that the checks of a call refuse a shard list
// that does not fit the shape.
func TestCallsReportAShardListThatDoesNotFit(t *testing.T) {
	rs := mustNew(t, 4, 2)

	tooFew := make([][]byte, 5)
	for i := range tooFew {
		tooFew[i] = make([]byte, 64)
	}
	if err := rs.Encode(tooFew); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("five shards for a 4x2 shape (err %v)", err)
	}

	uneven := [][]byte{
		make([]byte, 64),
		make([]byte, 64),
		make([]byte, 64),
		make([]byte, 65),
		make([]byte, 64),
		make([]byte, 64),
	}
	if err := rs.Encode(uneven); !errors.Is(err, ErrShardSize) {
		t.Fatalf("one shard of another length (err %v)", err)
	}

	empty := make([][]byte, 6)
	for i := range empty {
		empty[i] = []byte{}
	}
	if err := rs.Encode(empty); !errors.Is(err, ErrShardNoData) {
		t.Fatalf("no shard holds a byte (err %v)", err)
	}
	if _, err := rs.Verify(empty); !errors.Is(err, ErrShardNoData) {
		t.Fatalf("a verify of nothing (err %v)", err)
	}

	// A reconstruct of shards that all hold nothing has no block to work on, which the size check of
	// the call reports before it counts the shards.
	missing := make([][]byte, 6)
	if err := rs.Reconstruct(missing); !errors.Is(err, ErrShardNoData) {
		t.Fatalf("a reconstruct of nothing (err %v)", err)
	}

	// A shard of another length is the size error, even where the count would not be enough.
	unevenMissing := make([][]byte, 6)
	for i := range unevenMissing {
		unevenMissing[i] = bytes.Repeat([]byte{7}, 32)
	}
	unevenMissing[1] = nil
	unevenMissing[2] = nil
	unevenMissing[3] = bytes.Repeat([]byte{7}, 33)
	if err := rs.Reconstruct(unevenMissing); !errors.Is(err, ErrShardSize) {
		t.Fatalf("a reconstruct where a shard has another length (err %v)", err)
	}

	// Four of six shards are enough for a 4x2 shape, three are not.
	shards := make([][]byte, 6)
	for i := range shards {
		shards[i] = bytes.Repeat([]byte{7}, 32)
	}
	shards[0] = nil
	shards[1] = nil
	shards[2] = nil
	if err := rs.Reconstruct(shards); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("three of six shards for a 4x2 shape (err %v)", err)
	}

	// A block shorter than a shard still fills the shards it has bytes for. The parity shards behind
	// them come from memory that Split allocated, because the caller's buffer holds no room for them.
	blockLen := 4*32 + 1
	short, err := rs.Split(bytes.Repeat([]byte{9}, blockLen))
	if err != nil {
		t.Fatalf("a block of %d bytes: %v", blockLen, err)
	}
	if len(short) != 6 {
		t.Fatalf("a 4x2 shape gave %d shards", len(short))
	}
	for index, shard := range short {
		if len(shard) != 33 {
			t.Fatalf("shard %d holds %d bytes, the block needs 33", index, len(shard))
		}
	}
	// The first three shards are views into the caller's buffer. The fourth shard holds the last bytes
	// of the block in the memory Split allocated for it, followed by the zeros that fill the shard up.
	for index := 0; index < 3; index++ {
		if !bytes.Equal(short[index], bytes.Repeat([]byte{9}, 33)) {
			t.Fatalf("shard %d does not hold the bytes of the block", index)
		}
	}
	tail := append(bytes.Repeat([]byte{9}, 30), 0, 0, 0)
	if !bytes.Equal(short[3], tail) {
		t.Fatalf("shard 3 does not hold the last bytes of the block followed by zeros")
	}
	if _, err := rs.Split(nil); !errors.Is(err, ErrShortData) {
		t.Fatalf("a split of nothing (err %v)", err)
	}
	if _, err := rs.Split([]byte{}); !errors.Is(err, ErrShortData) {
		t.Fatalf("a split of an empty block (err %v)", err)
	}
}

// TestNewRefusesTheShapesTheFieldCannotHold checks the shapes that the shard count of the field decides.
// The constructor refuses the shapes no field of the package holds. The codec of GF(2^16) takes the
// shapes above the 256 where the field of eight bits ends. The codec that New builds for a shape reads
// that shape back.
func TestNewRefusesTheShapesTheFieldCannotHold(t *testing.T) {
	for _, shape := range [][2]int{{0, 1}, {0, 3}, {-1, 2}, {5, -1}, {0, 0}} {
		if _, err := New(shape[0], shape[1]); !errors.Is(err, ErrInvShardNum) {
			t.Fatalf("the shape %dx%d (err %v)", shape[0], shape[1], err)
		}
		if _, err := New(shape[0], shape[1], WithCauchyMatrix()); !errors.Is(err, ErrInvShardNum) {
			t.Fatalf("the shape %dx%d with the Cauchy matrix (err %v)", shape[0], shape[1], err)
		}
	}
	for _, shape := range [][2]int{{math.MaxInt, 1}, {math.MaxInt/2 + 1, math.MaxInt/2 + 1},
		{65536, 1}, {32768, 32769}} {
		if _, err := New(shape[0], shape[1]); !errors.Is(err, ErrMaxShardNum) {
			t.Fatalf("the shape %dx%d (err %v)", shape[0], shape[1], err)
		}
	}
	// The matrix codec cannot reach past the 256 shards of the field of eight bits. The codec of
	// GF(2^16) codes the shape of 257 shards. That codec reads its shape back, and it asks that a
	// shard be a whole count of the 64 byte units its transform deals in.
	wide, err := New(200, 57)
	if err != nil {
		t.Fatalf("the codec of GF(2^16) refuses the shape of 257 shards: %v", err)
	}
	if ext, ok := wide.(Extensions); !ok {
		t.Fatal("the codec of 257 shards does not name its shape")
	} else if ext.TotalShards() != 257 || ext.ShardSizeMultiple() != shardUnit16 {
		t.Fatalf("the codec of 257 shards reads %d shards with a multiple of %d",
			ext.TotalShards(), ext.ShardSizeMultiple())
	}
	// A shape without a parity shard has nothing to code, so the codec that the count alone chose has
	// nothing to answer with.
	if _, err := New(257, 0); !errors.Is(err, ErrInvShardNum) {
		t.Fatalf("the shape of 257 shards without a parity shard (err %v)", err)
	}
	rs, err := New(200, 56)
	if err != nil {
		t.Fatalf("256 shards fill the field: %v", err)
	}
	concrete := codecOf(t, rs)
	if concrete.TotalShards() != 256 || concrete.DataShards() != 200 || concrete.ParityShards() != 56 {
		t.Fatalf("the shape of 256 shards reads wrong: %dx%d", concrete.DataShards(), concrete.ParityShards())
	}
	if concrete.ShardSizeMultiple() != 1 {
		t.Fatalf("the codec limits a shard length to a multiple of %d", concrete.ShardSizeMultiple())
	}
	// The widest shape the field holds has no row of a dispatch table. The shape runs the groups of the
	// kernel pairs of a table where one of them serves the CPU. The shape runs the portable kernel
	// where no table serves the CPU. The tests of the dispatch pin each table in turn and check the
	// choice.
	if name := concrete.kern.name(); name != "table" && name != "groups of 200x56" {
		t.Fatalf("the widest shape runs the kernel %q", name)
	}

	// A shape with no parity shard encodes nothing and verifies a block of its own size.
	rs = mustNew(t, 3, 0)
	shards := [][]byte{make([]byte, 16), make([]byte, 16), make([]byte, 16)}
	if err := rs.Encode(shards); err != nil {
		t.Fatalf("a shape with no parity shard: %v", err)
	}
	ok, err := rs.Verify(shards)
	if err != nil || !ok {
		t.Fatalf("a shape without a parity shard refused its own block (err %v)", err)
	}

	// The two matrices of a shape differ, which is what the option asks for, and both leave the data
	// shards alone, which is what their identity on top stands for.
	van := codecOf(t, mustNew(t, 5, 3))
	cau := codecOf(t, mustNew(t, 5, 3, WithCauchyMatrix()))
	if bytes.Equal(van.m[5], cau.m[5]) {
		t.Fatal("the Cauchy matrix is the default matrix")
	}
	for index := 0; index < 5; index++ {
		if van.m[index][index] != 1 {
			t.Fatalf("the data row %d of the default matrix is not the identity row", index)
		}
		if cau.m[index][index] != 1 {
			t.Fatalf("the data row %d of the Cauchy matrix is not the identity row", index)
		}
	}
}

// TestGoroutineCodingMatchesTheSingleGoroutineCoding encodes, verifies and rebuilds the same block
// through an encoder that spreads a call over goroutines and one that does not. The bytes have to
// agree, which is what lets the generated kernels share this threading.
func TestGoroutineCodingMatchesTheSingleGoroutineCoding(t *testing.T) {
	if runtime.NumCPU() < 2 {
		t.Skip("the test needs two cores to spread a call")
	}
	size := 64 * 1024
	for _, sp := range [][2]int{{4, 2}, {8, 4}, {12, 4}} {
		data, parity := sp[0], sp[1]
		plain := mustNew(t, data, parity, WithMaxGoroutines(1))
		spread := mustNew(t, data, parity, WithMaxGoroutines(8))
		if _, split := codecOf(t, spread).splitRange(size); !split {
			t.Fatalf("%dx%d does not spread a call of %d-byte shards", data, parity, size)
		}
		r := &xorshift{0x5EED ^ uint64(data*256+parity)}
		original := block(data, parity, size, r)
		base := cloneShards(original)
		if err := plain.Encode(base); err != nil {
			t.Fatalf("%dx%d: encode: %v", data, parity, err)
		}
		fast := cloneShards(original)
		if err := spread.Encode(fast); err != nil {
			t.Fatalf("%dx%d: spread encode: %v", data, parity, err)
		}
		for index := range base {
			if !bytes.Equal(base[index], fast[index]) {
				t.Fatalf("%dx%d: shard %d differs between the one-goroutine and the spread encode", data, parity, index)
			}
		}
		ok, err := spread.Verify(fast)
		if err != nil || !ok {
			t.Fatalf("%dx%d: the spread encoder refused its own block (err %v)", data, parity, err)
		}

		// A rebuild through several goroutines has to give the same block back.
		for _, index := range []int{0, data + parity - 1} {
			fast[index] = nil
		}
		if err := spread.Reconstruct(fast); err != nil {
			t.Fatalf("%dx%d: spread reconstruct: %v", data, parity, err)
		}
		for index := range base {
			if !bytes.Equal(base[index], fast[index]) {
				t.Fatalf("%dx%d: shard %d differs after a spread reconstruct of %d and %d", data, parity, index, 0, data+parity-1)
			}
		}
	}
}
