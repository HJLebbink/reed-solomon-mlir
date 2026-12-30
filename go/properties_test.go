package reedsolomon

import (
	"bytes"
	"errors"
	"fmt"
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
// The generator of the record files has to agree with their writers, and this one only has to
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

// codedBlock is a block whose data shards are drawn from seed and whose parity shards enc wrote. The
// seed must not be 0.
func codedBlock(t testing.TB, enc Encoder, data, parity, size int, seed uint64) [][]byte {
	t.Helper()
	shards := block(data, parity, size, &xorshift{seed})
	if err := enc.Encode(shards); err != nil {
		t.Fatalf("%dx%d size %d: the block does not encode: %v", data, parity, size, err)
	}
	return shards
}

// rebuildDiffers rebuilds a copy of a coded block without the shards that lost names. It answers how the
// result differs from the block, or the empty string where every shard holds the bytes of the block.
func rebuildDiffers(enc Encoder, coded [][]byte, lost ...int) string {
	shards := cloneShards(coded)
	for _, index := range lost {
		shards[index] = nil
	}
	if err := enc.Reconstruct(shards); err != nil {
		return fmt.Sprintf("the rebuild of %v: %v", lost, err)
	}
	for i := range coded {
		if !bytes.Equal(shards[i], coded[i]) {
			return fmt.Sprintf("the rebuild of %v leaves shard %d with other bytes from byte %d on",
				lost, i, firstDiff(shards[i], coded[i]))
		}
	}
	return ""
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

// TestEncodeThenLoseShardsThenReconstructGivesTheOriginal rebuilds a block that lost shards. One
// shard of the block goes missing at a time, then every parity shard, then a random set of as many
// shards as the shape has parity shards, and finally parity + 1 shards, which no shape can recover. Every
// shard that comes back has to hold the bytes the block started with.
func TestEncodeThenLoseShardsThenReconstructGivesTheOriginal(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		total := data + parity
		for _, size := range sizes {
			for name, opts := range map[string][]Option{"vandermonde": nil, "cauchy": {WithCauchyMatrix()}} {
				where := fmt.Sprintf("%dx%d %s size %d", data, parity, name, size)
				rs := mustNew(t, data, parity, opts...)
				original := codedBlock(t, rs, data, parity, size, 0x9E3779B97F4A7C15^uint64(size*131+data*17+parity))
				if ok, err := rs.Verify(original); err != nil || !ok {
					t.Fatalf("%s: the block does not verify (err %v)", where, err)
				}
				r := &splitmix{state: uint64(size*131 + data*17 + parity)}
				cases := [][]int{r.distinct(parity, total)}
				var allParity []int
				for index := range total {
					cases = append(cases, []int{index})
					if index >= data {
						allParity = append(allParity, index)
					}
				}
				for _, lost := range append(cases, allParity) {
					if why := rebuildDiffers(rs, original, lost...); why != "" {
						t.Fatalf("%s: %s", where, why)
					}
				}

				tooMany := r.distinct(parity+1, total)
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
					t.Fatalf("%s lost %v recovered, which is more shards than the shape can lose (err %v, want %v)",
						where, tooMany, err, wantErr)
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
			shards := codedBlock(t, rs, data, parity, size, 0x123456789ABCDEF0^uint64(size*7+data+parity*13))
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
		seed := 0x5EED ^ uint64(data*256+parity)
		base := codedBlock(t, plain, data, parity, size, seed)
		fast := codedBlock(t, spread, data, parity, size, seed)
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
		if why := rebuildDiffers(spread, base, 0, data+parity-1); why != "" {
			t.Fatalf("%dx%d: spread: %s", data, parity, why)
		}
	}
}

// recordPreview shows the head of a run of bytes in a failure message: at most 16 bytes as hex, and
// the length of the run where it is longer.
func recordPreview(p []byte) string {
	keep := min(len(p), 16)
	if len(p) > keep {
		return fmt.Sprintf("%x.. (%d bytes)", p[:keep], len(p))
	}
	return fmt.Sprintf("%x", p)
}
