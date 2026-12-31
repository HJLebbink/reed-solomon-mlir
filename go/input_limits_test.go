package reedsolomon

import (
	"bytes"
	"errors"
	"io"
	"math"
	"testing"
)

// TestDecodeIdxTakesMoreShardsThanItNeeds marks more shards than a rebuild needs. The spare ones must not change the
// result. In some shapes they are far more than the data shards, which is where a buffer could be too small.
func TestDecodeIdxTakesMoreShardsThanItNeeds(t *testing.T) {
	const size = 1000
	for _, shape := range [][2]int{{1, 1}, {1, 15}, {2, 10}, {2, 14}, {3, 13}, {4, 4}, {5, 20}, {12, 4}} {
		data, parity := shape[0], shape[1]
		enc := mustNew(t, data, parity)
		block := codedBlock(t, enc, data, parity, size, 0x5DEECE66D)
		for lost := 1; lost <= parity; lost++ {
			for _, first := range []int{0, data + parity - lost} {
				expect := make([]bool, data+parity)
				input := make([][]byte, data+parity)
				whole := make([][]byte, data+parity)
				steps := make([][]byte, data+parity)
				for i := range block {
					if i >= first && i < first+lost {
						whole[i], steps[i] = make([]byte, size), make([]byte, size)
						continue
					}
					expect[i], input[i] = true, block[i]
				}
				ext := enc.(Extensions)
				if err := ext.DecodeIdx(whole, expect, input); err != nil {
					t.Fatalf("%dx%d, %d lost from %d on: %v", data, parity, lost, first, err)
				}
				for i := range input {
					if input[i] == nil {
						continue
					}
					one := make([][]byte, data+parity)
					one[i] = input[i]
					if err := ext.DecodeIdx(steps, expect, one); err != nil {
						t.Fatalf("%dx%d, %d lost from %d on, shard %d alone: %v", data, parity, lost, first, i, err)
					}
				}
				for i := first; i < first+lost; i++ {
					if !bytes.Equal(whole[i], block[i]) || !bytes.Equal(steps[i], block[i]) {
						t.Fatalf("%dx%d, %d lost from %d on: shard %d came back wrong", data, parity, lost, first, i)
					}
				}
			}
		}
	}
}

// TestNegativeSizesAreRefused checks that the error comes before a writer gets a byte.
func TestNegativeSizesAreRefused(t *testing.T) {
	shards := [][]byte{{1, 2}, {3, 4}, {5, 6}, {7, 8}}
	for name, opts := range map[string][]Option{
		"matrix":     nil,
		"leopard 8":  {WithLeopardGF(true)},
		"leopard 16": {WithLeopardGF16(true)},
	} {
		enc := mustNew(t, 2, 2, opts...)
		var out bytes.Buffer
		if err := enc.Join(&out, shards, -1); !errors.Is(err, ErrInvalidInput) || out.Len() != 0 {
			t.Errorf("%s: Join of -1 bytes answers %v and wrote %d bytes", name, err, out.Len())
		}
	}
	stream, err := NewStream(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	readers := []io.Reader{bytes.NewReader(shards[0]), bytes.NewReader(shards[1])}
	if err := stream.Join(&out, readers, -1); !errors.Is(err, ErrInvalidInput) || out.Len() != 0 {
		t.Errorf("stream: Join of -1 bytes answers %v and wrote %d bytes", err, out.Len())
	}
	for _, size := range []int64{-1, -2, -1 << 62} {
		sinks := []io.Writer{&out, &out}
		if err := stream.Split(bytes.NewReader(shards[0]), sinks, size); !errors.Is(err, ErrInvalidInput) || out.Len() != 0 {
			t.Errorf("stream: Split of %d bytes answers %v and wrote %d bytes", size, err, out.Len())
		}
	}
}

// TestStreamSplitRefusesASizeNoReaderHolds uses the largest int64. Rounding it up to whole shards wraps around.
func TestStreamSplitRefusesASizeNoReaderHolds(t *testing.T) {
	stream, err := NewStream(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	sinks := []io.Writer{&out, &out}
	if err := stream.Split(bytes.NewReader([]byte{1, 2}), sinks, math.MaxInt64); !errors.Is(err, ErrShortData) || out.Len() != 0 {
		t.Errorf("Split of the largest size answers %v and wrote %d bytes", err, out.Len())
	}
}

// TestSplitWithoutParity checks a shape that has nothing to lay apart, in a buffer without spare bytes.
func TestSplitWithoutParity(t *testing.T) {
	for _, data := range []int{1, 2, 4, 16} {
		enc := mustNew(t, data, 0)
		for _, per := range []int{1, 4096, 16384, 16385, 65536, 65537} {
			for _, short := range []int{0, data - 1} {
				block := bytes.Repeat([]byte{7}, data*per-short)
				shards, err := enc.Split(block[:len(block):len(block)])
				if err != nil || len(shards) != data {
					t.Fatalf("%d data shards of %d bytes: %d shards, %v", data, per, len(shards), err)
				}
			}
		}
	}
}

// TestCallsOfAShapeWithoutParity checks the codec that has no matrix.
func TestCallsOfAShapeWithoutParity(t *testing.T) {
	enc := mustNew(t, 3, 0)
	shards := [][]byte{{1}, {2}, {3}}
	if err := enc.(Extensions).DecodeIdx(make([][]byte, 3), []bool{true, true, true}, shards); err != nil {
		t.Errorf("DecodeIdx: %v", err)
	}
	if err := enc.EncodeIdx(shards[0], 0, nil); err != nil {
		t.Errorf("EncodeIdx: %v", err)
	}
	if err := enc.Reconstruct(shards); err != nil {
		t.Errorf("Reconstruct: %v", err)
	}
	if ok, err := enc.Verify(shards); !ok || err != nil {
		t.Errorf("Verify: %v, %v", ok, err)
	}
}

// TestStreamShardsOfUnequalLength ends one reader early, at every place around the end of a round. Going on would code
// old bytes of the buffer.
func TestStreamShardsOfUnequalLength(t *testing.T) {
	const block, size = 1024, 3 * 1024
	shards := codedBlock(t, mustNew(t, 2, 1), 2, 1, size, 0x1234567)
	for _, together := range []bool{false, true} {
		stream, err := NewStream(2, 1, WithStreamBlockSize(block), WithConcurrentStreams(together))
		if err != nil {
			t.Fatal(err)
		}
		for _, cut := range []int{0, 1, 100, block - 1, block, block + 1, 2 * block, size - 1, size} {
			for bad := range shards {
				readers := make([]io.Reader, len(shards))
				for i := range shards {
					readers[i] = bytes.NewReader(shards[i])
				}
				readers[bad] = bytes.NewReader(shards[bad][:cut])
				ok, err := stream.Verify(readers)
				if whole := cut == size; ok != whole || !whole && !errors.Is(err, ErrShardSize) {
					t.Errorf("Verify with shard %d cut to %d bytes, together %v: %v, %v", bad, cut, together, ok, err)
				}
				var out bytes.Buffer
				readers = []io.Reader{bytes.NewReader(shards[0]), nil, bytes.NewReader(shards[2][:cut])}
				err = stream.Reconstruct(readers, []io.Writer{nil, &out, nil})
				if whole := cut == size; (err == nil) != whole || whole && !bytes.Equal(out.Bytes(), shards[1]) {
					t.Errorf("Reconstruct with a shard cut to %d bytes, together %v: %v", cut, together, err)
				}
			}
		}
	}
}

// TestEncodeIdxWithAHugeSplitSize checks that rounding the size up does not wrap around.
func TestEncodeIdxWithAHugeSplitSize(t *testing.T) {
	enc := mustNew(t, 8, 4, WithMinSplitSize(math.MaxInt))
	const size = 1 << 20
	want := codedBlock(t, enc, 8, 4, size, 99)
	parity := AllocAligned(4, size)
	for i := range 8 {
		if err := enc.EncodeIdx(want[i], i, parity); err != nil {
			t.Fatal(err)
		}
	}
	for i := range parity {
		if !bytes.Equal(parity[i], want[8+i]) {
			t.Fatalf("parity shard %d differs", i)
		}
	}
}

// TestJoinRefusesAnEmptyShard checks that Join does not skip an empty shard, which would shift the bytes behind it.
func TestJoinRefusesAnEmptyShard(t *testing.T) {
	enc := mustNew(t, 4, 2)
	shards, err := enc.Split([]byte("abcdefghijkl"))
	if err != nil {
		t.Fatal(err)
	}
	shards[1] = shards[1][:0]
	var out bytes.Buffer
	if err := enc.Join(&out, shards, 9); !errors.Is(err, ErrReconstructRequired) || out.Len() != 0 {
		t.Errorf("Join over a lost shard answers %v and wrote %q", err, out.String())
	}
	if err := enc.Join(&out, shards, 3); err != nil || out.String() != "abc" {
		t.Errorf("Join of the bytes in front of the lost shard answers %v and wrote %q", err, out.String())
	}
}

// TestCallsRefuseShardsOfTwoLengths protects the memory of the caller, because the kernels check no length. A merge
// that fails must change nothing, so that the caller can repeat it.
func TestCallsRefuseShardsOfTwoLengths(t *testing.T) {
	enc := mustNew(t, 4, 2)
	for _, size := range []int{31, 33} {
		odd := make([]byte, size)
		shards := AllocAligned(6, 32)
		shards[1], shards[3] = nil, odd
		if err := enc.Reconstruct(shards); !errors.Is(err, ErrShardSize) {
			t.Errorf("Reconstruct with a shard of %d bytes: %v", size, err)
		}
		if err := enc.EncodeIdx(odd, 0, AllocAligned(2, 32)); !errors.Is(err, ErrShardSize) {
			t.Errorf("EncodeIdx of a shard of %d bytes: %v", size, err)
		}
		if err := enc.Update(AllocAligned(6, 32), [][]byte{nil, odd, nil, nil}); !errors.Is(err, ErrShardSize) {
			t.Errorf("Update with a shard of %d bytes: %v", size, err)
		}
		dst, input := AllocAligned(6, 32), AllocAligned(6, 32)
		input[0][0], input[1] = 1, odd
		if err := enc.(Extensions).DecodeIdx(dst, nil, input); !errors.Is(err, ErrInvalidShardSize) || dst[0][0] != 0 {
			t.Errorf("a merge with a shard of %d bytes: %v, and the first pair holds %d", size, err, dst[0][0])
		}
	}
	// The list has neither an entry per shard nor one per data shard.
	if err := enc.ReconstructSome(AllocAligned(6, 32), make([]bool, 5)); !errors.Is(err, ErrInvalidInput) {
		t.Errorf("ReconstructSome with a list of 5 entries: %v", err)
	}
	// An empty parity shard has no room for the parity.
	for _, opt := range []Option{WithLeopardGF(true), WithLeopardGF16(true)} {
		shards := AllocAligned(6, 64)
		shards[2] = nil
		if err := mustNew(t, 4, 2, opt).Encode(shards); !errors.Is(err, ErrShardSize) {
			t.Errorf("a Leopard Encode with an empty shard: %v", err)
		}
	}
	if err := enc.EncodeIdx(make([]byte, 32), 0, [][]byte{make([]byte, 32), nil}); !errors.Is(err, ErrShardSize) {
		t.Errorf("EncodeIdx into an empty parity shard: %v", err)
	}
}

// TestGF16SliceCallsTakeAnEmptyInput checks that an empty input is no panic, whatever the output is. The records do not
// cover it.
func TestGF16SliceCallsTakeAnEmptyInput(t *testing.T) {
	var l LowLevel
	l.GF16MulSliceXor(3, nil, nil)
	l.GF16MulSliceXor8(&[8]uint16{5}, nil, &[8][]byte{2: make([]byte, 63)})
}

// TestNewAnswersNoEncoderBesideAnError checks for a nil pointer inside of the interface. A caller that compares it with
// nil would take it for an encoder.
func TestNewAnswersNoEncoderBesideAnError(t *testing.T) {
	for _, opt := range []Option{WithLeopardGF(true), WithLeopardGF16(true)} {
		for _, parity := range []int{255, 65535} {
			if enc, err := New(1, parity, opt); (enc == nil) != (err != nil) {
				t.Errorf("New(1, %d) answers the encoder %v and the error %v", parity, enc, err)
			}
		}
	}
}
