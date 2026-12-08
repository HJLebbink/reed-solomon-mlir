package reedsolomon

import (
	"bytes"
	"errors"
	"slices"
	"testing"
)

// joinZeroErr is the error that joinWriter reports for a write of no byte.
var joinZeroErr = errors.New("a write of no byte")

// joinWriter is a writer that counts its calls, keeps the byte count of each one, and takes back a
// write of no byte. Where a block ends on the byte a shard ends on, Join hands the shard behind it a
// write of no byte and returns the error of that write, so this writer tells such a Join apart from
// one that stops at the last byte of the block.
type joinWriter struct {
	// sizes is the byte count of every write, in the order the calls were made.
	sizes []int
}

func (w *joinWriter) Write(p []byte) (int, error) {
	w.sizes = append(w.sizes, len(p))
	if len(p) == 0 {
		return 0, joinZeroErr
	}
	return len(p), nil
}

// TestJoinHandsTheNextShardAWriteOfNoByte checks the edge cases of Join.
//
// The invariant the test guards: the call that reaches the shard behind the one the block ends in
// hands that shard a write of no byte, and the error of that write is the error of the call.
func TestJoinHandsTheNextShardAWriteOfNoByte(t *testing.T) {
	const (
		data       = 4
		parity     = 2
		shardBytes = 64
	)

	// fullShards returns the data shards of a block of two whole shards, every shard holding one byte
	// value throughout.
	fullShards := func() [][]byte {
		shards := make([][]byte, data)
		for i := range shards {
			shards[i] = bytes.Repeat([]byte{byte(i + 1)}, shardBytes)
		}
		return shards
	}

	enc := mustNew(t, data, parity)
	for _, c := range []struct {
		name string
		// lost names the data shard the case leaves out, or -1 for a block that is whole.
		lost    int
		outSize int
		// writes is the byte count of every write the call makes, and err the error it answers with.
		writes []int
		err    error
	}{
		{
			name:    "no byte asked for, first shard missing",
			lost:    0,
			outSize: 0,
			writes:  nil,
			err:     ErrReconstructRequired,
		},
		{
			name:    "no byte asked for",
			lost:    -1,
			outSize: 0,
			writes:  []int{0},
			err:     joinZeroErr,
		},
		{
			name:    "block ending on the byte a shard ends on",
			lost:    -1,
			outSize: 2 * shardBytes,
			writes:  []int{shardBytes, shardBytes, 0},
			err:     joinZeroErr,
		},
		{
			name:    "block ending on the byte a shard ends on, shard 2 missing",
			lost:    2,
			outSize: 2 * shardBytes,
			writes:  []int{shardBytes, shardBytes, 0},
			err:     joinZeroErr,
		},
	} {
		shards := fullShards()
		if c.lost >= 0 {
			shards[c.lost] = nil
		}
		var w joinWriter
		err := enc.Join(&w, shards, c.outSize)
		if !errors.Is(err, c.err) {
			t.Errorf("%s: Join answered %v, expected %v", c.name, err, c.err)
		}
		if !slices.Equal(w.sizes, c.writes) {
			t.Errorf("%s: Join made %d writes of the sizes %v, expected %v",
				c.name, len(w.sizes), w.sizes, c.writes)
		}
	}
}

// TestJoinWritesTheBlockThatSplitCut checks Join against Split.
//
// The invariant the test guards: Join is the inverse of Split, so the bytes Join writes for an output
// size are the bytes of the block up to that size.
func TestJoinWritesTheBlockThatSplitCut(t *testing.T) {
	const data, parity, per = 4, 2, 1250
	block := bytes.Repeat([]byte("gb10"), per*data/4)
	enc := mustNew(t, data, parity)
	shards, err := enc.Split(block)
	if err != nil {
		t.Fatalf("Split of a block of %d bytes: %v", len(block), err)
	}
	var out bytes.Buffer
	if err := enc.Join(&out, shards, len(block)); err != nil {
		t.Fatalf("Join of the whole block: %v", err)
	}
	if !bytes.Equal(out.Bytes(), block) {
		t.Errorf("Join wrote other bytes than the block of %d bytes", len(block))
	}
}
