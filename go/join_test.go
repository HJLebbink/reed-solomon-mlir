package reedsolomon

import (
	"bytes"
	"errors"
	"slices"
	"testing"
)

// errNoByte is the error that a joinWriter reports for a write of no byte.
var errNoByte = errors.New("a write of no byte")

// joinWriter keeps the byte count of every write, and refuses a write of no byte.
type joinWriter struct{ sizes []int }

func (w *joinWriter) Write(p []byte) (int, error) {
	w.sizes = append(w.sizes, len(p))
	if len(p) == 0 {
		return 0, errNoByte
	}
	return len(p), nil
}

// TestJoinWritesNoByteBehindAWholeShard checks the rule that the three codecs take from upstream. Where a block ends on the
// byte a shard ends on, Join hands the shard behind it a write of no byte, also when that shard is missing. The error of
// that write is the error of the call.
func TestJoinWritesNoByteBehindAWholeShard(t *testing.T) {
	const size = 64
	for _, opt := range []Option{WithLeopardGF(false), WithLeopardGF16(true), WithLeopardGF(true)} {
		for _, c := range []struct {
			lost, outSize int
			writes        []int
			err           error
		}{
			{0, 0, nil, ErrReconstructRequired},
			{-1, 0, []int{0}, errNoByte},
			{-1, 2 * size, []int{size, size, 0}, errNoByte},
			{2, 2 * size, []int{size, size, 0}, errNoByte},
		} {
			shards := slices.Repeat([][]byte{bytes.Repeat([]byte{1}, size)}, 4)
			if c.lost >= 0 {
				shards[c.lost] = nil
			}
			var w joinWriter
			err := mustNew(t, 4, 2, opt).Join(&w, shards, c.outSize)
			if !errors.Is(err, c.err) || !slices.Equal(w.sizes, c.writes) {
				t.Errorf("Join of %d bytes without shard %d wrote %v and answered %v, want %v and %v",
					c.outSize, c.lost, w.sizes, err, c.writes, c.err)
			}
		}
	}
}
