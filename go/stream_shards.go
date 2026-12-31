package reedsolomon

import (
	"cmp"
	"io"
	"sync"
)

// shardRead is the result of one reader in a round.
type shardRead struct {
	n   int
	err error
}

// readShards fills each buffer from its reader and leaves the buffer of a nil reader empty. atOnce starts a goroutine
// per reader. Without it, readShards stops at the first reader that fails, and at one that ends at another place than
// those before it.
func readShards(dst [][]byte, in []io.Reader, atOnce bool) error {
	left := make([]shardRead, len(in))
	var wg sync.WaitGroup
	short := -1
	for i, src := range in {
		if src == nil {
			continue
		}
		if atOnce {
			wg.Go(func() { left[i].n, left[i].err = io.ReadFull(src, dst[i]) })
			continue
		}
		left[i].n, left[i].err = io.ReadFull(src, dst[i])
		if left[i].err == nil {
			continue
		}
		if left[i].failed() || short >= 0 && short != left[i].n {
			break
		}
		short = left[i].n
	}
	wg.Wait()
	return endRound(dst, in, left)
}

// failed reports an error other than the end of the reader.
func (r shardRead) failed() bool {
	return r.err != nil && r.err != io.EOF && r.err != io.ErrUnexpectedEOF
}

// endRound cuts the buffers to what was read, and checks that all readers gave the same count of bytes. Of several
// failed readers, it reports the first in the list, so that the answer does not depend on the order of the goroutines.
// It returns io.EOF when no reader had data.
func endRound(dst [][]byte, in []io.Reader, left []shardRead) error {
	for i := range left {
		if left[i].failed() {
			return StreamReadError{Err: left[i].err, Stream: i}
		}
	}
	size := -1
	for i := range in {
		switch {
		case in[i] == nil:
		case size < 0:
			size = left[i].n
		case size != left[i].n:
			return ErrShardSize
		}
		dst[i] = dst[i][:left[i].n]
	}
	if size <= 0 {
		return io.EOF
	}
	return nil
}

// writeShards writes each buffer to its writer and skips a nil writer. atOnce starts a goroutine per writer. Without
// it, writeShards stops at the first writer that fails. Of several failed writers, it reports the first in the list.
func writeShards(out []io.Writer, in [][]byte, atOnce bool) error {
	left := make([]error, len(out))
	var wg sync.WaitGroup
	for i := range in {
		if out[i] == nil {
			continue
		}
		if atOnce {
			wg.Go(func() { left[i] = writeShard(out[i], in[i], i) })
			continue
		}
		if left[i] = writeShard(out[i], in[i], i); left[i] != nil {
			break
		}
	}
	// The buffers go back to the pool after this call, so no goroutine may still use them.
	wg.Wait()
	return cmp.Or(left...)
}

func writeShard(out io.Writer, shard []byte, index int) error {
	taken, err := out.Write(shard)
	switch {
	case err != nil:
		return StreamWriteError{Err: err, Stream: index}
	case taken != len(shard):
		return StreamWriteError{Err: io.ErrShortWrite, Stream: index}
	}
	return nil
}
