package reedsolomon

import (
	"cmp"
	"io"
	"sync"
)

// shardRead is what one reader of a round left behind: the bytes it handed over and why it stopped.
type shardRead struct {
	n   int
	err error
}

// readShards fills the shard buffers of dst from the readers of in, with one goroutine per shard where atOnce asks for
// it. A shard whose reader is nil is left empty. Without atOnce, the round stops at a reader that fails for another
// reason than its end, and at one that ends on another count than a reader before it. The readers behind it are not
// called.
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

// failed says whether the reader stopped for another reason than its end.
func (r shardRead) failed() bool {
	return r.err != nil && r.err != io.EOF && r.err != io.ErrUnexpectedEOF
}

// endRound ends the read of a round: it cuts every shard of dst to the bytes its reader handed over.
//
// The failed reader of the lowest shard index is the answer of the round, as a [StreamReadError]. The
// shards of a block are of one length, so every reader has to hand over the same count. Where one does
// not, the answer is [ErrShardSize]. A round without a byte answers [io.EOF], which is how a method of
// [StreamEncoder] learns that the streams are done.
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

// writeShards hands the shard buffers of in to the writers of out, with one goroutine per shard where atOnce asks for it.
// A shard whose writer is nil is dropped. The answer is the failure of the lowest shard index. Without atOnce, the
// first writer that fails ends the round.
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
	// A goroutine must not write into a buffer after the round gave it back.
	wg.Wait()
	return cmp.Or(left...)
}

// writeShard hands the shard at index to its writer.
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
