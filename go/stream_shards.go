package reedsolomon

import (
	"io"
	"sync"
)

// The shard buffers of one round of a stream call, which the methods of [StreamEncoder] fill and
// empty through these two pairs of functions. One pair hands every shard of a round to a goroutine
// of its own, which is what the options of [WithConcurrentStreams] ask for.

// shardRead is what one reader of a round left behind: the bytes it handed over and why it stopped.
type shardRead struct {
	n   int
	err error
}

// readShards fills the shard buffers of dst from the readers of in, one shard after the other, and
// is the sequential form of a round. A shard whose reader is nil is left empty. The round stops at a
// reader that fails for another reason than its end, and at one that ends on another count than a reader
// before it. The readers behind it are not called.
func readShards(dst [][]byte, in []io.Reader) error {
	if len(in) != len(dst) {
		panic("the shard list and the reader list of a round are not of equal length")
	}
	left := make([]shardRead, len(in))
	short := -1
	for i, src := range in {
		if src == nil {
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
	return endRound(dst, in, left)
}

// readShardsAtOnce is the read of a round that every shard reads at a time: one goroutine per shard,
// and the same answers as [readShards].
func readShardsAtOnce(dst [][]byte, in []io.Reader) error {
	if len(in) != len(dst) {
		panic("the shard list and the reader list of a round are not of equal length")
	}
	left := make([]shardRead, len(in))
	var wg sync.WaitGroup
	for i := range in {
		if in[i] != nil {
			wg.Go(func() {
				left[i].n, left[i].err = io.ReadFull(in[i], dst[i])
			})
		}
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

// writeShards hands the shard buffers of in to the writers of out, one shard after the other, and is
// the sequential form of a round. A shard whose writer is nil is dropped. The first writer that fails
// ends the round with a [StreamWriteError] that names the writer. A writer that takes fewer bytes than
// the shard holds, without reporting an error, ends the round the same way.
func writeShards(out []io.Writer, in [][]byte) error {
	if len(out) != len(in) {
		panic("the writer list and the shard list of a round are not of equal length")
	}
	for i := range in {
		if out[i] == nil {
			continue
		}
		if err := writeShard(out[i], in[i], i); err != nil {
			return err
		}
	}
	return nil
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

// writeShardsAtOnce is the write of a round that every shard writes at a time: one goroutine per
// shard, and the same answers as [writeShards]. The call hands every writer of the round its shard,
// also when one of the writers fails. The call cannot return before a goroutine stopped writing into a
// buffer the goroutine no longer owns. The failure of the lowest shard index is the answer of the
// round.
func writeShardsAtOnce(out []io.Writer, in [][]byte) error {
	if len(out) != len(in) {
		panic("the writer list and the shard list of a round are not of equal length")
	}
	left := make([]error, len(out))
	var wg sync.WaitGroup
	for i := range in {
		if out[i] == nil {
			continue
		}
		wg.Go(func() { left[i] = writeShard(out[i], in[i], i) })
	}
	wg.Wait()

	for _, err := range left {
		if err != nil {
			return err
		}
	}
	return nil
}
