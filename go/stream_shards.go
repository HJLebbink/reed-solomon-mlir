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
// is the sequential form of a round. A shard whose reader is nil is left empty, as a shard of a
// reader that already had no byte left is. Only the readers that came to an end before the buffer was
// full are compared with each other. A reader that filled the buffer says nothing about where the
// block of a shard ends. Where two of those readers stopped at different counts, the round reports
// [ErrShardSize]. The reader that failed for another reason reports itself with a [StreamReadError],
// which is the answer of a round ahead of any other. A round in which no reader handed over a byte
// reports [io.EOF], which is how a method of [StreamEncoder] learns that the streams are done.
func readShards(dst [][]byte, in []io.Reader) error {
	if len(in) != len(dst) {
		panic("the shard list and the reader list of a round are not of equal length")
	}
	short := -1
	for i, src := range in {
		if src == nil {
			dst[i] = dst[i][:0]
			continue
		}
		n, err := io.ReadFull(src, dst[i])
		if err == nil {
			continue
		}
		if err != io.EOF && err != io.ErrUnexpectedEOF {
			return StreamReadError{Err: err, Stream: i}
		}
		if short < 0 {
			short = n
		} else if short != n {
			return ErrShardSize
		}
		dst[i] = dst[i][:n]
	}
	if short == 0 {
		return io.EOF
	}
	return nil
}

// readShardsAtOnce is the read of a round that every shard reads at a time: one goroutine per shard,
// and the same answers as [readShards]. The anomaly of a round is the one of the lowest shard index,
// whichever goroutine came to it first. The answer of a round therefore does not depend on how the
// goroutines were scheduled.
func readShardsAtOnce(dst [][]byte, in []io.Reader) error {
	if len(in) != len(dst) {
		panic("the shard list and the reader list of a round are not of equal length")
	}
	left := make([]shardRead, len(in))
	var wg sync.WaitGroup
	for i := range in {
		if in[i] == nil {
			dst[i] = dst[i][:0]
			continue
		}
		wg.Go(func() {
			left[i].n, left[i].err = io.ReadFull(in[i], dst[i])
		})
	}
	wg.Wait()

	short := -1
	for i := range in {
		err := left[i].err
		if err == nil {
			continue
		}
		if err != io.EOF && err != io.ErrUnexpectedEOF {
			return StreamReadError{Err: err, Stream: i}
		}
		if short < 0 {
			short = left[i].n
		} else if short != left[i].n {
			return ErrShardSize
		}
		dst[i] = dst[i][:left[i].n]
	}
	if short == 0 {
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
		taken, err := out[i].Write(in[i])
		switch {
		case err != nil:
			return StreamWriteError{Err: err, Stream: i}
		case taken != len(in[i]):
			return StreamWriteError{Err: io.ErrShortWrite, Stream: i}
		}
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
		wg.Go(func() {
			taken, err := out[i].Write(in[i])
			switch {
			case err != nil:
				left[i] = StreamWriteError{Err: err, Stream: i}
			case taken != len(in[i]):
				left[i] = StreamWriteError{Err: io.ErrShortWrite, Stream: i}
			}
		})
	}
	wg.Wait()

	for i := range out {
		if left[i] != nil {
			return left[i]
		}
	}
	return nil
}
