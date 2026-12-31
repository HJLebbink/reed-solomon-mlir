package reedsolomon

import "fmt"

// The errors that name which stream of a call a failure happened on. A reader or a writer of a
// shard reports its own error, and a stream call wraps that error in one of these two. The caller can
// then tell the shard it has to reopen or rewrite apart from the failure it was told about. Neither
// type unwraps to the error it carries, because the error of one reader of one round is rarely
// something the caller can compare with a sentinel of its own.

// StreamReadError is the error of a call that read a shard whose reader failed. Err holds what that
// reader reported. Stream is the index the reader has in the list the call was handed. That index is
// the shard number for [StreamEncoder.Verify] and the index into the data shards for
// [StreamEncoder.Encode] and [StreamEncoder.Join].
type StreamReadError struct {
	// Err is the error the reader of the shard reported.
	Err error
	// Stream is the index of the shard that failed, counted from the start of the list the call got.
	Stream int
}

func (e StreamReadError) Error() string {
	return fmt.Sprintf("error reading stream %d: %s", e.Stream, e.Err)
}

// String is the text of [StreamReadError.Error].
func (e StreamReadError) String() string { return e.Error() }

// StreamWriteError is the error of a call that wrote a shard whose writer failed, or took fewer
// bytes than it was handed. Err holds what that writer reported, or [io.ErrShortWrite] where the
// writer took too little without an error. Stream is the index the writer has in the list the call was
// handed. That index is the shard number for [StreamEncoder.Split] and [StreamEncoder.Reconstruct],
// and the index into the parity shards for [StreamEncoder.Encode].
type StreamWriteError struct {
	// Err is the error the writer of the shard reported.
	Err error
	// Stream is the index of the shard that failed, counted from the start of the list the call got.
	Stream int
}

func (e StreamWriteError) Error() string {
	return fmt.Sprintf("error writing stream %d: %s", e.Stream, e.Err)
}

// String is the text of [StreamWriteError.Error].
func (e StreamWriteError) String() string { return e.Error() }

// zeroBytes answers every Read with as many zero bytes as the caller asked for and never comes to an
// end. A stream call pads a block with zeroBytes behind the last byte of an object. An
// [io.LimitReader] in front of zeroBytes decides how many bytes that goes on for.
type zeroBytes struct{}

// Read fills p with zeros and returns its length.
func (zeroBytes) Read(p []byte) (int, error) {
	clear(p)
	return len(p), nil
}
