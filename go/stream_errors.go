package reedsolomon

import "fmt"

// The errors that name which stream of a call a failure happened on. A reader or a writer of a
// shard reports its own error, and a stream call wraps that error in one of these two, so that a
// caller can tell the shard it has to reopen or rewrite apart from the failure it was told about.
// Neither type unwraps to the error it carries, because the error of one reader of one round is
// rarely something the caller can compare with a sentinel of its own.

// StreamReadError is the error of a call that read a shard whose reader failed. Err holds what that
// reader reported and Stream is the index the reader has in the list the call was handed, which is
// the shard number for [StreamEncoder.Verify] and the index into the data shards for
// [StreamEncoder.Encode] and [StreamEncoder.Join].
type StreamReadError struct {
	// Err is the error the reader of the shard reported.
	Err error
	// Stream is the index of the shard that failed, counted from the start of the list the call got.
	Stream int
}

// Error returns the error as a string, naming the shard and carrying the text of the error of the
// reader.
func (e StreamReadError) Error() string { return streamFaultText(readFaultWord, e.Stream, e.Err) }

// String is the error as a string, which is what the [StreamReadError.Error] of the type answers.
func (e StreamReadError) String() string { return e.Error() }

// StreamWriteError is the error of a call that wrote a shard whose writer failed, or took fewer
// bytes than it was handed. Err holds what that writer reported, or [io.ErrShortWrite] where it took
// too little without an error, and Stream is the index the writer has in the list the call was
// handed, which is the shard number for [StreamEncoder.Split] and [StreamEncoder.Reconstruct] and
// the index into the parity shards for [StreamEncoder.Encode].
type StreamWriteError struct {
	// Err is the error the writer of the shard reported.
	Err error
	// Stream is the index of the shard that failed, counted from the start of the list the call got.
	Stream int
}

// Error returns the error as a string, naming the shard and carrying the text of the error of the
// writer.
func (e StreamWriteError) Error() string { return streamFaultText(writeFaultWord, e.Stream, e.Err) }

// String is the error as a string, which is what the [StreamWriteError.Error] of the type answers.
func (e StreamWriteError) String() string { return e.Error() }

// The words that name the two directions a stream call works in, which the message of a fault is
// built around.
const (
	readFaultWord  = "reading"
	writeFaultWord = "writing"
)

// streamFaultText is the message of a fault of one stream of a call: the direction the call was
// working in, the index of the shard, and the text of the error that stream answered with. Neither
// type unwraps to the error it carries, because the error of one reader of one round is rarely
// something a caller can compare with a sentinel of its own.
func streamFaultText(direction string, stream int, err error) string {
	return fmt.Sprintf("error %s stream %d: %s", direction, stream, err)
}

// zeroBytes answers every Read with as many zero bytes as the caller asked for and never comes to an
// end, so a stream call pads a block with it behind the last byte of an object. An
// [io.LimitReader] in front of it decides how many bytes that goes on for.
type zeroBytes struct{}

// Read fills p with zeros and returns its length.
func (zeroBytes) Read(p []byte) (int, error) {
	clear(p)
	return len(p), nil
}
