package reedsolomon

import "fmt"

// The two types do not unwrap to the error inside, as in upstream. A caller reads the field Err.

// StreamReadError means that a reader of a [StreamEncoder] call failed or was missing.
type StreamReadError struct {
	// Err is the error of the reader.
	Err error
	// Stream is the index of the reader in the list of the call.
	Stream int
}

func (e StreamReadError) Error() string {
	return fmt.Sprintf("error reading stream %d: %s", e.Stream, e.Err)
}

// String returns the text of Error.
func (e StreamReadError) String() string { return e.Error() }

// StreamWriteError means that a writer of a [StreamEncoder] call failed.
type StreamWriteError struct {
	// Err is the error of the writer, or [io.ErrShortWrite] when it took too few bytes without an error.
	Err error
	// Stream is the index of the writer in the list of the call.
	Stream int
}

func (e StreamWriteError) Error() string {
	return fmt.Sprintf("error writing stream %d: %s", e.Stream, e.Err)
}

// String returns the text of Error.
func (e StreamWriteError) String() string { return e.Error() }

// zeroBytes is a reader of zeros without an end.
type zeroBytes struct{}

func (zeroBytes) Read(p []byte) (int, error) {
	clear(p)
	return len(p), nil
}
