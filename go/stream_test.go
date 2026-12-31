package reedsolomon

import (
	"bytes"
	"errors"
	"io"
	"testing"
	"testing/iotest"
	"testing/synctest"
)

// heldStream blocks its first call until release is closed.
type heldStream struct{ release chan struct{} }

func (s heldStream) Read(p []byte) (int, error)  { <-s.release; return 0, io.EOF }
func (s heldStream) Write(p []byte) (int, error) { <-s.release; return len(p), nil }

// TestStreamCallWaitsForItsStreams lets one stream fail while another one blocks. The call must wait for that one,
// because its goroutine still uses a buffer that the next call would get.
func TestStreamCallWaitsForItsStreams(t *testing.T) {
	failed := errors.New("a stream that fails")
	for _, write := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			enc, err := NewStreamC(2, 2, true, true)
			if err != nil {
				t.Fatal(err)
			}
			held := heldStream{make(chan struct{})}
			in := []io.Reader{iotest.ErrReader(failed), held}
			out := []io.Writer{io.Discard, io.Discard}
			if write {
				in = []io.Reader{bytes.NewReader([]byte("shard 0")), bytes.NewReader([]byte("shard 1"))}
				// Without its reader, the pipe fails every write.
				r, w := io.Pipe()
				r.CloseWithError(failed)
				out = []io.Writer{w, held}
			}
			var answers []error
			go func() { answers = append(answers, enc.Encode(in, out)) }()
			synctest.Wait()
			if len(answers) != 0 {
				t.Errorf("Encode answered %v while a stream was held", answers)
			}
			close(held.release)
			synctest.Wait()
			if len(answers) != 1 || answers[0] == nil {
				t.Errorf("Encode answered %v after the streams came back", answers)
			}
		})
	}
}

// TestStreamConstructorsLeaveTheOptionsOfTheirCaller passes a slice with spare capacity. Appending to it would
// overwrite what the caller has there.
func TestStreamConstructorsLeaveTheOptionsOfTheirCaller(t *testing.T) {
	opts := make([]Option, 0, 4)
	if _, err := NewStream(4, 2, opts...); err != nil {
		t.Fatal(err)
	}
	if _, err := NewStreamC(4, 2, true, true, opts...); err != nil {
		t.Fatal(err)
	}
	for i, opt := range opts[:cap(opts)] {
		if opt != nil {
			t.Errorf("a constructor wrote an option of its own at index %d of the list of its caller", i)
		}
	}
}
