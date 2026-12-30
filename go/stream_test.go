package reedsolomon

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"
)

// These tests guard the streaming encoder against a call that fails and leaves something of itself
// behind. No goroutine of a round may still run after such a call, and none may write into a shard buffer
// that the encoder took back into its pool. A stream encoder hands those buffers out again to the next
// call of the same shape. A write behind a call that returned is a write into the block of that next call.
//
// The tests hold a reader and a writer inside a call on a channel. The tests check that the call does not
// answer before the stream was released. The guarantee has that shape: a method answers once every
// goroutine of its round stopped touching the buffers of that round. After the call failed, the same
// encoder codes a clean block, which is where a late write to a pooled buffer shows itself.

// stBlockErr is what the reader and the writer that were held report once they are released.
var stBlockErr = errors.New("the stream was held")

// stHold is the reader of a shard that stops at a chosen byte count and waits there until the test
// releases it. The wait keeps a goroutine of a round inside the call that reads the shard.
type stHold struct {
	data    []byte
	pos     int
	at      int
	entered chan struct{}
	once    sync.Once
	release <-chan struct{}
}

// Read hands over the bytes behind the position of the reader. The wait happens at the count that stHold
// holds the block at, so the reader stops there rather than where its bytes run out.
func (r *stHold) Read(p []byte) (int, error) {
	if r.pos >= r.at {
		r.once.Do(func() { close(r.entered) })
		<-r.release
		return 0, stBlockErr
	}
	n := min(len(p), r.at-r.pos, len(r.data)-r.pos)
	if n <= 0 {
		return 0, io.EOF
	}
	copy(p, r.data[r.pos:r.pos+n])
	r.pos += n
	return n, nil
}

// stHoldSink is the writer of a shard that takes bytes up to the count it holds the block at and waits
// there until the test releases it.
type stHoldSink struct {
	taken   int
	at      int
	entered chan struct{}
	once    sync.Once
	release <-chan struct{}
}

// Write takes the bytes of p up to the count that stHoldSink holds the block at and waits there. A writer
// that stops mid block differs from a writer that refuses the whole of p.
func (w *stHoldSink) Write(p []byte) (int, error) {
	n := min(len(p), max(w.at-w.taken, 0))
	w.taken += n
	if n < len(p) {
		w.once.Do(func() { close(w.entered) })
		<-w.release
		return n, stBlockErr
	}
	return n, nil
}

// stShardBytes is the bytes of one stream of a case. A count and an index alone draw the bytes, so a case
// of these tests always hands over the same bytes.
func stShardBytes(size, index int) []byte {
	return drawBytes(uint64(size)*7919+uint64(index)*104729+1, size)
}

// stReaders is one reader per shard.
func stReaders(shards [][]byte) []io.Reader {
	in := make([]io.Reader, len(shards))
	for i := range shards {
		in[i] = bytes.NewReader(shards[i])
	}
	return in
}

// stBuffers is n writers, and the buffers that take their bytes.
func stBuffers(n int) ([]io.Writer, []*bytes.Buffer) {
	out, taken := make([]io.Writer, n), make([]*bytes.Buffer, n)
	for i := range out {
		taken[i] = &bytes.Buffer{}
		out[i] = taken[i]
	}
	return out, taken
}

// stInputs is one reader per data shard of a case.
func stInputs(data, size int) []io.Reader {
	shards := make([][]byte, data)
	for i := range shards {
		shards[i] = stShardBytes(size, i)
	}
	return stReaders(shards)
}

// stDiscard is n writers that take every byte.
func stDiscard(n int) []io.Writer { return slices.Repeat([]io.Writer{io.Discard}, n) }

// TestStreamCallWaitsForItsStreams holds one reader and, for the calls that write, one writer inside a
// call, and fails the call that answers before the stream was released.
//
// The invariant the test guards is that no goroutine of a round outlives the call that started it. A
// method that answered while a shard stream still sat in a Read or a Write would hand the shard buffers
// of the round back to the pool. A goroutine would still write into those buffers.
func TestStreamCallWaitsForItsStreams(t *testing.T) {
	if testing.Short() {
		t.Skip("the case waits on a timer")
	}
	const size, block = 200000, 16384
	for _, conc := range []bool{false, true} {
		for _, shape := range [][2]int{{4, 2}, {8, 4}} {
			data, parity := shape[0], shape[1]
			enc, err := NewStreamC(data, parity, conc, conc, WithStreamBlockSize(block))
			if err != nil {
				t.Fatalf("the stream encoder of %dx%d does not build: %v", data, parity, err)
			}
			for _, holdReader := range []bool{true, false} {
				name := fmt.Sprintf("%dx%d concurrent %v holding reader %v", data, parity, conc, holdReader)
				baseline := stSettledGoroutines()
				stCallHolds(t, name, enc, data, parity, size, holdReader)
				if left := stSettledGoroutines(); left > baseline {
					t.Errorf("%s: %d goroutines are alive after the call that failed, %d were alive before it",
						name, left, baseline)
				}
				stCheckBlockAfterFailure(t, name, enc, data, parity, size)
			}
		}
	}
}

// stCallHolds runs one Encode with a held stream. The data reader of index 1 is held, or the parity
// writer of index 0 is held. stCallHolds fails the case when the call answers before the stream was
// released.
func stCallHolds(t *testing.T, name string, enc StreamEncoder, data, parity, size int, holdReader bool) {
	t.Helper()
	release := make(chan struct{})
	held := &stHold{data: stShardBytes(size, 1), at: size / 2,
		entered: make(chan struct{}), release: release}
	sink := &stHoldSink{at: size / 2, entered: make(chan struct{}), release: release}

	in, out := stInputs(data, size), stDiscard(parity)
	want := stxFaultRead
	if holdReader {
		in[1%data] = held
	} else {
		out[0] = sink
		want = stxFaultWrite
	}

	done := make(chan error, 1)
	start := time.Now()
	go func() { done <- enc.Encode(in, out) }()
	select {
	case err := <-done:
		t.Errorf("%s: the call answered %v before the stream it works on had been released", name, err)
		return
	case <-time.After(300 * time.Millisecond):
	}
	close(release)

	var err error
	select {
	case err = <-done:
	case <-time.After(10 * time.Second):
		t.Fatalf("%s: the call did not answer after the stream was released", name)
	}
	if stxFaultOf(err).kind != want {
		t.Errorf("%s: the call answered %v, a %s was expected", name, err, stxFaultKindName(want))
	}
	if spent := time.Since(start); spent < 300*time.Millisecond {
		t.Errorf("%s: the call answered after %v, before the held stream had been reached", name, spent)
	}
}

// stCheckBlockAfterFailure codes a clean block with the encoder of a case that failed. The helper compares
// the parity that every writer took with the parity that the codec of the shape computes for the same data
// shards. A goroutine of the failed call that wrote into a shard buffer behind the call is found here, in
// the block that the pool handed out again.
func stCheckBlockAfterFailure(t *testing.T, name string, enc StreamEncoder, data, parity, size int) {
	t.Helper()
	shards := codedBlock(t, mustNew(t, data, parity), data, parity, size, 1)
	for round := range 4 {
		writers, taken := stBuffers(parity)
		if err := enc.Encode(stReaders(shards[:data]), writers); err != nil {
			t.Fatalf("%s: round %d of the clean block failed: %v", name, round, err)
		}
		for i, got := range taken {
			if !bytes.Equal(got.Bytes(), shards[data+i]) {
				t.Errorf("%s: round %d wrote %d bytes into parity shard %d that differ from the parity of the codec",
					name, round, got.Len(), i)
			}
		}
	}
}

// stSettledGoroutines is the count of live goroutines once the runtime came down to a count it kept twice
// in a row. A goroutine that outlived a round would sit on top of that count.
func stSettledGoroutines() int {
	last := runtime.NumGoroutine()
	for i := 0; i < 20; i++ {
		runtime.Gosched()
		time.Sleep(10 * time.Millisecond)
		now := runtime.NumGoroutine()
		if now == last {
			return now
		}
		last = now
	}
	return runtime.NumGoroutine()
}
