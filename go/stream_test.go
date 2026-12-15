package reedsolomon

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"runtime"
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

// stSink is the writer of a shard that takes every byte it is offered.
type stSink struct{ taken int }

// Write takes all of p.
func (s *stSink) Write(p []byte) (int, error) {
	s.taken += len(p)
	return len(p), nil
}

// stShardBytes is the bytes of one stream of a case. A count and an index alone draw the bytes, so a case
// of these tests always hands over the same bytes.
func stShardBytes(size, index int) []byte {
	out := make([]byte, size)
	(&stxRand{state: uint64(size)*7919 + uint64(index)*104729 + 1}).fill(out)
	return out
}

// closedChan is a channel that is already done, for a stream that never has to be held.
func closedChan() chan struct{} {
	c := make(chan struct{})
	close(c)
	return c
}

// stCodec is the in-memory codec of a shape.
func stCodec(t *testing.T, data, parity int) Encoder {
	t.Helper()
	rs, err := New(data, parity)
	if err != nil {
		t.Fatalf("the codec of %dx%d does not build: %v", data, parity, err)
	}
	return rs
}

// TestStreamFailsReadersAtOffsets checks the error and the shard index that Encode answers with when
// the reader of a shard stops at a chosen byte. The test runs the case with the shards of a round read
// one after the other, and with every shard read by a goroutine of its own.
func TestStreamFailsReadersAtOffsets(t *testing.T) {
	const size = 9000
	for _, conc := range []bool{false, true} {
		for _, shape := range [][2]int{{1, 1}, {4, 2}, {8, 4}} {
			data, parity := shape[0], shape[1]
			enc := stStreamOf(t, data, parity, conc)
			for _, index := range []int{0, data - 1} {
				for _, offset := range []int{0, 1, size / 2, size - 1} {
					in := make([]io.Reader, data)
					for i := range in {
						in[i] = bytes.NewReader(stShardBytes(size, i))
					}
					in[index] = &stHold{data: stShardBytes(size, index), at: offset,
						entered: make(chan struct{}), release: closedChan()}
					out := make([]io.Writer, parity)
					for i := range out {
						out[i] = &stSink{}
					}

					err := enc.Encode(in, out)
					if got := stFaultKind(err); got != stxFaultRead {
						t.Errorf("%dx%d concurrent %v, shard %d stopped at %d: the call answered %v, a read error was expected",
							data, parity, conc, index, offset, err)
						continue
					}
					if got := stxFaultOf(err).stream; got != index {
						t.Errorf("%dx%d concurrent %v, shard %d stopped at %d: the call named shard %d, want %d",
							data, parity, conc, index, offset, got, index)
					}
				}
			}
		}
	}
}

// TestStreamFailsWritersAtOffsets checks the error and the shard index that Encode answers with when a
// parity writer stops taking bytes at a chosen count, sequential and concurrent.
func TestStreamFailsWritersAtOffsets(t *testing.T) {
	const size = 9000
	for _, conc := range []bool{false, true} {
		for _, shape := range [][2]int{{1, 1}, {4, 2}, {8, 4}} {
			data, parity := shape[0], shape[1]
			enc := stStreamOf(t, data, parity, conc)
			for _, index := range []int{0, parity - 1} {
				for _, offset := range []int{0, 1, size / 2, size - 1} {
					in := make([]io.Reader, data)
					for i := range in {
						in[i] = bytes.NewReader(stShardBytes(size, i))
					}
					out := make([]io.Writer, parity)
					for i := range out {
						out[i] = &stSink{}
					}
					out[index] = &stHoldSink{at: offset, entered: make(chan struct{}),
						release: closedChan()}

					err := enc.Encode(in, out)
					if got := stFaultKind(err); got != stxFaultWrite {
						t.Errorf("%dx%d concurrent %v, writer %d stopped at %d: the call answered %v, a write error was expected",
							data, parity, conc, index, offset, err)
						continue
					}
					if got := stxFaultOf(err).stream; got != index {
						t.Errorf("%dx%d concurrent %v, writer %d stopped at %d: the call named shard %d, want %d",
							data, parity, conc, index, offset, got, index)
					}
				}
			}
		}
	}
}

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

// stStreamOf is the streaming encoder of a shape with the concurrency a case asks for and a block size
// that cuts a shard into several rounds.
func stStreamOf(t *testing.T, data, parity int, conc bool) StreamEncoder {
	t.Helper()
	enc, err := NewStreamC(data, parity, conc, conc, WithStreamBlockSize(4096))
	if err != nil {
		t.Fatalf("the stream encoder of %dx%d does not build: %v", data, parity, err)
	}
	return enc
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

	in := make([]io.Reader, data)
	for i := range in {
		in[i] = bytes.NewReader(stShardBytes(size, i))
	}
	out := make([]io.Writer, parity)
	for i := range out {
		out[i] = &stSink{}
	}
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
	if stFaultKind(err) != want {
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
	shards := make([][]byte, data+parity)
	for i := range data {
		shards[i] = stShardBytes(size, i)
	}
	for i := data; i < len(shards); i++ {
		shards[i] = make([]byte, size)
	}
	stCodec(t, data, parity).Encode(shards)

	for round := 0; round < 4; round++ {
		in := make([]io.Reader, data)
		for i := range data {
			in[i] = bytes.NewReader(shards[i])
		}
		taken := make([]*bytes.Buffer, parity)
		writers := make([]io.Writer, parity)
		for i := range taken {
			taken[i] = &bytes.Buffer{}
			writers[i] = taken[i]
		}
		if err := enc.Encode(in, writers); err != nil {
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

// stFaultKind is the kind of the fault of an error, which the tests of this file read out of the two
// stream error types of the package.
func stFaultKind(err error) byte {
	return stxFaultOf(err).kind
}

// TestStreamRoundTrip checks the path of one block through every method. Split cuts an object into the
// writers of the data shards. Encode turns those into parity writers. Verify checks the shards. The test
// then loses two shards and rebuilds them, and Join puts the object back together.
func TestStreamRoundTrip(t *testing.T) {
	if testing.Short() {
		t.Skip("the case codes a block of half a megabyte")
	}
	const size = 512 << 10
	object := stShardBytes(size, 7)
	for _, shape := range [][2]int{{1, 1}, {4, 2}, {8, 4}, {12, 4}} {
		data, parity := shape[0], shape[1]
		enc, err := NewStream(data, parity, WithStreamBlockSize(8192))
		if err != nil {
			t.Fatalf("%dx%d: the stream encoder does not build: %v", data, parity, err)
		}

		dataTaken := make([]*bytes.Buffer, data)
		sinks := make([]io.Writer, data)
		for i := range dataTaken {
			dataTaken[i] = &bytes.Buffer{}
			sinks[i] = dataTaken[i]
		}
		if err := enc.Split(bytes.NewReader(object), sinks, size); err != nil {
			t.Fatalf("%dx%d: split: %v", data, parity, err)
		}

		shards := make([][]byte, data+parity)
		readers := make([]io.Reader, data)
		for i := range data {
			shards[i] = dataTaken[i].Bytes()
			readers[i] = bytes.NewReader(shards[i])
		}
		parityTaken := make([]*bytes.Buffer, parity)
		paritySinks := make([]io.Writer, parity)
		for i := range parityTaken {
			parityTaken[i] = &bytes.Buffer{}
			paritySinks[i] = parityTaken[i]
		}
		if err := enc.Encode(readers, paritySinks); err != nil {
			t.Fatalf("%dx%d: encode: %v", data, parity, err)
		}
		for i := range parity {
			shards[data+i] = parityTaken[i].Bytes()
		}

		// The parity of the in-memory codec of the shape is the answer the stream encoder has to reach
		// on its own.
		want := make([][]byte, data+parity)
		copy(want, shards[:data])
		for i := data; i < len(want); i++ {
			want[i] = make([]byte, len(shards[0]))
		}
		stCodec(t, data, parity).Encode(want)
		for i := data; i < len(want); i++ {
			if !bytes.Equal(shards[i], want[i]) {
				t.Fatalf("%dx%d: parity shard %d of the stream encoder differs from the codec", data, parity, i)
			}
		}

		all := make([]io.Reader, data+parity)
		for i := range shards {
			all[i] = bytes.NewReader(shards[i])
		}
		if ok, err := enc.Verify(all); err != nil || !ok {
			t.Fatalf("%dx%d: verify answered %v with %v", data, parity, ok, err)
		}

		joined := &bytes.Buffer{}
		joinReaders := make([]io.Reader, data)
		for i := range data {
			joinReaders[i] = bytes.NewReader(shards[i])
		}
		if err := enc.Join(joined, joinReaders, size); err != nil {
			t.Fatalf("%dx%d: join: %v", data, parity, err)
		}
		if !bytes.Equal(joined.Bytes(), object) {
			t.Fatalf("%dx%d: the joined object differs from the bytes that were split", data, parity)
		}

		// Two shards a reader lost are rebuilt from the rest, and what was rebuilt is the shard that
		// was lost. A shape with one parity shard loses that one and a data shard only, because a
		// reconstruction needs as many shards as there are data shards.
		lost := []int{1 % data}
		if parity > 1 {
			lost = append(lost, data+parity-1)
		}
		valid := make([]io.Reader, data+parity)
		fill := make([]io.Writer, data+parity)
		rebuilt := make([]*bytes.Buffer, data+parity)
		for i := range shards {
			if !stxHas(lost, i) {
				valid[i] = bytes.NewReader(shards[i])
				continue
			}
			rebuilt[i] = &bytes.Buffer{}
			fill[i] = rebuilt[i]
		}
		if err := enc.Reconstruct(valid, fill); err != nil {
			t.Fatalf("%dx%d: reconstruct: %v", data, parity, err)
		}
		for _, index := range lost {
			if !bytes.Equal(rebuilt[index].Bytes(), want[index]) {
				t.Errorf("%dx%d: the rebuilt shard %d differs from the shard that was lost", data, parity, index)
			}
		}
	}
}
