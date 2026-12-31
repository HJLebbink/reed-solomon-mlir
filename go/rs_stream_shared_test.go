// The answers of upstream to the stream encoder, also for readers and writers that fail. record_shared_test.go explains
// the record tests.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"io"
	"math"
	"runtime/debug"
	"slices"
	"testing"
)

const (
	stxNew byte = iota + 1
	stxEncode
	stxVerify
	stxReconstruct
	stxSplit
	stxJoin
)

var stxMethodNames = []string{"NewStream", "Encode", "Verify", "Reconstruct", "Split", "Join"}

var stxMethods = []byte{stxNew, stxEncode, stxVerify, stxReconstruct, stxSplit, stxJoin}

var stxCaseCount = [...]int{
	stxNew:    1,
	stxEncode: 12, stxVerify: 8, stxReconstruct: 9, stxSplit: 9, stxJoin: 8,
}

const (
	stxPlain byte = iota
	stxReads
	stxWrites
	stxBoth
)

var stxOptNames = []string{
	"plain", "concurrent reads", "concurrent writes", "concurrent reads and writes",
}

var (
	stxShapes    = [][2]int{{1, 1}, {4, 2}, {8, 4}, {12, 4}}
	stxWide      = [2]int{12, 4}
	stxNewShapes = [][2]int{{0, 1}, {1, -1}, {3, 3}, {1, 0}, {255, 1}, {256, 0}, {200, 100}}
)

// stxRound is a block size and a length: that of a shard, or that of the whole object for Split and Join. A block of 0
// is the default. The lengths end inside, at and behind the end of a round.
type stxRound struct{ block, size int }

var (
	stxRounds       = []stxRound{{0, 5000}, {64, 200}, {1024, 100}, {1024, 1024}, {1024, 3000}, {4096, 12345}}
	stxRoundsWide   = []stxRound{{0, 5000}, {1024, 1024}, {1024, 3000}}
	stxRoundsObject = []stxRound{{0, 4096}, {1024, 4096}, {4096, 100000}}
	stxRoundsOne    = []stxRound{{0, 0}}
)

func stxShapesOf(method byte) [][2]int {
	if method == stxNew {
		return stxNewShapes
	}
	return stxShapes
}

// stxRoundsOf gives the wide shape fewer rounds, because they take the most time.
func stxRoundsOf(method byte, shape [2]int) []stxRound {
	switch {
	case method == stxNew:
		return stxRoundsOne
	case method == stxSplit || method == stxJoin:
		return stxRoundsObject
	case shape == stxWide:
		return stxRoundsWide
	}
	return stxRounds
}

// stxOptSetsOf returns only plain for a method that reads or writes a single stream.
func stxOptSetsOf(method byte) []byte {
	if method == stxSplit || method == stxJoin || method == stxNew {
		return []byte{stxPlain}
	}
	return []byte{stxPlain, stxReads, stxWrites, stxBoth}
}

type stxCase struct {
	method       byte
	data, parity int
	opt          byte
	block, size  int
	caseIdx      int
}

func (c stxCase) name() string {
	method, opt := "method", "option"
	if int(c.method) <= len(stxMethodNames) {
		method = stxMethodNames[c.method-1]
	}
	if int(c.opt) < len(stxOptNames) {
		opt = stxOptNames[c.opt]
	}
	return fmt.Sprintf("%s %dx%d %s block %d size %d case %d",
		method, c.data, c.parity, opt, c.block, c.size, c.caseIdx)
}

func stxCases() []stxCase {
	var cases []stxCase
	for _, method := range stxMethods {
		for _, shape := range stxShapesOf(method) {
			for _, opt := range stxOptSetsOf(method) {
				for _, round := range stxRoundsOf(method, shape) {
					for caseIdx := range stxCaseCount[method] {
						cases = append(cases, stxCase{method, shape[0], shape[1], opt, round.block, round.size, caseIdx})
					}
				}
			}
		}
	}
	return cases
}

var (
	stxErrSink   = errors.New("the sink would take no more bytes")
	stxErrSource = errors.New("the source gave no more bytes")
)

// stxReader counts how it is used. It fails with stxErrSource after failsAt bytes, or never with a negative failsAt.
type stxReader struct {
	data    []byte
	pos     int
	calls   int
	first   int
	failsAt int
}

func (r *stxReader) Read(p []byte) (int, error) {
	if r.calls == 0 {
		r.first = len(p)
	}
	r.calls++
	if r.failsAt >= 0 && r.pos >= r.failsAt {
		return 0, stxErrSource
	}
	if r.pos >= len(r.data) {
		return 0, io.EOF
	}
	n := copy(p, r.data[r.pos:])
	r.pos += n
	return n, nil
}

// stxWriter counts how it is used, and takes at most limit bytes. After that it fails with stxErrSink, or with quiet it
// writes too little without an error.
type stxWriter struct {
	limit  int
	quiet  bool
	taken  int
	writes int
	digest hash.Hash
}

func stxSink() *stxWriter {
	return &stxWriter{limit: math.MaxInt, digest: sha256.New()}
}

func stxFailingSink(limit int, quiet bool) *stxWriter {
	w := stxSink()
	w.limit, w.quiet = limit, quiet
	return w
}

func (w *stxWriter) Write(p []byte) (int, error) {
	w.writes++
	n := len(p)
	if left := w.limit - w.taken; n > left {
		n = max(left, 0)
	}
	w.taken += n
	w.digest.Write(p[:n])
	if n < len(p) && !w.quiet {
		return n, stxErrSink
	}
	return n, nil
}

type stxResult struct {
	err error
	ok  int
	in  []*stxReader
	out []*stxWriter
}

// The role keeps the random inputs of one call apart.
const (
	stxRoleData   byte = iota + 1 // a data shard
	stxRoleObject                 // the object of Split and Join
	stxRoleExtra                  // bytes behind the object
	stxRoleLost                   // the choice of the lost shards
)

// stxSeed names the random bytes of one stream. Every field of the case is part of it, so no two calls share their
// input.
func stxSeed(c stxCase, role byte, index int) uint64 {
	var label [18]byte
	label[0] = c.method
	binary.LittleEndian.PutUint16(label[1:3], uint16(c.data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(c.parity))
	label[5] = c.opt
	binary.LittleEndian.PutUint32(label[6:10], uint32(c.block))
	binary.LittleEndian.PutUint32(label[10:14], uint32(c.size))
	binary.LittleEndian.PutUint16(label[14:16], uint16(c.caseIdx))
	label[16] = role
	label[17] = byte(index)
	return recordSeed(label[:])
}

func stxBytes(c stxCase, role byte, index, n int) []byte {
	return drawBytes(stxSeed(c, role, index), n)
}

func stxLost(c stxCase, count int) []int {
	return (&splitmix{state: stxSeed(c, stxRoleLost, 0)}).distinct(count, c.data+c.parity)
}

// stxStream uses both constructors: NewStream for the plain options, and NewStreamC for the others.
func stxStream(c stxCase) (StreamEncoder, error) {
	var opts []Option
	if c.block > 0 {
		opts = append(opts, WithStreamBlockSize(c.block))
	}
	if c.opt == stxPlain {
		return NewStream(c.data, c.parity, opts...)
	}
	return NewStreamC(c.data, c.parity, c.opt&stxReads != 0, c.opt&stxWrites != 0, opts...)
}

func stxMustStream(c stxCase) StreamEncoder {
	enc, err := stxStream(c)
	if err != nil {
		panic(fmt.Sprintf("the stream encoder of %s does not build: %v", c.name(), err))
	}
	return enc
}

func stxCodec(c stxCase) Encoder {
	enc, err := New(c.data, c.parity)
	if err != nil {
		panic(fmt.Sprintf("the codec of %s does not build: %v", c.name(), err))
	}
	return enc
}

func stxBlock(c stxCase, size int) [][]byte {
	shards := make([][]byte, c.data+c.parity)
	for i := range c.data {
		shards[i] = stxBytes(c, stxRoleData, i, size)
	}
	for i := c.data; i < len(shards); i++ {
		shards[i] = make([]byte, size)
	}
	if err := stxCodec(c).Encode(shards); err != nil {
		panic(fmt.Sprintf("%s: the block does not encode: %v", c.name(), err))
	}
	return shards
}

func stxObject(c stxCase) []byte { return stxBytes(c, stxRoleObject, 0, c.size) }

func stxPerShard(c stxCase) int { return (c.size + c.data - 1) / c.data }

// stxDataShards cuts the object as Split does, for a call of Join.
func stxDataShards(c stxCase, object []byte) [][]byte {
	per, shards := stxPerShard(c), make([][]byte, c.data)
	for i := range shards {
		shard := make([]byte, per)
		copy(shard, object[min(i*per, len(object)):min((i+1)*per, len(object))])
		shards[i] = shard
	}
	return shards
}

// stxReaders keeps a missing reader a nil interface. A nil *stxReader in the list would not count as nil.
func stxReaders(in []*stxReader) []io.Reader {
	list := make([]io.Reader, len(in))
	for i, r := range in {
		if r != nil {
			list[i] = r
		}
	}
	return list
}

// stxWriters keeps a missing writer a nil interface, as stxReaders does.
func stxWriters(out []*stxWriter) []io.Writer {
	list := make([]io.Writer, len(out))
	for i, w := range out {
		if w != nil {
			list[i] = w
		}
	}
	return list
}

// stxHalf is a position inside a shard.
func stxHalf(size int) int {
	if size <= 2 {
		return 1
	}
	return size / 2
}

func stxRun(c stxCase) stxResult {
	switch c.method {
	case stxEncode:
		return stxRunEncode(c)
	case stxVerify:
		return stxRunVerify(c)
	case stxReconstruct:
		return stxRunReconstruct(c)
	case stxSplit:
		return stxRunSplit(c)
	case stxJoin:
		return stxRunJoin(c)
	}
	_, err := stxStream(c)
	return stxResult{err: err}
}

func stxRunEncode(c stxCase) stxResult {
	enc := stxMustStream(c)
	in := make([]*stxReader, c.data)
	for i := range in {
		in[i] = &stxReader{data: stxBytes(c, stxRoleData, i, c.size), failsAt: -1}
	}
	out := make([]*stxWriter, c.parity)
	for i := range out {
		out[i] = stxSink()
	}

	switch c.caseIdx {
	case 1: // a reader is missing
		in[1%c.data] = nil
	case 2: // a reader fails at once
		in[1%c.data].failsAt = 0
	case 3: // a reader fails in the middle
		in[0].failsAt = stxHalf(c.size)
	case 4: // a writer fails at once
		out[1%c.parity] = stxFailingSink(0, false)
	case 5: // a writer fails in the middle
		out[0] = stxFailingSink(stxHalf(c.size), false)
	case 6: // a reader ends one byte early
		in[1%c.data].data = in[1%c.data].data[:c.size-1]
	case 7: // all readers are empty
		for i := range in {
			in[i] = &stxReader{failsAt: -1}
		}
	case 8: // the list of readers is too short
		in = in[:c.data-1]
	case 9: // the list of writers is too short
		out = out[:c.parity-1]
	case 10: // all writers are missing
		for i := range out {
			out[i] = nil
		}
	case 11: // a writer takes too little without an error
		out[0] = stxFailingSink(stxHalf(c.size), true)
	}

	err := enc.Encode(stxReaders(in), stxWriters(out))
	return stxResult{err: err, in: in, out: out}
}

func stxRunVerify(c stxCase) stxResult {
	enc := stxMustStream(c)
	block := stxBlock(c, c.size)
	in := make([]*stxReader, len(block))
	for i := range in {
		in[i] = &stxReader{data: block[i], failsAt: -1}
	}

	switch c.caseIdx {
	case 1: // a reader is missing
		in[c.data+1%c.parity] = nil
	case 2: // a parity shard has a wrong byte
		shard := append([]byte{}, block[c.data+1%c.parity]...)
		shard[0] ^= 0xA5
		in[c.data+1%c.parity] = &stxReader{data: shard, failsAt: -1}
	case 3: // a data shard has a wrong byte
		shard := append([]byte{}, block[1%c.data]...)
		shard[len(shard)-1] ^= 0x5A
		in[1%c.data] = &stxReader{data: shard, failsAt: -1}
	case 4: // a reader fails at once
		in[1%len(block)].failsAt = 0
	case 5: // a reader ends one byte early
		in[1%len(block)].data = in[1%len(block)].data[:c.size-1]
	case 6: // all readers are empty
		for i := range in {
			in[i] = &stxReader{failsAt: -1}
		}
	case 7: // the list of readers is too short
		in = in[:len(block)-1]
	}

	ok, err := enc.Verify(stxReaders(in))
	res := stxResult{err: err, in: in}
	if ok {
		res.ok = 1
	}
	return res
}

func stxRunReconstruct(c stxCase) stxResult {
	enc := stxMustStream(c)
	total := c.data + c.parity
	block := stxBlock(c, c.size)

	// The first cases lose fixed shards. The cases with too few shards draw theirs.
	var lost []int
	switch c.caseIdx {
	case 0: // a data shard
		lost = []int{1 % c.data}
	case 1: // a parity shard
		lost = []int{c.data + 1%c.parity}
	case 2: // both
		lost = []int{1 % c.data, c.data}
	case 3: // one more than the shape can lose
		lost = stxLost(c, min(c.parity+1, total))
	case 4: // all shards
		lost = stxLost(c, total)
	case 5: // a reader fails in the middle
		lost = []int{1 % c.data}
	case 6: // a writer fails at once
		lost = []int{1 % c.data}
	case 7: // no writer wants the shard
		lost = []int{1 % c.data}
	case 8: // a shard has a reader and a writer
		lost = []int{1 % c.data}
	}

	valid := make([]*stxReader, total)
	fill := make([]*stxWriter, total)
	for i := range valid {
		if !slices.Contains(lost, i) {
			valid[i] = &stxReader{data: block[i], failsAt: -1}
		}
	}
	for _, index := range lost {
		fill[index] = stxSink()
	}

	switch c.caseIdx {
	case 5: // the last reader fails
		// Only one reader may fail. With several, the answer of upstream depends on which goroutine is first.
		for i := total - 1; i >= 0; i-- {
			if valid[i] != nil {
				valid[i].failsAt = stxHalf(c.size)
				break
			}
		}
	case 6:
		fill[lost[0]] = stxFailingSink(0, false)
	case 7:
		for i := range fill {
			fill[i] = nil
		}
	case 8:
		for i := range valid {
			if valid[i] != nil {
				fill[i] = stxSink()
				break
			}
		}
	}

	err := enc.Reconstruct(stxReaders(valid), stxWriters(fill))
	return stxResult{err: err, in: valid, out: fill}
}

func stxRunSplit(c stxCase) stxResult {
	enc := stxMustStream(c)
	object := stxObject(c)
	out := make([]*stxWriter, c.data)
	for i := range out {
		out[i] = stxSink()
	}
	claim := int64(c.size)

	switch c.caseIdx {
	case 1: // the list of writers is too short
		out = out[:c.data-1]
	case 2: // the list of writers is too long
		out = append(out, stxSink())
	case 3: // a writer is missing
		out[1%c.data] = nil
	case 4: // the object ends before size
		object = object[:len(object)-1]
	case 5: // the object goes on behind size
		object = append(object, stxBytes(c, stxRoleExtra, 0, 7)...)
	case 6: // a writer fails at once
		out[1%c.data] = stxFailingSink(0, false)
	case 7: // a writer takes too little without an error
		out[0] = stxFailingSink(stxHalf(stxPerShard(c)), true)
	case 8: // a size of 0
		claim = 0
	}

	err := enc.Split(bytes.NewReader(object), stxWriters(out), claim)
	return stxResult{err: err, out: out}
}

func stxRunJoin(c stxCase) stxResult {
	enc := stxMustStream(c)
	object := stxObject(c)
	parts := stxDataShards(c, object)
	in := make([]*stxReader, c.data)
	for i := range in {
		in[i] = &stxReader{data: parts[i], failsAt: -1}
	}
	out := []*stxWriter{stxSink()}
	claim := int64(c.size)

	switch c.caseIdx {
	case 1: // one byte more than there is
		claim = int64(c.size) + 1
	case 2: // no bytes
		claim = 0
	case 3: // a reader is missing
		in[1%c.data] = nil
	case 4: // the list of readers is too short
		in = in[:c.data-1]
	case 5: // the list of readers is too long
		in = append(in, &stxReader{data: object, failsAt: -1})
	case 6: // the writer fails at once
		out[0] = stxFailingSink(0, false)
	case 7: // a reader fails in the middle
		in[1%c.data].failsAt = stxHalf(len(parts[1%c.data]))
	}

	err := enc.Join(out[0], stxReaders(in), claim)
	return stxResult{err: err, in: in, out: out}
}

// TestRSStreamRecords compares the errors, the answers of Verify, the bytes that every writer got, and how often and
// with what length every reader was called.
func TestRSStreamRecords(t *testing.T) {
	// Every call allocates buffers of 4 MiB per shard by default. The collector must run often, or the test takes
	// gigabytes.
	defer debug.SetGCPercent(debug.SetGCPercent(30))
	r := &recordCalls{}
	for _, c := range stxCases() {
		res := stxRun(c)
		var streams []any
		for _, in := range res.in {
			if in != nil {
				streams = append(streams, in.calls, in.first, in.pos)
			}
			streams = append(streams, in == nil)
		}
		for _, out := range res.out {
			if out != nil {
				streams = append(streams, out.writes, out.taken, out.digest.Sum(nil))
			}
			streams = append(streams, out == nil)
		}
		r.add(c.name(), res.err, nil, res.ok, streams)
	}
	r.finish(t, "rs_stream.sum")
}
