// The shared half of the stream comparison. Two tests compile this file: the replay test in
// stream_replay_test.go and the writer in testdata/rs_stream_writer_test.go. The writer runs inside
// a copy of the upstream package and records what that package answers for every case of the table.
// The replay rebuilds the same calls in this package and compares the answers. A record therefore
// carries only what a call answered. The shape, the option set, the block size, the byte count and the
// case all follow from the name of the case. The bytes of every stream follow from the generator below.
//
// The cases name the streams a caller hands a stream method, including the ones that do not fit.
//   - A reader stops at a chosen byte.
//   - A writer takes a chosen count and reports an error for the rest.
//   - A list is short by one.
//   - A shard is nil.
// The file pins down which error and which shard index each of those answers with. It also pins down the
// number of bytes a round reads in and the bytes every writer was handed.
//
// The writer copies this file into the upstream package, so the file uses only the exported API and
// names that upstream does not use.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"hash"
	"io"
	"runtime/debug"
	"sort"
)

// stxMagic starts the record file, so that a reader tells it apart from any other file.
const stxMagic = "RSSTREAM01"

// stxInlineLimit is the largest run of bytes a record stores whole. A longer run it stores as its
// SHA-256 digest, which keeps the committed file small next to the bytes of a big shard.
const stxInlineLimit = 48

// The methods a record names.
const (
	stxNew byte = iota + 1
	stxEncode
	stxVerify
	stxReconstruct
	stxSplit
	stxJoin
)

// stxMethodNames names every method of a record for a failure message and for a report, in the order
// of the constants above.
var stxMethodNames = []string{"NewStream", "Encode", "Verify", "Reconstruct", "Split", "Join"}

// stxMethods lists the methods in the order the sweep runs them.
var stxMethods = []byte{stxNew, stxEncode, stxVerify, stxReconstruct, stxSplit, stxJoin}

// stxCaseCount is the number of cases a method is recorded with, indexed by the constant above.
var stxCaseCount = [...]int{
	stxNew:    1,
	stxEncode: 12, stxVerify: 8, stxReconstruct: 9, stxSplit: 9, stxJoin: 8,
}

// The option sets a record builds its encoder with. The concurrent ones ask that the shards of a
// round be read and written by one goroutine each, which is what the codec does sequentially without
// them.
const (
	stxPlain byte = iota
	stxReads
	stxWrites
	stxBoth
)

// stxOptNames names every option set for a failure message and for a report.
var stxOptNames = []string{
	"plain", "concurrent reads", "concurrent writes", "concurrent reads and writes",
}

// stxShapes and stxNewShapes are the shapes the records run over. Every shape of a method that works
// on a block has at least one data shard and one parity shard. A shape without a parity shard hands out
// no parity stream to record. The shapes of NewStream include the ones a call cannot build.
var (
	stxShapes    = [][2]int{{1, 1}, {4, 2}, {8, 4}, {12, 4}}
	stxWide      = [2]int{12, 4}
	stxNewShapes = [][2]int{{0, 1}, {1, -1}, {3, 3}, {1, 0}, {255, 1}, {256, 0}, {200, 100}}
)

// stxRound is one entry of the size table of a method. block is the stream block size that the options
// asked for, or 0 for the default of the package. size is the number of bytes that one shard of a block
// holds. For [StreamEncoder.Split] and [StreamEncoder.Join], size is the number of bytes of the whole
// object. The entries reach below, up to and above the block size that they name. An entry whose size is
// not a whole multiple of the block size leaves a short last round.
type stxRound struct{ block, size int }

var (
	stxRounds       = []stxRound{{0, 5000}, {64, 200}, {1024, 100}, {1024, 1024}, {1024, 3000}, {4096, 12345}}
	stxRoundsWide   = []stxRound{{0, 5000}, {1024, 1024}, {1024, 3000}}
	stxRoundsObject = []stxRound{{0, 4096}, {1024, 4096}, {4096, 100000}}
	stxRoundsOne    = []stxRound{{0, 0}}
)

// stxShapesOf is the shape table of a method.
func stxShapesOf(method byte) [][2]int {
	if method == stxNew {
		return stxNewShapes
	}
	return stxShapes
}

// stxRoundsOf is the size table a method runs over for a shape. The widest shape takes the shorter
// table, because its rounds are the most expensive and the answer of a case does not depend on how
// many shards the block has. [StreamEncoder.Split] and [StreamEncoder.Join] copy between one reader
// and one writer, so their table names the sizes of an object instead of those of a shard.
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

// stxOptSetsOf is the option set table of a method. A method that copies between one reader and one
// writer has no shard of a round to hand a goroutine of its own, so it is recorded plain.
func stxOptSetsOf(method byte) []byte {
	if method == stxSplit || method == stxJoin || method == stxNew {
		return []byte{stxPlain}
	}
	return []byte{stxPlain, stxReads, stxWrites, stxBoth}
}

// stxCase names one call: a method of a shape with an option set, a block size, a byte count and a
// case number.
type stxCase struct {
	method       byte
	data, parity int
	opt          byte
	block, size  int
	caseIdx      int
}

// name says the case in a failure message.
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

// stxSweep walks every case of the table, in the order the file holds them, and calls visit for each.
// It stops when visit reports false.
func stxSweep(visit func(stxCase) bool) {
	// Every case hands its stream encoder a pool of buffers the size of a whole block. The default block
	// of the package is 4 MiB a shard, so the sweep of the table leaves gigabytes of collectable buffers
	// behind between collections. The lower collection target costs a little time and keeps the sweep
	// inside the memory a test is asked to stay within. The target that a sweep leaves is the one the
	// sweep found, which the deferred call puts back.
	defer debug.SetGCPercent(debug.SetGCPercent(30))
	for _, method := range stxMethods {
		for _, shape := range stxShapesOf(method) {
			for _, opt := range stxOptSetsOf(method) {
				for _, round := range stxRoundsOf(method, shape) {
					c := stxCase{method: method, data: shape[0], parity: shape[1],
						opt: opt, block: round.block, size: round.size}
					for c.caseIdx = 0; c.caseIdx < stxCaseCount[method]; c.caseIdx++ {
						if !visit(c) {
							return
						}
					}
				}
			}
		}
	}
}

// stxErrSink and stxErrSource are the errors that the failing writer and the failing reader of a case
// hand back. A record pins the shard that a failure was reported on, also for an error the package
// does not know.
var (
	stxErrSink   = errors.New("the sink would take no more bytes")
	stxErrSource = errors.New("the source gave no more bytes")
)

// stxErrs is the error table of the records: a record names an error of it by its index, and index 0
// is no error. The indices are written out because a record carries the number it compares against.
var stxErrs = []error{
	0:  nil,
	1:  ErrTooFewShards,
	2:  ErrShardNoData,
	3:  ErrShardSize,
	4:  ErrInvShardNum,
	5:  ErrMaxShardNum,
	6:  ErrNotSupported,
	7:  ErrInvalidInput,
	8:  ErrShortData,
	9:  ErrReconstructMismatch,
	10: ErrReconstructRequired,
	11: ErrInvalidShardSize,
	12: ErrInvShardCombo,
	13: errSingular,
	14: stxErrSink,
	15: stxErrSource,
	16: io.ErrShortWrite,
}

// The kinds of a fault, which tell the two stream errors apart from the errors a call answers with
// itself.
const (
	stxFaultNone byte = iota
	stxFaultPlain
	stxFaultRead
	stxFaultWrite
)

// stxErrOther is the code of an error that the table above does not name, whose message the record
// then carries.
const stxErrOther = 255

// stxFault is what a call answered. The fault holds the kind of error, the error of the table that the
// fault carries, and the shard of the call that the fault names. The fault also holds the message of an
// error that the table does not name.
type stxFault struct {
	kind   byte
	code   int
	stream int
	text   string
}

// stxFaultOf reads a fault out of the error a call answered with. A stream error is read by its type,
// because it does not unwrap to the error of the stream it names.
func stxFaultOf(err error) stxFault {
	switch e := err.(type) {
	case nil:
		return stxFault{kind: stxFaultNone, stream: -1}
	case StreamReadError:
		return stxFault{kind: stxFaultRead, code: stxErrCode(e.Err), stream: e.Stream, text: stxFaultText(e.Err)}
	case StreamWriteError:
		return stxFault{kind: stxFaultWrite, code: stxErrCode(e.Err), stream: e.Stream, text: stxFaultText(e.Err)}
	}
	return stxFault{kind: stxFaultPlain, code: stxErrCode(err), stream: -1, text: stxFaultText(err)}
}

// stxErrCode is the code of an error: its index in the table above, or stxErrOther where that table
// holds no entry for it.
func stxErrCode(err error) int {
	if err == nil {
		return 0
	}
	for i, sentinel := range stxErrs {
		if sentinel != nil && errors.Is(err, sentinel) {
			return i
		}
	}
	return stxErrOther
}

// stxFaultText is the message of an error, or the empty string where there is no error.
func stxFaultText(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// stxFaultKey is the key that the fault counts of a run are kept under: the kind of a fault above the
// code of the error it carries.
func stxFaultKey(f stxFault) uint64 {
	return uint64(f.kind)<<32 | uint64(f.code)
}

// stxFaultKeys are the keys of a fault count map, in the order of the keys.
func stxFaultKeys(perFault map[uint64]int) []uint64 {
	keys := make([]uint64, 0, len(perFault))
	for key := range perFault {
		keys = append(keys, key)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	return keys
}

// stxFaultKindName names the kind of a fault for a report.
func stxFaultKindName(kind byte) string {
	switch kind {
	case stxFaultNone:
		return "no error"
	case stxFaultPlain:
		return "error"
	case stxFaultRead:
		return "read error"
	case stxFaultWrite:
		return "write error"
	}
	return "an unknown kind"
}

// stxFaultName names the error a fault carries for a report: the message of the error of the table, or
// a note for an error the table does not name.
func stxFaultName(kind byte, code int) string {
	if kind == stxFaultNone || code == 0 {
		return ""
	}
	if code == stxErrOther {
		return "an error the table does not name"
	}
	if code < len(stxErrs) {
		return stxErrs[code].Error()
	}
	return "an unknown code"
}

// stxReader is the reader of one shard of a case. stxReader hands out the bytes it was given, as many as
// a caller asks for at a time. stxReader keeps what a record needs of a round. The reader counts how
// often it was called and how many bytes the first call was asked for. The reader counts the bytes it
// handed over in all. Where failsAt names a count of bytes the reader has reached, the next Read reports
// stxErrSource instead of a byte. A count below zero never fails.
type stxReader struct {
	data    []byte
	pos     int
	calls   int
	first   int
	failsAt int
}

// Read answers with the bytes of the shard that stand behind the position the reader reached, and with
// [io.EOF] once they are all handed over.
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

// stxWriter is the writer of one shard of a case. stxWriter takes limit bytes in all and reports
// stxErrSink for the bytes above that count. Where quiet is set, stxWriter reports no error at all. A
// call then ends with a write that came up short. stxWriter keeps the count of the writes it was handed
// and the number of bytes it took. The writer also keeps what it took: the bytes themselves while they are
// few, and their digest always.
type stxWriter struct {
	limit  int
	quiet  bool
	taken  int
	writes int
	small  []byte
	digest hash.Hash
}

// stxSink is the writer of a shard that takes every byte, which is what a case that tests no failure
// hands its outputs.
func stxSink() *stxWriter {
	return &stxWriter{limit: int(^uint(0) >> 1), digest: sha256.New()}
}

// stxFailingSink is the writer of a shard that takes limit bytes in all, quietly where quiet is set.
func stxFailingSink(limit int, quiet bool) *stxWriter {
	w := stxSink()
	w.limit, w.quiet = limit, quiet
	return w
}

// Write takes the bytes of p up to the limit of the writer, and reports the error of a writer that
// could not take all of it.
func (w *stxWriter) Write(p []byte) (int, error) {
	w.writes++
	n := len(p)
	if left := w.limit - w.taken; n > left {
		n = max(left, 0)
	}
	w.taken += n
	if len(w.small) <= stxInlineLimit {
		w.small = append(w.small, p[:n]...)
	}
	w.digest.Write(p[:n])
	if n < len(p) && !w.quiet {
		return n, stxErrSink
	}
	return n, nil
}

// stxResult is what the call of a case left behind: the error it answered with, the answer of Verify,
// and the streams it was handed.
type stxResult struct {
	err error
	ok  int
	in  []*stxReader
	out []*stxWriter
}

// The roles a generated run of bytes plays, which keep the streams of one call apart.
const (
	stxRoleData   byte = iota + 1 // a data shard of a block
	stxRoleObject                 // the object that Split cuts and Join writes back
	stxRoleExtra                  // the bytes a case adds behind an object
	stxRoleLost                   // the draw of the shards a Reconstruct case lost
)

// stxSeed folds the coordinates of a case and one run of bytes of it into the seed of the generator.
// Both halves of the comparison run it the same way, from the case alone. The label holds the method,
// the shape, the option set, the block size, the byte count, the case, the role and the index.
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
	const offset, prime = uint64(0xcbf29ce484222325), uint64(0x100000001b3)
	h := offset
	for _, b := range label {
		h ^= uint64(b)
		h *= prime
	}
	return h
}

// stxRand is splitmix64, the generator that fills the streams of a case. It draws 64-bit words, and
// fill takes the bytes of a word from the low byte up.
type stxRand struct{ state uint64 }

func (r *stxRand) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (r *stxRand) fill(p []byte) {
	for i := 0; i < len(p); {
		v := r.next()
		for k := 0; k < 8 && i < len(p); k++ {
			p[i] = byte(v >> (8 * k))
			i++
		}
	}
}

// stxBytes draws the bytes of one run of a case: one data shard of a block, or the object of a Split
// or a Join case.
func stxBytes(c stxCase, role byte, index, n int) []byte {
	out := make([]byte, n)
	(&stxRand{state: stxSeed(c, role, index)}).fill(out)
	return out
}

// stxLost is a set of count distinct shard indices of a case, drawn from the case alone, which the
// cases of [StreamEncoder.Reconstruct] lose.
func stxLost(c stxCase, count int) []int {
	total := c.data + c.parity
	r := &stxRand{state: stxSeed(c, stxRoleLost, 0)}
	lost := make([]int, 0, count)
	for len(lost) < count {
		candidate := int(r.next() % uint64(total))
		seen := false
		for _, index := range lost {
			seen = seen || index == candidate
		}
		if !seen {
			lost = append(lost, candidate)
		}
	}
	return lost
}

// stxStream builds the encoder of a case, with the block size of its round and the option set it
// names. The plain set goes through [NewStream] and every other one through [NewStreamC], so the table
// covers both constructors.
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

// stxMustStream is stxStream for a case whose shape every call has to build.
func stxMustStream(c stxCase) StreamEncoder {
	enc, err := stxStream(c)
	if err != nil {
		panic(fmt.Sprintf("the stream encoder of %s does not build: %v", c.name(), err))
	}
	return enc
}

// stxCodec is the in-memory codec of the shape of a case, which fills in the parity bytes that the
// readers of a Verify or a Reconstruct case hand back.
func stxCodec(c stxCase) Encoder {
	enc, err := New(c.data, c.parity)
	if err != nil {
		panic(fmt.Sprintf("the codec of %s does not build: %v", c.name(), err))
	}
	return enc
}

// stxBlock is the whole block of a case: the data shards the generator draws and the parity shards the
// codec of the shape computes for them. A case that hands the parity back as it was coded reads the
// block, and a case that lets the codec rebuild a shard compares against it.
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

// stxObject is the object of a Split or a Join case, and stxPerShard is the number of bytes one data
// shard of it holds.
func stxObject(c stxCase) []byte { return stxBytes(c, stxRoleObject, 0, c.size) }

func stxPerShard(c stxCase) int { return (c.size + c.data - 1) / c.data }

// stxDataShards is the list of data shards that the object of a case is cut into. The last shard is
// padded with zeros to the length of a shard. [StreamEncoder.Split] writes that layout, and
// [StreamEncoder.Join] reads it back.
func stxDataShards(c stxCase, object []byte) [][]byte {
	per, shards := stxPerShard(c), make([][]byte, c.data)
	for i := range shards {
		shard := make([]byte, per)
		copy(shard, object[min(i*per, len(object)):min((i+1)*per, len(object))])
		shards[i] = shard
	}
	return shards
}

// stxReaders turns the readers of a case into the list a call is handed, where a reader the case
// dropped is a nil entry.
func stxReaders(in []*stxReader) []io.Reader {
	list := make([]io.Reader, len(in))
	for i, r := range in {
		if r != nil {
			list[i] = r
		}
	}
	return list
}

// stxWriters turns the writers of a case into the list a call is handed, where a writer the case
// dropped is a nil entry.
func stxWriters(out []*stxWriter) []io.Writer {
	list := make([]io.Writer, len(out))
	for i, w := range out {
		if w != nil {
			list[i] = w
		}
	}
	return list
}

// stxHalf is the byte count that the cases which fail in the middle of a shard work from. A stream that
// reached stxHalf handed over or took some of a shard, but not all of it.
func stxHalf(size int) int {
	if size <= 2 {
		return 1
	}
	return size / 2
}

// stxHas says whether the set of lost shards names index.
func stxHas(lost []int, index int) bool {
	for _, e := range lost {
		if e == index {
			return true
		}
	}
	return false
}

// stxRun makes the call of a case and returns what it left behind. Both halves of the comparison call
// this, so the streams of a record are rebuilt rather than read from the file.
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

// stxRunEncode drives [StreamEncoder.Encode] over the data readers and the parity writers of a case.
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
	case 1: // the reader of one data shard is missing from the call
		in[1%c.data] = nil
	case 2: // the reader of one data shard fails on its first byte
		in[1%c.data].failsAt = 0
	case 3: // the reader of the first data shard fails after half of its bytes
		in[0].failsAt = stxHalf(c.size)
	case 4: // the writer of one parity shard refuses every byte
		out[1%c.parity] = stxFailingSink(0, false)
	case 5: // the writer of the first parity shard refuses the bytes above half a shard
		out[0] = stxFailingSink(stxHalf(c.size), false)
	case 6: // the reader of one data shard holds one byte less than the rest
		in[1%c.data].data = in[1%c.data].data[:c.size-1]
	case 7: // no reader holds a byte
		for i := range in {
			in[i] = &stxReader{failsAt: -1}
		}
	case 8: // the list of readers is one short
		in = in[:c.data-1]
	case 9: // the list of writers is one short
		out = out[:c.parity-1]
	case 10: // no writer is there at all
		for i := range out {
			out[i] = nil
		}
	case 11: // a writer takes fewer bytes than the shard holds and reports nothing
		out[0] = stxFailingSink(stxHalf(c.size), true)
	}

	err := enc.Encode(stxReaders(in), stxWriters(out))
	return stxResult{err: err, in: in, out: out}
}

// stxRunVerify drives [StreamEncoder.Verify] over the readers of a whole block. Cases 2 and 3 change a
// byte of the block behind the parity that was coded for it, which is what a check has to catch.
func stxRunVerify(c stxCase) stxResult {
	enc := stxMustStream(c)
	block := stxBlock(c, c.size)
	in := make([]*stxReader, len(block))
	for i := range in {
		in[i] = &stxReader{data: block[i], failsAt: -1}
	}

	switch c.caseIdx {
	case 1: // the reader of one parity shard is missing from the call
		in[c.data+1%c.parity] = nil
	case 2: // one byte of a parity shard is not the parity byte the block was coded with
		shard := append([]byte{}, block[c.data+1%c.parity]...)
		shard[0] ^= 0xA5
		in[c.data+1%c.parity] = &stxReader{data: shard, failsAt: -1}
	case 3: // one byte of a data shard changed after its parity was coded
		shard := append([]byte{}, block[1%c.data]...)
		shard[len(shard)-1] ^= 0x5A
		in[1%c.data] = &stxReader{data: shard, failsAt: -1}
	case 4: // the reader of one shard fails on its first byte
		in[1%len(block)].failsAt = 0
	case 5: // the reader of one shard holds one byte less than the rest
		in[1%len(block)].data = in[1%len(block)].data[:c.size-1]
	case 6: // no reader holds a byte
		for i := range in {
			in[i] = &stxReader{failsAt: -1}
		}
	case 7: // the list of readers is one short
		in = in[:len(block)-1]
	}

	ok, err := enc.Verify(stxReaders(in))
	res := stxResult{err: err, in: in}
	if ok {
		res.ok = 1
	}
	return res
}

// stxRunReconstruct drives [StreamEncoder.Reconstruct] over the readers and the writers of a case. The
// readers hold the shards the case kept and the writers stand where it lost them, so what a writer took
// is what the codec rebuilt for a shard.
func stxRunReconstruct(c stxCase) stxResult {
	enc := stxMustStream(c)
	total := c.data + c.parity
	block := stxBlock(c, c.size)

	// The lost set names the shards the call hands no reader for. Two cases lose a fixed index, so that
	// the answer of a shape does not turn on a draw, and the rest draw theirs from the case.
	var lost []int
	switch c.caseIdx {
	case 0: // one data shard is rebuilt
		lost = []int{1 % c.data}
	case 1: // one parity shard is rebuilt, which asks for the parity rows too
		lost = []int{c.data + 1%c.parity}
	case 2: // a data shard and the first parity shard are rebuilt
		lost = []int{1 % c.data, c.data}
	case 3: // too few shards are left to the readers for a reconstruction
		lost = stxLost(c, min(c.parity+1, total))
	case 4: // no reader holds a shard at all
		lost = stxLost(c, total)
	case 5: // a reader that is there fails halfway through its shard
		lost = []int{1 % c.data}
	case 6: // the writer of a rebuilt shard refuses every byte
		lost = []int{1 % c.data}
	case 7: // no writer is there to take a rebuilt shard
		lost = []int{1 % c.data}
	case 8: // one index of both lists holds a stream, which are the two a shard cannot be at once
		lost = []int{1 % c.data}
	}

	valid := make([]*stxReader, total)
	fill := make([]*stxWriter, total)
	for i := range valid {
		if !stxHas(lost, i) {
			valid[i] = &stxReader{data: block[i], failsAt: -1}
		}
	}
	for _, index := range lost {
		fill[index] = stxSink()
	}

	switch c.caseIdx {
	case 5: // the reader of the highest shard index fails at the same byte of its shard
		// One reader of a round fails, and no other. A round in which several readers fail at once has no
		// fixed answer when the shards are read at the same time. The shard that a call names then depends
		// on which goroutine reached its failure first.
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

// stxRunSplit drives [StreamEncoder.Split] over the object of a case and the writers of its data
// shards.
func stxRunSplit(c stxCase) stxResult {
	enc := stxMustStream(c)
	object := stxObject(c)
	out := make([]*stxWriter, c.data)
	for i := range out {
		out[i] = stxSink()
	}
	claim := int64(c.size)

	switch c.caseIdx {
	case 1: // the list of writers is one short
		out = out[:c.data-1]
	case 2: // the list of writers holds one too many
		out = append(out, stxSink())
	case 3: // the writer of one data shard is missing from the call
		out[1%c.data] = nil
	case 4: // the object stops short of the length the call was told about
		object = object[:len(object)-1]
	case 5: // the object holds more bytes than the call was told about, and the extra ones are left be
		object = append(object, stxBytes(c, stxRoleExtra, 0, 7)...)
	case 6: // the writer of one data shard refuses every byte
		out[1%c.data] = stxFailingSink(0, false)
	case 7: // the writer of the first data shard takes half a shard and reports nothing
		out[0] = stxFailingSink(stxHalf(stxPerShard(c)), true)
	case 8: // the object holds no byte
		claim = 0
	}

	err := enc.Split(bytes.NewReader(object), stxWriters(out), claim)
	return stxResult{err: err, out: out}
}

// stxRunJoin drives [StreamEncoder.Join] over the data shards of the object of a case and one writer.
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
	case 1: // the writer is asked for more bytes than the object holds
		claim = int64(c.size) + 1
	case 2: // the writer is asked for nothing
		claim = 0
	case 3: // the reader of one data shard is missing from the call
		in[1%c.data] = nil
	case 4: // the list of readers is one short
		in = in[:c.data-1]
	case 5: // the list of readers holds one too many, and the extra one is never read
		in = append(in, &stxReader{data: object, failsAt: -1})
	case 6: // the writer refuses every byte it is offered
		out[0] = stxFailingSink(0, false)
	case 7: // the reader of one data shard fails halfway through the shard
		in[1%c.data].failsAt = stxHalf(len(parts[1%c.data]))
	}

	err := enc.Join(out[0], stxReaders(in), claim)
	return stxResult{err: err, in: in, out: out}
}

// stxOut is the path of the record file: the file that the writer half writes and the file that the
// replay half reads when it is named. A plain go test leaves it empty, and the replay then takes the
// file committed next to it.
var stxOut = flag.String("rs-stream", "",
	"the path of the stream record file, which the writer writes and the replay reads")

// stxRecordFile is the record file of the comparison, committed next to the test that replays it.
const stxRecordFile = "testdata/rs_stream.bin"
