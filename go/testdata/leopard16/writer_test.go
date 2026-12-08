package reedsolomon

// This file is the writer of the record file of the GF(2^16) Leopard codec of the kernels
// repository. It runs inside a copy of this package, not inside that repository: the file is
// committed under go/testdata/leopard16/ of the kernels repository, where the go command never
// compiles it, and the run that refreshes the record file copies it into a writable copy of this
// package, runs the test below there, and names the file to write with
// -args -leo16-vectors=<path>.
//
// The record file holds what this package computes for a table of shapes and loss patterns: the
// parity shards of an encode, the shards a rebuild writes, the shards Split lays out, the bytes
// Join writes, and the error a call reports for an input it refuses. The portable codec of the
// kernels repository replays every record and has to reach the same bytes, which is how a codec
// that says it computes the same thing as this one is held to that claim.
//
// A call record names the method it replayed, the shape, the shard size of the case, a case number,
// the shard list the call was handed, the generator that filled that list, and what the call
// answered. The bytes of an input shard are not in the file: both sides fill a shard with the
// generator below, seeded from the shape, the size and the case number named in the record, so the
// file carries only the answer. A shard the file stores is small enough to be there as bytes, or it
// is in the file as its SHA-256 digest, which keeps the committed file far below the size of the
// blocks the big shapes make.
//
// leoCases says which generator filled the shards of a record. A rebuild record names the encode
// case of the same shape and size, because the block it hands over is the block that encode case
// produced with the lost shards taken out of it.

import (
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"testing"
)

// leoVectorsOut is the path of the record file to write. A plain go test leaves it empty and skips
// the test, so a normal run of this package never rewrites a file.
var leoVectorsOut = flag.String("leo16-vectors", "", "the path of the GF(2^16) Leopard record file to write")

// leoVectorMagic starts the file, so that a reader can tell the file from any other file.
const leoVectorMagic = "LEO16V01"

// leoInlineLimit is the largest shard the file stores as bytes. It stores a larger shard as its
// SHA-256 digest.
const leoInlineLimit = 512

// leoInlineLayout is the largest whole layout of Split the file stores as bytes.
const leoInlineLayout = 512

// The record tags of the file. A record starts with its tag.
const (
	leoRecordTable  byte = 1
	leoRecordDigest byte = 2
	leoRecordSample byte = 3
	leoRecordCall   byte = 4
)

// The table kinds of a table record: the tables a codec has to share to encode the same bytes.
const (
	leoTableLog byte = iota
	leoTableExp
	leoTableSkew
	leoTableWalsh
	leoTableMul16
)

// The methods of a call record, which name the call the record replayed.
const (
	leoMethodEncode byte = iota + 1
	leoMethodVerify
	leoMethodReconstruct
	leoMethodReconstructData
	leoMethodReconstructSome
	leoMethodSplit
	leoMethodJoin
	leoMethodEncodeIdx
	leoMethodDecodeIdx
	leoMethodUpdate
	leoMethodShardSizeMultiple
	leoMethodNew
)

// The required-list lengths of a ReconstructSome record.
const (
	leoRequiredTotal byte = iota
	leoRequiredData
)

// leoCases names the generator that filled the input shards of a record, so that a reader fills the
// very same bytes without being told the case number of another record.
type leoCases struct {
	method byte
	size   int
	caseNo int
}

// leoEncodeCase is the generator of the block of a shape and shard size, which is what an encode
// record checks and what a rebuild record hands over.
func leoEncodeCase(size, caseNo int) leoCases {
	return leoCases{method: leoMethodEncode, size: size, caseNo: caseNo}
}

// leoShapes returns the shapes of the records: shapes with more than 256 shards, which this package
// picks for the caller, and small shapes, which the record reaches by forcing the codec.
func leoShapes() (big, small [][2]int) {
	big = [][2]int{
		{256, 32},  // the smallest total above 256 of the set
		{300, 100}, // more data groups than one
		{600, 40},
		{511, 129}, // the data shards fill a whole transform
		{1000, 64}, // the rebuild of this shape transforms over 2048 buffers
		{128, 200}, // more parity shards than data shards
	}
	small = [][2]int{
		{1, 1},
		{1, 2},
		{2, 1},
		{2, 2},
		{3, 1},
		{5, 2}, // a parity count above a small data count
		{3, 5},
		{4, 3},
		{7, 9},
		{12, 4},
		{17, 14},
		{64, 33},
	}
	return big, small
}

// leoAllShapes is every shape of the file, the big ones first.
func leoAllShapes() [][2]int {
	big, small := leoShapes()
	return append(append([][2]int{}, big...), small...)
}

// leoEncodeSizes are the shard sizes of the encode records, in bytes: one unit of the codec, two
// units, and a size that spans several cache lines.
var leoEncodeSizes = []int{64, 128, 4096}

// leoChunkShapes are the shapes that also get the shard sizes above the chunk a transform pass works
// on, so that a record crosses the chunk boundary.
var leoChunkShapes = [][2]int{{4, 3}, {12, 4}, {17, 14}, {300, 100}}

// leoChunkSizes are those shard sizes, in bytes.
var leoChunkSizes = []int{65536, 87360, 100032}

// leoReconstructSizes are the shard sizes of the rebuild records, in bytes.
var leoReconstructSizes = []int{64, 4096}

// leoBuildCases are the shapes a codec refuses, and the largest shapes it accepts.
var leoBuildCases = [][2]int{
	{0, 1}, {-1, 4}, {4, -1}, {0, 0}, {1, 0},
	{60000, 60000}, {65536, 1}, {65535, 1}, {32769, 32768}, {40000, 20000}, {33000, 32000},
	{60000, 3000}, {32768, 32768},
}

// TestWriteLeopard16Vectors writes the record file of the GF(2^16) Leopard codec, and only when the
// flag -leo16-vectors names a path.
func TestWriteLeopard16Vectors(t *testing.T) {
	if *leoVectorsOut == "" {
		t.Skip("pass -args -leo16-vectors=<path> to write the record file")
	}
	path := filepath.FromSlash(*leoVectorsOut)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}

	w := &leoWriter{counts: map[string]int{}}
	// The tables of the field are built when the first codec of the field is built, and the file
	// holds them before any codec is built here.
	initConstants()
	w.bytes([]byte(leoVectorMagic))
	w.tables()
	w.sample()
	w.buildRecords()
	w.encodeRecords()
	w.reconstructRecords()
	w.splitRecords()
	w.joinRecords()
	w.callRecords()

	if err := os.WriteFile(path, w.buf, 0o644); err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(w.counts))
	for name := range w.counts {
		names = append(names, name)
	}
	sort.Strings(names)
	t.Logf("wrote %s: %d bytes, %d records", path, len(w.buf), w.records)
	for _, name := range names {
		t.Logf("records %s=%d", name, w.counts[name])
	}
}

// leoWriter builds the file in memory and counts the records it holds, per record name.
type leoWriter struct {
	buf     []byte
	records int
	counts  map[string]int
}

func (w *leoWriter) u8(v byte)      { w.buf = append(w.buf, v) }
func (w *leoWriter) u16(v int)      { w.buf = binary.LittleEndian.AppendUint16(w.buf, uint16(v)) }
func (w *leoWriter) u32(v int)      { w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(v)) }
func (w *leoWriter) i32(v int)      { w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(int32(v))) }
func (w *leoWriter) bytes(p []byte) { w.buf = append(w.buf, p...) }

// count adds one record to the tally a run prints.
func (w *leoWriter) count(name string) {
	w.counts[name]++
	w.records++
}

// header writes the fields that name a call record: the method, the shape, the shard size and the
// case number of the call, and the generator that filled the shard list the record describes. The
// shape counts are 32-bit and signed, because the records of the constructor rules ask for shapes
// with a negative or a 65536 shard count, and a narrower field would rename those shapes.
func (w *leoWriter) header(method byte, data, parity, size, caseIdx int, fill leoCases) {
	w.u8(leoRecordCall)
	w.u8(method)
	w.i32(data)
	w.i32(parity)
	w.u32(size)
	w.u32(caseIdx)
	w.u8(fill.method)
	w.u32(fill.size)
	w.u32(fill.caseNo)
}

// inputs writes the shard list a call was handed as runs of equal lengths, where a length of 0 is a
// shard the caller left out. A Split record names its buffer instead: the length first and the
// capacity second.
func (w *leoWriter) inputs(lengths []int) {
	w.u16(leoRunCount(lengths))
	for i := 0; i < len(lengths); {
		j := i + 1
		for j < len(lengths) && lengths[j] == lengths[i] {
			j++
		}
		w.u16(j - i)
		w.u32(lengths[i])
		i = j
	}
}

func leoRunCount(lengths []int) int {
	runs := 0
	for i := 0; i < len(lengths); {
		j := i + 1
		for j < len(lengths) && lengths[j] == lengths[i] {
			j++
		}
		runs++
		i = j
	}
	return runs
}

// result writes what a call returned: nothing when it returned no error, and the message of the
// error it did return. A reader compares the message with the message of its own error, so a codec
// that reports the right problem in the wrong words fails.
func (w *leoWriter) result(err error) {
	if err == nil {
		w.u8(0)
		return
	}
	w.u8(1)
	msg := []byte(err.Error())
	w.u16(len(msg))
	w.bytes(msg)
}

// expect writes the expected value of one shard: its bytes when it is small enough, and its
// SHA-256 digest otherwise. The length is always there, because the length of a shard is part of
// what a reader has to get right.
func (w *leoWriter) expect(sh []byte) {
	w.u32(len(sh))
	if len(sh) <= leoInlineLimit {
		w.u8(0)
		w.bytes(sh)
		return
	}
	sum := sha256.Sum256(sh)
	w.u8(1)
	w.bytes(sum[:])
}

// tables writes the field tables of this package, so that a reader compares the tables it builds
// itself against the ones this package multiplies with, one by one.
func (w *leoWriter) tables() {
	table := func(kind byte, entries []ffe) {
		w.u8(leoRecordTable)
		w.u8(kind)
		w.u32(len(entries) * 2)
		for _, e := range entries {
			w.u16(int(e))
		}
	}
	table(leoTableLog, logLUT[:])
	table(leoTableExp, expLUT[:])
	table(leoTableSkew, fftSkew[:])
	table(leoTableWalsh, logWalsh[:])

	// The multiply table is 64 MiB, so the file holds its digest rather than its bytes. A reader
	// hashes the table it built the same way.
	w.u8(leoRecordDigest)
	w.u8(leoTableMul16)
	label := []byte("mul16LUTs")
	w.u32(len(label))
	w.bytes(label)
	w.bytes(leoMulDigest())
}

// leoMulDigest is the digest of the whole multiply table of the field, taken over the low row and the
// high row of every constant in that order.
func leoMulDigest() []byte {
	h := sha256.New()
	var scratch [1024]byte
	for _, lut := range mul16LUTs[:] {
		for i, e := range lut.Lo {
			binary.LittleEndian.PutUint16(scratch[i*2:], uint16(e))
		}
		for i, e := range lut.Hi {
			binary.LittleEndian.PutUint16(scratch[512+i*2:], uint16(e))
		}
		h.Write(scratch[:])
	}
	return h.Sum(nil)
}

// sample writes the digest of a fixed payload, so that a reader checks its own digest
// implementation against this package's before it trusts a single digest of the file.
func (w *leoWriter) sample() {
	payload := []byte("leopard16-vectors-digest-sample")
	sum := sha256.Sum256(payload)
	w.u8(leoRecordSample)
	w.u32(len(payload))
	w.bytes(payload)
	w.bytes(sum[:])
}

// leoCodec builds the codec a record encodes with and checks that it really is the GF(2^16) Leopard
// codec: the shard unit the codec works on tells the two Leopard codecs and the matrix codec apart.
// A shape above 256 shards is built the way a caller builds it, through New, so that the records of
// those shapes also show that New picks this codec. A shape at or below 256 shards asks for the
// codec by name, which is how the file covers the small shapes too. A shape that cannot be built
// panics, which fails the run that asked for the file.
func leoCodec(data, parity int) Encoder {
	var opts []Option
	forced := data+parity <= 256
	if forced {
		opts = append(opts, WithLeopardGF16(true))
	}
	enc, err := New(data, parity, opts...)
	if err != nil {
		panic(fmt.Sprintf("new %dx%d forced %v: %v", data, parity, forced, err))
	}
	ext, ok := enc.(Extensions)
	if !ok {
		panic(fmt.Sprintf("%dx%d is no Extensions", data, parity))
	}
	if got := ext.ShardSizeMultiple(); got != 64 {
		panic(fmt.Sprintf("%dx%d is not the GF(2^16) Leopard codec: shard multiple %d", data, parity, got))
	}
	return enc
}

// leoNew16 calls the constructor of the codec itself, which is whose shape rules a build record
// holds. The work allocator is the one New would have given the codec.
func leoNew16(data, parity int) (Extensions, error) {
	o := defaultOptions
	o.workAlloc = &defaultWorkAllocator{}
	return newFF16(data, parity, o)
}

// leoFilled returns a shard list of the given lengths whose shards the generator filled.
func leoFilled(cases leoCases, data, parity int, lengths []int) [][]byte {
	shards := make([][]byte, len(lengths))
	for i, l := range lengths {
		if l == 0 {
			continue
		}
		shards[i] = make([]byte, l)
		(&leoRand{state: leoSeed(cases.method, data, parity, cases.size, cases.caseNo, i)}).fill(shards[i])
	}
	return shards
}

// leoBlock returns the complete block of a record: the generated data shards and the parity shards
// this package computes for them.
func leoBlock(enc Encoder, data, parity, size int, cases leoCases) [][]byte {
	shards := leoFilled(cases, data, parity, leoLengths(data+parity, size))
	for i := data; i < data+parity; i++ {
		shards[i] = make([]byte, size)
	}
	if err := enc.Encode(shards); err != nil {
		panic(fmt.Sprintf("encode %dx%d size %d: %v", data, parity, size, err))
	}
	return shards
}

func leoLengths(count, size int) []int {
	lengths := make([]int, count)
	for i := range lengths {
		lengths[i] = size
	}
	return lengths
}

// leoShardLengths is the length of every shard of a list, where a shard the caller left out has no
// length.
func leoShardLengths(shards [][]byte) []int {
	lengths := make([]int, len(shards))
	for i, shard := range shards {
		if shard != nil {
			lengths[i] = len(shard)
		}
	}
	return lengths
}

// buildRecords writes the shape rules of the constructor: the shapes it refuses and the error it
// refuses each with, and the shard counts it reports for the shapes it accepts.
func (w *leoWriter) buildRecords() {
	for caseIdx, shape := range leoBuildCases {
		_, err := leoNew16(shape[0], shape[1])
		w.header(leoMethodNew, shape[0], shape[1], 0, caseIdx, leoCases{})
		w.inputs(nil)
		w.result(err)
		if err == nil {
			w.u32(shape[0])
			w.u32(shape[1])
			w.u32(shape[0] + shape[1])
		}
		w.count("new")
	}
	for caseIdx, shape := range leoAllShapes() {
		ext, err := leoNew16(shape[0], shape[1])
		if err != nil {
			panic(fmt.Sprintf("new %dx%d: %v", shape[0], shape[1], err))
		}
		w.header(leoMethodNew, shape[0], shape[1], 0, 500+caseIdx, leoCases{})
		w.inputs(nil)
		w.result(nil)
		w.u32(ext.DataShards())
		w.u32(ext.ParityShards())
		w.u32(ext.TotalShards())
		w.count("new")

		w.header(leoMethodShardSizeMultiple, shape[0], shape[1], 0, 500+caseIdx, leoCases{})
		w.inputs(nil)
		w.result(nil)
		w.u32(ext.ShardSizeMultiple())
		w.count("shardsizemultiple")
	}
}

// encodeRecords writes the parity this package computes for the generated data shards of every shape
// and shard size.
func (w *leoWriter) encodeRecords() {
	for _, shape := range leoAllShapes() {
		data, parity := shape[0], shape[1]
		enc := leoCodec(data, parity)
		sizes := leoEncodeSizes
		for _, chunk := range leoChunkShapes {
			if chunk == shape {
				sizes = append(append([]int{}, leoEncodeSizes...), leoChunkSizes...)
			}
		}
		for _, size := range sizes {
			cases := leoEncodeCase(size, 0)
			shards := leoBlock(enc, data, parity, size, cases)
			w.header(leoMethodEncode, data, parity, size, 0, cases)
			w.inputs(leoLengths(data+parity, size))
			w.result(nil)
			w.u16(parity)
			for _, shard := range shards[data:] {
				w.expect(shard)
			}
			w.count("encode")
		}
	}
}

// reconstructRecords writes what the codec rebuilds for every lost shard set of a shape. The block
// starts complete; the run drops the lost shards, rebuilds them, and checks that the whole block is
// the block it started with. The file holds the rebuilt shards and the digest of the whole block
// afterwards, which covers the shards the call left alone.
func (w *leoWriter) reconstructRecords() {
	for _, shape := range leoAllShapes() {
		data, parity := shape[0], shape[1]
		enc := leoCodec(data, parity)
		for _, size := range leoReconstructSizes {
			cases := leoEncodeCase(size, 0)
			block := leoBlock(enc, data, parity, size, cases)
			sets := leoLostSets(data, parity, size)
			for caseIdx, lost := range sets {
				w.reconstructCase(enc, data, parity, size, caseIdx, lost, block, cases, leoMethodReconstruct, leoRequiredTotal)
				w.reconstructCase(enc, data, parity, size, caseIdx, lost, block, cases, leoMethodReconstructData, leoRequiredTotal)
				w.reconstructCase(enc, data, parity, size, caseIdx, lost, block, cases, leoMethodReconstructSome, leoRequiredTotal)
				w.reconstructCase(enc, data, parity, size, caseIdx, lost, block, cases, leoMethodReconstructSome, leoRequiredData)
			}
		}
	}
}

// reconstructCase writes one rebuild record. method names the call and, for ReconstructSome,
// requiredLen picks the length of the required list.
func (w *leoWriter) reconstructCase(enc Encoder, data, parity, size, caseIdx int, lost []int, block [][]byte, cases leoCases, method, requiredLen byte) {
	dataOnly := method == leoMethodReconstructData || method == leoMethodReconstructSome && requiredLen == leoRequiredData
	name := "reconstruct"
	switch method {
	case leoMethodReconstructData:
		name = "reconstructdata"
	case leoMethodReconstructSome:
		if requiredLen == leoRequiredData {
			name = "reconstructsome-data"
		} else {
			name = "reconstructsome-total"
		}
	}

	shards := make([][]byte, len(block))
	copy(shards, block)
	lengths := leoLengths(len(block), size)
	for _, idx := range lost {
		shards[idx] = nil
		lengths[idx] = 0
	}

	var required []bool
	switch {
	case method == leoMethodReconstructData:
	case requiredLen == leoRequiredData:
		required = make([]bool, data)
		for i := range required {
			required[i] = true
		}
	default:
		required = make([]bool, data+parity)
		for i := range required {
			required[i] = true
		}
	}

	var err error
	switch {
	case method == leoMethodReconstructData:
		err = enc.ReconstructData(shards)
	case method == leoMethodReconstructSome:
		err = enc.ReconstructSome(shards, required)
	default:
		err = enc.Reconstruct(shards)
	}
	if err != nil {
		panic(fmt.Sprintf("rebuild %dx%d size %d lost %v: %v", data, parity, size, lost, err))
	}
	for i := range shards {
		// A call that only rebuilds the data shards leaves a missing parity shard as empty as the
		// caller handed it over.
		want := size
		if dataOnly && i >= data && leoInSet(lost, i) {
			want = 0
		}
		if len(shards[i]) != want {
			panic(fmt.Sprintf("rebuild %dx%d size %d lost %v: shard %d has len %d, want %d", data, parity, size, lost, i, len(shards[i]), want))
		}
		for j := range shards[i] {
			if shards[i][j] != block[i][j] {
				panic(fmt.Sprintf("rebuild %dx%d size %d lost %v: shard %d byte %d differs", data, parity, size, lost, i, j))
			}
		}
	}

	w.header(method, data, parity, size, caseIdx, cases)
	w.inputs(lengths)
	w.result(nil)
	if method == leoMethodReconstructSome {
		w.u8(requiredLen)
	}
	w.u16(len(lost))
	for _, idx := range lost {
		w.u16(idx)
	}
	w.u16(len(lost))
	for _, idx := range lost {
		// A call that only rebuilds the data shards leaves a missing parity shard empty, which is
		// part of what the record pins down.
		w.expect(shards[idx])
	}
	w.bytes(leoLayoutDigest(shards))
	w.count(name)
}

// leoLayoutDigest is the digest of a whole block, with the length of every shard in front of its
// bytes so that two layouts of the same bytes cannot share a digest.
func leoLayoutDigest(shards [][]byte) []byte {
	h := sha256.New()
	var lenBuf [4]byte
	for _, shard := range shards {
		binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(shard)))
		h.Write(lenBuf[:])
		h.Write(shard)
	}
	return h.Sum(nil)
}

// leoLostSets returns the lost shard sets of a shape: every single shard where the shape is small
// enough for that to be worth the records, and three sets the generator draws, each with between 1
// and the parity count of shards lost.
func leoLostSets(data, parity, size int) [][]int {
	total := data + parity
	sets := [][]int{}
	add := func(set []int) {
		for _, other := range sets {
			if leoSameSet(other, set) {
				return
			}
		}
		sets = append(sets, set)
	}
	if total <= 40 {
		for i := range total {
			add([]int{i})
		}
	} else {
		// A shape of hundreds of shards does not get a record per lost shard; the positions below
		// stand for the parts of a block a lost shard can come from.
		for _, i := range []int{0, data / 2, data - 1, data, data + parity/2, total - 1} {
			if i >= 0 && i < total {
				add([]int{i})
			}
		}
	}
	r := &leoRand{state: leoSeed(leoMethodReconstruct, data, parity, size, 0, 99)}
	for range 3 {
		count := 1 + int(r.next()%uint64(parity))
		if count > total {
			count = total
		}
		lost := make([]int, 0, count)
		for len(lost) < count {
			candidate := int(r.next() % uint64(total))
			if !leoInSet(lost, candidate) {
				lost = append(lost, candidate)
			}
		}
		add(lost)
	}
	return sets
}

func leoSameSet(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for _, v := range a {
		if !leoInSet(b, v) {
			return false
		}
	}
	return true
}

func leoInSet(set []int, v int) bool {
	for _, e := range set {
		if e == v {
			return true
		}
	}
	return false
}

// splitRecords writes the shards Split returns for a data buffer of several lengths and several
// spare capacities. The record holds the count of shards, their common length, and either the bytes
// of the whole layout or its digest.
func (w *leoWriter) splitRecords() {
	lengths := []int{0, 1, 63, 64, 127, 1000, 4096, 4097, 100003}
	for _, shape := range leoAllShapes() {
		data, parity := shape[0], shape[1]
		enc := leoCodec(data, parity)
		for caseIdx, length := range lengths {
			perShard := ((length+data-1)/data + 63) &^ 63
			need := perShard * (data + parity)
			// Three capacities: exactly the block, room for the whole block inside the buffer, and
			// room half way to the whole block, which is the case Split pads out.
			capacity := length
			switch caseIdx % 3 {
			case 1:
				capacity = need
			case 2:
				capacity = length + (need-length)/2
			}
			if capacity < length {
				capacity = length
			}
			cases := leoCases{method: leoMethodSplit, size: length, caseNo: caseIdx}
			buf := make([]byte, capacity)[:length]
			(&leoRand{state: leoSeed(cases.method, data, parity, cases.size, cases.caseNo, 0)}).fill(buf)

			shards, err := enc.Split(buf)
			w.header(leoMethodSplit, data, parity, length, caseIdx, cases)
			w.inputs([]int{length, capacity})
			w.result(err)
			if err != nil {
				w.count("split-error")
				continue
			}
			if len(shards) > 0 {
				for _, shard := range shards {
					if len(shard) != len(shards[0]) {
						panic(fmt.Sprintf("split %dx%d length %d: shards of different length", data, parity, length))
					}
				}
			}
			w.u16(len(shards))
			w.u32(len(shards[0]))
			if len(shards)*len(shards[0]) <= leoInlineLayout {
				w.u8(0)
				for _, shard := range shards {
					w.bytes(shard)
				}
			} else {
				w.u8(1)
				w.bytes(leoLayoutDigest(shards))
			}
			w.count("split")
		}
	}
}

// joinRecords writes what Join produces out of the block of a record, including the inputs Join
// refuses.
func (w *leoWriter) joinRecords() {
	for _, shape := range leoAllShapes() {
		data, parity := shape[0], shape[1]
		enc := leoCodec(data, parity)
		for caseIdx := range 6 {
			size := []int{64, 64, 128, 4096, 64, 128}[caseIdx]
			cases := leoEncodeCase(size, 0)
			block := leoBlock(enc, data, parity, size, cases)
			shards := make([][]byte, len(block))
			copy(shards, block)
			outSize := size * data
			switch caseIdx {
			case 1: // fewer shards than the shape has data shards
				shards = shards[:data-1]
			case 2: // a data shard the caller left out
				shards[0] = nil
			case 3: // less to write than the block holds
				outSize = size*data - 1
			case 4: // nothing to write
				outSize = 0
			case 5: // more to write than the block holds
				outSize = size*data + 1
			}
			buf := &leoBuffer{}
			err := enc.Join(buf, shards, outSize)
			w.header(leoMethodJoin, data, parity, outSize, caseIdx, cases)
			w.inputs(leoShardLengths(shards))
			w.result(err)
			if err != nil {
				w.count("join-error")
				continue
			}
			w.u32(len(buf.buf))
			w.expect(buf.buf)
			w.count("join")
		}
	}
}

// callRecords writes the calls that report an error and the calls a codec of this kind does not
// support.
func (w *leoWriter) callRecords() {
	for _, shape := range leoAllShapes() {
		data, parity := shape[0], shape[1]
		enc := leoCodec(data, parity)

		// The calls that ask for one shard at a time are not supported.
		for _, method := range []byte{leoMethodEncodeIdx, leoMethodDecodeIdx, leoMethodUpdate} {
			cases := leoCases{method: method, size: 64, caseNo: 0}
			shards := leoFilled(cases, data, parity, leoLengths(data+parity, 64))
			w.header(method, data, parity, 64, 0, cases)
			w.inputs(leoLengths(data+parity, 64))
			w.result(leoCallMethod(enc, method, data, parity, shards))
			w.count("notsupported")
		}

		// Encode and Verify over a shard list that does not fit the shape, or over shards the codec
		// cannot work on. The size of a case is the shard size the size rule of the codec looks at.
		type shardCase struct {
			size  int
			count int
			skip  bool
		}
		cases := []shardCase{
			{size: 64, count: data + parity - 1},
			{size: 64, count: data + parity + 1},
			{size: 0, count: data + parity},
			{size: 63, count: data + parity},
			{size: 100, count: data + parity},
			{size: 4095, count: data + parity},
			{size: 64, count: data + parity, skip: true},
		}
		for caseIdx, c := range cases {
			lengths := leoLengths(c.count, c.size)
			if c.skip {
				lengths[c.count-1] = c.size + 64
			}
			fill := leoCases{method: leoMethodEncode, size: c.size, caseNo: 1000 + caseIdx}
			shards := leoFilled(fill, data, parity, lengths)

			w.header(leoMethodEncode, data, parity, c.size, 1000+caseIdx, fill)
			w.inputs(lengths)
			w.result(enc.Encode(shards))
			w.count("encode-error")

			w.header(leoMethodVerify, data, parity, c.size, 1000+caseIdx, fill)
			w.inputs(lengths)
			ok, err := enc.Verify(shards)
			w.result(err)
			if err == nil {
				w.u8(leoBool(ok))
			}
			w.count("verify")
		}

		// Verify over a good block answers true, and over a block with one flipped parity byte
		// answers false.
		for _, flip := range []bool{false, true} {
			fill := leoEncodeCase(64, 0)
			block := leoBlock(enc, data, parity, 64, fill)
			if flip {
				block[data][0] ^= 1
			}
			ok, err := enc.Verify(block)
			if err != nil {
				panic(fmt.Sprintf("verify %dx%d: %v", data, parity, err))
			}
			w.header(leoMethodVerify, data, parity, 64, 10+bool2int(flip), fill)
			w.inputs(leoLengths(data+parity, 64))
			w.result(nil)
			w.u8(leoBool(ok))
			w.count("verify")
		}

		// Rebuild over a shard list that does not fit the shape, that holds too few present shards,
		// or that holds shards the codec cannot work on.
		type rebuildCase struct {
			size     int
			count    int
			present  int
			mismatch bool
		}
		rebuildCases := []rebuildCase{
			{size: 64, count: data + parity - 1, present: data},
			{size: 64, count: data + parity + 1, present: data},
			{size: 64, count: data + parity, present: data - 1},
			{size: 64, count: data + parity, present: 0},
			{size: 63, count: data + parity, present: data},
			{size: 4095, count: data + parity, present: data},
			{size: 64, count: data + parity, present: data, mismatch: true},
			{size: 64, count: data + parity, present: data},
		}
		for caseIdx, c := range rebuildCases {
			lengths := leoLengths(c.count, c.size)
			for i := c.present; i < len(lengths); i++ {
				lengths[i] = 0
			}
			if c.mismatch && c.present > 0 {
				lengths[c.present-1] = c.size + 64
			}
			fill := leoCases{method: leoMethodReconstruct, size: c.size, caseNo: 2000 + caseIdx}
			shards := leoFilled(fill, data, parity, lengths)

			w.header(leoMethodReconstruct, data, parity, c.size, 2000+caseIdx, fill)
			w.inputs(lengths)
			err := enc.Reconstruct(shards)
			w.result(err)
			if err != nil {
				w.count("reconstruct-error")
				continue
			}
			// A list whose data shards are all present and whose parity shards are all missing is a
			// call the codec answers rather than refuses, which makes it a rebuild record like any
			// other: the shards it rebuilt and the block afterwards belong in the file.
			lost := make([]int, 0, len(lengths))
			for i, length := range lengths {
				if length == 0 {
					lost = append(lost, i)
				}
			}
			w.u16(len(lost))
			for _, idx := range lost {
				w.u16(idx)
			}
			w.u16(len(lost))
			for _, idx := range lost {
				w.expect(shards[idx])
			}
			w.bytes(leoLayoutDigest(shards))
			w.count("reconstruct-parityonly")
		}
	}
}

func leoBool(v bool) byte {
	if v {
		return 1
	}
	return 0
}

func bool2int(v bool) int {
	if v {
		return 1
	}
	return 0
}

// leoCallMethod runs the call of a method that a codec of this kind does not support, so that the
// record holds the error that method answers with.
func leoCallMethod(enc Encoder, method byte, data, parity int, shards [][]byte) error {
	switch method {
	case leoMethodEncodeIdx:
		return enc.EncodeIdx(make([]byte, 64), 0, shards[data:])
	case leoMethodDecodeIdx:
		return enc.(Extensions).DecodeIdx(shards, make([]bool, data+parity), shards)
	case leoMethodUpdate:
		return enc.Update(shards, shards[:data])
	}
	panic("unknown method")
}

// leoBuffer collects what Join writes.
type leoBuffer struct{ buf []byte }

func (b *leoBuffer) Write(p []byte) (int, error) {
	b.buf = append(b.buf, p...)
	return len(p), nil
}

// leoSeed folds the coordinates of one shard of one record into the seed of its generator. The codec
// that replays the file runs the same arithmetic on the same bytes, so both fill a shard the same
// way. The 16 label bytes hold the method, the data shard count, the parity shard count, the shard
// size, the case number and the shard index.
func leoSeed(method byte, data, parity, size, caseIdx, shardIdx int) uint64 {
	var label [16]byte
	label[0] = method
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	binary.LittleEndian.PutUint32(label[9:13], uint32(caseIdx))
	binary.LittleEndian.PutUint16(label[13:15], uint16(shardIdx))
	const offset, prime = uint64(0xcbf29ce484222325), uint64(0x100000001b3)
	h := offset
	for _, b := range label {
		h ^= uint64(b)
		h *= prime
	}
	return h
}

// leoRand is splitmix64, the generator that fills the input shards. It draws 64-bit words, and fill
// takes the bytes of a word from the low byte up.
type leoRand struct{ state uint64 }

func (r *leoRand) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (r *leoRand) fill(p []byte) {
	for i := 0; i < len(p); {
		v := r.next()
		for k := 0; k < 8 && i < len(p); k++ {
			p[i] = byte(v >> (8 * k))
			i++
		}
	}
}
