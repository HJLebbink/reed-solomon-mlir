// The shared half of the API comparison. Two tests compile this file: the replay test in
// api_replay_test.go and the writer in testdata/rs_api_writer_test.go. The writer runs inside a
// copy of the upstream package and records what that package answers. The replay rebuilds the same
// calls in this package and compares the answers. Every input of a call follows from the record
// header and the generator below, so the record file holds only the answers.
//
// The cases name the inputs a caller hands a method, including the ones that do not fit.
//   - A shard list is short.
//   - A shard has another length.
//   - A shard holds nothing.
// The file pins down which error each of those answers with.
//
// The writer copies this file into the upstream package, so the file uses only the exported API and
// names that upstream does not use.

package reedsolomon

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"reflect"
)

// rsAPIOut is the path of the record file: the file that the writer half writes and the file that
// the replay half reads when it is named. A plain go test leaves it empty, and the replay then takes
// the file committed next to it.
var rsAPIOut = flag.String("rs-api", "",
	"the path of the API record file, which the writer writes and the replay reads")

// rsAPIMagic starts the record file, so that a reader can tell it from any other file. Version 2
// carries the message of every error a call answers with, not only that of the ones the table of
// sentinels does not name.
const rsAPIMagic = "RSAPI002"

// rsAPIInlineLimit is the largest shard the file stores as bytes. It stores a larger shard as its
// SHA-256 digest, which keeps the committed file small next to the bytes of the big shard sizes.
const rsAPIInlineLimit = 512

// The methods a record names.
const (
	rsAPIEncode byte = iota + 1
	rsAPIEncodeIdx
	rsAPIVerify
	rsAPIReconstruct
	rsAPIReconstructData
	rsAPIReconstructSome
	rsAPIUpdate
	rsAPISplit
	rsAPIJoin
	rsAPIDecodeIdx
)

// rsAPIErrCase is the method of the records of a call that answers with an error of its own. No block of
// a shape brings such an error about. Three cases bring it about.
//   - The field refuses a construction.
//   - A hand-written matrix does not fit the shape.
//   - A pair of lists of a merge does not fit.
const rsAPIErrCase byte = 11

// rsAPIMethodNames names every method for a failure message, indexed by the constant above.
var rsAPIMethodNames = []string{
	"Encode", "EncodeIdx", "Verify", "Reconstruct", "ReconstructData",
	"ReconstructSome", "Update", "Split", "Join", "DecodeIdx", "ErrCase",
}

// rsAPIMethods lists the methods of the records, in the order the file holds them.
var rsAPIMethods = []byte{
	rsAPIEncode, rsAPIEncodeIdx, rsAPIVerify, rsAPIReconstruct, rsAPIReconstructData,
	rsAPIReconstructSome, rsAPIUpdate, rsAPISplit, rsAPIJoin, rsAPIDecodeIdx,
}

// rsAPICaseCount is the number of cases a method is recorded with, indexed by the constant above.
var rsAPICaseCount = [...]int{
	rsAPIEncode: 9, rsAPIEncodeIdx: 9, rsAPIVerify: 9,
	rsAPIReconstruct: 8, rsAPIReconstructData: 8, rsAPIReconstructSome: 6,
	rsAPIUpdate: 8, rsAPISplit: 7, rsAPIJoin: 8, rsAPIDecodeIdx: 11,
}

// The kinds of error case, which the data field of such a case names.
const (
	rsAPIErrNoDataShard = iota + 1
	rsAPIErrNegativeParity
	rsAPIErrTooManyShards
	rsAPIErrCustomRows
	rsAPIErrCustomCols
	rsAPIErrSingularRebuild
	rsAPIErrMergeLength
	rsAPIErrMergeNilDst
	rsAPIErrMergeSize
)

// rsAPIErrCases are the records of the calls that answer with an error no block of a shape brings
// about, in the order the file holds them. The shape of these cases is fixed, because the error
// follows from the input that does not fit rather than from the geometry of a block.
var rsAPIErrCases = []rsAPICase{
	{method: rsAPIErrCase, data: rsAPIErrNoDataShard},
	{method: rsAPIErrCase, data: rsAPIErrNegativeParity},
	{method: rsAPIErrCase, data: rsAPIErrTooManyShards},
	{method: rsAPIErrCase, data: rsAPIErrCustomRows},
	{method: rsAPIErrCase, data: rsAPIErrCustomCols},
	{method: rsAPIErrCase, data: rsAPIErrSingularRebuild},
	{method: rsAPIErrCase, data: rsAPIErrMergeLength},
	{method: rsAPIErrCase, data: rsAPIErrMergeNilDst},
	{method: rsAPIErrCase, data: rsAPIErrMergeSize},
}

// rsAPIErrCaseNames names each error case of the list above, for a failure message and for the report
// of a run.
var rsAPIErrCaseNames = []string{
	rsAPIErrNoDataShard - 1:     "a shape without a data shard",
	rsAPIErrNegativeParity - 1:  "a shape with a negative count of parity shards",
	rsAPIErrTooManyShards - 1:   "a shape with more shards than the field of sixteen bits holds",
	rsAPIErrCustomRows - 1:      "a hand-written matrix with too few rows",
	rsAPIErrCustomCols - 1:      "a hand-written matrix with too few columns",
	rsAPIErrSingularRebuild - 1: "a rebuild of a shape whose parity rows are the same",
	rsAPIErrMergeLength - 1:     "a merge of two lists of another length",
	rsAPIErrMergeNilDst - 1:     "a merge that hands a shard dst does not hold",
	rsAPIErrMergeSize - 1:       "a merge of two shards of another size",
}

// The matrix kinds a record names, which decide the coding matrix the encoder was built with.
const (
	rsAPIVandermonde byte = iota
	rsAPICauchy
)

// rsAPIShapes and rsAPISizes are the table the records run over. Every shape has at least one data and one
// parity shard. No shape has more than 16 shards in all, which is the most that the mask of a record can
// hold. The sizes reach across a cache line and a page. 16384 is the smallest size that is both a multiple
// of the page size and big enough to be worth padding apart. 16384 is the size where a layout that puts
// the shards apart can show itself.
var (
	rsAPIShapes = [][2]int{{1, 1}, {4, 2}, {5, 3}, {8, 4}, {12, 4}}
	rsAPISizes  = []int{1, 63, 64, 4096, 16384}
)

// rsAPIBigShape and rsAPIBigSize name the records of a shape whose shards are too big to store as
// bytes, which is where the file falls back to a digest.
var (
	rsAPIBigShape = [2]int{4, 2}
	rsAPIBigSize  = 100003
)

// rsAPIErrs is the error table of the records: index 0 is no error, and every other entry is an
// error variable of the package that a call may answer with. A record stores the index, and the
// replay compares with errors.Is, so a joined error is found by its sentinel.
var rsAPIErrs = []error{
	nil,
	ErrTooFewShards,
	ErrShardNoData,
	ErrShardSize,
	ErrInvalidShardSize,
	ErrInvShardNum,
	ErrMaxShardNum,
	ErrNotSupported,
	ErrInvalidInput,
	ErrShortData,
	ErrReconstructRequired,
	ErrReconstructMismatch,
	ErrInvShardCombo,
}

// rsAPIErrOther is the code of an error that is none of the errors above, whose message the record
// then carries.
const rsAPIErrOther = 255

// rsAPIErrSink is the error that the writer of a Join case reports for the shard it does not take,
// and rsAPIKeptBytes is the number of bytes it takes in all. Both halves of the comparison hand the
// very same writer, so the answer of the call is comparable.
var rsAPIErrSink = errors.New("the sink took the shard back")

// rsAPIKeptBytes is the number of bytes that the failing writer of a Join case takes in all.
const rsAPIKeptBytes = 3

// rsAPIErrSinkWriter is an io.Writer that takes rsAPIKeptBytes in all and reports rsAPIErrSink for
// the rest of them.
type rsAPIErrSinkWriter struct {
	keeps int
	taken []byte
}

func (w *rsAPIErrSinkWriter) Write(p []byte) (int, error) {
	n := len(p)
	if n > w.keeps {
		n = w.keeps
	}
	w.keeps -= n
	w.taken = append(w.taken, p[:n]...)
	if n < len(p) {
		return n, rsAPIErrSink
	}
	return n, nil
}

// rsAPISink is the writer of a Join case that takes every byte it is handed.
type rsAPISink struct{ taken []byte }

func (s *rsAPISink) Write(p []byte) (int, error) {
	s.taken = append(s.taken, p...)
	return len(p), nil
}

// rsAPICase names one call: a method of a shape with a matrix kind, a shard size and a case number.
type rsAPICase struct {
	method  byte
	data    int
	parity  int
	matrix  byte
	size    int
	caseIdx int
}

// name says the case in a failure message.
func (c rsAPICase) name() string {
	if c.method == rsAPIErrCase {
		return fmt.Sprintf("ErrCase %s", rsAPIErrCaseNames[c.data-1])
	}
	name := "method"
	if int(c.method) < len(rsAPIMethodNames) {
		name = rsAPIMethodNames[c.method-1]
	}
	kind := "vandermonde"
	if c.matrix == rsAPICauchy {
		kind = "cauchy"
	}
	return fmt.Sprintf("%s %dx%d %s size %d case %d", name, c.data, c.parity, kind, c.size, c.caseIdx)
}

// rsAPISweep walks every case of the table, in the order the file holds them, and calls visit for
// each. It stops when visit reports false. The error cases follow the table, because they answer with
// an error rather than with a block.
func rsAPISweep(visit func(rsAPICase) bool) {
	kinds := []byte{rsAPIVandermonde, rsAPICauchy}
	shapes := append(append([][2]int{}, rsAPIShapes...), rsAPIBigShape)
	for _, method := range rsAPIMethods {
		for _, shape := range shapes {
			for _, kind := range kinds {
				for _, size := range rsAPISizesWith(shape, method) {
					for caseIdx := 0; caseIdx < rsAPICaseCount[method]; caseIdx++ {
						c := rsAPICase{
							method: method, data: shape[0], parity: shape[1],
							matrix: kind, size: size, caseIdx: caseIdx,
						}
						if !visit(c) {
							return
						}
					}
				}
			}
		}
	}
	for _, c := range rsAPIErrCases {
		if !visit(c) {
			return
		}
	}
}

// rsAPISizesWith is the shard sizes a method is recorded with for a shape. The big shape gets the big size
// too, and that size is the digest case. The widest shape gets the small sizes for the method that codes
// one shard at a time. The answer of that method does not depend on the length of a shard.
func rsAPISizesWith(shape [2]int, method byte) []int {
	if shape[0] == rsAPIBigShape[0] && shape[1] == rsAPIBigShape[1] {
		return append(append([]int{}, rsAPISizes...), rsAPIBigSize)
	}
	if shape[0] > 8 && method == rsAPIEncodeIdx {
		return []int{1, 64}
	}
	return rsAPISizes
}

// rsAPIResult is what a call left behind. The result holds the error that the call answered with, the
// shard list as the caller sees it afterwards, and the memory that the call was allowed to write in.
type rsAPIResult struct {
	err    error
	answer int      // the answer of Verify, and the bytes that the writer of a failing Join took
	shards [][]byte // the list the call left behind
	handed [][]byte // the very list as handed, for the rule of the memory; nil where the rule says nothing
	buf    []byte   // the buffer whose bytes a call may have written, or nil
	kept   []byte   // the bytes a writer took, or nil
}

// inPlace says whether shard i of the result still sits in the memory the caller handed for it,
// which is the room a caller that reuses its buffers pays for. For Split the rule is looser: a
// shard is in place where it lies inside the buffer the caller gave.
func (r rsAPIResult) inPlace(i int) bool {
	if i >= len(r.shards) {
		return false
	}
	shard := r.shards[i]
	where := rsAPIPointer(shard)
	if where == 0 {
		return false
	}
	if r.buf != nil {
		start := rsAPIPointer(r.buf[:1])
		return where >= start && where < start+uintptr(cap(r.buf))
	}
	if r.handed == nil || i >= len(r.handed) || rsAPIPointer(r.handed[i]) == 0 {
		return false
	}
	return where == rsAPIPointer(r.handed[i])
}

// rsAPIPointer is the address of the first byte a slice could be written at, or 0 where the slice
// holds no memory at all.
func rsAPIPointer(b []byte) uintptr {
	if cap(b) == 0 {
		return 0
	}
	return reflect.ValueOf(b[:1]).Pointer()
}

// rsAPINew builds the encoder of a case.
func rsAPINew(data, parity int, matrix byte) Encoder {
	var opts []Option
	if matrix == rsAPICauchy {
		opts = append(opts, WithCauchyMatrix())
	}
	enc, err := New(data, parity, opts...)
	if err != nil {
		panic(fmt.Sprintf("the shape %dx%d does not build: %v", data, parity, err))
	}
	return enc
}

// rsAPIExt is the extensions of a codec, which the records of DecodeIdx need.
func rsAPIExt(enc Encoder) Extensions {
	ext, ok := enc.(Extensions)
	if !ok {
		panic("the codec of a shape does not answer to Extensions")
	}
	return ext
}

// rsAPISeed folds the coordinates of one shard of one case into the seed of its generator, which
// both halves of the comparison run the same way. The 16 label bytes hold the method, the shape, the
// shard size, the matrix kind, the case number, the role of the shard and its index.
func rsAPISeed(method byte, data, parity int, matrix byte, size, caseIdx int, role byte, shardIdx int) uint64 {
	var label [16]byte
	label[0] = method
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	label[9] = matrix
	binary.LittleEndian.PutUint16(label[10:12], uint16(caseIdx))
	label[12] = role
	binary.LittleEndian.PutUint16(label[13:15], uint16(shardIdx))
	const offset, prime = uint64(0xcbf29ce484222325), uint64(0x100000001b3)
	h := offset
	for _, b := range label {
		h ^= uint64(b)
		h *= prime
	}
	return h
}

// The roles a generated shard plays, which keep the streams of the inputs of one call apart.
const (
	rsAPIRoleShard byte = iota // a data shard of the block
	rsAPIRoleFill              // the bytes of a buffer of Split
	rsAPIRoleNew               // the new bytes of Update
	rsAPIRoleExtra             // a shard that is of another length than the block
)

// rsAPIRand is splitmix64, the generator that fills the shards. It draws 64-bit words, and fill
// takes the bytes of a word from the low byte up.
type rsAPIRand struct{ state uint64 }

func (r *rsAPIRand) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (r *rsAPIRand) fill(p []byte) {
	for i := 0; i < len(p); {
		v := r.next()
		for k := 0; k < 8 && i < len(p); k++ {
			p[i] = byte(v >> (8 * k))
			i++
		}
	}
}

// rsAPIBytes draws n bytes of one stream.
func rsAPIBytes(c rsAPICase, role byte, shardIdx, n int) []byte {
	out := make([]byte, n)
	seed := rsAPISeed(c.method, c.data, c.parity, c.matrix, c.size, c.caseIdx, role, shardIdx)
	(&rsAPIRand{state: seed}).fill(out)
	return out
}

// rsAPIBlock returns the complete block of a case: the data shards that the generator fills and the
// parity shards that the package computes for them.
func rsAPIBlock(c rsAPICase) [][]byte {
	shards := make([][]byte, c.data+c.parity)
	for i := range c.data {
		shards[i] = rsAPIBytes(c, rsAPIRoleShard, i, c.size)
	}
	for i := c.data; i < len(shards); i++ {
		shards[i] = make([]byte, c.size)
	}
	if err := rsAPINew(c.data, c.parity, c.matrix).Encode(shards); err != nil {
		panic(fmt.Sprintf("%s: the block does not encode: %v", c.name(), err))
	}
	return shards
}

// rsAPIList is the shard list of a case, which is the block of the case with the defect of its case
// number applied. Case 0 hands the block unchanged.
func rsAPIList(c rsAPICase) [][]byte {
	total := c.data + c.parity
	block := rsAPIBlock(c)
	list := make([][]byte, total)
	copy(list, block)
	switch c.caseIdx {
	case 1: // one data shard holds nothing
		list[1%c.data] = nil
	case 2: // one parity shard holds nothing
		list[c.data+1%c.parity] = nil
	case 3: // one shard is of another length than the block
		list[1%total] = rsAPIBytes(c, rsAPIRoleExtra, 1%total, c.size+1)
	case 4: // no shard holds anything
		for i := range list {
			list[i] = nil
		}
	case 5: // the list is one shard short
		list = list[:total-1]
	case 6: // the list holds one shard too many
		list = append(list, rsAPIBytes(c, rsAPIRoleExtra, total, c.size))
	case 7: // every shard is there but holds no byte
		for i := range list {
			list[i] = []byte{}
		}
	case 8: // a shard that holds nothing keeps the room of a whole shard
		list[1%c.data] = block[1%c.data][:0]
	}
	return list
}

// rsAPILostSet draws the lost shard set of a reconstruct case, count shards of the block.
func rsAPILostSet(c rsAPICase, count int) []int {
	total := c.data + c.parity
	lost := make([]int, 0, count)
	r := &rsAPIRand{state: rsAPISeed(c.method, c.data, c.parity, c.matrix, c.size, c.caseIdx, rsAPIRoleFill, 0)}
	for len(lost) < count {
		candidate := int(r.next() % uint64(total))
		seen := false
		for _, e := range lost {
			if e == candidate {
				seen = true
			}
		}
		if !seen {
			lost = append(lost, candidate)
		}
	}
	return lost
}

// rsAPIRun makes the call of a case and returns what it left behind. Both halves of the comparison
// call this, so the inputs of a record are rebuilt rather than read.
func rsAPIRun(c rsAPICase) rsAPIResult {
	enc := rsAPINew(c.data, c.parity, c.matrix)
	switch c.method {
	case rsAPIEncode:
		list := rsAPIList(c)
		handed := rsAPICopy(list)
		return rsAPIResult{err: enc.Encode(list), shards: list, handed: handed}

	case rsAPIVerify:
		list := rsAPIList(c)
		ok, err := enc.Verify(list)
		answer := 0
		if ok {
			answer = 1
		}
		return rsAPIResult{err: err, answer: answer, shards: list}

	case rsAPIEncodeIdx:
		parity, idx := rsAPIEncodeIdxArgs(c)
		handed := rsAPICopy(parity)
		dataShard := rsAPIBytes(c, rsAPIRoleShard, max(0, min(idx, c.data-1)), c.size)
		if c.caseIdx == 7 {
			dataShard = rsAPIBytes(c, rsAPIRoleExtra, 0, c.size+1)
		}
		return rsAPIResult{err: enc.EncodeIdx(dataShard, idx, parity), shards: parity, handed: handed}

	case rsAPIReconstruct, rsAPIReconstructData:
		list, handed := rsAPIReconstructArgs(c)
		var err error
		if c.method == rsAPIReconstructData {
			err = enc.ReconstructData(list)
		} else {
			err = enc.Reconstruct(list)
		}
		return rsAPIResult{err: err, shards: list, handed: handed}

	case rsAPIReconstructSome:
		list, handed := rsAPIReconstructArgs(c)
		return rsAPIResult{err: enc.ReconstructSome(list, rsAPIRequired(c)), shards: list, handed: handed}

	case rsAPIUpdate:
		list, handed := rsAPIUpdateArgs(c)
		return rsAPIResult{err: enc.Update(list, rsAPINewData(c)), shards: list, handed: handed}

	case rsAPISplit:
		buf := rsAPISplitBuffer(c)
		if buf == nil {
			shards, err := enc.Split(nil)
			return rsAPIResult{err: err, shards: shards}
		}
		shards, err := enc.Split(buf)
		return rsAPIResult{err: err, shards: shards, buf: buf[:cap(buf)]}

	case rsAPIJoin:
		list, outSize, fails := rsAPIJoinArgs(c)
		var kept []byte
		var err error
		if fails {
			sink := &rsAPIErrSinkWriter{keeps: rsAPIKeptBytes}
			err = enc.Join(sink, list, outSize)
			kept = sink.taken
		} else {
			sink := &rsAPISink{}
			err = enc.Join(sink, list, outSize)
			kept = sink.taken
		}
		return rsAPIResult{err: err, shards: list, kept: kept, answer: len(kept)}

	case rsAPIDecodeIdx:
		return rsAPIDecodeIdxRun(c)

	case rsAPIErrCase:
		return rsAPIErrCaseRun(c)
	}
	panic(fmt.Sprintf("no method %d", c.method))
}

// rsAPICopy is a shallow copy of a shard list, which keeps the slices the caller handed, so that a
// record can say whether a call wrote into them.
func rsAPICopy(list [][]byte) [][]byte {
	out := make([][]byte, len(list))
	copy(out, list)
	return out
}

// rsAPIEncodeIdxArgs is the parity list and the data shard index of an EncodeIdx case. The clean
// case hands the parity shards zeroed and the index of the last data shard, as a caller that adds
// the parity of every data shard in turn does.
func rsAPIEncodeIdxArgs(c rsAPICase) ([][]byte, int) {
	idx := c.data - 1
	parity := make([][]byte, c.parity)
	for i := range parity {
		parity[i] = make([]byte, c.size)
	}
	switch c.caseIdx {
	case 1: // the index names no data shard
		idx = -1
	case 2:
		idx = c.data
	case 3: // the parity list is one shard short
		parity = parity[:c.parity-1]
	case 4: // the parity list holds one shard too many
		parity = append(parity, make([]byte, c.size))
	case 5: // a parity shard holds nothing
		parity[0] = nil
	case 6: // a parity shard holds no byte
		parity[0] = []byte{}
	case 8: // no parity shard holds anything
		for i := range parity {
			parity[i] = nil
		}
	}
	return parity, idx
}

// rsAPIReconstructArgs is the shard list of a reconstruct case, with the lost shards cut out of the
// block. Case 7 hands a lost shard as an empty slice that still holds the room of a whole shard. A caller
// that reuses its shard buffers does the same. The room is where the shard has to come back.
func rsAPIReconstructArgs(c rsAPICase) (list, handed [][]byte) {
	block := rsAPIBlock(c)
	list = rsAPICopy(block)
	var lost []int
	switch c.caseIdx {
	case 0: // nothing is lost, which the call answers without touching a byte
	case 1:
		lost = []int{1 % c.data}
	case 2:
		lost = []int{c.data + 1%c.parity}
	case 3:
		lost = []int{1 % c.data, c.data + 1%c.parity}
	case 4: // as many shards as the shape can lose, drawn from the whole block
		lost = rsAPILostSet(c, c.parity)
	case 5: // one shard more than the shape can lose
		lost = rsAPILostSet(c, c.parity+1)
	case 6: // every shard is lost
		lost = rsAPILostSet(c, c.data+c.parity)
	case 7:
		lost = []int{1 % c.data}
	}
	if c.caseIdx == 7 {
		handed = rsAPICopy(list)
		for _, index := range lost {
			list[index] = block[index][:0]
		}
		return list, handed
	}
	for _, index := range lost {
		list[index] = nil
	}
	return list, list
}

// rsAPIRequired is the required list of a ReconstructSome case.
func rsAPIRequired(c rsAPICase) []bool {
	total := c.data + c.parity
	list := make([]bool, total)
	switch c.caseIdx {
	case 0: // one entry per shard of the shape, every one of them asked for
		for i := range list {
			list[i] = true
		}
	case 1: // one entry per data shard, every one of them asked for
		list = make([]bool, c.data)
		for i := range list {
			list[i] = true
		}
	case 2: // the lost data shard only, out of a list as long as the shape
		list[1%c.data] = true
	case 3: // a list as long as the shape that asks for nothing
	case 4: // a list of another length than the data shards and the shape
		list = make([]bool, total+1)
		for i := range list {
			list[i] = true
		}
	case 5: // the lost data shard only, out of a list as long as the data shards
		list = make([]bool, c.data)
		list[1%c.data] = true
	}
	return list
}

// rsAPIUpdateArgs is the shard list of an Update case: the block of the case, with the defect of the
// case number applied.
func rsAPIUpdateArgs(c rsAPICase) (list, handed [][]byte) {
	block := rsAPIBlock(c)
	list = rsAPICopy(block)
	switch c.caseIdx {
	case 4: // the old shard of an index the call changes holds nothing
		list[1%c.data] = nil
	case 5: // the shard list is one shard short
		list = list[:c.data+c.parity-1]
	case 7: // a parity shard holds nothing
		list[c.data+1%c.parity] = nil
	}
	return list, list
}

// rsAPINewData is the new data shard list of an Update case, which holds new bytes for the shards
// the case changes and nothing for the rest.
func rsAPINewData(c rsAPICase) [][]byte {
	changed := rsAPIChanged(c)
	out := make([][]byte, c.data)
	for i, index := range changed {
		out[index] = rsAPIBytes(c, rsAPIRoleNew, index, c.size)
		if c.caseIdx == 3 && i == 0 {
			out[index] = rsAPIBytes(c, rsAPIRoleExtra, index, c.size+1)
		}
	}
	if c.caseIdx == 6 { // the list is one shard short
		out = out[:c.data-1]
	}
	return out
}

// rsAPIChanged names the data shards an Update case changes.
func rsAPIChanged(c rsAPICase) []int {
	if c.caseIdx == 2 { // nothing changed
		return nil
	}
	changed := []int{1 % c.data}
	if other := c.data / 2; c.caseIdx != 0 && other != changed[0] {
		changed = append(changed, other)
	}
	return changed
}

// rsAPISplitBuffer is the buffer of a Split case: a block of the shape cut out of a buffer whose
// length and capacity the case number decides. The bytes below the block are those of a block
// before it, so that the record shows what the call left alone.
func rsAPISplitBuffer(c rsAPICase) []byte {
	per := (c.size*c.data + c.data - 1) / c.data
	blockLen, capacity := c.size*c.data, c.size*c.data
	switch c.caseIdx {
	case 0: // the buffer holds the block and nothing else
	case 1: // the buffer is the reuse buffer of a caller that encodes block after block
		blockLen, capacity = shortBlock(c), 2*c.size*c.data+16
	case 3: // the block is a single byte
		blockLen, capacity = 1, 1
	case 4: // there is no block at all
		return nil
	case 5: // the block holds no byte
		return make([]byte, 0)
	case 6: // the room behind the block is exactly the parity of the block
		blockLen = shortBlock(c)
		capacity = blockLen + c.parity*per
	}
	if capacity < blockLen {
		capacity = blockLen
	}
	buf := make([]byte, blockLen, capacity)
	(&rsAPIRand{state: rsAPISeed(c.method, c.data, c.parity, c.matrix, c.size, c.caseIdx, rsAPIRoleFill, 0)}).
		fill(buf[:cap(buf)])
	return buf
}

// shortBlock is the length of a block that falls a few bytes short of the shards it fills. The last data
// shard is then short of a shard, and the bytes behind the block have to be zeroed.
func shortBlock(c rsAPICase) int {
	blockLen := c.size*c.data - 7
	if blockLen < 1 {
		blockLen = 1
	}
	return blockLen
}

// rsAPIJoinArgs is the shard list and the byte count of a Join case, and whether its writer takes
// the shard it is handed back.
func rsAPIJoinArgs(c rsAPICase) (list [][]byte, outSize int, fails bool) {
	block := rsAPIBlock(c)
	list = rsAPICopy(block)
	outSize = c.size * c.data
	switch c.caseIdx {
	case 1: // half a shard, which stops inside the first shard
		outSize = c.size / 2
	case 2: // no byte at all
		outSize = 0
	case 3: // more bytes than the shards hold between them
		outSize = c.size*c.data + 1
	case 4: // a data shard the reader lost
		list[1%c.data] = nil
	case 5: // the last data shard is lost, and the bytes asked for never reach it
		list[c.data-1] = nil
		outSize = c.size / 2
	case 6: // the list is short of the data shards
		list = list[:c.data-1]
	case 7: // the writer takes the shard it is handed back
		fails = true
	}
	return list, outSize, fails
}

// rsAPIDecodeIdxRun drives DecodeIdx through the calls of a case. Three kinds of call sit here.
//   - The reader that rebuilds a block shard by shard.
//   - The reader that merges two partial decodings.
//   - The calls that hand a list that does not fit.
func rsAPIDecodeIdxRun(c rsAPICase) rsAPIResult {
	ext := rsAPIExt(rsAPINew(c.data, c.parity, c.matrix))
	total := c.data + c.parity
	block := rsAPIBlock(c)
	lost := []int{1 % c.data, c.data + 1%c.parity}
	lostHere := func(index int) bool { return index == lost[0] || index == lost[1] }

	// The cases from 2 up hand one call that does not fit and stop there.
	all := rsAPIExpectAll(total)
	switch c.caseIdx {
	case 2: // the expected list is of another length than the shape
		return rsAPISingleDecode(ext, block, all[:total-1], nil, nil)
	case 3: // the dst list is one shard short
		return rsAPISingleDecode(ext, block, all, make([][]byte, total-1), rsAPIInputAll(block, all))
	case 4: // the input list is one shard short
		return rsAPISingleDecode(ext, block, all, rsAPIDstFor(all, c.size), make([][]byte, total-1))
	case 5: // an input that the expected list does not name
		expect := rsAPIExpectAll(total)
		expect[0] = false
		input := rsAPIInputAll(block, expect)
		input[0] = block[0]
		return rsAPISingleDecode(ext, block, expect, rsAPIDstFor(expect, c.size), input)
	case 6: // a shard that dst already holds although the call will be given it
		dst := rsAPIDstFor(all, c.size)
		dst[1%total] = block[1%total]
		return rsAPISingleDecode(ext, block, all, dst, rsAPIInputAll(block, all))
	case 7: // fewer expected shards than the shape has data shards
		expect := make([]bool, total)
		for i := 0; i < c.data-1; i++ {
			expect[i] = true
		}
		return rsAPISingleDecode(ext, block, expect, rsAPIDstFor(expect, c.size), rsAPIInputAll(block, expect))
	case 8: // inputs of two different lengths
		input := rsAPIInputAll(block, all)
		for i := range input {
			if input[i] != nil {
				input[i] = append(input[i], 0)
				break
			}
		}
		return rsAPISingleDecode(ext, block, all, rsAPIDstFor(all, c.size), input)
	case 9: // a dst shard of another length than the inputs of the call
		expect := rsAPIExpectAll(total)
		expect[c.data] = false
		dst := rsAPIDstFor(expect, c.size)
		dst[c.data] = make([]byte, c.size-1)
		return rsAPISingleDecode(ext, block, expect, dst, rsAPIInputAll(block, expect))
	case 10: // the block decoded in two halves and merged back together
		return rsAPIDecodeIdxMerge(c)
	}

	// The reader rebuilds the block one shard at a time. The order is the order of the shape, or that
	// order turned round. The first call of the block then is not always the one that names both halves.
	expect := rsAPIExpectAll(total)
	order := make([]int, 0, total)
	for i := range expect {
		if lostHere(i) {
			expect[i] = false
			continue
		}
		order = append(order, i)
	}
	dst := rsAPIDstFor(expect, c.size)
	handed := rsAPICopy(dst)
	if c.caseIdx == 1 {
		order = append(append([]int{}, order[len(order)/2:]...), order[:len(order)/2]...)
	}
	input := make([][]byte, total)
	var err error
	for _, index := range order {
		for i := range input {
			input[i] = nil
		}
		input[index] = block[index]
		if err = ext.DecodeIdx(dst, expect, input); err != nil {
			break
		}
	}
	if c.caseIdx == 0 && err == nil {
		// A call that carries no shard at all is nothing to add.
		for i := range input {
			input[i] = nil
		}
		err = ext.DecodeIdx(dst, expect, input)
	}
	return rsAPIResult{err: err, shards: dst, handed: handed}
}

// rsAPIDecodeIdxMerge is the record of the reader that decodes the block in two halves and merges
// them, which is what DecodeIdx with no expected list is for.
func rsAPIDecodeIdxMerge(c rsAPICase) rsAPIResult {
	ext := rsAPIExt(rsAPINew(c.data, c.parity, c.matrix))
	total := c.data + c.parity
	block := rsAPIBlock(c)
	lost := []int{1 % c.data, c.data + 1%c.parity}
	expect := rsAPIExpectAll(total)
	for _, index := range lost {
		expect[index] = false
	}
	order := make([]int, 0, total)
	for i := range expect {
		if expect[i] {
			order = append(order, i)
		}
	}
	half := len(order) / 2
	left, right := rsAPIDstFor(expect, c.size), rsAPIDstFor(expect, c.size)
	handed := rsAPICopy(left)
	input := make([][]byte, total)
	var err error
	for _, round := range []struct {
		hand   []int
		target [][]byte
	}{
		{order[:half], left},
		{order[half:], right},
	} {
		for _, index := range round.hand {
			for i := range input {
				input[i] = nil
			}
			input[index] = block[index]
			if err = ext.DecodeIdx(round.target, expect, input); err != nil {
				return rsAPIResult{err: err, shards: left, handed: handed}
			}
		}
	}
	err = ext.DecodeIdx(left, nil, right)
	return rsAPIResult{err: err, shards: left, handed: handed}
}

// rsAPISingleDecode makes one DecodeIdx call with the lists a case hands and returns what it left.
func rsAPISingleDecode(ext Extensions, block [][]byte, expect []bool, dst, input [][]byte) rsAPIResult {
	size := len(block[0])
	if dst == nil {
		dst = rsAPIDstFor(expect, size)
	}
	if input == nil {
		input = rsAPIInputAll(block, expect)
	}
	handed := rsAPICopy(dst)
	return rsAPIResult{err: ext.DecodeIdx(dst, expect, input), shards: dst, handed: handed}
}

// rsAPIErrCaseRun makes the call of an error case and returns what it answered. These cases have no
// block of their own: the error follows from an argument that does not fit, so the call is the shortest
// one that reaches it.
func rsAPIErrCaseRun(c rsAPICase) rsAPIResult {
	switch c.data {
	case rsAPIErrNoDataShard:
		_, err := New(0, 2)
		return rsAPIResult{err: err}
	case rsAPIErrNegativeParity:
		_, err := New(4, -1)
		return rsAPIResult{err: err}
	case rsAPIErrTooManyShards:
		_, err := New(70000, 1)
		return rsAPIResult{err: err}
	case rsAPIErrCustomRows:
		_, err := New(4, 2, WithCustomMatrix([][]byte{{1, 1, 1, 1}}))
		return rsAPIResult{err: err}
	case rsAPIErrCustomCols:
		_, err := New(4, 2, WithCustomMatrix([][]byte{{1, 1, 1}, {1, 1, 1}}))
		return rsAPIResult{err: err}
	case rsAPIErrSingularRebuild:
		// Two parity rows that are the same leave the square that a rebuild of two lost data shards
		// has to invert without a pivot it could put under the diagonal.
		enc, err := New(4, 2, WithCustomMatrix([][]byte{{1, 1, 1, 1}, {1, 1, 1, 1}}))
		if err != nil {
			return rsAPIResult{err: err}
		}
		list := make([][]byte, 6)
		for i := range list {
			list[i] = rsAPIBytes(c, rsAPIRoleShard, i, 64)
		}
		if err := enc.Encode(list); err != nil {
			return rsAPIResult{err: err, shards: list}
		}
		list[1] = nil
		list[2] = nil
		return rsAPIResult{err: enc.Reconstruct(list), shards: list}
	case rsAPIErrMergeLength:
		ext, dst, input := rsAPIErrMergeLists(c)
		return rsAPIResult{err: ext.DecodeIdx(dst, nil, input[:len(input)-1])}
	case rsAPIErrMergeNilDst:
		ext, dst, input := rsAPIErrMergeLists(c)
		dst[1] = nil
		return rsAPIResult{err: ext.DecodeIdx(dst, nil, input)}
	case rsAPIErrMergeSize:
		ext, dst, input := rsAPIErrMergeLists(c)
		input[1] = make([]byte, 65)
		return rsAPIResult{err: ext.DecodeIdx(dst, nil, input)}
	}
	panic(fmt.Sprintf("no error case %d", c.data))
}

// rsAPIErrMergeLists is the codec of a merge case, the list a merge call fills, and the list of the same
// shards that the call adds into it. A reader that decoded the block in two halves hands such a pair.
func rsAPIErrMergeLists(c rsAPICase) (Extensions, [][]byte, [][]byte) {
	ext := rsAPIExt(rsAPINew(4, 2, rsAPIVandermonde))
	dst := make([][]byte, 6)
	for _, index := range []int{1, 4} {
		dst[index] = rsAPIBytes(c, rsAPIRoleExtra, index, 64)
	}
	return ext, dst, append([][]byte(nil), dst...)
}

// rsAPIExpectAll marks every shard of the shape an expected input.
func rsAPIExpectAll(total int) []bool {
	list := make([]bool, total)
	for i := range list {
		list[i] = true
	}
	return list
}

// rsAPIInputAll is the input list that an expected list allows: a shard of the block only where the
// call is to be given one.
func rsAPIInputAll(block [][]byte, expect []bool) [][]byte {
	input := make([][]byte, len(expect))
	for i, expected := range expect {
		if expected && i < len(block) {
			input[i] = block[i]
		}
	}
	return input
}

// rsAPIDstFor is the dst list that an expected list asks for: nil for every shard that will be
// handed in, and a zeroed shard for every shard to rebuild.
func rsAPIDstFor(expect []bool, size int) [][]byte {
	dst := make([][]byte, len(expect))
	for i, expected := range expect {
		if !expected {
			dst[i] = make([]byte, size)
		}
	}
	return dst
}

// The tags of a stored shard and of a stored blob.
const (
	rsAPITagNil    byte = 0
	rsAPITagShard  byte = 1
	rsAPITagInline byte = 0
	rsAPITagDigest byte = 1
)

// The flags of a stored shard.
const (
	rsAPIFlagInPlace byte = 1 << 0
	rsAPIFlagDigest  byte = 1 << 1
)

// rsAPIErrCodes is the error codes of a count map, in the order of the codes.
func rsAPIErrCodes(perErr map[int]int) []int {
	codes := make([]int, 0, len(perErr))
	for code := range perErr {
		codes = append(codes, code)
	}
	for i := 1; i < len(codes); i++ {
		for j := i; j > 0 && codes[j] < codes[j-1]; j-- {
			codes[j], codes[j-1] = codes[j-1], codes[j]
		}
	}
	return codes
}

// rsAPIErrCode is the code of an error: its index in the error table, or rsAPIErrOther where the
// error is none of the errors the table names.
func rsAPIErrCode(err error) int {
	if err == nil {
		return 0
	}
	for i := 1; i < len(rsAPIErrs); i++ {
		if errors.Is(err, rsAPIErrs[i]) {
			return i
		}
	}
	return rsAPIErrOther
}

// rsAPIErrText is the message of an error. The record carries the text next to its code, so a joined or
// wrapped error is pinned to the very text the package answered with.
func rsAPIErrText(err error) []byte { return []byte(err.Error()) }

// rsAPIErrMessage is the message of an error, and nothing where the call answered without one.
func rsAPIErrMessage(err error) []byte {
	if err == nil {
		return nil
	}
	return []byte(err.Error())
}

// rsAPIDigest is the SHA-256 digest of a run of bytes, which is how the file stores anything too
// big to keep whole.
func rsAPIDigest(p []byte) []byte {
	sum := sha256.Sum256(p)
	return sum[:]
}
