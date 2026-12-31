// The answers of upstream to every method of the API, also for arguments that do not fit. record_shared_test.go
// explains the record tests.

package reedsolomon

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"reflect"
	"testing"
)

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

// rsAPIErrCase is a call that fails without any block: a shape that cannot exist, a custom matrix of the wrong size, or
// a merge of lists that do not fit. The field data of the case says which.
const rsAPIErrCase byte = 11

var rsAPIMethodNames = []string{
	"Encode", "EncodeIdx", "Verify", "Reconstruct", "ReconstructData",
	"ReconstructSome", "Update", "Split", "Join", "DecodeIdx", "ErrCase",
}

var rsAPIMethods = []byte{
	rsAPIEncode, rsAPIEncodeIdx, rsAPIVerify, rsAPIReconstruct, rsAPIReconstructData,
	rsAPIReconstructSome, rsAPIUpdate, rsAPISplit, rsAPIJoin, rsAPIDecodeIdx,
}

var rsAPICaseCount = [...]int{
	rsAPIEncode: 9, rsAPIEncodeIdx: 9, rsAPIVerify: 9,
	rsAPIReconstruct: 8, rsAPIReconstructData: 8, rsAPIReconstructSome: 6,
	rsAPIUpdate: 8, rsAPISplit: 7, rsAPIJoin: 8, rsAPIDecodeIdx: 11,
}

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

const (
	rsAPIVandermonde byte = iota
	rsAPICauchy
)

// The sizes lie around a cache line and a page. 16384 is the smallest one whose shards Split lays apart. A record names
// lost shards in a mask of 16 bits, so no shape has more shards.
var (
	rsAPIShapes = [][2]int{{1, 1}, {4, 2}, {5, 3}, {8, 4}, {12, 4}}
	rsAPISizes  = []int{1, 63, 64, 4096, 16384}
)

// One size that is no multiple of a cache line and larger than the first level cache.
var (
	rsAPIBigShape = [2]int{4, 2}
	rsAPIBigSize  = 100003
)

// The writer of a Join case takes rsAPIKeptBytes bytes and then fails with rsAPIErrSink.
var rsAPIErrSink = errors.New("the sink took the shard back")

const rsAPIKeptBytes = 3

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

type rsAPICase struct {
	method  byte
	data    int
	parity  int
	matrix  byte
	size    int
	caseIdx int
}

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

func rsAPICases() []rsAPICase {
	var cases []rsAPICase
	for _, method := range rsAPIMethods {
		for _, shape := range append(rsAPIShapes, rsAPIBigShape) {
			for _, kind := range []byte{rsAPIVandermonde, rsAPICauchy} {
				for _, size := range rsAPISizesWith(shape, method) {
					for caseIdx := range rsAPICaseCount[method] {
						cases = append(cases, rsAPICase{method, shape[0], shape[1], kind, size, caseIdx})
					}
				}
			}
		}
	}
	return append(cases, rsAPIErrCases...)
}

// EncodeIdx makes a call per data shard, so the wide shape gets only short shards there.
func rsAPISizesWith(shape [2]int, method byte) []int {
	if shape[0] == rsAPIBigShape[0] && shape[1] == rsAPIBigShape[1] {
		return append(append([]int{}, rsAPISizes...), rsAPIBigSize)
	}
	if shape[0] > 8 && method == rsAPIEncodeIdx {
		return []int{1, 64}
	}
	return rsAPISizes
}

type rsAPIResult struct {
	err    error
	answer int // of Verify, or the count of bytes that the writer took
	shards [][]byte
	handed [][]byte // the same list before the call, or nil
	buf    []byte   // the buffer of a Split, or nil
	kept   []byte   // what the writer took, or nil
}

// inPlace reports whether shard i is still in the memory that the caller gave. For Split, that is any place in its
// buffer.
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

// rsAPIPointer is the address of a slice, or 0 without capacity.
func rsAPIPointer(b []byte) uintptr {
	if cap(b) == 0 {
		return 0
	}
	return reflect.ValueOf(b[:1]).Pointer()
}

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

func rsAPIExt(enc Encoder) Extensions {
	ext, ok := enc.(Extensions)
	if !ok {
		panic("the codec of a shape does not answer to Extensions")
	}
	return ext
}

// seed names the random bytes of one shard. Every field of the case is part of it, so no two calls share their input.
func (c rsAPICase) seed(role byte, shardIdx int) uint64 {
	var label [16]byte
	label[0] = c.method
	binary.LittleEndian.PutUint16(label[1:3], uint16(c.data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(c.parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(c.size))
	label[9] = c.matrix
	binary.LittleEndian.PutUint16(label[10:12], uint16(c.caseIdx))
	label[12] = role
	binary.LittleEndian.PutUint16(label[13:15], uint16(shardIdx))
	return recordSeed(label[:])
}

// The role keeps the random inputs of one call apart.
const (
	rsAPIRoleShard byte = iota // a data shard
	rsAPIRoleFill              // the buffer of Split
	rsAPIRoleNew               // the new version of a shard for Update
	rsAPIRoleExtra             // a shard of the wrong length
)

func rsAPIBytes(c rsAPICase, role byte, shardIdx, n int) []byte {
	return drawBytes(c.seed(role, shardIdx), n)
}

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

// rsAPIList returns the block of a case with one thing wrong. Case 0 is a correct call.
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

func rsAPILostSet(c rsAPICase, count int) []int {
	return (&splitmix{state: c.seed(rsAPIRoleFill, 0)}).distinct(count, c.data+c.parity)
}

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
			var sink bytes.Buffer
			err = enc.Join(&sink, list, outSize)
			kept = sink.Bytes()
		}
		return rsAPIResult{err: err, shards: list, kept: kept, answer: len(kept)}

	case rsAPIDecodeIdx:
		return rsAPIDecodeIdxRun(c)

	case rsAPIErrCase:
		return rsAPIErrCaseRun(c)
	}
	panic(fmt.Sprintf("no method %d", c.method))
}

// rsAPICopy copies the list but not the shards, so that a record can tell whether a call kept their memory.
func rsAPICopy(list [][]byte) [][]byte {
	out := make([][]byte, len(list))
	copy(out, list)
	return out
}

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

// rsAPIReconstructArgs returns a block with lost shards. In case 7, the lost shard is empty but has capacity, and the
// call must rebuild it there.
func rsAPIReconstructArgs(c rsAPICase) (list, handed [][]byte) {
	block := rsAPIBlock(c)
	list = rsAPICopy(block)
	var lost []int
	switch c.caseIdx {
	case 0: // nothing is lost, so the call must change nothing
	case 1:
		lost = []int{1 % c.data}
	case 2:
		lost = []int{c.data + 1%c.parity}
	case 3:
		lost = []int{1 % c.data, c.data + 1%c.parity}
	case 4: // as many shards as the shape can lose
		lost = rsAPILostSet(c, c.parity)
	case 5: // one more than the shape can lose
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

func rsAPIRequired(c rsAPICase) []bool {
	total := c.data + c.parity
	list := make([]bool, total)
	switch c.caseIdx {
	case 0: // every shard, with an entry per shard
		return allTrue(total)
	case 1: // every data shard, with an entry per data shard
		return allTrue(c.data)
	case 2: // one lost shard, with an entry per shard
		list[1%c.data] = true
	case 3: // nothing
	case 4: // a list of the wrong length
		return allTrue(total + 1)
	case 5: // one lost shard, with an entry per data shard
		list = make([]bool, c.data)
		list[1%c.data] = true
	}
	return list
}

func rsAPIUpdateArgs(c rsAPICase) (list, handed [][]byte) {
	block := rsAPIBlock(c)
	list = rsAPICopy(block)
	switch c.caseIdx {
	case 4: // the old version of a changed shard is missing
		list[1%c.data] = nil
	case 5: // the shard list is one shard short
		list = list[:c.data+c.parity-1]
	case 7: // a parity shard is missing
		list[c.data+1%c.parity] = nil
	}
	return list, list
}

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

// rsAPISplitBuffer returns the block of a Split case. The capacity behind it holds random bytes, which shows what Split
// clears and what it leaves alone.
func rsAPISplitBuffer(c rsAPICase) []byte {
	per := (c.size*c.data + c.data - 1) / c.data
	blockLen, capacity := c.size*c.data, c.size*c.data
	switch c.caseIdx {
	case 0: // no capacity behind the block
	case 1: // capacity for the parity and more, as in MinIO
		blockLen, capacity = shortBlock(c), 2*c.size*c.data+16
	case 3: // the block is a single byte
		blockLen, capacity = 1, 1
	case 4: // nil
		return nil
	case 5: // empty but not nil
		return make([]byte, 0)
	case 6: // capacity for exactly the parity
		blockLen = shortBlock(c)
		capacity = blockLen + c.parity*per
	}
	if capacity < blockLen {
		capacity = blockLen
	}
	buf := make([]byte, blockLen, capacity)
	(&splitmix{state: c.seed(rsAPIRoleFill, 0)}).fill(buf[:cap(buf)])
	return buf
}

// shortBlock is a block that does not fill its last data shard.
func shortBlock(c rsAPICase) int {
	blockLen := c.size*c.data - 7
	if blockLen < 1 {
		blockLen = 1
	}
	return blockLen
}

func rsAPIJoinArgs(c rsAPICase) (list [][]byte, outSize int, fails bool) {
	block := rsAPIBlock(c)
	list = rsAPICopy(block)
	outSize = c.size * c.data
	switch c.caseIdx {
	case 1: // the end is inside the first shard
		outSize = c.size / 2
	case 2: // no byte at all
		outSize = 0
	case 3: // more bytes than there are
		outSize = c.size*c.data + 1
	case 4: // a missing shard that Join needs
		list[1%c.data] = nil
	case 5: // a missing shard that Join does not need
		list[c.data-1] = nil
		outSize = c.size / 2
	case 6: // the list is too short
		list = list[:c.data-1]
	case 7: // the writer fails
		fails = true
	}
	return list, outSize, fails
}

// rsAPIDecodeIdxRun rebuilds a block shard by shard in cases 0 and 1, makes one wrong call in cases 2 to 9, and merges
// two halves in case 10.
func rsAPIDecodeIdxRun(c rsAPICase) rsAPIResult {
	ext := rsAPIExt(rsAPINew(c.data, c.parity, c.matrix))
	total := c.data + c.parity
	block := rsAPIBlock(c)
	lost := []int{1 % c.data, c.data + 1%c.parity}
	lostHere := func(index int) bool { return index == lost[0] || index == lost[1] }

	all := allTrue(total)
	switch c.caseIdx {
	case 2: // an expectInput of the wrong length
		return rsAPISingleDecode(ext, block, all[:total-1], nil, nil)
	case 3: // a dst that is too short
		return rsAPISingleDecode(ext, block, all, make([][]byte, total-1), rsAPIInputAll(block, all))
	case 4: // an input that is too short
		return rsAPISingleDecode(ext, block, all, rsAPIDstFor(all, c.size), make([][]byte, total-1))
	case 5: // a shard that expectInput does not mark
		expect := allTrue(total)
		expect[0] = false
		input := rsAPIInputAll(block, expect)
		input[0] = block[0]
		return rsAPISingleDecode(ext, block, expect, rsAPIDstFor(expect, c.size), input)
	case 6: // a dst that already holds a marked shard
		dst := rsAPIDstFor(all, c.size)
		dst[1%total] = block[1%total]
		return rsAPISingleDecode(ext, block, all, dst, rsAPIInputAll(block, all))
	case 7: // too few marked shards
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
		expect := allTrue(total)
		expect[c.data] = false
		dst := rsAPIDstFor(expect, c.size)
		dst[c.data] = make([]byte, c.size-1)
		return rsAPISingleDecode(ext, block, expect, dst, rsAPIInputAll(block, expect))
	case 10: // two halves and a merge
		return rsAPIDecodeIdxMerge(c)
	}

	// Case 1 starts in the middle, so that the order of the shards differs from their index.
	expect := allTrue(total)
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
		// A call without any shard must change nothing.
		for i := range input {
			input[i] = nil
		}
		err = ext.DecodeIdx(dst, expect, input)
	}
	return rsAPIResult{err: err, shards: dst, handed: handed}
}

// rsAPIDecodeIdxMerge decodes the two halves of a block apart and joins them.
func rsAPIDecodeIdxMerge(c rsAPICase) rsAPIResult {
	ext := rsAPIExt(rsAPINew(c.data, c.parity, c.matrix))
	total := c.data + c.parity
	block := rsAPIBlock(c)
	lost := []int{1 % c.data, c.data + 1%c.parity}
	expect := allTrue(total)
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
		// Two equal parity rows cannot give two lost data shards back.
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

// rsAPIErrMergeLists returns two partial decodings that would merge. Each case then breaks one of them.
func rsAPIErrMergeLists(c rsAPICase) (Extensions, [][]byte, [][]byte) {
	ext := rsAPIExt(rsAPINew(4, 2, rsAPIVandermonde))
	dst := make([][]byte, 6)
	for _, index := range []int{1, 4} {
		dst[index] = rsAPIBytes(c, rsAPIRoleExtra, index, 64)
	}
	return ext, dst, append([][]byte(nil), dst...)
}

// rsAPIInputAll returns the marked shards of a block.
func rsAPIInputAll(block [][]byte, expect []bool) [][]byte {
	input := make([][]byte, len(expect))
	for i, expected := range expect {
		if expected && i < len(block) {
			input[i] = block[i]
		}
	}
	return input
}

// rsAPIDstFor returns zeroed shards where expect marks none.
func rsAPIDstFor(expect []bool, size int) [][]byte {
	dst := make([][]byte, len(expect))
	for i, expected := range expect {
		if !expected {
			dst[i] = make([]byte, size)
		}
	}
	return dst
}

// TestRSAPIRecords compares everything that a caller can see: the error, the shards with their lengths and capacities,
// whether they stayed in the memory of the caller, and the bytes that a call wrote around them.
func TestRSAPIRecords(t *testing.T) {
	r := &recordCalls{}
	for _, c := range rsAPICases() {
		res := rsAPIRun(c)
		var room []any
		for i, shard := range res.shards {
			room = append(room, cap(shard), res.inPlace(i))
		}
		buffer := rsAPIBufferOf(c, res)
		r.add(c.name(), res.err, append(res.shards, buffer, res.kept), res.answer, room)
	}
	r.finish(t, "rs_api.sum")
}

// rsAPIBufferOf returns the buffer to compare. api_layout_test.go replaces it, because this package puts gaps between
// the shards of a Split and upstream does not.
var rsAPIBufferOf = func(c rsAPICase, res rsAPIResult) []byte { return res.buf }
