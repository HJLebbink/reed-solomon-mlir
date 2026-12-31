// The answers of upstream for the Leopard codec of GF(2^16), and its tables. The Rust tests read the same record.
// record_shared_test.go explains the record tests.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"slices"
	"testing"
)

const leoVectorMagic = "LEO16V01"

const (
	leoRecordTable  byte = 1
	leoRecordDigest byte = 2
	leoRecordSample byte = 3
	leoRecordCall   byte = 4
)

const leoTableMul16 byte = 4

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

// The two lengths of the list of ReconstructSome.
const (
	leoRequiredTotal byte = iota
	leoRequiredData
)

var leoMethodName = map[byte]string{
	leoMethodEncode:            "encode",
	leoMethodVerify:            "verify",
	leoMethodReconstruct:       "reconstruct",
	leoMethodReconstructData:   "reconstructdata",
	leoMethodReconstructSome:   "reconstructsome",
	leoMethodSplit:             "split",
	leoMethodJoin:              "join",
	leoMethodEncodeIdx:         "encodeidx",
	leoMethodDecodeIdx:         "decodeidx",
	leoMethodUpdate:            "update",
	leoMethodShardSizeMultiple: "shardsizemultiple",
	leoMethodNew:               "new",
}

// leoMulTableDigest stands for the products of all constants, which take 64 MiB.
func leoMulTableDigest() []byte {
	h := sha256.New()
	var scratch [1024]byte
	for exponent := range 1 << 16 {
		for i, product := range leo16MulRow(exponent) {
			binary.LittleEndian.PutUint16(scratch[i*2:], product)
		}
		h.Write(scratch[:])
	}
	return h.Sum(nil)
}

// leoLayoutDigest includes the lengths, so that two ways to cut the same bytes differ.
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

// leoSeed names the random bytes of one shard. The arguments fix them.
func leoSeed(method byte, data, parity, size, caseIdx, shardIdx int) uint64 {
	var label [16]byte
	label[0] = method
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	binary.LittleEndian.PutUint32(label[9:13], uint32(caseIdx))
	binary.LittleEndian.PutUint16(label[13:15], uint16(shardIdx))
	return recordSeed(label[:])
}

var leoVectorsOut = flag.String("leo16-vectors", "", "the path of the GF(2^16) Leopard record file to write")

const leoInlineLayout = 512

// leoCases names the block that a record uses. Several records share one.
type leoCases struct {
	method byte
	size   int
	caseNo int
}

func leoEncodeCase(size, caseNo int) leoCases {
	return leoCases{method: leoMethodEncode, size: size, caseNo: caseNo}
}

// leoShapes returns shapes above 256 shards, which get this codec by default, and small ones, which the test has to ask
// for.
func leoShapes() (big, small [][2]int) {
	big = [][2]int{
		{256, 32},  // just above 256 shards
		{300, 100}, // several groups of data shards
		{600, 40},
		{511, 129}, // the data shards fill the transform
		{1000, 64}, // a rebuild with 2048 buffers
		{128, 200}, // more parity shards than data shards
	}
	small = [][2]int{
		{1, 1},
		{1, 2},
		{2, 1},
		{2, 2},
		{3, 1},
		{5, 2}, // the group is larger than half of the data shards
		{3, 5},
		{4, 3},
		{7, 9},
		{12, 4},
		{17, 14},
		{64, 33},
	}
	return big, small
}

func leoAllShapes() [][2]int {
	big, small := leoShapes()
	return append(append([][2]int{}, big...), small...)
}

var leoEncodeSizes = []int{64, 128, 4096}

// These shapes also get shards that take several chunks.
var leoChunkShapes = [][2]int{{4, 3}, {12, 4}, {17, 14}, {300, 100}}

var leoChunkSizes = []int{65536, 87360, 100032}

var leoReconstructSizes = []int{64, 4096}

// Shapes that New refuses, and the largest ones that it takes.
var leoBuildCases = [][2]int{
	{0, 1}, {-1, 4}, {4, -1}, {0, 0}, {1, 0},
	{60000, 60000}, {65536, 1}, {65535, 1}, {32769, 32768}, {40000, 20000}, {33000, 32000},
	{60000, 3000}, {32768, 32768},
}

func TestLeopard16Records(t *testing.T) {
	w := &leoWriter{}
	w.bytes([]byte(leoVectorMagic))
	w.tables()
	w.sample()
	w.buildRecords()
	w.encodeRecords()
	w.reconstructRecords()
	w.splitRecords()
	w.joinRecords()
	w.callRecords()

	w.finish(t, *leoVectorsOut, "testdata/leopard16/vectors.bin")
}

type leoWriter struct{ recordWriter }

// header names the call. The counts are signed and have 32 bits, because some cases ask for a negative count or for
// 65536.
func (w *leoWriter) header(method byte, data, parity, size, caseIdx int, fill leoCases) {
	w.begin(fmt.Sprintf("%s %dx%d of %d bytes, case %d", leoMethodName[method], data, parity, size, caseIdx))
	w.u8(leoRecordCall)
	w.u8(method)
	w.u32(data)
	w.u32(parity)
	w.u32(size)
	w.u32(caseIdx)
	w.u8(fill.method)
	w.u32(fill.size)
	w.u32(fill.caseNo)
}

// inputs writes the lengths of the shards, equal ones as a run. A length of 0 is a missing shard. For Split, it writes
// the length and the capacity of the buffer.
func (w *leoWriter) inputs(lengths []int) {
	type run struct{ count, length int }
	var runs []run
	for _, length := range lengths {
		if n := len(runs); n > 0 && runs[n-1].length == length {
			runs[n-1].count++
			continue
		}
		runs = append(runs, run{1, length})
	}
	w.u16(len(runs))
	for _, r := range runs {
		w.u16(r.count)
		w.u32(r.length)
	}
}

// The text of an error is part of the record.
func (w *leoWriter) result(err error) {
	w.flag(err != nil)
	if err != nil {
		w.text(err.Error())
	}
}

func (w *leoWriter) expect(sh []byte) {
	w.u32(len(sh))
	if len(sh) <= recordInlineLimit {
		w.u8(recordTagInline)
		w.bytes(sh)
		return
	}
	w.u8(recordTagDigest)
	w.bytes(recordDigest(sh))
}

// tables writes the tables of the field, so that a wrong entry shows before a wrong shard does.
func (w *leoWriter) tables() {
	for kind, entries := range leo16FieldTables() {
		w.u8(leoRecordTable)
		w.u8(byte(kind))
		w.u32(len(entries) * 2)
		for _, e := range entries {
			w.u16(int(e))
		}
	}

	w.u8(leoRecordDigest)
	w.u8(leoTableMul16)
	label := []byte("mul16LUTs")
	w.u32(len(label))
	w.bytes(label)
	w.bytes(leoMulTableDigest())
}

// sample lets a reader check that it computes the same kind of digest.
func (w *leoWriter) sample() {
	payload := []byte("leopard16-vectors-digest-sample")
	w.u8(leoRecordSample)
	w.u32(len(payload))
	w.bytes(payload)
	w.bytes(recordDigest(payload))
}

func leoCodec(data, parity int) Encoder {
	enc, err := leo16New(data, parity)
	if err != nil {
		panic(fmt.Sprintf("new %dx%d: %v", data, parity, err))
	}
	return enc
}

func leoFilled(cases leoCases, data, parity int, lengths []int) [][]byte {
	shards := make([][]byte, len(lengths))
	for i, l := range lengths {
		if l == 0 {
			continue
		}
		shards[i] = drawBytes(leoSeed(cases.method, data, parity, cases.size, cases.caseNo, i), l)
	}
	return shards
}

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

func leoLengths(count, size int) []int { return slices.Repeat([]int{size}, count) }

func leoShardLengths(shards [][]byte) []int {
	lengths := make([]int, len(shards))
	for i, shard := range shards {
		if shard != nil {
			lengths[i] = len(shard)
		}
	}
	return lengths
}

func (w *leoWriter) buildRecords() {
	for caseIdx, shape := range leoBuildCases {
		_, err := leo16New(shape[0], shape[1])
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
		ext, err := leo16New(shape[0], shape[1])
		if err != nil {
			panic(fmt.Sprintf("new %dx%d: %v", shape[0], shape[1], err))
		}
		w.header(leoMethodNew, shape[0], shape[1], 0, 500+caseIdx, leoCases{})
		w.inputs(nil)
		w.result(nil)
		w.u32(ext.(Extensions).DataShards())
		w.u32(ext.(Extensions).ParityShards())
		w.u32(ext.(Extensions).TotalShards())
		w.count("new")

		w.header(leoMethodShardSizeMultiple, shape[0], shape[1], 0, 500+caseIdx, leoCases{})
		w.inputs(nil)
		w.result(nil)
		w.u32(ext.(Extensions).ShardSizeMultiple())
		w.count("shardsizemultiple")
	}
}

func (w *leoWriter) encodeRecords() {
	for _, shape := range leoAllShapes() {
		data, parity := shape[0], shape[1]
		enc := leoCodec(data, parity)
		sizes := leoEncodeSizes
		if slices.Contains(leoChunkShapes, shape) {
			sizes = slices.Concat(leoEncodeSizes, leoChunkSizes)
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

// reconstructRecords also writes a digest of the whole block, which shows a call that changes another shard.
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
		required = allTrue(data)
	default:
		required = allTrue(data + parity)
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
		// The missing parity shards stay empty.
		want := size
		if dataOnly && i >= data && slices.Contains(lost, i) {
			want = 0
		}
		if len(shards[i]) != want {
			panic(fmt.Sprintf("rebuild %dx%d size %d lost %v: shard %d has len %d, want %d", data, parity, size, lost, i, len(shards[i]), want))
		}
		if want != 0 && !bytes.Equal(shards[i], block[i]) {
			panic(fmt.Sprintf("rebuild %dx%d size %d lost %v: shard %d differs", data, parity, size, lost, i))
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
		w.expect(shards[idx])
	}
	w.bytes(leoLayoutDigest(shards))
	w.count(name)
}

// leoLostSets returns every loss of one shard for a small shape, and three random losses.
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
		// For a large shape, these stand for the start, the middle and the end of both kinds of shard.
		for _, i := range []int{0, data / 2, data - 1, data, data + parity/2, total - 1} {
			if i >= 0 && i < total {
				add([]int{i})
			}
		}
	}
	r := &splitmix{state: leoSeed(leoMethodReconstruct, data, parity, size, 0, 99)}
	for range 3 {
		add(r.distinct(1+int(r.next()%uint64(parity)), total))
	}
	return sets
}

func leoSameSet(a, b []int) bool {
	return len(a) == len(b) && !slices.ContainsFunc(a, func(v int) bool { return !slices.Contains(b, v) })
}

func (w *leoWriter) splitRecords() {
	lengths := []int{0, 1, 63, 64, 127, 1000, 4096, 4097, 100003}
	for _, shape := range leoAllShapes() {
		data, parity := shape[0], shape[1]
		enc := leoCodec(data, parity)
		for caseIdx, length := range lengths {
			perShard := ((length+data-1)/data + 63) &^ 63
			need := perShard * (data + parity)
			// No room behind the block, room for all shards, and room for half of them.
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
			(&splitmix{state: leoSeed(cases.method, data, parity, cases.size, cases.caseNo, 0)}).fill(buf)

			shards, err := enc.Split(buf)
			w.header(leoMethodSplit, data, parity, length, caseIdx, cases)
			w.inputs([]int{length, capacity})
			w.result(err)
			if err != nil {
				w.count("split-error")
				continue
			}
			for _, shard := range shards {
				if len(shard) != len(shards[0]) {
					panic(fmt.Sprintf("split %dx%d length %d: shards of different length", data, parity, length))
				}
			}
			w.u16(len(shards))
			w.u32(len(shards[0]))
			if len(shards)*len(shards[0]) <= leoInlineLayout {
				w.u8(recordTagInline)
				w.bytes(bytes.Join(shards, nil))
			} else {
				w.u8(recordTagDigest)
				w.bytes(leoLayoutDigest(shards))
			}
			w.count("split")
		}
	}
}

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
			case 1: // the list is too short
				shards = shards[:data-1]
			case 2: // a missing data shard
				shards[0] = nil
			case 3: // one byte less than the block
				outSize = size*data - 1
			case 4: // no bytes
				outSize = 0
			case 5: // one byte more than the block
				outSize = size*data + 1
			}
			var buf bytes.Buffer
			err := enc.Join(&buf, shards, outSize)
			w.header(leoMethodJoin, data, parity, outSize, caseIdx, cases)
			w.inputs(leoShardLengths(shards))
			w.result(err)
			if err != nil {
				w.count("join-error")
				continue
			}
			w.u32(buf.Len())
			w.expect(buf.Bytes())
			w.count("join")
		}
	}
}

func (w *leoWriter) callRecords() {
	for _, shape := range leoAllShapes() {
		data, parity := shape[0], shape[1]
		enc := leoCodec(data, parity)

		// This codec does not have the calls for single shards.
		for _, method := range []byte{leoMethodEncodeIdx, leoMethodDecodeIdx, leoMethodUpdate} {
			cases := leoCases{method: method, size: 64, caseNo: 0}
			shards := leoFilled(cases, data, parity, leoLengths(data+parity, 64))
			w.header(method, data, parity, 64, 0, cases)
			w.inputs(leoLengths(data+parity, 64))
			w.result(leoCallMethod(enc, method, data, parity, shards))
			w.count("notsupported")
		}

		// Lists of a wrong length, and shards of a wrong one.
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
				w.flag(ok)
			}
			w.count("verify")
		}

		// A correct block, and one with a wrong byte.
		for caseIdx, flip := range []bool{false, true} {
			fill := leoEncodeCase(64, 0)
			block := leoBlock(enc, data, parity, 64, fill)
			if flip {
				block[data][0] ^= 1
			}
			ok, err := enc.Verify(block)
			if err != nil {
				panic(fmt.Sprintf("verify %dx%d: %v", data, parity, err))
			}
			w.header(leoMethodVerify, data, parity, 64, 10+caseIdx, fill)
			w.inputs(leoLengths(data+parity, 64))
			w.result(nil)
			w.flag(ok)
			w.count("verify")
		}

		// Lists of a wrong length, too few shards, and shards of a wrong length.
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
			// The last case is correct: only the parity is missing.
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
