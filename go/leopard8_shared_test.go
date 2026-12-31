// The answers of upstream for the Leopard codec of GF(2^8), and its tables. The Rust tests read the same record.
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

const leopard8VectorMagic = "LEO8VEC01"

const (
	leo8RecordTable     byte = 1
	leo8RecordDigest    byte = 2
	leo8RecordEncode    byte = 3
	leo8RecordRebuild   byte = 4
	leo8RecordAnswer    byte = 5
	leo8RecordSplit     byte = 6
	leo8RecordJoin      byte = 7
	leo8RecordNew       byte = 8
	leo8RecordUnsupport byte = 9
)

const (
	leo8RebuildAll byte = iota
	leo8RebuildData
	leo8RebuildSomeAll
	leo8RebuildSomeData
)

const (
	leo8AnswerVerify byte = iota
	leo8AnswerVerifyWrong
	leo8AnswerVerifyOddSize
	leo8AnswerRebuildTooFew
	leo8AnswerRebuildEmpty
	leo8AnswerEncodeTooFew
	leo8AnswerEncodeEmpty
	leo8AnswerEncodeMismatch
	leo8AnswerEncodeOddSize
	leo8AnswerSplitEmpty
)

// leo8OddSize is no multiple of 64.
const leo8OddSize = 65

// leo8NoShard marks a record of Join without a missing shard.
const leo8NoShard = 0xffff

func leo8Input(tag byte, data, parity, size, caseIdx, shard int) []byte {
	return drawBytes(leo8Seed(tag, data, parity, size, caseIdx, shard), size)
}

// leo8Seed names the random bytes of one shard. The arguments fix them.
func leo8Seed(tag byte, data, parity, size, caseIdx, shard int) uint64 {
	var label [16]byte
	label[0] = tag
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	binary.LittleEndian.PutUint32(label[10:14], uint32(caseIdx))
	binary.LittleEndian.PutUint16(label[14:16], uint16(shard))
	return recordSeed(label[:])
}

// leo8RawBlock returns random bytes also for the parity, for a call that fails before it looks at them.
func leo8RawBlock(data, parity, size, caseIdx int) [][]byte {
	shards := make([][]byte, data+parity)
	for i := range shards {
		shards[i] = leo8Input(leo8RecordAnswer, data, parity, size, caseIdx, i)
	}
	return shards
}

var leopard8VectorsOut = flag.String("leopard8-vectors", "",
	"the path of the GF(2^8) Leopard vector file to write")

var leo8RecordNames = map[byte]string{
	leo8RecordTable: "table", leo8RecordDigest: "digest", leo8RecordEncode: "encode",
	leo8RecordRebuild: "rebuild", leo8RecordAnswer: "answer", leo8RecordSplit: "split",
	leo8RecordJoin: "join", leo8RecordNew: "new", leo8RecordUnsupport: "unsupported",
}

var leo8Unsupported = []string{"EncodeIdx", "Update", "DecodeIdx"}

// The smallest shapes, parity counts that are no power of two, data in several groups, and the widest shapes of 256
// shards.
var leo8Shapes = [][2]int{
	{1, 1}, {1, 2}, {1, 3}, {1, 7}, {1, 128},
	{2, 1}, {2, 2}, {3, 1}, {3, 2}, {4, 2}, {5, 3}, {6, 6}, {7, 4}, {8, 8},
	{10, 4}, {12, 5}, {16, 16}, {17, 3}, {31, 9}, {32, 32},
	{61, 4}, {64, 16}, {100, 12}, {100, 16}, {128, 64}, {128, 128},
	{129, 2}, {192, 64}, {200, 32}, {255, 1},
}

// leo8SmallSizes takes several chunks per shard. Only small shapes get these sizes.
var leo8SmallSizes = []int{32768, 40960, 65536}

var leo8SplitLengths = []int{1, 63, 64, 65, 4096, 5000, 100003}

var leo8AnswerShapes = [][2]int{{5, 3}, {4, 4}, {8, 8}, {17, 3}, {64, 16}}

// Shapes that New refuses, among others.
var leo8NewCases = [][2]int{
	{0, 1}, {-1, 1}, {1, 0}, {1, -1}, {256, 1}, {300, 1}, {1, 256}, {1, 300},
	{200, 56}, {255, 2}, {128, 129}, {60, 5}, {100, 100}, {40000, 30000},
}

func TestLeopard8Records(t *testing.T) {
	w := &leo8Writer{t: t}
	w.bytes([]byte(leopard8VectorMagic))
	w.tables()
	w.digestSample()
	w.encodeRecords()
	w.rebuildRecords()
	w.answerRecords()
	w.splitRecords()
	w.joinRecords()
	w.newRecords()
	w.unsupportedRecords()

	w.finish(t, *leopard8VectorsOut, "testdata/leopard8/records.bin")
}

type leo8Writer struct {
	recordWriter
	t *testing.T
}

func (w *leo8Writer) tag(tag byte) {
	w.begin(leo8RecordNames[tag])
	w.u8(tag)
	w.count(leo8RecordNames[tag])
}

func (w *leo8Writer) header(tag byte, data, parity, size, caseIdx int) {
	w.tag(tag)
	w.marks[len(w.marks)-1].name += fmt.Sprintf(" %dx%d of %d bytes, case %d", data, parity, size, caseIdx)
	w.u16(data)
	w.u16(parity)
	w.u32(size)
	w.u32(caseIdx)
}

// kept writes a digest of the shards that a call must not change.
func (w *leo8Writer) kept(shards [][]byte, lost []int) {
	h := sha256.New()
	for i, sh := range shards {
		if !slices.Contains(lost, i) {
			h.Write(sh)
		}
	}
	w.bytes(h.Sum(nil))
}

// tables writes the tables of the field, so that a wrong entry shows before a wrong shard does.
func (w *leo8Writer) tables() {
	for kind, table := range leo8FieldTables() {
		w.table(byte(kind), table)
	}
}

func (w *leo8Writer) table(kind byte, b []byte) {
	w.tag(leo8RecordTable)
	w.u8(kind)
	w.u32(len(b))
	w.bytes(b)
}

// digestSample lets a reader check that it computes the same kind of digest.
func (w *leo8Writer) digestSample() {
	payload := []byte("leopard8-vectors-digest-sample")
	w.tag(leo8RecordDigest)
	w.u32(len(payload))
	w.bytes(payload)
	w.bytes(recordDigest(payload))
}

func (w *leo8Writer) encodeRecords() {
	for _, shape := range leo8Shapes {
		data, parity := shape[0], shape[1]
		cases := 1
		if leo8IsNarrow(data, parity) {
			cases = 2
		}
		for _, size := range leo8Sizes(data, parity) {
			for caseIdx := range cases {
				enc := w.newCodec(data, parity)
				shards := w.block(data, parity, size, caseIdx, enc)
				w.header(leo8RecordEncode, data, parity, size, caseIdx)
				w.u16(len(shards) - data)
				for _, sh := range shards[data:] {
					w.blob(sh)
				}
			}
		}
	}
}

// rebuildRecords makes every call twice with one codec, because the second takes the error locator from the cache.
func (w *leo8Writer) rebuildRecords() {
	for _, shape := range leo8Shapes {
		data, parity := shape[0], shape[1]
		narrow := leo8IsNarrow(data, parity)
		kinds := []byte{leo8RebuildAll, leo8RebuildData}
		if data == 5 && parity == 3 || data == 8 && parity == 8 {
			kinds = append(kinds, leo8RebuildSomeAll, leo8RebuildSomeData)
		}
		for _, size := range leo8Sizes(data, parity) {
			sets := leo8LostSets(data, parity, size)
			if !narrow || size > 4096 {
				sets = sets[:min(len(sets), 2)]
			}
			for _, lost := range sets {
				for _, kind := range kinds {
					enc := w.newCodec(data, parity)
					passes := 1
					if data+parity <= 64 {
						passes = 2
					}
					for pass := range passes {
						shards := w.block(data, parity, size, 0, enc)
						for _, idx := range lost {
							shards[idx] = nil
						}
						var err error
						switch kind {
						case leo8RebuildAll:
							err = enc.Reconstruct(shards)
						case leo8RebuildData:
							err = enc.ReconstructData(shards)
						case leo8RebuildSomeAll:
							err = enc.ReconstructSome(shards, allTrue(data+parity))
						case leo8RebuildSomeData:
							err = enc.ReconstructSome(shards, allTrue(data))
						}
						if err != nil {
							w.t.Fatalf("rebuild %dx%d size %d kind %d pass %d lost %v: %v",
								data, parity, size, kind, pass, lost, err)
						}
						w.header(leo8RecordRebuild, data, parity, size, 0)
						w.u8(kind)
						w.u8(byte(pass))
						w.u16(len(lost))
						for _, idx := range lost {
							w.u16(idx)
						}
						w.u16(len(lost))
						for _, idx := range lost {
							w.blob(shards[idx])
						}
						w.kept(shards, lost)
					}
				}
			}
		}
	}
}

func (w *leo8Writer) answerRecords() {
	for _, shape := range leo8AnswerShapes {
		data, parity := shape[0], shape[1]
		for _, size := range []int{64, 4096} {
			enc := w.newCodec(data, parity)
			block := w.block(data, parity, size, 0, enc)
			total := data + parity

			ok, err := enc.Verify(block)
			w.answer(leo8AnswerVerify, data, parity, size, ok, err)

			wrong := leo8Copy(block)
			wrong[total-1][0] ^= 0x80
			ok, err = enc.Verify(wrong)
			w.answer(leo8AnswerVerifyWrong, data, parity, size, ok, err)

			_, err = enc.Verify(leo8RawBlock(data, parity, leo8OddSize, 0))
			w.answer(leo8AnswerVerifyOddSize, data, parity, size, false, err)

			// Too few shards for a rebuild.
			gap := leo8Copy(block)
			for i := 1; i < total; i++ {
				gap[i] = nil
			}
			err = enc.Reconstruct(gap)
			w.answer(leo8AnswerRebuildTooFew, data, parity, size, false, err)

			err = enc.Reconstruct(make([][]byte, total))
			w.answer(leo8AnswerRebuildEmpty, data, parity, size, false, err)

			err = enc.Encode(block[:total-1])
			w.answer(leo8AnswerEncodeTooFew, data, parity, size, false, err)

			err = enc.Encode(make([][]byte, total))
			w.answer(leo8AnswerEncodeEmpty, data, parity, size, false, err)

			mismatch := leo8Copy(block)
			mismatch[total-1] = mismatch[total-1][:len(mismatch[total-1])-1]
			err = enc.Encode(mismatch)
			w.answer(leo8AnswerEncodeMismatch, data, parity, size, false, err)

			err = enc.Encode(leo8RawBlock(data, parity, leo8OddSize, 0))
			w.answer(leo8AnswerEncodeOddSize, data, parity, size, false, err)

			_, err = enc.Split(nil)
			w.answer(leo8AnswerSplitEmpty, data, parity, size, false, err)
		}
	}
}

func (w *leo8Writer) answer(work byte, data, parity, size int, ok bool, err error) {
	w.header(leo8RecordAnswer, data, parity, size, 0)
	w.u8(work)
	w.flag(ok)
	w.text(errMessage(err))
}

// splitRecords uses one buffer with room for all shards and one without.
func (w *leo8Writer) splitRecords() {
	for _, shape := range leo8Shapes {
		data, parity := shape[0], shape[1]
		if data+parity > 64 {
			continue
		}
		enc := w.newCodec(data, parity)
		for _, length := range leo8SplitLengths {
			payload := leo8Input(leo8RecordSplit, data, parity, length, 0, 0)
			for spare := range 2 {
				buf := make([]byte, length, length+spare*8192)
				copy(buf, payload)
				shards, err := enc.Split(buf)
				if err != nil {
					w.t.Fatalf("split %dx%d len %d spare %d: %v", data, parity, length, spare, err)
				}
				w.header(leo8RecordSplit, data, parity, length, spare)
				w.u16(len(shards))
				for _, sh := range shards {
					w.u32(len(sh))
					w.u32(cap(sh))
					w.blob(sh)
				}
			}
		}
	}
}

func (w *leo8Writer) joinRecords() {
	for _, shape := range leo8Shapes {
		data, parity := shape[0], shape[1]
		if data+parity > 64 {
			continue
		}
		enc := w.newCodec(data, parity)
		for _, length := range []int{1, 64, 65, 4096, 5000} {
			payload := leo8Input(leo8RecordSplit, data, parity, length, 0, 0)
			buf := make([]byte, length, length+8192)
			copy(buf, payload)
			shards, err := enc.Split(buf)
			if err != nil {
				w.t.Fatalf("join setup %dx%d len %d: %v", data, parity, length, err)
			}
			for _, outSize := range []int{0, length / 2, length, length + 1} {
				var out bytes.Buffer
				err := enc.Join(&out, shards, outSize)
				w.header(leo8RecordJoin, data, parity, length, outSize)
				w.u16(leo8NoShard)
				w.blob(out.Bytes())
				w.text(errMessage(err))
			}
			// Once Join needs the missing shard, and once it does not.
			for _, lost := range []int{0, data - 1} {
				for _, outSize := range []int{1, length} {
					gap := leo8Copy(shards)
					gap[lost] = nil
					var out bytes.Buffer
					err := enc.Join(&out, gap, outSize)
					w.header(leo8RecordJoin, data, parity, length, outSize)
					w.u16(lost)
					w.blob(out.Bytes())
					w.text(errMessage(err))
				}
			}
		}
	}
}

func (w *leo8Writer) newRecords() {
	for _, shape := range leo8NewCases {
		_, err := leo8New(shape[0], shape[1])
		w.tag(leo8RecordNew)
		w.u32(shape[0])
		w.u32(shape[1])
		w.text(errMessage(err))
	}
}

func (w *leo8Writer) unsupportedRecords() {
	enc := w.newCodec(5, 3)
	for _, name := range leo8Unsupported {
		var err error
		switch name {
		case "EncodeIdx":
			err = enc.EncodeIdx(nil, 0, nil)
		case "Update":
			err = enc.Update(nil, nil)
		case "DecodeIdx":
			err = enc.(Extensions).DecodeIdx(nil, nil, nil)
		default:
			w.t.Fatalf("unknown method %s", name)
		}
		w.header(leo8RecordUnsupport, 5, 3, 0, 0)
		w.text(name)
		w.text(errMessage(err))
	}
}

func (w *leo8Writer) newCodec(data, parity int) Encoder {
	w.t.Helper()
	enc, err := leo8New(data, parity)
	if err != nil {
		w.t.Fatalf("build %dx%d: %v", data, parity, err)
	}
	return enc
}

// leo8IsNarrow selects the shapes that get the long shards.
func leo8IsNarrow(data, parity int) bool {
	return data+parity <= 20
}

func leo8Sizes(data, parity int) []int {
	sizes := []int{64, 4096}
	if leo8IsNarrow(data, parity) {
		sizes = append(sizes, leo8SmallSizes...)
	}
	return sizes
}

// leo8LostSets returns every loss of one shard and four random losses.
func leo8LostSets(data, parity, size int) [][]int {
	total := data + parity
	sets := make([][]int, 0, total+4)
	for i := range total {
		sets = append(sets, []int{i})
	}
	r := &splitmix{state: leo8Seed(leo8RecordRebuild, data, parity, size, 0, 0)}
	for range 4 {
		sets = append(sets, r.distinct(1+int(r.next()%uint64(parity)), total))
	}
	return sets
}

func leo8Copy(shards [][]byte) [][]byte {
	out := make([][]byte, len(shards))
	for i, sh := range shards {
		out[i] = append([]byte(nil), sh...)
	}
	return out
}

// block takes the codec of the caller, so that all records of a shape use one cache.
func (w *leo8Writer) block(data, parity, size, caseIdx int, enc Encoder) [][]byte {
	shards := make([][]byte, data+parity)
	for i := range data {
		shards[i] = leo8Input(leo8RecordEncode, data, parity, size, caseIdx, i)
	}
	for i := data; i < len(shards); i++ {
		shards[i] = make([]byte, size)
	}
	if err := enc.Encode(shards); err != nil {
		w.t.Fatalf("encode %dx%d size %d: %v", data, parity, size, err)
	}
	return shards
}
