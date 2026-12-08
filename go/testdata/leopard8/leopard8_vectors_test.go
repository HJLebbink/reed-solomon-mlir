package reedsolomon

// This file is the writer of the vector file that the portable GF(2^8) Leopard codec of the kernels
// repository compares itself against. It is a test of the upstream package: copy it into a writable
// copy of github.com/klauspost/reedsolomon and run
//
//	go test -count=1 -run TestWriteLeopard8Vectors -args -leopard8-vectors=records.bin
//
// The committed copy of the file it writes lives at go/testdata/leopard8/records.bin of the kernels
// repository, beside this writer, and the replay test of go/ reads it. A plain go test run leaves
// the flag empty and skips, so a normal run never rewrites a file.

import (
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"os"
	"path/filepath"
	"testing"
)

// leopard8VectorsOut is the path of the file to write.
var leopard8VectorsOut = flag.String("leopard8-vectors", "",
	"the path of the GF(2^8) Leopard vector file to write")

// leopard8VectorMagic starts the file, so that a reader tells a vector file from any other file.
const leopard8VectorMagic = "LEO8VEC01"

// leopard8InlineLimit is the largest shard the file stores as bytes. It stores a larger shard as its
// SHA-256 digest, which keeps the committed file small next to the bytes of the big shard sizes.
const leopard8InlineLimit = 512

// The record tags of the file. A record starts with its tag.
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

// The table kinds of a table record.
const (
	leo8TableExp byte = iota
	leo8TableLog
	leo8TableSkew
	leo8TableWalsh
	leo8TableProducts
)

// The call a rebuild record asks for.
const (
	leo8RebuildAll byte = iota
	leo8RebuildData
	leo8RebuildSomeAll
	leo8RebuildSomeData
)

// The call an answer record asks for.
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

// leo8Unsupported names the methods of the codec that answer that they cannot be done.
var leo8Unsupported = []string{"EncodeIdx", "Update", "DecodeIdx"}

// leo8Shapes covers the smallest shapes, the shapes whose parity count is not a power of two, the
// shapes whose data spans several blocks of one transform, and the widest shapes the family accepts,
// which reach 256 shards.
var leo8Shapes = [][2]int{
	{1, 1}, {1, 2}, {1, 3}, {1, 7}, {1, 128},
	{2, 1}, {2, 2}, {3, 1}, {3, 2}, {4, 2}, {5, 3}, {6, 6}, {7, 4}, {8, 8},
	{10, 4}, {12, 5}, {16, 16}, {17, 3}, {31, 9}, {32, 32},
	{61, 4}, {64, 16}, {100, 12}, {100, 16}, {128, 64}, {128, 128},
	{129, 2}, {192, 64}, {200, 32}, {255, 1},
}

// leo8SmallSizes are the shard sizes a narrow shape codes at, in bytes, past the two every shape
// takes. They reach past the bytes one pass of a transform covers, which forces a second pass, and
// past the point where the marks of the lost shards start to pay off.
var leo8SmallSizes = []int{32768, 40960, 65536}

// leo8SplitLengths are the block lengths of the Split and Join records, in bytes.
var leo8SplitLengths = []int{1, 63, 64, 65, 4096, 5000, 100003}

// leo8AnswerShapes are the shapes of the answer records.
var leo8AnswerShapes = [][2]int{{5, 3}, {4, 4}, {8, 8}, {17, 3}, {64, 16}}

// leo8OddSize is a shard length that is not a multiple of the unit the codec needs.
const leo8OddSize = 65

// leo8NewCases are the shapes the constructor records take, including the ones it refuses.
var leo8NewCases = [][2]int{
	{0, 1}, {-1, 1}, {1, 0}, {1, -1}, {256, 1}, {300, 1}, {1, 256}, {1, 300},
	{200, 56}, {255, 2}, {128, 129}, {60, 5}, {100, 100}, {40000, 30000},
}

// TestWriteLeopard8Vectors writes the vectors of the GF(2^8) Leopard codec: the parity it codes for
// every shape and shard size, the shards it rebuilds for every lost shard set, what Split cuts a
// block into, what Join hands back, and the error every refused input comes with.
//
// A record names its shape, its shard size, its case number and its lost set. Those fields are also
// the seed of the generator that fills the input shards, which the replay test repeats, so the file
// carries only the expected output of every record.
func TestWriteLeopard8Vectors(t *testing.T) {
	if *leopard8VectorsOut == "" {
		t.Skip("pass -args -leopard8-vectors=<path> to write the vector file")
	}
	path := filepath.FromSlash(*leopard8VectorsOut)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}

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

	if err := os.WriteFile(path, w.buf, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %s: %d bytes, %d records", path, len(w.buf), w.records)
}

// leo8Writer builds the file in memory and counts the records it holds.
type leo8Writer struct {
	buf     []byte
	records int
	t       *testing.T
}

func (w *leo8Writer) u8(v byte)      { w.buf = append(w.buf, v) }
func (w *leo8Writer) u16(v int)      { w.buf = binary.LittleEndian.AppendUint16(w.buf, uint16(v)) }
func (w *leo8Writer) u32(v int)      { w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(v)) }
func (w *leo8Writer) i32(v int)      { w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(int32(v))) }
func (w *leo8Writer) bytes(p []byte) { w.buf = append(w.buf, p...) }
func (w *leo8Writer) str(s string)   { w.u16(len(s)); w.bytes([]byte(s)) }
func (w *leo8Writer) count(n int)    { w.u16(n) }

func (w *leo8Writer) yes(v bool) {
	if v {
		w.u8(1)
		return
	}
	w.u8(0)
}

func (w *leo8Writer) err(err error) {
	if err != nil {
		w.str(err.Error())
		return
	}
	w.str("")
}

// header writes the fields that name a record. They are also the seed of the input generator, so a
// reader rebuilds the input shards from them.
func (w *leo8Writer) header(tag byte, data, parity, size, caseIdx int) {
	w.u8(tag)
	w.u16(data)
	w.u16(parity)
	w.u32(size)
	w.u32(caseIdx)
	w.records++
}

// shard writes the expected value of one shard: its bytes when it is small enough, and its SHA-256
// digest otherwise. A shard a call left empty is stored with a length of zero, which is what tells it
// apart from a shard full of zeros.
func (w *leo8Writer) shard(sh []byte) {
	if len(sh) <= leopard8InlineLimit {
		w.u8(0)
		w.u32(len(sh))
		w.bytes(sh)
		return
	}
	sum := sha256.Sum256(sh)
	w.u8(1)
	w.bytes(sum[:])
}

// kept writes one digest over the shards a call was not asked to touch, which is how the file says
// that they came out unchanged.
func (w *leo8Writer) kept(shards [][]byte, touched []bool) {
	h := sha256.New()
	for i, sh := range shards {
		if !touched[i] {
			h.Write(sh)
		}
	}
	w.bytes(h.Sum(nil))
}

// tables writes the field tables of the package, so that the replay test compares the tables it
// builds itself against the ones this codec multiplies with.
func (w *leo8Writer) tables() {
	initConstants8()
	w.table(leo8TableExp, leo8Bytes(expLUT8[:]))
	w.table(leo8TableLog, leo8Bytes(logLUT8[:]))
	w.table(leo8TableSkew, leo8Bytes(fftSkew8[:]))
	w.table(leo8TableWalsh, leo8Bytes(logWalsh8[:]))
	products := make([]byte, 0, len(mul8LUTs)*len(mul8LUTs[0].Value))
	for i := range mul8LUTs {
		products = append(products, leo8Bytes(mul8LUTs[i].Value[:])...)
	}
	w.table(leo8TableProducts, products)
}

func (w *leo8Writer) table(kind byte, b []byte) {
	w.u8(leo8RecordTable)
	w.u8(kind)
	w.u32(len(b))
	w.bytes(b)
	w.records++
}

// digestSample writes the digest of a fixed payload, so that the reader can check its own digest
// implementation against this package's before it trusts a single digest of the file.
func (w *leo8Writer) digestSample() {
	payload := []byte("leopard8-vectors-digest-sample")
	sum := sha256.Sum256(payload)
	w.u8(leo8RecordDigest)
	w.u32(len(payload))
	w.bytes(payload)
	w.bytes(sum[:])
	w.records++
}

// encodeRecords writes the parity shards the reference codec codes for the generated data shards of
// every shape at every shard size it takes.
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
				w.count(len(shards) - data)
				for _, sh := range shards[data:] {
					w.shard(sh)
				}
			}
		}
	}
}

// rebuildRecords writes the shards the codec rebuilds for a lost shard set, and the digest of the
// shards it was not asked to touch. The first pass of a shape runs on a codec that has not seen the
// lost set before, and the second runs on that same codec, which answers the second from its cache
// of error locators.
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
							err = enc.ReconstructSome(shards, leo8Required(data+parity))
						case leo8RebuildSomeData:
							err = enc.ReconstructSome(shards, leo8Required(data))
						}
						if err != nil {
							w.t.Fatalf("rebuild %dx%d size %d kind %d pass %d lost %v: %v",
								data, parity, size, kind, pass, lost, err)
						}
						w.header(leo8RecordRebuild, data, parity, size, 0)
						w.u8(kind)
						w.u8(byte(pass))
						w.count(len(lost))
						for _, idx := range lost {
							w.u16(idx)
						}
						w.count(len(lost))
						for _, idx := range lost {
							w.shard(shards[idx])
						}
						w.kept(shards, leo8Set(len(shards), lost))
					}
				}
			}
		}
	}
}

// answerRecords writes the verdict of Verify, and the error of the calls that refuse their shards.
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

			_, err = enc.Verify(w.rawBlock(data, parity, leo8OddSize, 0))
			w.answer(leo8AnswerVerifyOddSize, data, parity, size, false, err)

			// One shard present is fewer than the shape can rebuild from.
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

			err = enc.Encode(w.rawBlock(data, parity, leo8OddSize, 0))
			w.answer(leo8AnswerEncodeOddSize, data, parity, size, false, err)

			_, err = enc.Split(nil)
			w.answer(leo8AnswerSplitEmpty, data, parity, size, false, err)
		}
	}
}

func (w *leo8Writer) answer(work byte, data, parity, size int, ok bool, err error) {
	w.header(leo8RecordAnswer, data, parity, size, 0)
	w.u8(work)
	w.yes(ok)
	w.err(err)
}

// splitRecords writes what Split cuts a block into: the length, the capacity and the bytes of every
// shard, for a buffer with room for the whole block and for one without it.
func (w *leo8Writer) splitRecords() {
	for _, shape := range leo8Shapes {
		data, parity := shape[0], shape[1]
		if data+parity > 64 {
			continue
		}
		enc := w.newCodec(data, parity)
		for _, length := range leo8SplitLengths {
			payload := leo8Input(data, parity, length, 0, leo8RecordSplit, 0)
			for spare := range 2 {
				buf := make([]byte, length, length+spare*8192)
				copy(buf, payload)
				shards, err := enc.Split(buf)
				if err != nil {
					w.t.Fatalf("split %dx%d len %d spare %d: %v", data, parity, length, spare, err)
				}
				w.header(leo8RecordSplit, data, parity, length, spare)
				w.count(len(shards))
				for _, sh := range shards {
					w.u32(len(sh))
					w.u32(cap(sh))
					w.shard(sh)
				}
			}
		}
	}
}

// joinRecords writes what Join hands back for a block Split cut, for the output sizes around the
// length of the block and for a block with a data shard missing.
func (w *leo8Writer) joinRecords() {
	for _, shape := range leo8Shapes {
		data, parity := shape[0], shape[1]
		if data+parity > 64 {
			continue
		}
		enc := w.newCodec(data, parity)
		for _, length := range []int{1, 64, 65, 4096, 5000} {
			payload := leo8Input(data, parity, length, 0, leo8RecordSplit, 0)
			buf := make([]byte, length, length+8192)
			copy(buf, payload)
			shards, err := enc.Split(buf)
			if err != nil {
				w.t.Fatalf("join setup %dx%d len %d: %v", data, parity, length, err)
			}
			for _, outSize := range []int{0, length / 2, length, length + 1} {
				var out leo8Buffer
				err := enc.Join(&out, shards, outSize)
				w.header(leo8RecordJoin, data, parity, length, outSize)
				w.u16(noShard)
				w.shard(out.buf)
				w.err(err)
			}
			// A data shard that is missing, with an output size the shards before it cover and one
			// that reaches the missing shard.
			for _, lost := range []int{0, data - 1} {
				for _, outSize := range []int{1, length} {
					gap := leo8Copy(shards)
					gap[lost] = nil
					var out leo8Buffer
					err := enc.Join(&out, gap, outSize)
					w.header(leo8RecordJoin, data, parity, length, outSize)
					w.u16(lost)
					w.shard(out.buf)
					w.err(err)
				}
			}
		}
	}
}

// newRecords writes the error the constructor answers with for a shape it does not take. The two
// counts are signed, because the case table asks for a codec with negative shard counts too.
func (w *leo8Writer) newRecords() {
	for _, shape := range leo8NewCases {
		_, err := newFF8(shape[0], shape[1], leo8Options())
		w.u8(leo8RecordNew)
		w.i32(shape[0])
		w.i32(shape[1])
		w.err(err)
		w.records++
	}
}

// unsupportedRecords writes the error of the three methods a codec of this family cannot do.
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
			err = enc.DecodeIdx(nil, nil, nil)
		default:
			w.t.Fatalf("unknown method %s", name)
		}
		w.header(leo8RecordUnsupport, 5, 3, 0, 0)
		w.str(name)
		w.err(err)
	}
}

// noShard is the lost index of a Join record that drops no shard.
const noShard = 0xffff

// leo8Buffer collects what Join writes.
type leo8Buffer struct{ buf []byte }

func (b *leo8Buffer) Write(p []byte) (int, error) {
	b.buf = append(b.buf, p...)
	return len(p), nil
}

// newCodec builds the reference codec of a shape, with the options New gives it.
func (w *leo8Writer) newCodec(data, parity int) *leopardFF8 {
	w.t.Helper()
	enc, err := newFF8(data, parity, leo8Options())
	if err != nil {
		w.t.Fatalf("build %dx%d: %v", data, parity, err)
	}
	return enc
}

// leo8Options is the option set New builds a Leopard codec with, including the work buffer allocator
// it installs when a caller gives it none.
func leo8Options() options {
	o := defaultOptions
	if o.workAlloc == nil {
		o.workAlloc = &defaultWorkAllocator{}
	}
	return o
}

// leo8IsNarrow reports whether a shape is small enough for the shard sizes past 4096 bytes and for
// the second case of each record, which is where the wide loops of the codec get their extra work.
func leo8IsNarrow(data, parity int) bool {
	return data+parity <= 20
}

// leo8Sizes returns the shard sizes of a shape: two for a wide shape, and the sizes that run past one
// pass of a transform for a narrow one.
func leo8Sizes(data, parity int) []int {
	sizes := []int{64, 4096}
	if leo8IsNarrow(data, parity) {
		sizes = append(sizes, leo8SmallSizes...)
	}
	return sizes
}

// leo8LostSets returns the lost shard sets of a shape: one per single shard, and four drawn sets that
// lose up to the parity count.
func leo8LostSets(data, parity, size int) [][]int {
	total := data + parity
	sets := make([][]int, 0, total+4)
	for i := range total {
		sets = append(sets, []int{i})
	}
	r := &leo8Rand{state: leo8Seed(int(leo8RecordRebuild), data, parity, size, 0, 0)}
	for range 4 {
		count := 1 + int(r.next()%uint64(parity))
		lost := make([]int, 0, count)
		for len(lost) < count {
			candidate := int(r.next() % uint64(total))
			if !inList(lost, candidate) {
				lost = append(lost, candidate)
			}
		}
		sets = append(sets, lost)
	}
	return sets
}

func inList(list []int, v int) bool {
	for _, e := range list {
		if e == v {
			return true
		}
	}
	return false
}

// leo8Set marks the positions of lost in a list of n shards.
func leo8Set(n int, lost []int) []bool {
	set := make([]bool, n)
	for _, i := range lost {
		set[i] = true
	}
	return set
}

// leo8Required is the required list of a ReconstructSome call that asks for every shard it covers.
func leo8Required(n int) []bool {
	out := make([]bool, n)
	for i := range out {
		out[i] = true
	}
	return out
}

// leo8Copy returns a copy of a shard list, with every shard in its own bytes.
func leo8Copy(shards [][]byte) [][]byte {
	out := make([][]byte, len(shards))
	for i, sh := range shards {
		out[i] = append([]byte(nil), sh...)
	}
	return out
}

// block returns the complete block of a record: the generated data shards and the parity shards the
// reference codec computes for them. The codec comes from the caller, so that the records of one
// shape share the error locator cache that codec builds.
func (w *leo8Writer) block(data, parity, size, caseIdx int, enc *leopardFF8) [][]byte {
	shards := make([][]byte, data+parity)
	for i := range data {
		shards[i] = leo8Input(data, parity, size, caseIdx, leo8RecordEncode, i)
	}
	for i := data; i < len(shards); i++ {
		shards[i] = make([]byte, size)
	}
	if err := enc.Encode(shards); err != nil {
		w.t.Fatalf("encode %dx%d size %d: %v", data, parity, size, err)
	}
	return shards
}

// rawBlock returns a shard list whose every shard holds generated bytes, which is what a call that
// refuses its shards needs: the bytes of its parity shards are never the parity of its data shards.
func (w *leo8Writer) rawBlock(data, parity, size, caseIdx int) [][]byte {
	shards := make([][]byte, data+parity)
	for i := range shards {
		shards[i] = leo8Input(data, parity, size, caseIdx, leo8RecordAnswer, i)
	}
	return shards
}

// leo8Input returns the input bytes of one shard of one record, drawn by the generator. A reader that
// runs the same arithmetic on the same coordinates fills the same bytes.
func leo8Input(data, parity, size, caseIdx int, tag byte, shard int) []byte {
	out := make([]byte, size)
	r := &leo8Rand{state: leo8Seed(int(tag), data, parity, size, caseIdx, shard)}
	r.fill(out)
	return out
}

// leo8Seed folds the coordinates of one shard of one record into the seed of its generator. The
// replay test runs the same arithmetic on the same bytes, so both sides fill a shard the same way.
// The 16 label bytes hold the tag of the record, the shape, the shard size, the case number and the
// shard index.
func leo8Seed(tag, data, parity, size, caseIdx, shard int) uint64 {
	var label [16]byte
	label[0] = byte(tag)
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	binary.LittleEndian.PutUint32(label[10:14], uint32(caseIdx))
	binary.LittleEndian.PutUint16(label[14:16], uint16(shard))
	const offset, prime = uint64(0xcbf29ce484222325), uint64(0x100000001b3)
	h := offset
	for _, b := range label {
		h ^= uint64(b)
		h *= prime
	}
	return h
}

// leo8Rand is splitmix64, the generator that fills the input shards. It draws 64-bit words, and fill
// takes the bytes of a word from the low byte up.
type leo8Rand struct{ state uint64 }

func (r *leo8Rand) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (r *leo8Rand) fill(p []byte) {
	for i := 0; i < len(p); {
		v := r.next()
		for k := 0; k < 8 && i < len(p); k, i = k+1, i+1 {
			p[i] = byte(v >> (8 * k))
		}
	}
}

// leo8Bytes copies a field table into bytes, which is how the file carries it.
func leo8Bytes[T ~uint8](in []T) []byte {
	out := make([]byte, len(in))
	for i, v := range in {
		out[i] = byte(v)
	}
	return out
}
