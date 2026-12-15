package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"sort"
	"testing"
)

// Replays the vectors the reference GF(2^8) Leopard codec of the Go package wrote.
//
// testdata/leopard8/records.bin holds the field tables of that codec. The file holds the parity the
// codec codes for every shape and shard size, and the shards the codec rebuilds for every lost shard
// set. The file holds what Split cuts a block into, what Join hands back, and the message of every
// error the codec answers with. The tests here read each record and run it. A shard of a record holds
// its bytes, or the SHA-256 digest of the shard when the shard is too big to commit.
//
// The writer of the file, leopard8_vectors_test.go, lies beside it in testdata/leopard8/. The writer
// runs in a copy of the upstream Go package, so no build of this package compiles the writer. Beyond
// the format, the two sides share one thing: the generator that fills the input shards of a record
// from the coordinates the record names. Every builder below runs that generator on the same bytes.

// leopard8VectorFile is the vector file, relative to this directory.
const leopard8VectorFile = "testdata/leopard8/records.bin"

// leopard8VectorMagic is the byte sequence that starts the file.
var leopard8VectorMagic = []byte("LEO8VEC01")

// leopard8InlineLimit is the largest shard the file stores as bytes.
const leopard8InlineLimit = 512

// leopard8OddSize is a shard length that is not a multiple of the unit the codec needs, which the
// records of a shard size the codec refuses use.
const leopard8OddSize = 65

// leopard8NoShard is the lost index of a Join record that drops no shard.
const leopard8NoShard = 0xffff

// The record tags of the file.
const (
	leo8RecordTable     = 1
	leo8RecordDigest    = 2
	leo8RecordEncode    = 3
	leo8RecordRebuild   = 4
	leo8RecordAnswer    = 5
	leo8RecordSplit     = 6
	leo8RecordJoin      = 7
	leo8RecordNew       = 8
	leo8RecordUnsupport = 9
)

// The table kinds of a table record.
const (
	leo8TableExp      = 0
	leo8TableLog      = 1
	leo8TableSkew     = 2
	leo8TableWalsh    = 3
	leo8TableProducts = 4
)

// The call a rebuild record asks for.
const (
	leo8RebuildAll      = 0
	leo8RebuildData     = 1
	leo8RebuildSomeAll  = 2
	leo8RebuildSomeData = 3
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

// leo8RecordNames names the record of each tag, so that a failure and the count report say what they
// looked at.
var leo8RecordNames = map[byte]string{
	leo8RecordTable: "table", leo8RecordDigest: "digest", leo8RecordEncode: "encode",
	leo8RecordRebuild: "rebuild", leo8RecordAnswer: "answer", leo8RecordSplit: "split",
	leo8RecordJoin: "join", leo8RecordNew: "new", leo8RecordUnsupport: "unsupported",
}

// leo8RebuildCalls names the call of a rebuild record.
var leo8RebuildCalls = []string{"Reconstruct", "ReconstructData", "ReconstructSome-all",
	"ReconstructSome-data"}

// leo8AnswerCalls names the call of an answer record, which is also the name of the error case it
// covers.
var leo8AnswerCalls = []string{
	"Verify-intact", "Verify-wrong-parity", "Verify-odd-shard-size", "Reconstruct-lost-too-much",
	"Reconstruct-no-shard-data", "Encode-too-few-shards", "Encode-no-shard-data",
	"Encode-shard-size-mismatch", "Encode-odd-shard-size", "Split-empty-data",
}

// leo8Tables holds the field tables of the file, read in the order they were written.
type leo8Tables struct {
	exp, log, skew, walsh, products []byte
}

// leo8SplitShard is one shard of a Split record, with the length and the capacity the record names.
type leo8SplitShard struct {
	want             recordBytes
	length, capacity int
}

// leo8Record is one record of the file, with the fields its tag decides.
type leo8Record struct {
	tag          byte
	data         int
	parity       int
	signedData   int
	signedParity int
	size         int
	caseIdx      int
	tableKind    byte
	sample       []byte
	sampleDigest []byte
	shards       []recordBytes
	split        []leo8SplitShard
	lostShards   []recordBytes
	joined       recordBytes
	kept         []byte
	lost         []int
	call         byte
	pass         byte
	answered     bool
	errText      string
	name         string
	dropped      int
}

// leo8Parse reads the whole file.
func leo8Parse(data []byte) (leo8Tables, []leo8Record, error) {
	var tables leo8Tables
	var records []leo8Record
	c := &recordCursor{name: "leopard8 vectors", data: data}
	c.literal(string(leopard8VectorMagic))
	for !c.done() {
		rec := leo8Record{tag: c.u8()}
		switch rec.tag {
		case leo8RecordTable:
			rec.tableKind = c.u8()
			b := c.take(c.u32())
			switch rec.tableKind {
			case leo8TableExp:
				tables.exp = b
			case leo8TableLog:
				tables.log = b
			case leo8TableSkew:
				tables.skew = b
			case leo8TableWalsh:
				tables.walsh = b
			case leo8TableProducts:
				tables.products = b
			default:
				c.failf("offset %d: unknown table kind %d", c.pos-2, rec.tableKind)
			}
			continue
		case leo8RecordDigest:
			rec.sample = c.take(c.u32())
			rec.sampleDigest = c.take(sha256.Size)
		case leo8RecordNew:
			rec.signedData = c.i32()
			rec.signedParity = c.i32()
			rec.errText = leo8ReadText(c)
		case leo8RecordEncode, leo8RecordRebuild, leo8RecordAnswer, leo8RecordSplit, leo8RecordJoin,
			leo8RecordUnsupport:
			rec.data = c.u16()
			rec.parity = c.u16()
			rec.size = c.u32()
			rec.caseIdx = c.u32()
			leo8ReadBody(c, &rec)
		default:
			c.failf("offset %d: unknown record tag %d", c.pos-1, rec.tag)
		}
		records = append(records, rec)
	}
	return tables, records, c.err
}

// leo8ReadBody reads the part of a record that its tag decides.
func leo8ReadBody(c *recordCursor, rec *leo8Record) {
	switch rec.tag {
	case leo8RecordEncode:
		rec.shards = leo8ReadShards(c, c.u16())
	case leo8RecordRebuild:
		rec.call = c.u8()
		rec.pass = c.u8()
		for range c.u16() {
			rec.lost = append(rec.lost, c.u16())
		}
		rec.lostShards = leo8ReadShards(c, c.u16())
		rec.kept = c.take(sha256.Size)
	case leo8RecordAnswer:
		rec.call = c.u8()
		rec.answered = c.u8() != 0
		rec.errText = leo8ReadText(c)
	case leo8RecordSplit:
		rec.split = make([]leo8SplitShard, c.u16())
		for i := range rec.split {
			sh := &rec.split[i]
			sh.length = c.u32()
			sh.capacity = c.u32()
			sh.want = leo8ReadShard(c)
		}
	case leo8RecordJoin:
		rec.dropped = c.u16()
		rec.joined = leo8ReadShard(c)
		rec.errText = leo8ReadText(c)
	case leo8RecordUnsupport:
		rec.name = leo8ReadText(c)
		rec.errText = leo8ReadText(c)
	}
}

// leo8ReadText reads a text that the file stores behind its 16-bit length.
func leo8ReadText(c *recordCursor) string {
	return string(c.take(c.u16()))
}

// leo8ReadShard reads one shard value.
func leo8ReadShard(c *recordCursor) recordBytes {
	switch kind := c.u8(); kind {
	case 0:
		n := c.u32()
		if n > leopard8InlineLimit {
			c.failf("offset %d: a shard of %d bytes is stored as bytes, above the limit of %d",
				c.pos, n, leopard8InlineLimit)
		}
		return recordBytes{bytes: c.take(n)}
	case 1:
		return recordBytes{digest: true, bytes: c.take(sha256.Size)}
	default:
		c.failf("offset %d: unknown shard kind %d", c.pos-1, kind)
		return recordBytes{}
	}
}

// leo8ReadShards reads count shard values.
func leo8ReadShards(c *recordCursor, count int) []recordBytes {
	out := make([]recordBytes, count)
	for i := range out {
		out[i] = leo8ReadShard(c)
	}
	return out
}

// leo8Vectors is the content of the file.
type leo8Vectors struct {
	tables  leo8Tables
	records []leo8Record
}

// readLeo8Vectors loads and parses the file, and skips the test when a lone module copy does not hold
// the file beside it.
func readLeo8Vectors(t *testing.T) *leo8Vectors {
	t.Helper()
	tables, records, err := leo8Parse(readRecordFile(t, leopard8VectorFile, true))
	if err != nil {
		t.Fatalf("%s is not a vector file (%v)", leopard8VectorFile, err)
	}
	return &leo8Vectors{tables: tables, records: records}
}

// recordsOf returns the records of one tag, in the order of the file.
func (v *leo8Vectors) recordsOf(tag byte) []leo8Record {
	var out []leo8Record
	for _, rec := range v.records {
		if rec.tag == tag {
			out = append(out, rec)
		}
	}
	return out
}

// leo8ErrText names what a call answered: the message of its error.
func leo8ErrText(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// leo8Input returns the input bytes of one shard of one record, drawn by the generator. The writer
// runs the same arithmetic on the same bytes.
func leo8Input(tag, data, parity, size, caseIdx, shard int) []byte {
	out := make([]byte, size)
	r := &splitmix{state: leo8Seed(tag, data, parity, size, caseIdx, shard)}
	r.fill(out)
	return out
}

// leo8Seed folds the coordinates of one shard of one record into the seed of its generator. The 16
// label bytes hold the tag of the record, the shape, the shard size, the case number and the shard
// index.
func leo8Seed(tag, data, parity, size, caseIdx, shard int) uint64 {
	var label [16]byte
	label[0] = byte(tag)
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	binary.LittleEndian.PutUint32(label[10:14], uint32(caseIdx))
	binary.LittleEndian.PutUint16(label[14:16], uint16(shard))
	return fnv1a(string(label[:]))
}

// leo8Codec builds the codec of a shape, with the set of kernels a check forced upon the codecs of this
// family where a check forced one. It fails the test or the benchmark when the shape refuses to build.
func leo8Codec(t testing.TB, data, parity int) *leopardFF8 {
	t.Helper()
	enc, err := newLeopardFF8(data, parity, nil, 0)
	if err != nil {
		t.Fatalf("a codec of %dx%d refused to build: %v", data, parity, err)
	}
	leo8ApplyForcedSet(enc)
	return enc
}

// leo8Block returns the complete block of a record: the generated data shards and the parity shards
// this codec codes for them.
func leo8Block(t testing.TB, enc *leopardFF8, data, parity, size, caseIdx int) [][]byte {
	t.Helper()
	shards := make([][]byte, data+parity)
	for i := range data {
		shards[i] = leo8Input(leo8RecordEncode, data, parity, size, caseIdx, i)
	}
	for i := data; i < len(shards); i++ {
		shards[i] = make([]byte, size)
	}
	if err := enc.Encode(shards); err != nil {
		t.Fatalf("encode of the block of %dx%d size %d: %v", data, parity, size, err)
	}
	return shards
}

// TestLeopard8VerifyCoversEveryRange guards that Verify checks a block of more than one range of
// leo8Chunk bytes. Verify accepts the intact block and rejects a block with one byte changed in any
// range.
func TestLeopard8VerifyCoversEveryRange(t *testing.T) {
	const data, parity = 8, 4
	enc := leo8Codec(t, data, parity)
	for _, size := range []int{leo8Chunk + leo8Unit, 2 * leo8Chunk, 3*leo8Chunk + 5*leo8Unit} {
		shards := leo8Block(t, enc, data, parity, size, 0)
		if ok, err := enc.Verify(shards); !ok || err != nil {
			t.Fatalf("size %d: Verify of the intact block answers %v, %v", size, ok, err)
		}
		for _, at := range []int{0, leo8Chunk, size - 1} {
			last := shards[data+parity-1]
			last[at] ^= 1
			if ok, err := enc.Verify(shards); ok || err != nil {
				t.Errorf("size %d: Verify with parity byte %d changed answers %v, %v", size, at, ok, err)
			}
			last[at] ^= 1
		}
	}
}

// leo8RawBlock returns a shard list whose every shard holds generated bytes. That is what a call that
// refuses its shards needs, because the bytes of the parity shards are never the parity of the data
// shards.
func leo8RawBlock(data, parity, size, caseIdx int) [][]byte {
	shards := make([][]byte, data+parity)
	for i := range shards {
		shards[i] = leo8Input(leo8RecordAnswer, data, parity, size, caseIdx, i)
	}
	return shards
}

// leo8Required is the required list of a ReconstructSome call that asks for every shard it covers.
func leo8Required(n int) []bool {
	out := make([]bool, n)
	for i := range out {
		out[i] = true
	}
	return out
}

// leo8Bytes copies a field table into bytes, which is how the file carries it.
func leo8Bytes[T ~uint8](in []T) []byte {
	out := make([]byte, len(in))
	for i, v := range in {
		out[i] = byte(v)
	}
	return out
}

// leo8Buffer collects what Join writes.
type leo8Buffer struct{ buf []byte }

func (b *leo8Buffer) Write(p []byte) (int, error) {
	b.buf = append(b.buf, p...)
	return len(p), nil
}

func TestLeopard8FieldTablesMatchTheGoCodec(t *testing.T) {
	v := readLeo8Vectors(t)
	leopard8InitConstants()
	check := func(name string, got, want []byte) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: this package builds %d entries, the file holds %d", name, len(got), len(want))
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("%s entry %d: this package builds %d, the file holds %d", name, i, got[i], want[i])
			}
		}
	}
	check("exp", leo8Bytes(leopard8Exp[:]), v.tables.exp)
	check("log", leo8Bytes(leopard8Log[:]), v.tables.log)
	check("skew", leo8Bytes(leopard8Skew[:]), v.tables.skew)
	check("walsh", leo8Bytes(leopard8LogWalsh[:]), v.tables.walsh)
	products := make([]byte, 0, len(leopard8Products)*len(leopard8Products[0]))
	for i := range leopard8Products {
		products = append(products, leo8Bytes(leopard8Products[i][:])...)
	}
	check("products", products, v.tables.products)
}

func TestLeopard8DigestImplementationMatchesTheGoCodec(t *testing.T) {
	v := readLeo8Vectors(t)
	var sample, digest []byte
	for _, rec := range v.records {
		if rec.tag == leo8RecordDigest {
			sample, digest = rec.sample, rec.sampleDigest
		}
	}
	if sample == nil {
		t.Fatal("the file holds no digest sample")
	}
	// The digest implementation has to agree with the one that wrote the file, or a digest of a big
	// shard would prove nothing.
	if sum := sha256.Sum256(sample); !bytes.Equal(sum[:], digest) {
		t.Errorf("this sha256 disagrees with the one that wrote the file")
	}
}

func TestLeopard8EncodeMatchesTheGoCodec(t *testing.T) {
	records := readLeo8Vectors(t).recordsOf(leo8RecordEncode)
	leopard8InitConstants()
	for _, rec := range records {
		enc := leo8Codec(t, rec.data, rec.parity)
		shards := leo8Block(t, enc, rec.data, rec.parity, rec.size, rec.caseIdx)
		if len(rec.shards) != rec.parity {
			t.Fatalf("the record of %dx%d holds %d parity shards, the shape has %d",
				rec.data, rec.parity, len(rec.shards), rec.parity)
		}
		for i, want := range rec.shards {
			got := shards[rec.data+i]
			if !want.matches(got) {
				t.Fatalf("parity shard %d of %dx%d size %d case %d differs\n  want %s\n  got  %s",
					i, rec.data, rec.parity, rec.size, rec.caseIdx,
					want.preview(), recordPreview(got))
			}
		}
	}
	if len(records) < 100 {
		t.Fatalf("the file holds only %d encode records", len(records))
	}
	t.Logf("encode: %d records compared", len(records))
}

// TestLeopard8RebuildMatchesTheGoCodec runs the rebuild of every record. The codec of a shape carries
// over from one pass to the next. That is what makes the second pass of a lost shard set read the
// error locator the first pass evaluated.
func TestLeopard8RebuildMatchesTheGoCodec(t *testing.T) {
	records := readLeo8Vectors(t).recordsOf(leo8RecordRebuild)
	leopard8InitConstants()
	var cur *leopardFF8
	key, curKey := "", ""
	for _, rec := range records {
		if int(rec.call) >= len(leo8RebuildCalls) {
			t.Fatalf("the record of %dx%d names rebuild %d, which this test does not know",
				rec.data, rec.parity, rec.call)
		}
		// The writer built the two passes of a lost shard set with one codec, back to back. The record
		// of the second pass therefore belongs to the codec the first pass left its locator in.
		key = fmt.Sprintf("%dx%d-%d-%d-%d-%d", rec.data, rec.parity, rec.size, rec.call, rec.pass-1,
			len(rec.lost))
		if cur == nil || rec.pass == 0 || key != curKey {
			cur = leo8Codec(t, rec.data, rec.parity)
		}
		curKey = key
		shards := leo8Block(t, cur, rec.data, rec.parity, rec.size, rec.caseIdx)
		for _, idx := range rec.lost {
			if idx >= len(shards) {
				t.Fatalf("the record of %dx%d drops shard %d, which the shape does not have",
					rec.data, rec.parity, idx)
			}
			shards[idx] = nil
		}
		var err error
		switch rec.call {
		case leo8RebuildAll:
			err = cur.Reconstruct(shards)
		case leo8RebuildData:
			err = cur.ReconstructData(shards)
		case leo8RebuildSomeAll:
			err = cur.ReconstructSome(shards, leo8Required(len(shards)))
		case leo8RebuildSomeData:
			err = cur.ReconstructSome(shards, leo8Required(rec.data))
		}
		if err != nil {
			t.Fatalf("%s of %dx%d size %d pass %d lost %v: %v",
				leo8RebuildCalls[rec.call], rec.data, rec.parity, rec.size, rec.pass, rec.lost, err)
		}
		for i, idx := range rec.lost {
			want := rec.lostShards[i]
			got := shards[idx]
			if !want.matches(got) {
				t.Fatalf("%s of %dx%d size %d pass %d lost %v: rebuilt shard %d differs\n  want %s\n  got  %s",
					leo8RebuildCalls[rec.call], rec.data, rec.parity, rec.size, rec.pass, rec.lost, idx,
					want.preview(), recordPreview(got))
			}
		}
		touched := make([]bool, len(shards))
		for _, idx := range rec.lost {
			touched[idx] = true
		}
		h := sha256.New()
		for i, sh := range shards {
			if !touched[i] {
				h.Write(sh)
			}
		}
		if sum := h.Sum(nil); !bytes.Equal(sum, rec.kept) {
			t.Fatalf("%s of %dx%d size %d pass %d lost %v: a shard the call was not asked to touch changed",
				leo8RebuildCalls[rec.call], rec.data, rec.parity, rec.size, rec.pass, rec.lost)
		}
	}
	if len(records) < 1000 {
		t.Fatalf("the file holds only %d rebuild records", len(records))
	}
	t.Logf("rebuild: %d records compared", len(records))
}

func TestLeopard8AnswersMatchTheGoCodec(t *testing.T) {
	records := readLeo8Vectors(t).recordsOf(leo8RecordAnswer)
	leopard8InitConstants()
	for _, rec := range records {
		if int(rec.call) >= len(leo8AnswerCalls) {
			t.Fatalf("the record of %dx%d names answer %d, which this test does not know",
				rec.data, rec.parity, rec.call)
		}
		enc := leo8Codec(t, rec.data, rec.parity)
		total := rec.data + rec.parity
		block := leo8Block(t, enc, rec.data, rec.parity, rec.size, rec.caseIdx)
		ok := false
		var gotErr error
		switch rec.call {
		case leo8AnswerVerify, leo8AnswerVerifyWrong:
			if rec.call == leo8AnswerVerifyWrong {
				block[total-1][0] ^= 0x80
			}
			ok, gotErr = enc.Verify(block)
		case leo8AnswerVerifyOddSize:
			ok, gotErr = enc.Verify(leo8RawBlock(rec.data, rec.parity, leopard8OddSize, 0))
		case leo8AnswerRebuildTooFew:
			gap := make([][]byte, total)
			gap[0] = block[0]
			gotErr = enc.Reconstruct(gap)
		case leo8AnswerRebuildEmpty:
			gotErr = enc.Reconstruct(make([][]byte, total))
		case leo8AnswerEncodeTooFew:
			gotErr = enc.Encode(block[:total-1])
		case leo8AnswerEncodeEmpty:
			gotErr = enc.Encode(make([][]byte, total))
		case leo8AnswerEncodeMismatch:
			mismatch := make([][]byte, total)
			copy(mismatch, block)
			mismatch[total-1] = mismatch[total-1][:len(mismatch[total-1])-1]
			gotErr = enc.Encode(mismatch)
		case leo8AnswerEncodeOddSize:
			gotErr = enc.Encode(leo8RawBlock(rec.data, rec.parity, leopard8OddSize, 0))
		case leo8AnswerSplitEmpty:
			_, gotErr = enc.Split(nil)
		}
		if ok != rec.answered {
			t.Fatalf("%s of %dx%d size %d: this codec answers %v, the file holds %v",
				leo8AnswerCalls[rec.call], rec.data, rec.parity, rec.size, ok, rec.answered)
		}
		if got := leo8ErrText(gotErr); got != rec.errText {
			t.Fatalf("%s of %dx%d size %d: this codec answers %q, the file holds %q",
				leo8AnswerCalls[rec.call], rec.data, rec.parity, rec.size, got, rec.errText)
		}
	}
	if len(records) < 40 {
		t.Fatalf("the file holds only %d answer records", len(records))
	}
	t.Logf("error cases: %d records compared", len(records))
}

func TestLeopard8SplitMatchesTheGoCodec(t *testing.T) {
	records := readLeo8Vectors(t).recordsOf(leo8RecordSplit)
	leopard8InitConstants()
	for _, rec := range records {
		enc := leo8Codec(t, rec.data, rec.parity)
		payload := leo8Input(leo8RecordSplit, rec.data, rec.parity, rec.size, 0, 0)
		buf := make([]byte, rec.size, rec.size+rec.caseIdx*8192)
		copy(buf, payload)
		shards, err := enc.Split(buf)
		if err != nil {
			t.Fatalf("split %dx%d len %d spare %d: %v", rec.data, rec.parity, rec.size, rec.caseIdx, err)
		}
		if len(shards) != len(rec.split) {
			t.Fatalf("split %dx%d len %d spare %d cut %d shards, the file holds %d",
				rec.data, rec.parity, rec.size, rec.caseIdx, len(shards), len(rec.split))
		}
		for i, sh := range shards {
			want := rec.split[i]
			if len(sh) != want.length || cap(sh) != want.capacity {
				t.Fatalf("split %dx%d len %d spare %d shard %d: this codec gives %d bytes of capacity %d, the file holds %d of %d",
					rec.data, rec.parity, rec.size, rec.caseIdx, i, len(sh), cap(sh), want.length, want.capacity)
			}
			if !want.want.matches(sh) {
				t.Fatalf("split %dx%d len %d spare %d shard %d differs\n  want %s\n  got  %s",
					rec.data, rec.parity, rec.size, rec.caseIdx, i,
					want.want.preview(), recordPreview(sh))
			}
		}
	}
	if len(records) < 100 {
		t.Fatalf("the file holds only %d split records", len(records))
	}
	t.Logf("split: %d records compared", len(records))
}

func TestLeopard8JoinMatchesTheGoCodec(t *testing.T) {
	records := readLeo8Vectors(t).recordsOf(leo8RecordJoin)
	leopard8InitConstants()
	for _, rec := range records {
		enc := leo8Codec(t, rec.data, rec.parity)
		payload := leo8Input(leo8RecordSplit, rec.data, rec.parity, rec.size, 0, 0)
		buf := make([]byte, rec.size, rec.size+8192)
		copy(buf, payload)
		shards, err := enc.Split(buf)
		if err != nil {
			t.Fatalf("the join record of %dx%d len %d needs a block Split refuses: %v",
				rec.data, rec.parity, rec.size, err)
		}
		if rec.dropped != leopard8NoShard {
			if rec.dropped >= len(shards) {
				t.Fatalf("the join record of %dx%d drops shard %d, which Split did not return",
					rec.data, rec.parity, rec.dropped)
			}
			shards[rec.dropped] = nil
		}
		var out leo8Buffer
		err = enc.Join(&out, shards, rec.caseIdx)
		want := rec.joined
		if !want.matches(out.buf) {
			t.Fatalf("join %dx%d len %d out %d dropped %d wrote something else\n  want %s\n  got  %s",
				rec.data, rec.parity, rec.size, rec.caseIdx, rec.dropped,
				want.preview(), recordPreview(out.buf))
		}
		if got := leo8ErrText(err); got != rec.errText {
			t.Fatalf("join %dx%d len %d out %d dropped %d: this codec answers %q, the file holds %q",
				rec.data, rec.parity, rec.size, rec.caseIdx, rec.dropped, got, rec.errText)
		}
	}
	if len(records) < 100 {
		t.Fatalf("the file holds only %d join records", len(records))
	}
	t.Logf("join: %d records compared", len(records))
}

func TestLeopard8RefusedShapesMatchTheGoCodec(t *testing.T) {
	records := readLeo8Vectors(t).recordsOf(leo8RecordNew)
	for _, rec := range records {
		_, err := newLeopardFF8(rec.signedData, rec.signedParity, nil, 0)
		if got := leo8ErrText(err); got != rec.errText {
			t.Errorf("a codec of %dx%d: this package answers %q, the file holds %q",
				rec.signedData, rec.signedParity, got, rec.errText)
		}
	}
	if len(records) < 10 {
		t.Fatalf("the file holds only %d constructor records", len(records))
	}
	t.Logf("constructor: %d records compared", len(records))
}

func TestLeopard8UnsupportedMethodsMatchTheGoCodec(t *testing.T) {
	records := readLeo8Vectors(t).recordsOf(leo8RecordUnsupport)
	for _, rec := range records {
		enc := leo8Codec(t, rec.data, rec.parity)
		var err error
		switch rec.name {
		case "EncodeIdx":
			err = enc.EncodeIdx(nil, 0, nil)
		case "Update":
			err = enc.Update(nil, nil)
		case "DecodeIdx":
			err = enc.DecodeIdx(nil, nil, nil)
		default:
			t.Fatalf("the file names the method %s, which this test does not know", rec.name)
		}
		if got := leo8ErrText(err); got != rec.errText {
			t.Errorf("%s of %dx%d: this package answers %q, the file holds %q",
				rec.name, rec.data, rec.parity, got, rec.errText)
		}
	}
	if len(records) < 3 {
		t.Fatalf("the file holds only %d unsupported-method records", len(records))
	}
	t.Logf("unsupported methods: %d records compared", len(records))
}

// TestLeopard8RecordCounts reports what the file covers, which is what a reviewer checks against the
// shapes and the error cases the codec is meant to answer.
func TestLeopard8RecordCounts(t *testing.T) {
	v := readLeo8Vectors(t)
	perTag := map[string]int{}
	perShape := map[[2]int]int{}
	perMethod := map[string]int{}
	perError := map[string]int{}
	sizes := map[int]int{}
	for _, rec := range v.records {
		perTag[leo8RecordNames[rec.tag]]++
		if rec.tag == leo8RecordTable || rec.tag == leo8RecordDigest {
			continue
		}
		if rec.tag == leo8RecordNew {
			perShape[[2]int{rec.signedData, rec.signedParity}]++
			continue
		}
		perShape[[2]int{rec.data, rec.parity}]++
		sizes[rec.size]++
		switch rec.tag {
		case leo8RecordRebuild:
			perMethod[leo8RebuildCalls[rec.call]]++
		case leo8RecordAnswer:
			perError[leo8AnswerCalls[rec.call]]++
			perMethod[leo8AnswerCalls[rec.call]]++
		case leo8RecordEncode:
			perMethod["Encode"]++
		case leo8RecordSplit:
			perMethod["Split"]++
		case leo8RecordJoin:
			perMethod["Join"]++
		case leo8RecordUnsupport:
			perMethod[rec.name]++
		}
	}
	report := func(title string, counts map[string]int) {
		t.Helper()
		keys := make([]string, 0, len(counts))
		for k := range counts {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		total := 0
		for _, k := range keys {
			t.Logf("%s %-26s %d", title, k, counts[k])
			total += counts[k]
		}
		t.Logf("%s %-26s %d", title, "total", total)
	}
	report("record", perTag)
	report("method", perMethod)
	report("error case", perError)
	shapes := make([][2]int, 0, len(perShape))
	for k := range perShape {
		shapes = append(shapes, k)
	}
	sort.Slice(shapes, func(i, j int) bool {
		if shapes[i][0] != shapes[j][0] {
			return shapes[i][0] < shapes[j][0]
		}
		return shapes[i][1] < shapes[j][1]
	})
	for _, k := range shapes {
		t.Logf("shape %dx%-23d %d", k[0], k[1], perShape[k])
	}
	t.Logf("shapes: %d", len(shapes))
	sizesSeen := make([]int, 0, len(sizes))
	for size := range sizes {
		sizesSeen = append(sizesSeen, size)
	}
	sort.Ints(sizesSeen)
	for _, size := range sizesSeen {
		t.Logf("shard size %-6d %d records", size, sizes[size])
	}
	t.Logf("records: %d", len(v.records))
}

// TestLeo8GroupClearCoversThePaddingTheTransformReads guards the clear of [leo8Work.code]. The clear
// covers exactly the positions the inverse transform of a group reads before writing them. The clear
// therefore reaches every position that needs zeros and no position a later write fills.
func TestLeo8GroupClearCoversThePaddingTheTransformReads(t *testing.T) {
	for _, shape := range [][2]int{{32, 32}, {100, 16}, {3, 5}, {5, 5}, {7, 9}, {12, 4}, {17, 33}, {1, 2}, {2, 3}, {64, 64}} {
		enc, err := newLeopardFF8(shape[0], shape[1], nil, 0)
		if err != nil {
			t.Fatalf("codec of %dx%d: %v", shape[0], shape[1], err)
		}
		data := make([][]byte, shape[0])
		for i := range data {
			data[i] = leo8Input(leo8RecordEncode, shape[0], shape[1], leo8Unit, 0, i)
		}
		for g := range enc.groups {
			count := enc.groupCount(g)
			clean := leo8ProbeGroup(enc, data, g, count, -1, 0)
			var read []int
			for position := range enc.m {
				if leo8GroupKey(leo8ProbeGroup(enc, data, g, count, position, 0xA5)) != leo8GroupKey(clean) {
					read = append(read, position)
				}
			}
			var cleared []int
			for i := leo8ClearStart(count, enc.m); i < enc.m; i++ {
				cleared = append(cleared, i)
			}
			if fmt.Sprint(read) != fmt.Sprint(cleared) {
				t.Errorf("%dx%d group %d of %d: the transform reads %v and the call clears %v",
					shape[0], shape[1], g, enc.groups, read, cleared)
			}
		}
	}
}

// leo8ProbeGroup runs the inverse transform of one group of a shape over fresh buffers, with the buffer
// of one position filled with a byte no clean run leaves behind. The group of a coding call differs from
// these buffers in that one position alone.
func leo8ProbeGroup(enc *leopardFF8, data [][]byte, g, count, position int, dirt byte) [][]byte {
	m := enc.m
	zeros := make([]byte, leo8Unit)
	buf := make([][]byte, m)
	for i := range buf {
		b := make([]byte, leo8Unit)
		if i == position {
			for j := range b {
				b[j] = dirt
			}
		}
		buf[i] = b
	}
	sources := make([][]byte, m)
	for i := range count {
		sources[i] = data[g*m+i][:leo8Unit]
	}
	for i := count; i < m; i++ {
		sources[i] = zeros
	}
	leo8Inverse(enc.kernels, enc.xors, buf, sources, m, count, (g+1)*m-1)
	return buf
}

// leo8GroupKey is the bytes of a buffer list, for the comparison of one run against another.
func leo8GroupKey(buf [][]byte) string {
	var out bytes.Buffer
	for _, b := range buf {
		out.Write(b)
	}
	return out.String()
}

// TestLeo8EncodeIgnoresTheParityShards guards what lets [leo8Work.code] transform the first group into
// the scratch of the call. Every scratch position is written before the call reads the position, and
// the same holds for every parity buffer. No byte left in a parity shard by the caller reaches the
// parity the call answers with.
func TestLeo8EncodeIgnoresTheParityShards(t *testing.T) {
	const length = 4 * leo8Unit
	for _, shape := range [][2]int{{32, 32}, {100, 16}, {3, 5}, {5, 5}, {7, 9}, {12, 4}, {17, 33}, {1, 2}, {2, 3}, {64, 64}} {
		enc, err := newLeopardFF8(shape[0], shape[1], nil, 0)
		if err != nil {
			t.Fatalf("codec of %dx%d: %v", shape[0], shape[1], err)
		}
		shards := make([][]byte, shape[0]+shape[1])
		for i := range shards[:shape[0]] {
			shards[i] = leo8Input(leo8RecordEncode, shape[0], shape[1], length, 0, i)
		}
		for i := shape[0]; i < len(shards); i++ {
			shards[i] = make([]byte, length)
		}
		if err := enc.Encode(shards); err != nil {
			t.Fatalf("encode of %dx%d: %v", shape[0], shape[1], err)
		}
		want := make([][]byte, shape[1])
		for i := range want {
			want[i] = append([]byte(nil), shards[shape[0]+i]...)
		}
		for i := shape[0]; i < len(shards); i++ {
			for j := range shards[i] {
				shards[i][j] = 0x5A
			}
		}
		if err := enc.Encode(shards); err != nil {
			t.Fatalf("encode of %dx%d from dirty parity: %v", shape[0], shape[1], err)
		}
		for i := range want {
			if !bytes.Equal(want[i], shards[shape[0]+i]) {
				t.Errorf("%dx%d: parity shard %d depends on the bytes the caller left in it", shape[0], shape[1], i)
			}
		}
	}
}
