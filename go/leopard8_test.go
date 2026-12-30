package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"slices"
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
// runs in a copy of the upstream Go package, so no build of this package compiles the writer. The two
// sides share leopard8_shared_test.go, which holds the layout of the file and the generator that fills
// the input shards of a record from the coordinates the record names.

// leopard8VectorFile is the vector file, relative to this directory.
const leopard8VectorFile = "testdata/leopard8/records.bin"

// leo8SplitShard is one shard of a Split record, with the length and the capacity the record names.
type leo8SplitShard struct {
	want             recordBytes
	length, capacity int
}

// leo8Record is one record of the file, with the fields its tag decides.
type leo8Record struct {
	tag        byte
	data       int
	parity     int
	size       int
	caseIdx    int
	shards     []recordBytes
	split      []leo8SplitShard
	lostShards []recordBytes
	joined     recordBytes
	kept       []byte
	lost       []int
	call       byte
	pass       byte
	answered   bool
	errText    string
	name       string
	dropped    int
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
		rec.kept = c.digest()
	case leo8RecordAnswer:
		rec.call = c.u8()
		rec.answered = c.u8() != 0
		rec.errText = c.text()
	case leo8RecordSplit:
		rec.split = make([]leo8SplitShard, c.u16())
		for i := range rec.split {
			sh := &rec.split[i]
			sh.length = c.u32()
			sh.capacity = c.u32()
			sh.want = c.blob()
		}
	case leo8RecordJoin:
		rec.dropped = c.u16()
		rec.joined = c.blob()
		rec.errText = c.text()
	case leo8RecordUnsupport:
		rec.name = c.text()
		rec.errText = c.text()
	}
}

// leo8ReadShards reads count shard values.
func leo8ReadShards(c *recordCursor, count int) []recordBytes {
	out := make([]recordBytes, count)
	for i := range out {
		out[i] = c.blob()
	}
	return out
}

// leo8Vectors is the content of the file: the field tables by their kind, and the records.
type leo8Vectors struct {
	tables  map[byte][]byte
	records []leo8Record
}

// readLeo8Vectors loads and parses the file, and skips the test when a lone module copy does not hold
// the file beside it.
func readLeo8Vectors(t *testing.T) *leo8Vectors {
	t.Helper()
	c := openRecordFile(t, leopard8VectorFile, leopard8VectorMagic, true)
	v := &leo8Vectors{tables: map[byte][]byte{}}
	for !c.done() {
		rec := leo8Record{tag: c.u8()}
		switch rec.tag {
		case leo8RecordTable:
			kind := c.u8()
			v.tables[kind] = c.take(c.u32())
			continue
		case leo8RecordDigest: // a text and its digest, which name the digest of the format
			c.take(c.u32())
			c.digest()
			continue
		case leo8RecordNew:
			rec.data, rec.parity = c.i32(), c.i32()
			rec.errText = c.text()
		case leo8RecordEncode, leo8RecordRebuild, leo8RecordAnswer, leo8RecordSplit, leo8RecordJoin,
			leo8RecordUnsupport:
			rec.data, rec.parity, rec.size, rec.caseIdx = c.u16(), c.u16(), c.u32(), c.u32()
			leo8ReadBody(c, &rec)
		default:
			c.failf("offset %d: unknown record tag %d", c.pos-1, rec.tag)
		}
		v.records = append(v.records, rec)
	}
	c.finish(t)
	return v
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

// TestLeopard8FieldTablesMatchTheGoCodec compares the tables of GF(2^8) that a codec multiplies with
// against those of the Go codec, so a difference in the field, the basis or the skew vector shows up
// here and not as a parity byte somewhere.
func TestLeopard8FieldTablesMatchTheGoCodec(t *testing.T) {
	v := readLeo8Vectors(t)
	leopard8InitConstants()
	var products []byte
	for i := range leopard8Products {
		products = append(products, leo8Bytes(leopard8Products[i][:])...)
	}
	for kind, got := range map[byte][]byte{
		leo8TableExp: leo8Bytes(leopard8Exp[:]), leo8TableLog: leo8Bytes(leopard8Log[:]),
		leo8TableSkew: leo8Bytes(leopard8Skew[:]), leo8TableWalsh: leo8Bytes(leopard8LogWalsh[:]),
		leo8TableProducts: products,
	} {
		if want := v.tables[kind]; !bytes.Equal(got, want) {
			t.Errorf("table %d: this package builds %d entries, the file holds %d, and they differ from entry %d on",
				kind, len(got), len(want), firstDiff(got, want))
		}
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
			err = cur.ReconstructSome(shards, allTrue(len(shards)))
		case leo8RebuildSomeData:
			err = cur.ReconstructSome(shards, allTrue(rec.data))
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
		h := sha256.New()
		for i, sh := range shards {
			if !slices.Contains(rec.lost, i) {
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
			ok, gotErr = enc.Verify(leo8RawBlock(rec.data, rec.parity, leo8OddSize, 0))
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
			gotErr = enc.Encode(leo8RawBlock(rec.data, rec.parity, leo8OddSize, 0))
		case leo8AnswerSplitEmpty:
			_, gotErr = enc.Split(nil)
		}
		if ok != rec.answered {
			t.Fatalf("%s of %dx%d size %d: this codec answers %v, the file holds %v",
				leo8AnswerCalls[rec.call], rec.data, rec.parity, rec.size, ok, rec.answered)
		}
		if got := errMessage(gotErr); got != rec.errText {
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
		if rec.dropped != leo8NoShard {
			if rec.dropped >= len(shards) {
				t.Fatalf("the join record of %dx%d drops shard %d, which Split did not return",
					rec.data, rec.parity, rec.dropped)
			}
			shards[rec.dropped] = nil
		}
		var out bytes.Buffer
		err = enc.Join(&out, shards, rec.caseIdx)
		want := rec.joined
		if !want.matches(out.Bytes()) {
			t.Fatalf("join %dx%d len %d out %d dropped %d wrote something else\n  want %s\n  got  %s",
				rec.data, rec.parity, rec.size, rec.caseIdx, rec.dropped,
				want.preview(), recordPreview(out.Bytes()))
		}
		if got := errMessage(err); got != rec.errText {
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
		_, err := newLeopardFF8(rec.data, rec.parity, nil, 0)
		if got := errMessage(err); got != rec.errText {
			t.Errorf("a codec of %dx%d: this package answers %q, the file holds %q",
				rec.data, rec.parity, got, rec.errText)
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
		if got := errMessage(err); got != rec.errText {
			t.Errorf("%s of %dx%d: this package answers %q, the file holds %q",
				rec.name, rec.data, rec.parity, got, rec.errText)
		}
	}
	if len(records) < 3 {
		t.Fatalf("the file holds only %d unsupported-method records", len(records))
	}
	t.Logf("unsupported methods: %d records compared", len(records))
}

// leo8PaddingShapes are shapes whose data shards fill the groups of a transform and shapes whose last group
// is short.
var leo8PaddingShapes = [][2]int{{32, 32}, {100, 16}, {3, 5}, {5, 5}, {7, 9}, {12, 4}, {17, 33}, {1, 2}, {2, 3}, {64, 64}}

// TestLeo8GroupClearCoversThePaddingTheTransformReads guards the clear of [leo8Work.code]. The clear
// covers exactly the positions the inverse transform of a group reads before writing them. The clear
// therefore reaches every position that needs zeros and no position a later write fills.
func TestLeo8GroupClearCoversThePaddingTheTransformReads(t *testing.T) {
	for _, shape := range leo8PaddingShapes {
		enc := leo8Codec(t, shape[0], shape[1])
		data := make([][]byte, shape[0])
		for i := range data {
			data[i] = leo8Input(leo8RecordEncode, shape[0], shape[1], leo8Unit, 0, i)
		}
		for g := range enc.groups {
			count := enc.groupCount(g)
			clean := leo8ProbeGroup(enc, data, g, count, -1, 0)
			var read []int
			for position := range enc.m {
				if !slices.EqualFunc(leo8ProbeGroup(enc, data, g, count, position, 0xA5), clean, bytes.Equal) {
					read = append(read, position)
				}
			}
			var cleared []int
			for i := leo8ClearStart(count, enc.m); i < enc.m; i++ {
				cleared = append(cleared, i)
			}
			if !slices.Equal(read, cleared) {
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

// TestLeo8EncodeIgnoresTheParityShards guards what lets [leo8Work.code] transform the first group into
// the scratch of the call. Every scratch position is written before the call reads the position, and
// the same holds for every parity buffer. No byte left in a parity shard by the caller reaches the
// parity the call answers with.
func TestLeo8EncodeIgnoresTheParityShards(t *testing.T) {
	const length = 4 * leo8Unit
	for _, shape := range leo8PaddingShapes {
		enc := leo8Codec(t, shape[0], shape[1])
		shards := leo8Block(t, enc, shape[0], shape[1], length, 0)
		want := cloneShards(shards)
		for _, shard := range shards[shape[0]:] {
			writeOver(shard, 0x5A)
		}
		if err := enc.Encode(shards); err != nil {
			t.Fatalf("encode of %dx%d from dirty parity: %v", shape[0], shape[1], err)
		}
		for i := range want {
			if !bytes.Equal(want[i], shards[i]) {
				t.Errorf("%dx%d: shard %d depends on the bytes the caller left in the parity", shape[0], shape[1], i)
			}
		}
	}
}
