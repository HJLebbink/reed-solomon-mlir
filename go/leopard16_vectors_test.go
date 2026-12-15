package reedsolomon

// Replays the record file the Go codec wrote for the GF(2^16) Leopard codec.
//
// testdata/leopard16/vectors.bin holds the field tables of that codec. For a table of shapes, shard
// sizes and loss patterns, the file holds what the calls of the codec answer. The records cover the
// parity of an encode, the shards a rebuild writes, the layout Split produces, the bytes Join writes,
// and the error message a call reports. The file is written by the writer beside it. That writer runs
// inside a copy of the Go package rather than here, so this test is the other half of the comparison.
// The portable codec has to reach every byte of that file with the same calls.
//
// The file names the generator that filled the input shards of a record, so this test fills the
// same bytes itself and hands the codec the same call. An input shard whose fill is the encode case
// of the shape is the block of that case. The test builds that block by encoding the generated data
// shards with the codec under test.
//
// A shard the file holds as bytes is compared byte for byte, and a bigger shard by its SHA-256
// digest. An error is compared by its message, so a codec that reports the right problem in other
// words fails here.
//
// The file lies beside the module in the kernels repository. A copy of the module that travels alone
// does not carry the file. The tests skip there and run where the file is present.

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"sort"
	"strings"
	"testing"
)

// leoVectorFile is the record file, relative to this directory.
const leoVectorFile = "testdata/leopard16/vectors.bin"

// leoVectorMagic is the byte sequence that starts the file.
var leoVectorMagic = []byte("LEO16V01")

// The record tags of the file.
const (
	leoTagTable  = 1
	leoTagDigest = 2
	leoTagSample = 3
	leoTagCall   = 4
)

// The methods of a call record, which name the call the record replayed.
const (
	leoMethEncode = iota + 1
	leoMethVerify
	leoMethReconstruct
	leoMethReconstructData
	leoMethReconstructSome
	leoMethSplit
	leoMethJoin
	leoMethEncodeIdx
	leoMethDecodeIdx
	leoMethUpdate
	leoMethShardSizeMultiple
	leoMethNew
)

// leoMethodName is what a record of a method is called in a failure and in a tally.
var leoMethodName = map[byte]string{
	leoMethEncode:            "encode",
	leoMethVerify:            "verify",
	leoMethReconstruct:       "reconstruct",
	leoMethReconstructData:   "reconstructdata",
	leoMethReconstructSome:   "reconstructsome",
	leoMethSplit:             "split",
	leoMethJoin:              "join",
	leoMethEncodeIdx:         "encodeidx",
	leoMethDecodeIdx:         "decodeidx",
	leoMethUpdate:            "update",
	leoMethShardSizeMultiple: "shardsizemultiple",
	leoMethNew:               "new",
}

// The table kinds of a table record.
const (
	leoKindLog = iota
	leoKindExp
	leoKindSkew
	leoKindWalsh
	leoKindMul16
)

// leoExpect is the expected value of one shard of a record: its length, and its bytes or their
// SHA-256 digest, for the two ways the file stores a shard.
type leoExpect struct {
	length int
	recordBytes
}

// leoCall is one call record of the file: the header, the shard list the call was handed, the answer
// the record expects, and the payload of that answer.
type leoCall struct {
	method byte
	// shape and the shard size or output size of the case, plus the case number, which names the
	// record in a failure.
	data, parity, size, caseNo int
	// fill names the generator of the input shards.
	fillMethod byte
	fillSize   int
	fillCase   int
	// lengths is the length of every shard the call was handed, where 0 is a shard left out.
	lengths []int
	// wantErr is the message of the error the call reports, empty when it reports none.
	wantErr string

	// The payload of the answer, per method. Unused fields stay empty.
	required       byte
	hasRequired    bool
	lost           []int
	expects        []leoExpect
	blockDigest    []byte
	wantOK         bool
	hasOK          bool
	counts         [3]int
	shardCount     int
	shardLen       int
	layoutBytes    []byte
	layoutDigest   []byte
	isLayoutDigest bool
	written        int
	u32Value       int
}

// leoVectors is the content of the file.
type leoVectors struct {
	tables       map[byte][]byte
	mulDigest    []byte
	sample       []byte
	sampleDigest []byte
	calls        []leoCall
}

// readLeoVectors loads and parses the file, and skips the test when a lone module copy does not hold
// the file beside it.
func readLeoVectors(t *testing.T) *leoVectors {
	t.Helper()
	v, err := parseLeoVectors(readRecordFile(t, leoVectorFile, true))
	if err != nil {
		t.Fatalf("%s is not a record file (%v)", leoVectorFile, err)
	}
	return v
}

// parseLeoVectors reads the whole file and reports the offset it stopped at, so that a truncated or a
// damaged file never looks like a coding mistake.
func parseLeoVectors(data []byte) (*leoVectors, error) {
	c := &recordCursor{name: "record file", data: data}
	c.literal(string(leoVectorMagic))
	v := &leoVectors{tables: map[byte][]byte{}}
	for !c.done() {
		switch tag := c.u8(); tag {
		case leoTagTable:
			kind := c.u8()
			n := c.u32()
			b := c.take(n)
			if kind == leoKindMul16 {
				c.failf("the multiply table is stored as a digest, not as %d bytes", n)
			}
			v.tables[kind] = b
		case leoTagDigest:
			kind := c.u8()
			c.take(c.u32()) // the label naming what was hashed
			digest := c.take(32)
			if kind != leoKindMul16 {
				c.failf("unknown digest kind %d", kind)
			}
			v.mulDigest = digest
		case leoTagSample:
			v.sample = c.take(c.u32())
			v.sampleDigest = c.take(32)
		case leoTagCall:
			v.calls = append(v.calls, leoReadCall(c))
		default:
			c.failf("offset %d: unknown record tag %d", c.pos-1, tag)
		}
	}
	return v, c.err
}

// leoReadCall reads one call record: the header, the shard list, the answer, and the payload the
// method of the record needs.
func leoReadCall(c *recordCursor) leoCall {
	var rec leoCall
	rec.method = c.u8()
	rec.data = c.i32()
	rec.parity = c.i32()
	rec.size = c.u32()
	rec.caseNo = c.u32()
	rec.fillMethod = c.u8()
	rec.fillSize = c.u32()
	rec.fillCase = c.u32()
	for range c.u16() {
		count := c.u16()
		length := c.u32()
		for range count {
			rec.lengths = append(rec.lengths, length)
		}
	}
	if status := c.u8(); status == 1 {
		rec.wantErr = string(c.take(c.u16()))
		return rec
	}

	switch rec.method {
	case leoMethEncode:
		n := c.u16()
		if n != rec.parity {
			c.failf("the encode record of %dx%d holds %d shards", rec.data, rec.parity, n)
		}
		rec.expects = leoReadExpects(c, n)
	case leoMethVerify:
		rec.wantOK, rec.hasOK = c.u8() != 0, true
	case leoMethReconstruct, leoMethReconstructData, leoMethReconstructSome:
		if rec.method == leoMethReconstructSome {
			rec.required, rec.hasRequired = c.u8(), true
		}
		lostCount := c.u16()
		for range lostCount {
			rec.lost = append(rec.lost, c.u16())
		}
		n := c.u16()
		if n != len(rec.lost) {
			c.failf("the rebuild record of %dx%d holds %d shards for %d lost", rec.data, rec.parity, n, lostCount)
		}
		rec.expects = leoReadExpects(c, n)
		rec.blockDigest = c.take(32)
	case leoMethSplit:
		rec.shardCount = c.u16()
		rec.shardLen = c.u32()
		if kind := c.u8(); kind == 0 {
			rec.layoutBytes = c.take(rec.shardCount * rec.shardLen)
		} else {
			rec.isLayoutDigest = true
			rec.layoutDigest = c.take(32)
		}
	case leoMethJoin:
		rec.written = c.u32()
		rec.expects = leoReadExpects(c, 1)
	case leoMethShardSizeMultiple:
		rec.u32Value = c.u32()
	case leoMethNew:
		for i := range rec.counts {
			rec.counts[i] = c.u32()
		}
	case leoMethEncodeIdx, leoMethDecodeIdx, leoMethUpdate:
	default:
		c.failf("offset %d: unknown method %d", c.pos, rec.method)
	}
	return rec
}

// leoReadExpects reads the expected value of n shards.
func leoReadExpects(c *recordCursor, n int) []leoExpect {
	list := make([]leoExpect, n)
	for i := range list {
		list[i].length = c.u32()
		switch kind := c.u8(); kind {
		case 0:
			list[i].bytes = c.take(list[i].length)
		case 1:
			list[i].recordBytes = recordBytes{digest: true, bytes: c.take(32)}
		default:
			c.failf("offset %d: unknown shard tag %d", c.pos, kind)
		}
	}
	return list
}

// matches reports whether a shard is the one the record expects. The shard has to hold the length the
// record names, and its bytes or its digest have to be the ones the record holds.
func (e leoExpect) matches(got []byte) bool {
	return len(got) == e.length && e.recordBytes.matches(got)
}

// TestLeopard16DigestImplementationMatchesTheGoCodec checks this test's own digest implementation
// against the writer's, before any digest of the file is trusted.
func TestLeopard16DigestImplementationMatchesTheGoCodec(t *testing.T) {
	v := readLeoVectors(t)
	sum := sha256.Sum256(v.sample)
	if !bytes.Equal(sum[:], v.sampleDigest) {
		t.Errorf("%q digests to %x, the file says %x", v.sample, sum[:], v.sampleDigest)
	}
}

// TestLeopard16FieldTablesMatchTheGoCodec compares the tables of GF(2^16) against the tables the Go
// codec multiplies with. A difference in the field, the basis or the skew vector shows up here.
// Otherwise such a difference would show up as a parity byte somewhere.
func TestLeopard16FieldTablesMatchTheGoCodec(t *testing.T) {
	v := readLeoVectors(t)
	initFF16()

	tables := map[byte]struct {
		want []byte
		have []ffe16
	}{
		leoKindLog:   {v.tables[leoKindLog], logLUT16[:]},
		leoKindExp:   {v.tables[leoKindExp], expLUT16[:]},
		leoKindSkew:  {v.tables[leoKindSkew], fftSkew16[:]},
		leoKindWalsh: {v.tables[leoKindWalsh], logWalsh16[:]},
	}
	for _, kind := range []byte{leoKindLog, leoKindExp, leoKindSkew, leoKindWalsh} {
		table := tables[kind]
		if table.want == nil {
			t.Errorf("the file holds no table %d", kind)
			continue
		}
		if len(table.want) != 2*len(table.have) {
			t.Errorf("table %d holds %d bytes, the codec has %d elements", kind, len(table.want), len(table.have))
			continue
		}
		for i, e := range table.have {
			if got := binary.LittleEndian.Uint16(table.want[i*2:]); got != uint16(e) {
				t.Fatalf("table %d entry %d is %d, the codec has %d", kind, i, got, e)
			}
		}
	}

	if v.mulDigest == nil {
		t.Fatal("the file holds no digest of the multiply table")
	}
	if got := leoMulTableDigest(); !bytes.Equal(got, v.mulDigest) {
		t.Errorf("the multiply table digests to %x, the file says %x", got, v.mulDigest)
	}
}

// leoMulTableDigest is the digest of the whole multiply table of the field, taken over the low row
// and the high row of every constant in that order.
func leoMulTableDigest() []byte {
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

// TestLeopard16CallsMatchTheGoCodec replays every call of the file against the portable codec: the
// same shard list goes in, and the same bytes or the same error message have to come out.
func TestLeopard16CallsMatchTheGoCodec(t *testing.T) {
	v := readLeoVectors(t)
	initFF16()

	tallies := map[string]int{}
	shapes := map[string]int{}
	errs := map[string]int{}
	codecs := map[[2]int]*leopardFF16{}
	failures := 0
	report := func(t *testing.T, rec leoCall, format string, args ...any) {
		t.Helper()
		if failures < 20 {
			head := fmt.Sprintf("%s %dx%d size %d case %d: ", leoMethodName[rec.method], rec.data, rec.parity, rec.size, rec.caseNo)
			t.Error(head + fmt.Sprintf(format, args...))
		}
		failures++
	}

	for _, rec := range v.calls {
		name := leoMethodName[rec.method]
		if name == "" {
			t.Fatalf("unknown method %d", rec.method)
		}
		tallies[name]++
		if rec.wantErr != "" {
			tallies[name+"-error"]++
			errs[name+": "+rec.wantErr]++
		}
		shapes[fmt.Sprintf("%dx%d", rec.data, rec.parity)]++
		if testing.Short() && rec.data+rec.parity > 256 {
			tallies["skipped"]++
			continue
		}
		key := [2]int{rec.data, rec.parity}
		enc, ok := codecs[key]
		if !ok && rec.method != leoMethNew {
			built, err := newFF16(rec.data, rec.parity, nil, 0)
			if err != nil {
				t.Fatalf("newFF16(%d, %d): %v", rec.data, rec.parity, err)
			}
			leo16ApplyForcedSet(built)
			enc = built
			codecs[key] = enc
		}

		switch rec.method {
		case leoMethNew:
			built, err := newFF16(rec.data, rec.parity, nil, 0)
			if msg := leoMessage(err); msg != rec.wantErr {
				report(t, rec, "reports %q, the file says %q", msg, rec.wantErr)
				continue
			}
			if err != nil {
				continue
			}
			want := [3]int{built.DataShards(), built.ParityShards(), built.TotalShards()}
			if want != rec.counts {
				report(t, rec, "counts %v, the file says %v", want, rec.counts)
			}

		case leoMethShardSizeMultiple:
			if got := enc.ShardSizeMultiple(); got != rec.u32Value {
				report(t, rec, "reports the shard multiple %d, the file says %d", got, rec.u32Value)
			}

		case leoMethEncode:
			shards := leoShards(enc, rec)
			// The parity of an encode is what the record is about, so the call starts from empty
			// shards rather than from the parity the input build already computed.
			for i := rec.data; i < len(shards); i++ {
				if shards[i] != nil {
					shards[i] = make([]byte, len(shards[i]))
				}
			}
			err := enc.Encode(shards)
			if msg := leoMessage(err); msg != rec.wantErr {
				report(t, rec, "Encode reports %q, the file says %q", msg, rec.wantErr)
				continue
			}
			if err != nil {
				continue
			}
			for i, want := range rec.expects {
				if !want.matches(shards[rec.data+i]) {
					report(t, rec, "parity shard %d differs from the file", i)
				}
			}

		case leoMethVerify:
			shards := leoShards(enc, rec)
			ok, err := enc.Verify(shards)
			if msg := leoMessage(err); msg != rec.wantErr {
				report(t, rec, "Verify reports %q, the file says %q", msg, rec.wantErr)
				continue
			}
			if err != nil {
				continue
			}
			if !rec.hasOK {
				report(t, rec, "Verify answers %v and the file holds no answer", ok)
			} else if ok != rec.wantOK {
				report(t, rec, "Verify answers %v, the file says %v", ok, rec.wantOK)
			}

		case leoMethReconstruct, leoMethReconstructData, leoMethReconstructSome:
			shards := leoShards(enc, rec)
			var err error
			switch rec.method {
			case leoMethReconstructData:
				err = enc.ReconstructData(shards)
			case leoMethReconstructSome:
				required := make([]bool, rec.data)
				if rec.required == 0 {
					required = make([]bool, rec.data+rec.parity)
				}
				for i := range required {
					required[i] = true
				}
				err = enc.ReconstructSome(shards, required)
			default:
				err = enc.Reconstruct(shards)
			}
			if msg := leoMessage(err); msg != rec.wantErr {
				report(t, rec, "rebuild reports %q, the file says %q", msg, rec.wantErr)
				continue
			}
			if err != nil {
				continue
			}
			for j, idx := range rec.lost {
				if !rec.expects[j].matches(shards[idx]) {
					report(t, rec, "rebuilt shard %d differs from the file", idx)
				}
			}
			if got := leoLayoutDigest(shards); !bytes.Equal(got, rec.blockDigest) {
				report(t, rec, "the rebuilt block digests to %x, the file says %x", got, rec.blockDigest)
			}

		case leoMethSplit:
			// The two lengths of the shard list are the length of the buffer and its capacity.
			if len(rec.lengths) != 2 {
				t.Fatalf("split record of %dx%d holds %d lengths", rec.data, rec.parity, len(rec.lengths))
			}
			length, capacity := rec.lengths[0], rec.lengths[1]
			buf := make([]byte, capacity)[:length]
			(&splitmix{state: leoSeed(rec.fillMethod, rec.data, rec.parity, rec.fillSize, rec.fillCase, 0)}).fill(buf)
			shards, err := enc.Split(buf)
			if msg := leoMessage(err); msg != rec.wantErr {
				report(t, rec, "Split reports %q, the file says %q", msg, rec.wantErr)
				continue
			}
			if err != nil {
				continue
			}
			if len(shards) != rec.shardCount {
				report(t, rec, "Split returns %d shards, the file says %d", len(shards), rec.shardCount)
				continue
			}
			if rec.isLayoutDigest {
				if got := leoLayoutDigest(shards); !bytes.Equal(got, rec.layoutDigest) {
					report(t, rec, "the layout digests to %x, the file says %x", got, rec.layoutDigest)
				}
				for _, shard := range shards {
					if len(shard) != rec.shardLen {
						report(t, rec, "Split returns a shard of %d bytes, the file says %d", len(shard), rec.shardLen)
						break
					}
				}
			} else {
				for i, shard := range shards {
					want := rec.layoutBytes[i*rec.shardLen : (i+1)*rec.shardLen]
					if !bytes.Equal(want, shard) {
						report(t, rec, "split shard %d differs from the file", i)
					}
				}
			}

		case leoMethJoin:
			shards := leoShards(enc, rec)
			buf := &leoWriteBuffer{}
			err := enc.Join(buf, shards, rec.size)
			if msg := leoMessage(err); msg != rec.wantErr {
				report(t, rec, "Join reports %q, the file says %q", msg, rec.wantErr)
				continue
			}
			if err != nil {
				continue
			}
			if buf.buf.Len() != rec.written {
				report(t, rec, "Join writes %d bytes, the file says %d", buf.buf.Len(), rec.written)
				continue
			}
			if !rec.expects[0].matches(buf.buf.Bytes()) {
				report(t, rec, "the bytes Join wrote differ from the file")
			}

		case leoMethEncodeIdx, leoMethDecodeIdx, leoMethUpdate:
			shards := leoShards(enc, rec)
			var err error
			switch rec.method {
			case leoMethEncodeIdx:
				err = enc.EncodeIdx(make([]byte, 64), 0, shards[rec.data:])
			case leoMethDecodeIdx:
				err = enc.DecodeIdx(shards, make([]bool, len(shards)), shards)
			default:
				err = enc.Update(shards, shards[:rec.data])
			}
			if msg := leoMessage(err); msg != rec.wantErr {
				report(t, rec, "reports %q, the file says %q", msg, rec.wantErr)
			}
		}
	}

	names := make([]string, 0, len(tallies))
	for name := range tallies {
		names = append(names, name)
	}
	sort.Strings(names)
	var lines []string
	for _, name := range names {
		lines = append(lines, fmt.Sprintf("%s=%d", name, tallies[name]))
	}
	t.Logf("replayed %d records: %s", len(v.calls), strings.Join(lines, " "))

	names = names[:0]
	for name := range shapes {
		names = append(names, name)
	}
	sort.Strings(names)
	lines = lines[:0]
	for _, name := range names {
		lines = append(lines, fmt.Sprintf("%s=%d", name, shapes[name]))
	}
	t.Logf("%d shapes: %s", len(shapes), strings.Join(lines, " "))

	names = names[:0]
	for name := range errs {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		t.Logf("error case %q: %d records", name, errs[name])
	}
	if failures > 20 {
		t.Errorf("%d records differ, 20 of them reported above", failures)
	}
}

// leoMessage is the message of an error, empty for no error.
func leoMessage(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// leoShards fills the shard list a record hands over.
//
// The fill fields of a record name the generator of its input shards. A record whose generator is the
// encode case of the shape stands for a block. The data shards of that block hold the bytes that
// generator draws. The parity shards hold what the codec computes for the data shards, and that is the
// half the codec under test has to reach itself. Every other record hands over shards the generator
// filled straight away, which is also how the records of a refused call get their bytes.
//
// The lengths of the record then shape that list for the call. A length of 0 is a shard the caller
// left out, and a short list is a list the caller cut short. A block is built complete before the
// lengths are applied. A rebuild gets a shard list that is a block with holes. The parity of those
// holes has to come from the block while the block was still whole.
func leoShards(enc *leopardFF16, rec leoCall) [][]byte {
	shards := make([][]byte, len(rec.lengths))
	if !leoIsBlock(rec) {
		for i, length := range rec.lengths {
			if length == 0 {
				continue
			}
			shards[i] = make([]byte, length)
			leoFill(rec, i, shards[i])
		}
		return shards
	}

	total := rec.data + rec.parity
	block := make([][]byte, total)
	for i := range block {
		block[i] = make([]byte, rec.fillSize)
		leoFill(rec, i, block[i])
	}
	for i := rec.data; i < total; i++ {
		clear(block[i])
	}
	if err := enc.Encode(block); err != nil {
		return nil
	}
	if rec.method == leoMethVerify && rec.caseNo == 11 {
		// The record of a Verify that answers false is the block with one parity byte flipped.
		block[rec.data][0] ^= 1
	}
	for i, length := range rec.lengths {
		if length != 0 {
			shards[i] = block[i]
		}
	}
	return shards
}

// leoIsBlock reports whether the inputs of a record are the block of its shape rather than the bytes
// the generator drew into the shards themselves.
func leoIsBlock(rec leoCall) bool {
	return rec.fillMethod == leoMethEncode && rec.data > 0 && rec.caseNo < 1000
}

// leoFill draws the bytes the generator of a record fills into one shard.
func leoFill(rec leoCall, shardIdx int, b []byte) {
	(&splitmix{state: leoSeed(rec.fillMethod, rec.data, rec.parity, rec.fillSize, rec.fillCase, shardIdx)}).fill(b)
}

// leoLayoutDigest is the digest of a whole shard list. The digest puts the length of every shard in
// front of the bytes of that shard, so two layouts of the same bytes cannot share a digest.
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

// leoWriteBuffer collects what Join writes.
type leoWriteBuffer struct{ buf bytes.Buffer }

func (b *leoWriteBuffer) Write(p []byte) (int, error) { return b.buf.Write(p) }

// leoSeed folds the coordinates of one shard of one record into the seed of its generator, in the
// way the writer of the file does it.
func leoSeed(method byte, data, parity, size, caseIdx, shardIdx int) uint64 {
	var label [16]byte
	label[0] = method
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	binary.LittleEndian.PutUint32(label[9:13], uint32(caseIdx))
	binary.LittleEndian.PutUint16(label[13:15], uint16(shardIdx))
	return fnv1a(string(label[:]))
}
