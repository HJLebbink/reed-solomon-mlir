package reedsolomon

// Replays the record file the Go codec wrote for the GF(2^16) Leopard codec.
//
// testdata/leopard16/vectors.bin holds the field tables of that codec. For a table of shapes, shard
// sizes and loss patterns, the file holds what the calls of the codec answer. The records cover the
// parity of an encode, the shards a rebuild writes, the layout Split produces, the bytes Join writes,
// and the error message a call reports. The writer beside the file runs inside a copy of the Go
// package. The layout that the two halves share is in leopard16_shared_test.go.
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
	"encoding/binary"
	"fmt"
	"slices"
	"testing"
)

// leoVectorFile is the record file, relative to this directory.
const leoVectorFile = "testdata/leopard16/vectors.bin"

// leoExpect is the expected value of one shard of a record: its length, and its bytes or their
// SHA-256 digest, for the two ways the file stores a shard.
type leoExpect struct {
	length int
	recordBytes
}

// leoCall is one call record of the file: the header, the shard list the call was handed, and the answer
// the record expects. A method fills only the fields of its own answer.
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

	required    byte        // the length of the required list of a ReconstructSome
	lost        []int       // the shards a rebuild has to bring back
	expects     []leoExpect // the parity of an encode, the shards of a rebuild, or what Join writes
	blockDigest []byte      // the digest of the whole block after a rebuild
	verified    bool        // the answer of Verify
	counts      [3]int      // the shard counts of a codec
	shardCount  int         // the count of shards of a Split
	shardLen    int         // the length of each of them
	layout      recordBytes // the bytes of all of them, or the digest leoLayoutDigest gives
	multiple    int         // the shard size multiple of a codec
}

// leoVectors is the content of the file.
type leoVectors struct {
	tables    map[byte][]byte
	mulDigest []byte
	calls     []leoCall
}

// readLeoVectors loads and parses the file, and skips the test when a lone module copy does not hold
// the file beside it.
func readLeoVectors(t *testing.T) *leoVectors {
	t.Helper()
	c := openRecordFile(t, leoVectorFile, leoVectorMagic, true)
	v := &leoVectors{tables: map[byte][]byte{}}
	for !c.done() {
		switch tag := c.u8(); tag {
		case leoRecordTable:
			kind := c.u8()
			v.tables[kind] = c.take(c.u32())
		case leoRecordDigest:
			if kind := c.u8(); kind != leoTableMul16 {
				c.failf("unknown digest kind %d", kind)
			}
			c.take(c.u32()) // the label naming what was hashed
			v.mulDigest = c.digest()
		case leoRecordSample: // a text and its digest, which name the digest of the format
			c.take(c.u32())
			c.digest()
		case leoRecordCall:
			v.calls = append(v.calls, leoReadCall(c))
		default:
			c.failf("offset %d: unknown record tag %d", c.pos-1, tag)
		}
	}
	c.finish(t)
	return v
}

// leoReadCall reads one call record: the header, the shard list, and the answer.
func leoReadCall(c *recordCursor) leoCall {
	rec := leoCall{
		method: c.u8(), data: c.i32(), parity: c.i32(), size: c.u32(), caseNo: c.u32(),
		fillMethod: c.u8(), fillSize: c.u32(), fillCase: c.u32(),
	}
	for range c.u16() {
		count := c.u16()
		rec.lengths = append(rec.lengths, slices.Repeat([]int{c.u32()}, count)...)
	}
	if c.u8() != 0 {
		rec.wantErr = c.text()
		return rec
	}

	switch rec.method {
	case leoMethodEncode:
		rec.expects = leoReadExpects(c, rec.parity)
	case leoMethodVerify:
		rec.verified = c.u8() != 0
	case leoMethodReconstruct, leoMethodReconstructData, leoMethodReconstructSome:
		if rec.method == leoMethodReconstructSome {
			rec.required = c.u8()
		}
		for range c.u16() {
			rec.lost = append(rec.lost, c.u16())
		}
		rec.expects = leoReadExpects(c, len(rec.lost))
		rec.blockDigest = c.digest()
	case leoMethodSplit:
		rec.shardCount, rec.shardLen = c.u16(), c.u32()
		if rec.layout.digest = c.u8() != 0; rec.layout.digest {
			rec.layout.bytes = c.digest()
		} else {
			rec.layout.bytes = c.take(rec.shardCount * rec.shardLen)
		}
	case leoMethodJoin:
		written := c.u32()
		rec.expects = []leoExpect{leoReadExpect(c)}
		if rec.expects[0].length != written {
			c.failf("a join record of %d bytes holds %d", written, rec.expects[0].length)
		}
	case leoMethodShardSizeMultiple:
		rec.multiple = c.u32()
	case leoMethodNew:
		rec.counts = [3]int{c.u32(), c.u32(), c.u32()}
	case leoMethodEncodeIdx, leoMethodDecodeIdx, leoMethodUpdate:
	default:
		c.failf("offset %d: unknown method %d", c.pos, rec.method)
	}
	return rec
}

// leoReadExpects reads the expected value of the shards of an answer, whose count has to be want.
func leoReadExpects(c *recordCursor, want int) []leoExpect {
	if n := c.u16(); n != want {
		c.failf("offset %d: the answer holds %d shards, want %d", c.pos, n, want)
		return nil
	}
	list := make([]leoExpect, want)
	for i := range list {
		list[i] = leoReadExpect(c)
	}
	return list
}

// leoReadExpect reads the expected value of one shard.
func leoReadExpect(c *recordCursor) leoExpect {
	e := leoExpect{length: c.u32()}
	switch kind := c.u8(); kind {
	case recordTagInline:
		e.bytes = c.take(e.length)
	case recordTagDigest:
		e.recordBytes = recordBytes{digest: true, bytes: c.digest()}
	default:
		c.failf("offset %d: unknown shard tag %d", c.pos, kind)
	}
	return e
}

// matches reports whether a shard is the one the record expects. The shard has to hold the length the
// record names, and its bytes or its digest have to be the ones the record holds.
func (e leoExpect) matches(got []byte) bool {
	return len(got) == e.length && e.recordBytes.matches(got)
}

// TestLeopard16FieldTablesMatchTheGoCodec compares the tables of GF(2^16) against the tables the Go
// codec multiplies with. A difference in the field, the basis or the skew vector shows up here.
// Otherwise such a difference would show up as a parity byte somewhere.
func TestLeopard16FieldTablesMatchTheGoCodec(t *testing.T) {
	v := readLeoVectors(t)
	initFF16()

	for kind, table := range map[byte][]ffe16{
		leoTableLog: logLUT16[:], leoTableExp: expLUT16[:], leoTableSkew: fftSkew16[:], leoTableWalsh: logWalsh16[:],
	} {
		var have []byte
		for _, e := range table {
			have = binary.LittleEndian.AppendUint16(have, uint16(e))
		}
		if want := v.tables[kind]; !bytes.Equal(have, want) {
			t.Errorf("table %d holds %d bytes, the file holds %d, and they differ from entry %d on",
				kind, len(have), len(want), firstDiff(have, want)/2)
		}
	}
	if got := leoMulTableDigest(); !bytes.Equal(got, v.mulDigest) {
		t.Errorf("the multiply table digests to %x, the file says %x", got, v.mulDigest)
	}
}

// TestLeopard16CallsMatchTheGoCodec replays every call of the file against the portable codec: the
// same shard list goes in, and the same bytes or the same error message have to come out.
func TestLeopard16CallsMatchTheGoCodec(t *testing.T) {
	v := readLeoVectors(t)
	initFF16()

	codecs := map[[2]int]*leopardFF16{}
	var fails cappedFails
	skipped := 0
	for _, rec := range v.calls {
		if testing.Short() && rec.data+rec.parity > 256 {
			skipped++
			continue
		}
		key := [2]int{rec.data, rec.parity}
		enc := codecs[key]
		if enc == nil && rec.method != leoMethodNew {
			built, err := newFF16(rec.data, rec.parity, nil, 0)
			if err != nil {
				t.Fatalf("newFF16(%d, %d): %v", rec.data, rec.parity, err)
			}
			leo16ApplyForcedSet(built)
			enc = built
			codecs[key] = enc
		}
		if msg := leoReplay(enc, rec); msg != "" {
			fails.errorf(t, "%s %dx%d size %d case %d: %s",
				leoMethodName[rec.method], rec.data, rec.parity, rec.size, rec.caseNo, msg)
		}
	}
	t.Logf("%d records replayed, %d skipped", len(v.calls)-skipped, skipped)
}

// leoReplay makes the call of a record and answers how its answer differs from the record, or the empty
// string where the two agree.
func leoReplay(enc *leopardFF16, rec leoCall) string {
	var (
		shards [][]byte
		out    bytes.Buffer
		ok     bool
		err    error
	)
	switch rec.method {
	case leoMethodNew, leoMethodShardSizeMultiple, leoMethodSplit:
	default:
		shards = leoShards(enc, rec)
	}

	switch rec.method {
	case leoMethodNew:
		enc, err = newFF16(rec.data, rec.parity, nil, 0)
	case leoMethodShardSizeMultiple:
	case leoMethodEncode:
		// The parity of an encode is what the record is about, so the call starts from empty
		// shards rather than from the parity the input build already computed.
		for _, shard := range shards[min(rec.data, len(shards)):] {
			clear(shard)
		}
		err = enc.Encode(shards)
	case leoMethodVerify:
		ok, err = enc.Verify(shards)
	case leoMethodReconstruct:
		err = enc.Reconstruct(shards)
	case leoMethodReconstructData:
		err = enc.ReconstructData(shards)
	case leoMethodReconstructSome:
		count := rec.data
		if rec.required == leoRequiredTotal {
			count += rec.parity
		}
		err = enc.ReconstructSome(shards, allTrue(count))
	case leoMethodSplit:
		// The two lengths of the shard list are the length of the buffer and its capacity.
		buf := make([]byte, rec.lengths[1])[:rec.lengths[0]]
		leoFill(rec, 0, buf)
		shards, err = enc.Split(buf)
	case leoMethodJoin:
		err = enc.Join(&out, shards, rec.size)
	case leoMethodEncodeIdx:
		err = enc.EncodeIdx(make([]byte, 64), 0, shards[rec.data:])
	case leoMethodDecodeIdx:
		err = enc.DecodeIdx(shards, make([]bool, len(shards)), shards)
	case leoMethodUpdate:
		err = enc.Update(shards, shards[:rec.data])
	}
	if msg := errMessage(err); msg != rec.wantErr {
		return fmt.Sprintf("the call reports %q, the file says %q", msg, rec.wantErr)
	}
	if err != nil {
		return ""
	}

	switch rec.method {
	case leoMethodNew:
		if got := [3]int{enc.DataShards(), enc.ParityShards(), enc.TotalShards()}; got != rec.counts {
			return fmt.Sprintf("the codec counts %v shards, the file says %v", got, rec.counts)
		}
	case leoMethodShardSizeMultiple:
		if got := enc.ShardSizeMultiple(); got != rec.multiple {
			return fmt.Sprintf("the codec reports the shard multiple %d, the file says %d", got, rec.multiple)
		}
	case leoMethodEncode:
		for i, want := range rec.expects {
			if !want.matches(shards[rec.data+i]) {
				return fmt.Sprintf("parity shard %d differs from the file", i)
			}
		}
	case leoMethodVerify:
		if ok != rec.verified {
			return fmt.Sprintf("Verify answers %v, the file says %v", ok, rec.verified)
		}
	case leoMethodReconstruct, leoMethodReconstructData, leoMethodReconstructSome:
		for j, idx := range rec.lost {
			if !rec.expects[j].matches(shards[idx]) {
				return fmt.Sprintf("rebuilt shard %d differs from the file", idx)
			}
		}
		if got := leoLayoutDigest(shards); !bytes.Equal(got, rec.blockDigest) {
			return fmt.Sprintf("the rebuilt block digests to %x, the file says %x", got, rec.blockDigest)
		}
	case leoMethodSplit:
		if len(shards) != rec.shardCount {
			return fmt.Sprintf("Split returns %d shards, the file says %d", len(shards), rec.shardCount)
		}
		for i, shard := range shards {
			if len(shard) != rec.shardLen {
				return fmt.Sprintf("split shard %d holds %d bytes, the file says %d", i, len(shard), rec.shardLen)
			}
		}
		got := bytes.Join(shards, nil)
		if rec.layout.digest {
			got = leoLayoutDigest(shards)
		}
		if !bytes.Equal(got, rec.layout.bytes) {
			return "the layout differs from the file"
		}
	case leoMethodJoin:
		if !rec.expects[0].matches(out.Bytes()) {
			return fmt.Sprintf("the %d bytes Join wrote differ from the %d of the file", out.Len(), rec.expects[0].length)
		}
	}
	return ""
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
			if length != 0 {
				shards[i] = make([]byte, length)
				leoFill(rec, i, shards[i])
			}
		}
		return shards
	}

	block := make([][]byte, rec.data+rec.parity)
	for i := range block {
		block[i] = make([]byte, rec.fillSize)
		if i < rec.data {
			leoFill(rec, i, block[i])
		}
	}
	if err := enc.Encode(block); err != nil {
		return nil
	}
	if rec.method == leoMethodVerify && rec.caseNo == 11 {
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
	return rec.fillMethod == leoMethodEncode && rec.data > 0 && rec.caseNo < 1000
}

// leoFill draws the bytes the generator of a record fills into one shard.
func leoFill(rec leoCall, shardIdx int, b []byte) {
	seed := leoSeed(rec.fillMethod, rec.data, rec.parity, rec.fillSize, rec.fillCase, shardIdx)
	(&splitmix{state: seed}).fill(b)
}
