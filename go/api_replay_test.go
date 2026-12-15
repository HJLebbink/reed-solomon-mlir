// The replay half of the API comparison. It reads the record file that the writer in
// testdata/rs_api_writer_test.go wrote inside a copy of the upstream package, and it compares every
// record with the answer of this package. The cases, the generator and the calls are in
// rs_api_shared_test.go.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"sort"
	"testing"
)

// rsAPIShardValue is the expected value of one shard of a record: its bytes when the file stores
// them, its digest otherwise, and its length and its capacity either way.
type rsAPIShardValue struct {
	isNil   bool
	inPlace bool
	length  int
	capa    int
	recordBytes
}

// matches says whether a shard is the value of the record: the same length, the same capacity, the
// same memory, and the same bytes.
func (v rsAPIShardValue) matches(shard []byte, inPlace bool) bool {
	if v.isNil {
		return shard == nil
	}
	if shard == nil {
		return false
	}
	if len(shard) != v.length || cap(shard) != v.capa || inPlace != v.inPlace {
		return false
	}
	return v.recordBytes.matches(shard)
}

// rsAPISplitLayout is the shape of the memory a Split took out of the buffer it was given. The first
// answer is the byte one past the last of its shards that sits in that buffer. The second answer
// says whether two of those shards are further apart than a shard is long. The second answer is the
// mark of the padding of strideGap, which puts a gap between shards that no shard hands out.
func rsAPISplitLayout(res rsAPIResult) (end int, padded bool) {
	if res.buf == nil || len(res.buf) == 0 {
		return 0, false
	}
	base := rsAPIPointer(res.buf[:1])
	shardSize := 0
	start := -1
	for _, shard := range res.shards {
		where := rsAPIPointer(shard)
		if where == 0 {
			continue
		}
		off := int(where - base)
		if off < 0 || off >= len(res.buf) {
			// A shard the call allocated for itself, which sits outside the buffer of the caller.
			continue
		}
		if start >= 0 && shardSize > 0 && off-start > shardSize {
			padded = true
		}
		start, shardSize = off, len(shard)
		if stop := off + cap(shard); stop > end {
			end = stop
		}
	}
	return end, padded
}

// rsAPICommittedFile is the record file of the comparison, committed next to the test that replays
// it. The -rs-api flag names another file, which is how the run that wrote a fresh one compares it.
const rsAPICommittedFile = "testdata/rs_api.bin"

// TestReplayAPIRecords compares the codec against the answers the upstream package gave for the
// same calls. The comparison covers the error a call answers with, the shards it writes, and the
// length and the capacity of each of them. It covers too whether the shard still sits in the memory
// the caller handed, and the bytes a call wrote outside the shards it returned.
func TestReplayAPIRecords(t *testing.T) {
	path := *rsAPIOut
	if path == "" {
		path = rsAPICommittedFile
	}
	records, err := rsAPIParseRecords(path, readRecordFile(t, path, false))
	if err != nil {
		t.Fatal(err)
	}

	seen := 0
	perMethod := make([]int, len(rsAPIMethodNames)+1)
	perErr := make(map[int]int)
	perErrText := make(map[string]int)
	firstErrText := make(map[string]string)
	rsAPISweep(func(c rsAPICase) bool {
		if seen >= len(records) {
			t.Fatalf("the table replayed %d cases and the file holds %d records: %s has no record for this one",
				seen, len(records), c.name())
			return false
		}
		rec := records[seen]
		seen++
		if rec.method != c.method || rec.data != c.data || rec.parity != c.parity ||
			rec.matrix != c.matrix || rec.size != c.size || rec.caseIdx != c.caseIdx {
			t.Fatalf("record %d names %d/%dx%d/%d/%d/%d, the table expects %s",
				seen-1, rec.method, rec.data, rec.parity, rec.matrix, rec.size, rec.caseIdx, c.name())
		}
		res := rsAPIRun(c)
		perMethod[c.method]++
		perErr[rsAPIErrCode(res.err)]++

		msg := rsAPIErrMessage(res.err)
		if got := rsAPIErrCode(res.err); got != rec.errCode {
			t.Errorf("%s: the call answered %q, the record holds error code %d", c.name(), msg, rec.errCode)
		} else if !rec.errBlob.matches(msg) {
			t.Errorf("%s: the call answered %q, the record holds %q", c.name(), msg, rec.errText)
		} else if len(msg) > 0 {
			perErrText[string(msg)]++
			if _, held := firstErrText[string(msg)]; !held {
				firstErrText[string(msg)] = c.name()
			}
		}
		if res.answer != rec.answer {
			t.Errorf("%s: the call answered %d bytes written, the record holds %d", c.name(), res.answer, rec.answer)
		}
		if len(res.shards) != rec.listLen {
			t.Errorf("%s: the call left a list of %d shards, the record holds %d", c.name(), len(res.shards), rec.listLen)
		} else {
			for i, shard := range res.shards {
				if !rec.shards[i].matches(shard, res.inPlace(i)) {
					t.Errorf("%s: shard %d is %d bytes in %d of the caller's memory, the record holds %d bytes in %d (%s)",
						c.name(), i, len(shard), cap(shard),
						rec.shards[i].length, rec.shards[i].capa, rsAPIShardKind(rec.shards[i]))
				}
			}
		}
		// The record of the buffer comes from a package that lays no gap between the shards of a
		// block. Where this package laid such a gap, no shard reaches the bytes of the gap. The
		// caller wrote those bytes itself, so the record of the whole buffer says nothing about
		// them. What is left to pin is that the call wrote no byte behind the memory its layout
		// covers. The bytes of every shard, the empty parity shards among them, are checked against
		// the record above.
		if end, padded := rsAPISplitLayout(res); c.method == rsAPISplit && padded {
			caller := rsAPISplitBuffer(c)
			caller = caller[:cap(caller)]
			if !bytes.Equal(res.buf[end:], caller[end:]) {
				t.Errorf("%s: the %d bytes behind the padded layout of the call are not those the caller wrote",
					c.name(), len(res.buf)-end)
			}
		} else if !rec.buf.matches(res.buf) {
			t.Errorf("%s: the buffer of the call holds other bytes than the record", c.name())
		}
		if !rec.kept.matches(res.kept) {
			t.Errorf("%s: the bytes the writer took are not those of the record", c.name())
		}
		return !t.Failed()
	})
	if seen != len(records) {
		t.Fatalf("the file holds %d records, the table replayed %d", len(records), seen)
	}
	for _, method := range append(rsAPIMethods, rsAPIErrCase) {
		t.Logf("%-16s %5d records", rsAPIMethodNames[method-1], perMethod[method])
	}
	for _, code := range rsAPIErrCodes(perErr) {
		name := "no error"
		if code < len(rsAPIErrs) && rsAPIErrs[code] != nil {
			name = rsAPIErrs[code].Error()
		}
		if code == rsAPIErrOther {
			name = "another error"
		}
		t.Logf("error %-3d %-60s %5d records", code, name, perErr[code])
	}
	texts := make([]string, 0, len(perErrText))
	for text := range perErrText {
		texts = append(texts, text)
	}
	sort.Strings(texts)
	for _, text := range texts {
		t.Logf("text %4d %-52s %q", perErrText[text], firstErrText[text], text)
	}
}

// rsAPIShardKind names the value a record carries for a shard.
func rsAPIShardKind(v rsAPIShardValue) string {
	switch {
	case v.isNil:
		return "nil"
	case v.digest:
		return "digest"
	default:
		return "bytes"
	}
}

// rsAPIBlob is a run of bytes a record carries, either whole or as its digest. A record that carries
// no run matches only an empty run.
type rsAPIBlob struct {
	present bool
	recordBytes
}

// matches says whether a run of bytes is the one the record carries.
func (b rsAPIBlob) matches(p []byte) bool {
	if !b.present {
		return len(p) == 0
	}
	if b.digest && len(p) == 0 {
		return false
	}
	return b.recordBytes.matches(p)
}

// rsAPIRecord is one record of the file.
type rsAPIRecord struct {
	method  byte
	data    int
	parity  int
	matrix  byte
	size    int
	caseIdx int
	errCode int
	errBlob rsAPIBlob
	errText []byte
	answer  int
	listLen int
	shards  []rsAPIShardValue
	buf     rsAPIBlob
	kept    rsAPIBlob
}

// rsAPIParseRecords reads the records of the file at path.
func rsAPIParseRecords(path string, data []byte) ([]rsAPIRecord, error) {
	c := &recordCursor{name: path, data: data}
	c.literal(rsAPIMagic)
	var records []rsAPIRecord
	for !c.done() {
		rec := rsAPIReadRecord(c)
		if c.err != nil {
			return nil, fmt.Errorf("record %d: %w", len(records), c.err)
		}
		records = append(records, rec)
	}
	return records, c.err
}

// rsAPIReadBlob reads a run of bytes that the file stores whole or as its digest.
func rsAPIReadBlob(c *recordCursor) rsAPIBlob {
	switch tag := c.u8(); tag {
	case rsAPITagInline:
		return rsAPIBlob{present: true, recordBytes: recordBytes{bytes: c.take(c.u32())}}
	case rsAPITagDigest:
		return rsAPIBlob{present: true, recordBytes: recordBytes{digest: true, bytes: c.take(sha256.Size)}}
	default:
		c.failf("blob tag %d", tag)
		return rsAPIBlob{}
	}
}

// rsAPIReadOptionalBlob reads a blob that the writer may have left out.
func rsAPIReadOptionalBlob(c *recordCursor) rsAPIBlob {
	if c.u8() == 0 {
		return rsAPIBlob{}
	}
	return rsAPIReadBlob(c)
}

// rsAPIReadShard reads the value of one shard of a record.
func rsAPIReadShard(c *recordCursor) rsAPIShardValue {
	tag := c.u8()
	if tag == rsAPITagNil {
		return rsAPIShardValue{isNil: true}
	}
	if tag != rsAPITagShard {
		c.failf("shard tag %d", tag)
		return rsAPIShardValue{}
	}
	flags := c.u8()
	v := rsAPIShardValue{inPlace: flags&rsAPIFlagInPlace != 0, length: c.u32(), capa: c.u32()}
	v.digest = flags&rsAPIFlagDigest != 0
	if v.digest {
		v.bytes = c.take(sha256.Size)
	} else {
		v.bytes = c.take(v.length)
	}
	return v
}

// rsAPIReadRecord reads one record of the file.
func rsAPIReadRecord(c *recordCursor) rsAPIRecord {
	rec := rsAPIRecord{
		method:  c.u8(),
		data:    c.u16(),
		parity:  c.u16(),
		matrix:  c.u8(),
		size:    c.u32(),
		caseIdx: c.u16(),
		errCode: int(c.u8()),
		answer:  c.u32(),
	}
	if rec.errCode != 0 {
		rec.errBlob = rsAPIReadBlob(c)
		if !rec.errBlob.digest {
			rec.errText = rec.errBlob.bytes
		}
	}
	rec.listLen = c.u16()
	rec.shards = make([]rsAPIShardValue, rec.listLen)
	for i := range rec.shards {
		rec.shards[i] = rsAPIReadShard(c)
	}
	rec.buf = rsAPIReadOptionalBlob(c)
	rec.kept = rsAPIReadOptionalBlob(c)
	return rec
}
