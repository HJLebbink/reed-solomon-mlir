// The replay half of the option comparison. It reads the record file that the writer in
// testdata/rs_options_writer_test.go wrote inside a copy of the upstream package, and it compares
// every record with the answer of this package. The cases, the generator and the calls are in
// rs_options_shared_test.go.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"testing"
)

// rsOptCommittedFile is the record file of the option comparison, committed next to the test that
// replays it. The -rs-options flag names another file, which is how the run that wrote a fresh one
// compares against it.
const rsOptCommittedFile = "testdata/rs_options.bin"

// rsOptShardValue is the expected value of one shard of a record: its bytes where the file stores them,
// its digest where it does not, and its length either way. A record of a call that answered with an
// error stores the length of a shard only, because what that record pins is the error.
type rsOptShardValue struct {
	isNil  bool
	length int
	pinned bool
	recordBytes
}

// matches says whether a shard is the value of the record.
func (v rsOptShardValue) matches(shard []byte) bool {
	if v.isNil {
		return shard == nil
	}
	if shard == nil || len(shard) != v.length {
		return false
	}
	return !v.pinned || v.recordBytes.matches(shard)
}

// rsOptRecord is one record of the file: the case it was made for and what the package answered.
type rsOptRecord struct {
	c       rsOptCase
	errCode int
	errText []byte
	ok      bool
	shards  []rsOptShardValue
}

// rsOptParseRecords reads every record of the record file at path, which has to start with the magic
// of the format and hold nothing after its last record.
func rsOptParseRecords(path string, data []byte) ([]rsOptRecord, error) {
	c := &recordCursor{name: path, data: data}
	c.literal(rsOptMagic)
	var records []rsOptRecord
	for !c.done() {
		rec := rsOptRecord{
			c: rsOptCase{
				method: int(c.u8()),
				set:    int(c.u8()),
				data:   c.u16(),
				parity: c.u16(),
				size:   c.i32(),
				defect: int(c.u8()),
			},
		}
		rec.errCode = int(c.u8())
		if rec.errCode == rsOptErrOther {
			rec.errText = rsOptReadBlob(c)
		}
		rec.ok = c.u8() != 0
		listLen := c.u16()
		pinned := rec.errCode == 0
		for range listLen {
			rec.shards = append(rec.shards, rsOptReadShard(c, pinned))
		}
		records = append(records, rec)
	}
	return records, c.err
}

// rsOptReadBlob reads a run of bytes that a record carries whole or as its digest.
func rsOptReadBlob(c *recordCursor) []byte {
	switch tag := c.u8(); tag {
	case rsOptTagInline:
		return c.take(c.u32())
	case rsOptTagDigest:
		return c.take(sha256.Size)
	default:
		c.failf("a blob of a record carries the unknown tag %d", tag)
		return nil
	}
}

// rsOptReadShard reads the value of one shard of a record list.
func rsOptReadShard(c *recordCursor, pinned bool) rsOptShardValue {
	if c.u8() == rsOptTagNil {
		return rsOptShardValue{isNil: true}
	}
	flags := c.u8()
	v := rsOptShardValue{length: c.u32()}
	if flags&rsOptFlagBytes != 0 {
		v.pinned, v.bytes = true, c.take(v.length)
		return v
	}
	if flags&rsOptFlagAbsent == 0 && pinned {
		v.pinned, v.digest = true, true
		v.bytes = c.take(sha256.Size)
	}
	return v
}

// TestReplayRSOptionsRecords compares the codec against the answers the upstream package gave for the
// same calls made with the same options. The recorded answers are the error New and every method
// answered with, the parity a call wrote, the shards a rebuild wrote back, and whether Verify found
// a block intact.
func TestReplayRSOptionsRecords(t *testing.T) {
	path := *rsOptOut
	if path == "" {
		path = rsOptCommittedFile
	}
	data := readRecordFile(t, path, false)
	records, err := rsOptParseRecords(path, data)
	if err != nil {
		t.Fatal(err)
	}

	seen := 0
	perSet := make([]int, len(rsOptSets))
	perMethod := make([]int, len(rsOptMethodNames)+1)
	perErr := make(map[int]int)
	rsOptSweep(func(c rsOptCase) bool {
		if seen >= len(records) {
			t.Fatalf("the table replayed %d cases and the file holds %d records: %s has no record for this one",
				seen, len(records), c.name())
			return false
		}
		rec := records[seen]
		seen++
		if rec.c != c {
			t.Fatalf("record %d names %s, the table expects %s", seen-1, rec.c.name(), c.name())
		}
		res := rsOptRun(c)
		perSet[c.set]++
		perMethod[c.method]++
		perErr[rsOptErrCode(res.err)]++

		if got := rsOptErrCode(res.err); got != rec.errCode {
			t.Errorf("%s: the call answered %v, the record holds error code %d (%s)",
				c.name(), res.err, rec.errCode, rsOptErrName(rec.errCode))
		} else if rec.errCode == rsOptErrOther && !bytes.Equal(rsOptErrText(res.err), rec.errText) {
			t.Errorf("%s: the call answered %q, the record holds %q", c.name(), res.err.Error(), rec.errText)
		}
		if res.ok != rec.ok {
			t.Errorf("%s: the call answered %v, the record holds %v", c.name(), res.ok, rec.ok)
		}
		if len(res.shards) != len(rec.shards) {
			t.Errorf("%s: the call left a list of %d shards, the record holds %d",
				c.name(), len(res.shards), len(rec.shards))
			return true
		}
		for i, shard := range res.shards {
			if !rec.shards[i].matches(shard) {
				t.Errorf("%s: shard %d is %d bytes that are %s, the record holds %d bytes that are %s",
					c.name(), i, len(shard), rsOptShardKind(shard), rec.shards[i].length,
					rsOptShardWanted(rec.shards[i]))
			}
		}
		return true
	})
	if seen != len(records) {
		t.Fatalf("the file holds %d records and the table replayed %d of them", len(records), seen)
	}
	for si := range rsOptSets {
		t.Logf("%-24s %5d records", rsOptSets[si].name, perSet[si])
	}
	for method := 1; method < len(rsOptMethodNames); method++ {
		t.Logf("%-24s %5d records", rsOptMethodNames[method], perMethod[method+1])
	}
	for _, code := range rsOptErrCodes(perErr) {
		t.Logf("%-24s %5d records", "error: "+rsOptErrName(code), perErr[code])
	}
	t.Logf("replayed %s: %d bytes, %d records", path, len(data), seen)
}

// rsOptShardKind says what a shard of a call holds, for a failure message.
func rsOptShardKind(shard []byte) string {
	switch {
	case shard == nil:
		return "nothing at all"
	case len(shard) == 0:
		return "no byte"
	}
	return "the bytes of a block"
}

// rsOptShardWanted says what a shard of a record holds, for a failure message.
func rsOptShardWanted(v rsOptShardValue) string {
	switch {
	case v.isNil:
		return "nothing at all"
	case !v.pinned:
		return "bytes the record does not store"
	case v.digest:
		return "a digest of the bytes it holds"
	}
	return "the bytes it holds"
}
