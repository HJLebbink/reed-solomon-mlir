// The replay half of the option comparison. It reads the record file that the writer in
// testdata/rs_options_writer_test.go wrote inside a copy of the upstream package, and it compares
// every record with the answer of this package. The cases, the generator and the calls are in
// rs_options_shared_test.go.

package reedsolomon

import (
	"cmp"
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
	message recordBytes
	ok      bool
	shards  []rsOptShardValue
}

// rsOptReadRecord reads one record of the file.
func rsOptReadRecord(r *recordCursor) rsOptRecord {
	rec := rsOptRecord{
		c: rsOptCase{
			method: r.u8(), set: int(r.u8()), data: r.u16(), parity: r.u16(), size: r.i32(), defect: int(r.u8()),
		},
		errCode: int(r.u8()),
	}
	if rec.errCode == rsOptErrOther {
		rec.message = r.blob()
	}
	rec.ok = r.u8() != 0
	rec.shards = make([]rsOptShardValue, r.u16())
	for i := range rec.shards {
		rec.shards[i] = rsOptReadShard(r, rec.errCode == 0)
	}
	return rec
}

// rsOptReadShard reads the value of one shard of a record list.
func rsOptReadShard(r *recordCursor, pinned bool) rsOptShardValue {
	if r.u8() == rsOptTagNil {
		return rsOptShardValue{isNil: true}
	}
	flags := r.u8()
	v := rsOptShardValue{length: r.u32()}
	if flags&rsOptFlagBytes != 0 {
		v.pinned, v.bytes = true, r.take(v.length)
		return v
	}
	if flags&rsOptFlagAbsent == 0 && pinned {
		v.pinned = true
		v.recordBytes = recordBytes{digest: true, bytes: r.digest()}
	}
	return v
}

// TestReplayRSOptionsRecords compares the codec against the answers the upstream package gave for the
// same calls made with the same options. The recorded answers are the error New and every method
// answered with, the parity a call wrote, the shards a rebuild wrote back, and whether Verify found
// a block intact.
func TestReplayRSOptionsRecords(t *testing.T) {
	r := openRecordFile(t, cmp.Or(*rsOptOut, rsOptCommittedFile), rsOptMagic, false)
	seen := 0
	rsOptSweep(func(c rsOptCase) bool {
		rec := rsOptReadRecord(r)
		if r.err != nil {
			t.Fatalf("record %d, %s: %v", seen, c.name(), r.err)
		}
		if rec.c != c {
			t.Fatalf("record %d names %+v, the table expects %s", seen, rec.c, c.name())
		}
		seen++
		res := rsOptRun(c)

		if got := rsOptErrCode(res.err); got != rec.errCode {
			t.Errorf("%s: the call answered %v, the record holds error code %d (%s)",
				c.name(), res.err, rec.errCode, rsOptErrName(rec.errCode))
		} else if got == rsOptErrOther && !rec.message.matches([]byte(res.err.Error())) {
			t.Errorf("%s: the call answered %q, the record holds %q", c.name(), res.err, rec.message.bytes)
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
			if want := rec.shards[i]; !want.matches(shard) {
				t.Errorf("%s: shard %d holds %s (nil %t), the record holds %d bytes, %s (nil %t)",
					c.name(), i, recordPreview(shard), shard == nil, want.length, want.preview(), want.isNil)
			}
		}
		return true
	})
	r.finish(t)
	t.Logf("%d records replayed", seen)
}
