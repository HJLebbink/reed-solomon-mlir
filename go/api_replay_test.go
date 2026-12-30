// The replay half of the API comparison. It reads the record file that the writer in
// testdata/rs_api_writer_test.go wrote inside a copy of the upstream package, and it compares every
// record with the answer of this package. The cases, the generator and the calls are in
// rs_api_shared_test.go.

package reedsolomon

import (
	"bytes"
	"cmp"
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
	r := openRecordFile(t, cmp.Or(*rsAPIOut, rsAPICommittedFile), rsAPIMagic, false)
	seen := 0
	rsAPISweep(func(c rsAPICase) bool {
		rec := rsAPIReadRecord(r)
		if r.err != nil {
			t.Fatalf("record %d, %s: %v", seen, c.name(), r.err)
		}
		if rec.c != c {
			t.Fatalf("record %d names %+v, the table expects %s", seen, rec.c, c.name())
		}
		seen++
		res := rsAPIRun(c)

		msg := errMessage(res.err)
		if got := recordErrCode(recordErrs, res.err); got != rec.errCode {
			t.Errorf("%s: the call answered %q, the record holds error code %d", c.name(), msg, rec.errCode)
		} else if !rec.message.matches([]byte(msg)) {
			t.Errorf("%s: the call answered %q, the record holds %q", c.name(), msg, rec.message.bytes)
		}
		if res.answer != rec.answer {
			t.Errorf("%s: the call answered %d bytes written, the record holds %d", c.name(), res.answer, rec.answer)
		}
		if len(res.shards) != len(rec.shards) {
			t.Errorf("%s: the call left a list of %d shards, the record holds %d", c.name(), len(res.shards), len(rec.shards))
		} else {
			for i, shard := range res.shards {
				if want := rec.shards[i]; !want.matches(shard, res.inPlace(i)) {
					t.Errorf("%s: shard %d is %d bytes in %d of the caller's memory (nil %t), the record holds %d bytes in %d (nil %t)",
						c.name(), i, len(shard), cap(shard), shard == nil, want.length, want.capa, want.isNil)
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
	r.finish(t)
	t.Logf("%d records replayed", seen)
}

// rsAPIRecord is one record of the file. A message, a buffer or a run of kept bytes that the call did
// not bring about matches only an empty run.
type rsAPIRecord struct {
	c       rsAPICase
	errCode int
	message recordBytes
	answer  int
	shards  []rsAPIShardValue
	buf     recordBytes
	kept    recordBytes
}

// rsAPIReadRecord reads one record of the file.
func rsAPIReadRecord(r *recordCursor) rsAPIRecord {
	rec := rsAPIRecord{
		c: rsAPICase{
			method: r.u8(), data: r.u16(), parity: r.u16(), matrix: r.u8(), size: r.u32(), caseIdx: r.u16(),
		},
		errCode: int(r.u8()),
		answer:  r.u32(),
	}
	if rec.errCode != 0 {
		rec.message = r.blob()
	}
	rec.shards = make([]rsAPIShardValue, r.u16())
	for i := range rec.shards {
		rec.shards[i] = rsAPIReadShard(r)
	}
	for _, run := range []*recordBytes{&rec.buf, &rec.kept} {
		if r.u8() != 0 {
			*run = r.blob()
		}
	}
	return rec
}

// rsAPIReadShard reads the value of one shard of a record.
func rsAPIReadShard(r *recordCursor) rsAPIShardValue {
	switch tag := r.u8(); tag {
	case rsAPITagNil:
		return rsAPIShardValue{isNil: true}
	case rsAPITagShard:
	default:
		r.failf("shard tag %d", tag)
		return rsAPIShardValue{}
	}
	flags := r.u8()
	v := rsAPIShardValue{inPlace: flags&rsAPIFlagInPlace != 0, length: r.u32(), capa: r.u32()}
	if v.digest = flags&rsAPIFlagDigest != 0; v.digest {
		v.bytes = r.digest()
	} else {
		v.bytes = r.take(v.length)
	}
	return v
}
