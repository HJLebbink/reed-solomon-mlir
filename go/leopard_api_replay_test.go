// The replay half of the Leopard API comparison. The test reads the record file that the writer in
// testdata/leopard_api_writer_test.go wrote inside a copy of the upstream package. The test compares
// every record with the answer of this package. The cases, the generator and the calls are in
// leopard_api_shared_test.go.

package reedsolomon

import (
	"cmp"
	"testing"
)

// leoAPISkipped reports whether the replay skips the record of c. The replay skips a route record of a
// shape of leoAPIWideShapes on a build whose int cannot hold the shard counts of that shape.
func leoAPISkipped(c leoAPICase) bool {
	return leoAPIIntBits < 64 && c.kind == leoKindRoute &&
		c.i >= len(leoAPIRouteShapes)-len(leoAPIWideShapes)
}

// leoAPIWant is one field of a record: a number, or a run of bytes that the file stores whole or as its
// digest.
type leoAPIWant struct {
	num     uint64
	isBytes bool
	recordBytes
}

// matches says whether got is the answer the record holds.
func (w leoAPIWant) matches(got leoAPIField) bool {
	return got.isBytes == w.isBytes && got.num == w.num && w.recordBytes.matches(got.bytes)
}

// leoAPIRecord is one record as the file holds it: which case it is, and the fields that case answered
// with.
type leoAPIRecord struct {
	c      leoAPICase
	fields []leoAPIWant
}

// leoAPIReadRecord reads one record.
func leoAPIReadRecord(r *recordCursor) leoAPIRecord {
	rec := leoAPIRecord{c: leoAPICase{kind: r.u8(), i: r.u32(), j: r.u32()}}
	for n := r.u32(); n > 0 && r.err == nil; n-- {
		var field leoAPIWant
		switch tag := r.u8(); tag {
		case leoFieldNum:
			field.num = r.u64()
		case leoFieldBytes:
			field.isBytes, field.bytes = true, r.take(r.u32())
		case leoFieldDigest:
			field.isBytes, field.recordBytes = true, recordBytes{digest: true, bytes: r.digest()}
		default:
			r.failf("field %d of a record has the unknown tag %d", len(rec.fields), tag)
		}
		rec.fields = append(rec.fields, field)
	}
	return rec
}

// TestReplayLeopardAPIRecords rebuilds every case of the record file and compares what this package
// answers with what the upstream package answered when the file was written.
//
// A record names the inputs of its call as an index into the tables of the shared half. The test makes
// the very call again: the same New with the same option script, the same Encode or Reconstruct of the
// same block, the same low level call, and the same allocator that keeps or breaks the allocator
// contract. The comparison covers the error of a call and its message, the shard counts and the shard
// size multiple of a codec, the bytes of a block, the bytes of a slice, and the message of a panic.
func TestReplayLeopardAPIRecords(t *testing.T) {
	r := openRecordFile(t, cmp.Or(*leoAPIOut, "testdata/leopard_api.bin"), leoAPIMagic, false)
	replays, skipped := 0, 0
	leoAPISweep(func(c leoAPICase) bool {
		rec := leoAPIReadRecord(r)
		if r.err != nil {
			t.Fatalf("%s: %v", c.name(), r.err)
		}
		if rec.c != c {
			t.Fatalf("%s: the file holds a record of %+v here", c.name(), rec.c)
		}
		if leoAPISkipped(c) {
			skipped++
			return true
		}
		replays++
		fields, _ := leoAPIRun(c)
		if len(fields) != len(rec.fields) {
			t.Errorf("%s: the call answered %d fields where the record holds %d", c.name(), len(fields), len(rec.fields))
			return true
		}
		for k, want := range rec.fields {
			if got := fields[k]; !want.matches(got) {
				t.Errorf("%s: field %d is the number %d and the bytes %s, the record holds %d and %s",
					c.name(), k, got.num, recordPreview(got.bytes), want.num, want.preview())
			}
		}
		return true
	})
	r.finish(t)
	t.Logf("%d records replayed, %d route records skipped whose shard counts an int of %d bits cannot hold",
		replays, skipped, leoAPIIntBits)
}
