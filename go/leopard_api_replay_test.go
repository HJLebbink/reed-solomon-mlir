// The replay half of the Leopard API comparison. The test reads the record file that the writer in
// testdata/leopard_api_writer_test.go wrote inside a copy of the upstream package. The test compares
// every record with the answer of this package. The cases, the generator and the calls are in
// leopard_api_shared_test.go.
//
// go/testdata/leopard_api_writer_test.go says how to regenerate go/testdata/leopard_api.bin. A plain
// run of this test never rewrites the record file.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"path/filepath"
	"testing"
)

// leoAPISkipped reports whether the replay skips the record of c. The replay skips a route record of a
// shape of leoAPIWideShapes on a build whose int cannot hold the shard counts of that shape.
func leoAPISkipped(c leoAPICase) bool {
	return leoAPIIntBits < 64 && c.kind == leoKindRoute &&
		c.i >= len(leoAPIRouteShapes)-len(leoAPIWideShapes)
}

// leoAPIRecord is one record as the file holds it. The record names which case it is and the fields
// that case answered with. The record keeps the tag the file stored above each field.
type leoAPIRecord struct {
	kind   byte
	i      int
	j      int
	tags   []byte
	fields []leoAPIField
}

// leoAPIReadRecord reads one record. The cursor holds an error where the file holds fewer records than
// the sweep asked for.
func leoAPIReadRecord(c *recordCursor) leoAPIRecord {
	rec := leoAPIRecord{kind: c.u8(), i: c.u32(), j: c.u32()}
	count := c.u32()
	if count > len(c.data) {
		c.failf("record claims %d fields, which the file cannot hold", count)
	}
	if c.err != nil {
		return leoAPIRecord{}
	}
	rec.tags = make([]byte, count)
	rec.fields = make([]leoAPIField, count)
	for k := range rec.fields {
		tag := c.u8()
		rec.tags[k] = tag
		switch tag {
		case leoFieldNum:
			rec.fields[k] = leoAPIField{num: c.u64()}
		case leoFieldBytes:
			rec.fields[k] = leoAPIField{bytes: c.take(c.u32()), isBytes: true}
		case leoFieldDigest:
			rec.fields[k] = leoAPIField{bytes: c.take(sha256.Size), isBytes: true}
		default:
			c.failf("field %d of a record has the unknown tag %d", k, tag)
		}
		if c.err != nil {
			return leoAPIRecord{}
		}
	}
	return rec
}

// TestReplayLeopardAPIRecords rebuilds every case of the record file and compares what this package
// answers with what the upstream package answered when the file was written.
//
// A record carries the inputs of its call as an index into the tables of the shared half. The test
// therefore makes the very call again rather than reading arguments out of the file. The test runs the
// same New with the same shard counts and the same option script, and the same Encode or Reconstruct of
// the same block. The test runs the same low level call with the same elements. The test hands the
// codec the same allocator that keeps or breaks the allocator contract. The test compares what each
// call left behind. The comparison covers the error of a call and the message of that error. The
// comparison covers the shard counts and the shard size multiple of a codec. The comparison covers the
// bytes of a block, the bytes of a slice, and the message of a panic.
//
// The test reads go/testdata/leopard_api.bin unless a run names another file with
// -args -leopard-api=<path>, which is also the flag that makes the writer in go/testdata write one.
func TestReplayLeopardAPIRecords(t *testing.T) {
	path := *leoAPIOut
	if path == "" {
		path = filepath.Join("testdata", "leopard_api.bin")
	}
	cursor := &recordCursor{name: path, data: readRecordFile(t, path, false)}
	if cursor.literal(leoAPIMagic); cursor.err != nil {
		t.Fatal(cursor.err)
	}

	perKind := make([]int, len(leoKindNames))
	perErr := make(map[int]int)
	replays, skipped := 0, 0
	leoAPISweep(func(c leoAPICase) bool {
		rec := leoAPIReadRecord(cursor)
		if cursor.err != nil {
			t.Fatalf("%s: %v", c.name(), cursor.err)
		}
		if rec.kind != c.kind || rec.i != c.i || rec.j != c.j {
			t.Fatalf("%s: the file holds a record of kind %d, index %d/%d here",
				c.name(), rec.kind, rec.i, rec.j)
		}
		if leoAPISkipped(c) {
			skipped++
			return true
		}
		fields, err := leoAPIRun(c)
		if reason := leoAPIDiff(rec, fields); reason != "" {
			t.Errorf("%s: %s", c.name(), reason)
		}
		perKind[c.kind]++
		perErr[leoAPIErrCode(err)]++
		replays++
		return true
	})
	if !cursor.done() {
		t.Errorf("%s holds %d bytes more than the %d records the sweep replayed and the %d it skipped",
			path, len(cursor.data)-cursor.pos, replays, skipped)
	}
	if skipped > 0 {
		t.Logf("skipped %d route records whose shard counts an int of %d bits cannot hold",
			skipped, leoAPIIntBits)
	}

	for kind, count := range perKind {
		if count > 0 {
			t.Logf("%-16s %5d records replayed", leoKindNames[kind], count)
		}
	}
	for _, code := range leoAPIErrCodes(perErr) {
		t.Logf("error %-3d %-60s %5d records", code, leoAPIErrName(code), perErr[code])
	}
	t.Logf("replayed %d records of %s", replays, path)
}

// leoAPIDiff answers the reason that the fields this package built are not the fields a record holds,
// or the empty string where the two agree. A field of a record stored as a digest agrees with a field
// of bytes whose digest is the same. The digest comparison is how the test compares a whole shard
// without keeping the bytes of that shard.
func leoAPIDiff(rec leoAPIRecord, got []leoAPIField) string {
	if len(got) != len(rec.fields) {
		return fmt.Sprintf("the call answered %d fields where the record holds %d: %v",
			len(got), len(rec.fields), leoAPIFieldBrief(got))
	}
	for k, field := range rec.fields {
		tag := rec.tags[k]
		mine := got[k]
		switch tag {
		case leoFieldNum:
			if mine.isBytes {
				return fmt.Sprintf("field %d is the number %d where the record holds bytes", k, field.num)
			}
			if mine.num != field.num {
				return fmt.Sprintf("field %d is %d, record holds %d", k, mine.num, field.num)
			}
		case leoFieldBytes, leoFieldDigest:
			if !mine.isBytes {
				return fmt.Sprintf("field %d is bytes where the record holds the number %d", k, field.num)
			}
			if tag == leoFieldDigest {
				if !bytes.Equal(leoAPIDigest(mine.bytes), field.bytes) {
					return fmt.Sprintf("field %d has the digest %x, record holds %x",
						k, leoAPIDigest(mine.bytes), field.bytes)
				}
				continue
			}
			if !bytes.Equal(mine.bytes, field.bytes) {
				return fmt.Sprintf("field %d holds %d bytes, record holds %d bytes of another answer",
					k, len(mine.bytes), len(field.bytes))
			}
		default:
			return fmt.Sprintf("field %d carries the unknown tag %d", k, tag)
		}
	}
	return ""
}

// leoAPIFieldBrief says the fields a call answered with, shortly, for the failure message of a record
// whose shape differs from the one the file holds.
func leoAPIFieldBrief(fields []leoAPIField) []string {
	brief := make([]string, len(fields))
	for k, field := range fields {
		switch {
		case !field.isBytes:
			brief[k] = fmt.Sprintf("num %d", field.num)
		case len(field.bytes) == 0:
			brief[k] = "no bytes"
		default:
			brief[k] = fmt.Sprintf("%d bytes", len(field.bytes))
		}
	}
	return brief
}
