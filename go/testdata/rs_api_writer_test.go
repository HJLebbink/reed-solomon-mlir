// The writer half of the API comparison. It runs inside a writable copy of the upstream package,
// beside a copy of go/rs_api_shared_test.go, and records what that package answers for every case
// of the shared table. The replay in go/api_replay_test.go reads the file it writes.

package reedsolomon

import (
	"bytes"
	"encoding/binary"
	"os"
	"testing"
)

// TestWriteRSAPIRecords records what the package answers for every case of the table, so that the
// codec of this repository can be checked against those answers instead of against a reading of the
// documentation.
//
// The person who regenerates the records copies this file and go/rs_api_shared_test.go into a
// writable copy of the upstream package at the commit the family names. The person runs the test
// there with -args -rs-api=<path> and commits the file it wrote next to the test that replays it. A
// plain go test names no file and skips, so a normal run never rewrites one.
func TestWriteRSAPIRecords(t *testing.T) {
	path := *rsAPIOut
	if path == "" {
		t.Skip("pass -args -rs-api=<path> to write the API record file")
	}
	if i := bytes.LastIndexByte([]byte(path), '/'); i >= 0 {
		if err := os.MkdirAll(path[:i], 0o755); err != nil {
			t.Fatal(err)
		}
	}

	w := &rsAPIRecordWriter{}
	w.bytes([]byte(rsAPIMagic))
	perMethod := make([]int, len(rsAPIMethodNames)+1)
	perErr := make(map[int]int)
	rsAPISweep(func(c rsAPICase) bool {
		res := rsAPIRun(c)
		w.record(c, res)
		perMethod[c.method]++
		perErr[rsAPIErrCode(res.err)]++
		return true
	})

	if err := os.WriteFile(path, w.buf, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, method := range append(rsAPIMethods, rsAPIErrCase) {
		t.Logf("%-16s %5d records", rsAPIMethodNames[method-1], perMethod[method])
	}
	for _, code := range rsAPIErrCodes(perErr) {
		t.Logf("error %-3d %-60s %5d records", code, rsAPIErrName(code), perErr[code])
	}
	t.Logf("wrote %s: %d bytes, %d records", path, len(w.buf), w.records)
}

// rsAPIErrName names an error code of a record for a report.
func rsAPIErrName(code int) string {
	if code == 0 {
		return "no error"
	}
	if code == rsAPIErrOther {
		return "an error the table does not name"
	}
	if code < len(rsAPIErrs) {
		return rsAPIErrs[code].Error()
	}
	return "an unknown code"
}

// rsAPIRecordWriter builds the record file in memory and counts the records it holds.
type rsAPIRecordWriter struct {
	buf     []byte
	records int
}

func (w *rsAPIRecordWriter) u8(v byte) { w.buf = append(w.buf, v) }
func (w *rsAPIRecordWriter) u16(v int) {
	w.buf = binary.LittleEndian.AppendUint16(w.buf, uint16(v))
}
func (w *rsAPIRecordWriter) u32(v int) {
	w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(v))
}
func (w *rsAPIRecordWriter) bytes(p []byte) { w.buf = append(w.buf, p...) }

// record writes one case: what it was, and what the package answered.
func (w *rsAPIRecordWriter) record(c rsAPICase, res rsAPIResult) {
	w.u8(c.method)
	w.u16(c.data)
	w.u16(c.parity)
	w.u8(c.matrix)
	w.u32(c.size)
	w.u16(c.caseIdx)
	code := rsAPIErrCode(res.err)
	w.u8(byte(code))
	w.u32(res.answer)
	if res.err != nil {
		w.blob(rsAPIErrText(res.err))
	}
	w.u16(len(res.shards))
	for i, shard := range res.shards {
		w.shard(shard, res.inPlace(i))
	}
	if res.buf != nil {
		w.u8(1)
		w.blob(res.buf)
	} else {
		w.u8(0)
	}
	if res.kept != nil {
		w.u8(1)
		w.blob(res.kept)
	} else {
		w.u8(0)
	}
	w.records++
}

// shard writes the value of one shard of the list a call left behind.
func (w *rsAPIRecordWriter) shard(shard []byte, inPlace bool) {
	if shard == nil {
		w.u8(rsAPITagNil)
		return
	}
	w.u8(rsAPITagShard)
	flags := byte(0)
	if inPlace {
		flags |= rsAPIFlagInPlace
	}
	if len(shard) > rsAPIInlineLimit {
		flags |= rsAPIFlagDigest
	}
	w.u8(flags)
	w.u32(len(shard))
	w.u32(cap(shard))
	if flags&rsAPIFlagDigest != 0 {
		w.bytes(rsAPIDigest(shard))
		return
	}
	w.bytes(shard)
}

// blob writes a run of bytes that a call wrote or collected: the buffer of Split, the bytes that
// the writer of Join took, the message of an error.
func (w *rsAPIRecordWriter) blob(p []byte) {
	if len(p) <= rsAPIInlineLimit {
		w.u8(rsAPITagInline)
		w.u32(len(p))
		w.bytes(p)
		return
	}
	w.u8(rsAPITagDigest)
	w.bytes(rsAPIDigest(p))
}
