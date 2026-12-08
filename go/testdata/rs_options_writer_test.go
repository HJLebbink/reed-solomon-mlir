// The writer half of the option comparison. It runs inside a writable copy of the upstream package,
// beside a copy of go/rs_options_shared_test.go, and records what that package answers for every
// case of the shared table. The replay in go/options_replay_test.go reads the file it writes.

package reedsolomon

import (
	"bytes"
	"encoding/binary"
	"os"
	"testing"
)

// rsOptRecordWriter builds the record file in memory and counts the records it holds.
type rsOptRecordWriter struct {
	buf     []byte
	records int
}

func (w *rsOptRecordWriter) u8(v int) { w.buf = append(w.buf, byte(v)) }
func (w *rsOptRecordWriter) u16(v int) {
	w.buf = binary.LittleEndian.AppendUint16(w.buf, uint16(v))
}
func (w *rsOptRecordWriter) u32(v int) {
	w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(v))
}
func (w *rsOptRecordWriter) bytes(p []byte) { w.buf = append(w.buf, p...) }

// record writes one case: what it was, and what the package answered. A call that returned an error
// stores the length of every shard of its list and nothing else, because what the record of a refused
// call pins is the error.
func (w *rsOptRecordWriter) record(c rsOptCase, res rsOptResult) {
	w.u8(c.method)
	w.u8(c.set)
	w.u16(c.data)
	w.u16(c.parity)
	w.u32(c.size)
	w.u8(c.defect)
	code := rsOptErrCode(res.err)
	w.u8(code)
	if res.err != nil && code == rsOptErrOther {
		w.blob(rsOptErrText(res.err))
	}
	if res.err == nil && res.ok {
		w.u8(1)
	} else {
		w.u8(0)
	}
	w.u16(len(res.shards))
	for _, shard := range res.shards {
		w.shard(shard, res.err == nil)
	}
	w.records++
}

// shard writes the value of one shard of the list a call left behind.
func (w *rsOptRecordWriter) shard(shard []byte, withBytes bool) {
	if shard == nil {
		w.u8(rsOptTagNil)
		return
	}
	w.u8(rsOptTagShard)
	flags := 0
	if len(shard) == 0 {
		flags |= rsOptFlagAbsent
	}
	if withBytes && len(shard) <= rsOptInlineLimit {
		flags |= rsOptFlagBytes
	}
	w.u8(flags)
	w.u32(len(shard))
	if flags&rsOptFlagBytes != 0 {
		w.bytes(shard)
		return
	}
	if flags&rsOptFlagAbsent == 0 && withBytes {
		w.bytes(rsOptDigest(shard))
	}
}

// blob writes a run of bytes that a record carries whole, or its digest where it is longer than the
// inline limit.
func (w *rsOptRecordWriter) blob(p []byte) {
	if len(p) <= rsOptInlineLimit {
		w.u8(rsOptTagInline)
		w.u32(len(p))
		w.bytes(p)
		return
	}
	w.u8(rsOptTagDigest)
	w.bytes(rsOptDigest(p))
}

// TestWriteRSOptionsRecords records what the package answers for every case of the option table, so that
// the codec of this repository can be checked against those answers instead of against a reading of the
// documentation.
//
// The person who regenerates the records copies this file and go/rs_options_shared_test.go into a
// writable copy of the upstream package at the commit the family names. The person runs the test
// there with -args -rs-options=<path> and commits the file it wrote next to the test that replays
// it. A plain go test names no file and skips, so a normal run never rewrites one.
func TestWriteRSOptionsRecords(t *testing.T) {
	path := *rsOptOut
	if path == "" {
		t.Skip("pass -args -rs-options=<path> to write the option record file")
	}
	if i := bytes.LastIndexByte([]byte(path), '/'); i >= 0 {
		if err := os.MkdirAll(path[:i], 0o755); err != nil {
			t.Fatal(err)
		}
	}
	w := &rsOptRecordWriter{}
	w.bytes([]byte(rsOptMagic))
	perSet := make([]int, len(rsOptSets))
	perMethod := make([]int, len(rsOptMethodNames)+1)
	perErr := make(map[int]int)
	rsOptSweep(func(c rsOptCase) bool {
		res := rsOptRun(c)
		w.record(c, res)
		perSet[c.set]++
		perMethod[c.method]++
		perErr[rsOptErrCode(res.err)]++
		return true
	})
	if err := os.WriteFile(path, w.buf, 0o644); err != nil {
		t.Fatal(err)
	}
	for si := range rsOptSets {
		t.Logf("%-24s %5d records", rsOptSets[si].name, perSet[si])
	}
	for _, method := range []byte{rsOptNew, rsOptEncode, rsOptVerify, rsOptEncodeIdx, rsOptUpdate,
		rsOptReconstruct, rsOptReconstructData, rsOptReconstructSome} {
		t.Logf("%-24s %5d records", rsOptMethodNames[method-1], perMethod[method])
	}
	for _, code := range rsOptErrCodes(perErr) {
		t.Logf("%-24s %5d records", "error: "+rsOptErrName(code), perErr[code])
	}
	t.Logf("wrote %s: %d bytes, %d records", path, len(w.buf), w.records)
}
