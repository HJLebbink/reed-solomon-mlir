// The writer half of the stream comparison. It runs inside a writable copy of the upstream package,
// beside a copy of go/rs_stream_shared_test.go, and records what that package answers for every
// case of the shared table. The replay in go/stream_replay_test.go reads the file it writes.

package reedsolomon

import (
	"bytes"
	"encoding/binary"
	"os"
	"testing"
)

// TestWriteRSStreamRecords records what the package answers for every case of the table, so that the
// codec of this repository can be checked against those answers instead of against a reading of the
// documentation.
//
// The person who regenerates the records copies this file and go/rs_stream_shared_test.go into a
// writable copy of the upstream package at the commit the family names. The person runs the test
// there with -args -rs-stream=<path> and commits the file it wrote next to the test that replays
// it. A plain go test names no file and skips, so a normal run never rewrites one.
func TestWriteRSStreamRecords(t *testing.T) {
	path := *stxOut
	if path == "" {
		t.Skip("pass -args -rs-stream=<path> to write the stream record file")
	}
	if i := bytes.LastIndexByte([]byte(path), '/'); i >= 0 {
		if err := os.MkdirAll(path[:i], 0o755); err != nil {
			t.Fatal(err)
		}
	}

	f := &stxFile{}
	f.bytes([]byte(stxMagic))
	perMethod := make([]int, len(stxMethodNames)+1)
	perOpt := make([]int, len(stxOptNames))
	perFault := make(map[uint64]int)
	stxSweep(func(c stxCase) bool {
		res := stxRun(c)
		fault := stxFaultOf(res.err)
		f.record(c, res, fault)
		perMethod[c.method]++
		perOpt[c.opt]++
		perFault[stxFaultKey(fault)]++
		return true
	})

	if err := os.WriteFile(path, f.buf, 0o644); err != nil {
		t.Fatal(err)
	}
	for i, name := range stxMethodNames {
		t.Logf("%-14s %5d records", name, perMethod[i+1])
	}
	for i, name := range stxOptNames {
		t.Logf("%-28s %5d records", name, perOpt[i])
	}
	for _, key := range stxFaultKeys(perFault) {
		kind, code := byte(key>>32), int(key&0xffffffff)
		t.Logf("fault %-9s code %-3d %s %5d records", stxFaultKindName(kind), code,
			stxFaultName(kind, code), perFault[key])
	}
	t.Logf("wrote %s: %d bytes, %d records", path, len(f.buf), f.records)
}

// stxFile builds the record file in memory and counts the records it holds.
type stxFile struct {
	buf     []byte
	records int
}

func (f *stxFile) u8(v byte) { f.buf = append(f.buf, v) }
func (f *stxFile) u16(v int) {
	f.buf = binary.LittleEndian.AppendUint16(f.buf, uint16(v))
}
func (f *stxFile) u32(v int) {
	f.buf = binary.LittleEndian.AppendUint32(f.buf, uint32(v))
}
func (f *stxFile) bytes(p []byte) { f.buf = append(f.buf, p...) }

// blob writes a run of bytes of a record: the message of an error the table does not name, the bytes a
// writer took, or the digest of a run too long to keep whole.
func (f *stxFile) blob(p []byte) {
	f.u32(len(p))
	f.bytes(p)
}

// record writes one case: the call it was, and everything the package left behind.
func (f *stxFile) record(c stxCase, res stxResult, fault stxFault) {
	f.u8(c.method)
	f.u16(c.data)
	f.u16(c.parity)
	f.u8(c.opt)
	f.u32(c.block)
	f.u32(c.size)
	f.u8(byte(c.caseIdx))
	f.u8(fault.kind)
	f.u8(byte(fault.code))
	f.u32(fault.stream)
	if fault.code == stxErrOther {
		f.blob([]byte(fault.text))
	}
	f.u32(res.ok)

	f.u8(byte(len(res.in)))
	for _, r := range res.in {
		if r == nil {
			f.u8(0)
			continue
		}
		f.u8(1)
		f.u32(r.calls)
		f.u32(r.first)
		f.u32(r.pos)
	}

	f.u8(byte(len(res.out)))
	for _, w := range res.out {
		if w == nil {
			f.u8(0)
			continue
		}
		f.u8(1)
		f.u32(w.writes)
		f.u32(w.taken)
		if w.taken > stxInlineLimit {
			f.u8(1)
			f.blob(w.digest.Sum(nil))
			continue
		}
		f.u8(0)
		f.blob(w.small)
	}
	f.records++
}
