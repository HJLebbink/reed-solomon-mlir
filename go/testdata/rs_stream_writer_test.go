// The writer half of the stream comparison. It runs inside a writable copy of the upstream package,
// beside copies of go/rs_stream_shared_test.go and go/record_shared_test.go, and records what that
// package answers for every case of the shared table. The replay in go/stream_replay_test.go reads
// the file it writes. docs/testing.md gives the commands.

package reedsolomon

import "testing"

// TestWriteRSStreamRecords records what the package answers for every case of the table, so that the
// codec of this repository can be checked against those answers instead of against a reading of the
// documentation. A plain go test names no file and skips, so a normal run never rewrites one.
func TestWriteRSStreamRecords(t *testing.T) {
	if *stxOut == "" {
		t.Skip("pass -args -rs-stream=<path> to write the stream record file")
	}
	w := &recordWriter{}
	w.bytes([]byte(stxMagic))
	stxSweep(func(c stxCase) bool {
		stxWriteRecord(w, c, stxRun(c))
		return true
	})
	w.save(t, *stxOut)
}

// stxWriteRecord writes one case: the call it was, and everything the package left behind.
func stxWriteRecord(w *recordWriter, c stxCase, res stxResult) {
	fault := stxFaultOf(res.err)
	w.u8(c.method)
	w.u16(c.data)
	w.u16(c.parity)
	w.u8(c.opt)
	w.u32(c.block)
	w.u32(c.size)
	w.u8(byte(c.caseIdx))
	w.u8(fault.kind)
	w.u8(byte(fault.code))
	w.u32(fault.stream)
	if fault.code == recordErrOther {
		w.u32(len(fault.text))
		w.bytes([]byte(fault.text))
	}
	w.u32(res.ok)

	w.u8(byte(len(res.in)))
	for _, r := range res.in {
		w.flag(r != nil)
		if r != nil {
			w.u32(r.calls)
			w.u32(r.first)
			w.u32(r.pos)
		}
	}

	w.u8(byte(len(res.out)))
	for _, out := range res.out {
		w.flag(out != nil)
		if out == nil {
			continue
		}
		w.u32(out.writes)
		w.u32(out.taken)
		payload := out.small
		if out.taken > stxInlineLimit {
			payload = out.digest.Sum(nil)
		}
		w.flag(out.taken > stxInlineLimit)
		w.u32(len(payload))
		w.bytes(payload)
	}
	w.count(stxMethodNames[c.method-1])
	w.count("options: " + stxOptNames[c.opt])
	w.count(stxFaultKindName(fault.kind) + ": " + recordErrName(stxErrs, fault.code))
}
