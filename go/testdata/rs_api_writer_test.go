// The writer half of the API comparison. It runs inside a writable copy of the upstream package,
// beside copies of go/rs_api_shared_test.go and go/record_shared_test.go, and records what that
// package answers for every case of the shared table. The replay in go/api_replay_test.go reads the
// file it writes. docs/testing.md gives the commands.

package reedsolomon

import "testing"

// TestWriteRSAPIRecords records what the package answers for every case of the table, so that the
// codec of this repository can be checked against those answers instead of against a reading of the
// documentation. A plain go test names no file and skips, so a normal run never rewrites one.
func TestWriteRSAPIRecords(t *testing.T) {
	if *rsAPIOut == "" {
		t.Skip("pass -args -rs-api=<path> to write the API record file")
	}
	w := &recordWriter{}
	w.bytes([]byte(rsAPIMagic))
	rsAPISweep(func(c rsAPICase) bool {
		rsAPIWriteRecord(w, c, rsAPIRun(c))
		return true
	})
	w.save(t, *rsAPIOut)
}

// rsAPIWriteRecord writes one case: what it was, and what the package answered.
func rsAPIWriteRecord(w *recordWriter, c rsAPICase, res rsAPIResult) {
	w.u8(c.method)
	w.u16(c.data)
	w.u16(c.parity)
	w.u8(c.matrix)
	w.u32(c.size)
	w.u16(c.caseIdx)
	code := recordErrCode(recordErrs, res.err)
	w.u8(byte(code))
	w.u32(res.answer)
	if res.err != nil {
		w.blob([]byte(res.err.Error()))
	}
	w.u16(len(res.shards))
	for i, shard := range res.shards {
		rsAPIWriteShard(w, shard, res.inPlace(i))
	}
	for _, run := range [][]byte{res.buf, res.kept} {
		w.flag(run != nil)
		if run != nil {
			w.blob(run)
		}
	}
	w.count(rsAPIMethodNames[c.method-1])
	w.count("error: " + recordErrName(recordErrs, code))
}

// rsAPIWriteShard writes the value of one shard of the list a call left behind.
func rsAPIWriteShard(w *recordWriter, shard []byte, inPlace bool) {
	if shard == nil {
		w.u8(rsAPITagNil)
		return
	}
	w.u8(rsAPITagShard)
	flags := byte(0)
	if inPlace {
		flags |= rsAPIFlagInPlace
	}
	if len(shard) > recordInlineLimit {
		flags |= rsAPIFlagDigest
	}
	w.u8(flags)
	w.u32(len(shard))
	w.u32(cap(shard))
	if flags&rsAPIFlagDigest != 0 {
		w.bytes(recordDigest(shard))
		return
	}
	w.bytes(shard)
}
