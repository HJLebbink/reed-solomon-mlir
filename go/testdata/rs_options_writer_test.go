// The writer half of the option comparison. It runs inside a writable copy of the upstream package,
// beside copies of go/rs_options_shared_test.go and go/record_shared_test.go, and records what that
// package answers for every case of the shared table. The replay in go/options_replay_test.go reads
// the file it writes. docs/testing.md gives the commands.

package reedsolomon

import "testing"

// TestWriteRSOptionsRecords records what the package answers for every case of the option table, so that
// the codec of this repository can be checked against those answers instead of against a reading of the
// documentation. A plain go test names no file and skips, so a normal run never rewrites one.
func TestWriteRSOptionsRecords(t *testing.T) {
	if *rsOptOut == "" {
		t.Skip("pass -args -rs-options=<path> to write the option record file")
	}
	w := &recordWriter{}
	w.bytes([]byte(rsOptMagic))
	rsOptSweep(func(c rsOptCase) bool {
		rsOptWriteRecord(w, c, rsOptRun(c))
		return true
	})
	w.save(t, *rsOptOut)
}

// rsOptWriteRecord writes one case: what it was, and what the package answered. A call that returned an
// error stores the length of every shard of its list and nothing else, because what the record of a
// refused call pins is the error.
func rsOptWriteRecord(w *recordWriter, c rsOptCase, res rsOptResult) {
	w.u8(c.method)
	w.u8(byte(c.set))
	w.u16(c.data)
	w.u16(c.parity)
	w.u32(c.size)
	w.u8(byte(c.defect))
	code := rsOptErrCode(res.err)
	w.u8(byte(code))
	if code == rsOptErrOther {
		w.blob([]byte(res.err.Error()))
	}
	w.flag(res.err == nil && res.ok)
	w.u16(len(res.shards))
	for _, shard := range res.shards {
		rsOptWriteShard(w, shard, res.err == nil)
	}
	w.count("set: " + rsOptSets[c.set].name)
	w.count(rsOptMethodNames[c.method-1])
	w.count("error: " + rsOptErrName(code))
}

// rsOptWriteShard writes the value of one shard of the list a call left behind.
func rsOptWriteShard(w *recordWriter, shard []byte, withBytes bool) {
	if shard == nil {
		w.u8(rsOptTagNil)
		return
	}
	w.u8(rsOptTagShard)
	flags := byte(0)
	if len(shard) == 0 {
		flags |= rsOptFlagAbsent
	}
	if withBytes && len(shard) <= recordInlineLimit {
		flags |= rsOptFlagBytes
	}
	w.u8(flags)
	w.u32(len(shard))
	if flags&rsOptFlagBytes != 0 {
		w.bytes(shard)
		return
	}
	if flags&rsOptFlagAbsent == 0 && withBytes {
		w.bytes(recordDigest(shard))
	}
}
