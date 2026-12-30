// The replay half of the stream comparison. It reads the record file that the writer in
// testdata/rs_stream_writer_test.go wrote inside a copy of the upstream package, and it compares
// every record with the answer of this package. The cases, the generator and the calls are in
// rs_stream_shared_test.go.

package reedsolomon

import (
	"bytes"
	"cmp"
	"testing"
)

// stxInStat is what one reader of a record kept back. The record keeps whether the call was handed
// a reader for the shard at all. It keeps how often the reader was called, how many bytes the first
// call asked for, and how many bytes the reader handed over. The last two pin the size of the block
// that a round reads in.
type stxInStat struct {
	present bool
	calls   int
	first   int
	bytes   int
}

// stxOutStat is what one writer of a record kept back. The record keeps whether the call was handed
// a writer for the shard at all, and how many writes the writer was offered. It keeps how many bytes
// the writer took, and what those bytes were. The record stores those bytes as themselves while they
// are few and as a SHA-256 digest when they are many.
type stxOutStat struct {
	present bool
	writes  int
	taken   int
	payload recordBytes
}

// stxRecord is one case of the file: the call it names and everything the package left behind.
type stxRecord struct {
	c     stxCase
	fault stxFault
	ok    int
	in    []stxInStat
	out   []stxOutStat
}

// stxReadRecord reads one record of the file, from where the cursor stands.
func stxReadRecord(c *recordCursor) stxRecord {
	r := stxRecord{c: stxCase{
		method:  c.u8(),
		data:    c.u16(),
		parity:  int(int16(uint16(c.u16()))),
		opt:     c.u8(),
		block:   c.u32(),
		size:    c.u32(),
		caseIdx: int(c.u8()),
	}}
	r.fault = stxFault{kind: c.u8(), code: int(c.u8()), stream: c.i32()}
	if r.fault.code == recordErrOther {
		r.fault.text = string(c.take(c.u32()))
	}
	r.ok = c.u32()

	for n := int(c.u8()); n > 0 && c.err == nil; n-- {
		stat := stxInStat{present: c.u8() != 0}
		if stat.present {
			stat.calls, stat.first, stat.bytes = c.u32(), c.u32(), c.u32()
		}
		r.in = append(r.in, stat)
	}
	for n := int(c.u8()); n > 0 && c.err == nil; n-- {
		stat := stxOutStat{present: c.u8() != 0}
		if stat.present {
			stat.writes, stat.taken = c.u32(), c.u32()
			stat.payload = recordBytes{digest: c.u8() != 0, bytes: c.take(c.u32())}
		}
		r.out = append(r.out, stat)
	}
	return r
}

// TestReplayRSStreamRecords compares the streaming encoder of this package against the answers the
// upstream package gave for the very same calls. The record holds the error and the shard index that
// the upstream package answered with, and the answer of Verify. It also holds the bytes every writer
// was handed and the sizes every reader was asked for.
func TestReplayRSStreamRecords(t *testing.T) {
	r := openRecordFile(t, cmp.Or(*stxOut, stxRecordFile), stxMagic, false)
	seen := 0
	stxSweep(func(c stxCase) bool {
		rec := stxReadRecord(r)
		if r.err != nil {
			t.Fatalf("record %d, %s: %v", seen, c.name(), r.err)
		}
		if rec.c != c {
			t.Fatalf("record %d names %+v, the table expects %+v", seen, rec.c, c)
		}
		seen++
		res := stxRun(c)
		stxCompareFault(t, c, stxFaultOf(res.err), rec.fault)
		stxCompareStreams(t, c, res, rec)
		if res.ok != rec.ok {
			t.Errorf("%s: the call answered %d, the record holds %d", c.name(), res.ok, rec.ok)
		}
		return true
	})
	r.finish(t)
	t.Logf("%d records replayed", seen)
}

// stxCompareFault reports where the error a call answered with differs from the fault of its record.
func stxCompareFault(t *testing.T, c stxCase, got, want stxFault) {
	switch {
	case got.kind != want.kind:
		t.Errorf("%s: the call answered a %s, the record holds a %s",
			c.name(), stxFaultKindName(got.kind), stxFaultKindName(want.kind))
		return
	case got.code != want.code:
		t.Errorf("%s: the call answered %v, the record holds the code %d", c.name(), got.code, want.code)
	case got.stream != want.stream:
		t.Errorf("%s: the call named shard %d, the record holds shard %d",
			c.name(), got.stream, want.stream)
	case want.code == recordErrOther && got.text != want.text:
		t.Errorf("%s: the call answered %q, the record holds %q", c.name(), got.text, want.text)
	}
}

// stxCompareStreams reports where the streams a call was handed differ from what its record kept back.
func stxCompareStreams(t *testing.T, c stxCase, res stxResult, rec stxRecord) {
	if len(res.in) != len(rec.in) || len(res.out) != len(rec.out) {
		t.Errorf("%s: the call read %d streams and wrote %d, the record holds %d and %d",
			c.name(), len(res.in), len(res.out), len(rec.in), len(rec.out))
		return
	}
	for i, r := range res.in {
		var got stxInStat
		if r != nil {
			got = stxInStat{present: true, calls: r.calls, first: r.first, bytes: r.pos}
		}
		if got != rec.in[i] {
			t.Errorf("%s: input stream %d is %+v, the record holds %+v", c.name(), i, got, rec.in[i])
		}
	}
	for i, w := range res.out {
		want := rec.out[i]
		if w == nil {
			if want.present {
				t.Errorf("%s: output stream %d is missing, the record holds one", c.name(), i)
			}
			continue
		}
		if !want.present || w.writes != want.writes || w.taken != want.taken {
			t.Errorf("%s: output stream %d took %d bytes over %d writes; the record holds %d over %d (present %t)",
				c.name(), i, w.taken, w.writes, want.taken, want.writes, want.present)
			continue
		}
		got := w.small
		if want.payload.digest {
			got = w.digest.Sum(nil)
		}
		if !bytes.Equal(got, want.payload.bytes) {
			t.Errorf("%s: output stream %d holds %x, the record holds %x", c.name(), i, got, want.payload.bytes)
		}
	}
}
