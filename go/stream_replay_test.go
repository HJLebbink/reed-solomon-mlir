// The replay half of the stream comparison. It reads the record file that the writer in
// testdata/rs_stream_writer_test.go wrote inside a copy of the upstream package, and it compares
// every record with the answer of this package. The cases, the generator and the calls are in
// rs_stream_shared_test.go.

package reedsolomon

import (
	"bytes"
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
	digest  bool
	payload []byte
}

// stxRecord is one case of the file: the call it names and everything the package left behind.
type stxRecord struct {
	c     stxCase
	fault stxFault
	ok    int
	in    []stxInStat
	out   []stxOutStat
}

// stxReadBlob reads a run of bytes of a record: the length of it and the bytes behind that length.
func stxReadBlob(c *recordCursor) []byte {
	return c.take(c.u32())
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
	if r.fault.code == stxErrOther {
		r.fault.text = string(stxReadBlob(c))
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
			stat.digest = c.u8() != 0
			stat.payload = stxReadBlob(c)
		}
		r.out = append(r.out, stat)
	}
	return r
}

// stxParseRecords reads every record of the record file at path and checks that the file held nothing
// behind the last one.
func stxParseRecords(path string, data []byte) ([]stxRecord, error) {
	c := &recordCursor{name: path, data: data}
	c.literal(stxMagic)
	var records []stxRecord
	for !c.done() {
		records = append(records, stxReadRecord(c))
	}
	return records, c.err
}

// TestReplayRSStreamRecords compares the streaming encoder of this package against the answers the
// upstream package gave for the very same calls. The record holds the error and the shard index that
// the upstream package answered with, and the answer of Verify. It also holds the bytes every writer
// was handed and the sizes every reader was asked for.
func TestReplayRSStreamRecords(t *testing.T) {
	path := *stxOut
	if path == "" {
		path = stxRecordFile
	}
	records, err := stxParseRecords(path, readRecordFile(t, path, false))
	if err != nil {
		t.Fatal(err)
	}

	seen := 0
	perMethod := make([]int, len(stxMethodNames)+1)
	perOpt := make([]int, len(stxOptNames))
	perFault := make(map[uint64]int)
	stxSweep(func(c stxCase) bool {
		if seen >= len(records) {
			t.Fatalf("the table replayed %d cases and the file holds %d records: %s has no record",
				seen, len(records), c.name())
			return false
		}
		rec := records[seen]
		seen++
		if rec.c != c {
			t.Fatalf("record %d names %+v, the table expects %+v", seen-1, rec.c, c)
		}
		res := stxRun(c)
		perMethod[c.method]++
		perOpt[c.opt]++
		fault := stxFaultOf(res.err)
		perFault[stxFaultKey(fault)]++
		stxCompareFault(t, c, fault, rec.fault)
		stxCompareStreams(t, c, res, rec)
		if res.ok != rec.ok {
			t.Errorf("%s: the call answered %d, the record holds %d", c.name(), res.ok, rec.ok)
		}
		return true
	})

	if seen != len(records) {
		t.Errorf("the file holds %d records and the table replayed %d cases of them", len(records), seen)
	}
	t.Logf("replayed %d records of %s", seen, path)
	for i, name := range stxMethodNames {
		t.Logf("%-14s %5d records", name, perMethod[i+1])
	}
	for i, name := range stxOptNames {
		t.Logf("%-28s %5d records", name, perOpt[i])
	}
	for _, key := range stxFaultKeys(perFault) {
		kind, code := byte(key>>32), int(key&0xffffffff)
		t.Logf("fault %-9s code %-3d %-46s %5d records", stxFaultKindName(kind), code,
			stxFaultName(kind, code), perFault[key])
	}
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
	case want.code == stxErrOther && got.text != want.text:
		t.Errorf("%s: the call answered %q, the record holds %q", c.name(), got.text, want.text)
	}
}

// stxCompareStreams reports where the streams a call was handed differ from what its record kept back.
func stxCompareStreams(t *testing.T, c stxCase, res stxResult, rec stxRecord) {
	if len(res.in) != len(rec.in) {
		t.Errorf("%s: the call read %d streams, the record holds %d", c.name(), len(res.in), len(rec.in))
	} else {
		for i, got := range res.in {
			want := rec.in[i]
			if got == nil || !want.present {
				if got != nil || want.present {
					t.Errorf("%s: stream %d of the call is %s, the record holds %s",
						c.name(), i, stxPresent(got != nil), stxPresent(want.present))
				}
				continue
			}
			if got.calls != want.calls || got.first != want.first || got.pos != want.bytes {
				t.Errorf("%s: stream %d was called %d times, first for %d bytes, took %d; the record holds %d, %d, %d",
					c.name(), i, got.calls, got.first, got.pos, want.calls, want.first, want.bytes)
			}
		}
	}
	if len(res.out) != len(rec.out) {
		t.Errorf("%s: the call wrote %d streams, the record holds %d", c.name(), len(res.out), len(rec.out))
	} else {
		for i, got := range res.out {
			want := rec.out[i]
			if got == nil || !want.present {
				if got != nil || want.present {
					t.Errorf("%s: stream %d of the call is %s, the record holds %s",
						c.name(), i, stxPresent(got != nil), stxPresent(want.present))
				}
				continue
			}
			if got.writes != want.writes || got.taken != want.taken {
				t.Errorf("%s: stream %d took %d bytes over %d writes; the record holds %d over %d",
					c.name(), i, got.taken, got.writes, want.taken, want.writes)
				continue
			}
			if want.digest {
				if sum := got.digest.Sum(nil); !bytes.Equal(sum, want.payload) {
					t.Errorf("%s: stream %d holds the digest %x, the record holds %x",
						c.name(), i, sum, want.payload)
				}
				continue
			}
			if !bytes.Equal(got.small, want.payload) {
				t.Errorf("%s: stream %d took %x, the record holds %x", c.name(), i, got.small, want.payload)
			}
		}
	}
}

// stxPresent names whether a stream of a record was there at all, for a failure message.
func stxPresent(present bool) string {
	if present {
		return "a stream"
	}
	return "no stream"
}
