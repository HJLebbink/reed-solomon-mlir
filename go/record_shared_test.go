// The helpers of the record files. A file *_shared_test.go makes a fixed set of calls and writes down what the package
// answers. A normal test run compares the answers with the committed record file. A run inside a copy of upstream
// writes that file. Every such file therefore uses only names that both packages define, and names that upstream does
// not use. docs/testing.md lists the files and says how to write one again.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/fnv"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// splitmix is splitmix64, the generator that draws the input bytes of the records. A record file
// holds no input, because every run draws the same bytes from the same seed.
type splitmix struct{ state uint64 }

func (r *splitmix) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// fill writes the drawn words over p, eight bytes per draw, from the low byte of a word up.
func (r *splitmix) fill(p []byte) {
	var word [8]byte
	for len(p) > 0 {
		binary.LittleEndian.PutUint64(word[:], r.next())
		p = p[copy(p, word[:]):]
	}
}

// distinct draws count different numbers below total, which are the lost shards of a block.
func (r *splitmix) distinct(count, total int) []int {
	out := make([]int, 0, count)
	for len(out) < count {
		if v := int(r.next() % uint64(total)); !slices.Contains(out, v) {
			out = append(out, v)
		}
	}
	return out
}

// drawBytes draws the n bytes of the stream that seed names.
func drawBytes(seed uint64, n int) []byte {
	out := make([]byte, n)
	(&splitmix{state: seed}).fill(out)
	return out
}

// recordSeed folds the label of a stream into its seed. A label holds the coordinates of the stream:
// the case, the role of the bytes in the call, and the index of the shard.
func recordSeed(label []byte) uint64 {
	h := fnv.New64a()
	h.Write(label)
	return h.Sum64()
}

// allTrue is a list of n answers of true, such as the required list that asks for every shard.
func allTrue(n int) []bool { return slices.Repeat([]bool{true}, n) }

// recordErrs is the error table of the record files. A record stores the index of an error.
// errors.Is finds it, so a joined error is found by its sentinel. Index 0 is no error.
var recordErrs = []error{
	nil,
	ErrTooFewShards,
	ErrShardNoData,
	ErrShardSize,
	ErrInvalidShardSize,
	ErrInvShardNum,
	ErrMaxShardNum,
	ErrNotSupported,
	ErrInvalidInput,
	ErrShortData,
	ErrReconstructRequired,
	ErrReconstructMismatch,
	ErrInvShardCombo,
}

// recordErrOther is the code of an error that a table does not name. The record then carries the
// message of that error.
const recordErrOther = 255

// recordErrCode is the code of err: its index in table, or recordErrOther.
func recordErrCode(table []error, err error) int {
	if err == nil {
		return 0
	}
	code := slices.IndexFunc(table, func(want error) bool { return want != nil && errors.Is(err, want) })
	if code < 0 {
		return recordErrOther
	}
	return code
}

// recordErrName names an error code for a report and for a failure message.
func recordErrName(table []error, code int) string {
	switch {
	case code == 0:
		return "no error"
	case code < len(table):
		return table[code].Error()
	}
	return "an error the table does not name"
}

// errMessage is the message of err, or the empty string where the call answered without an error.
func errMessage(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// panicMessage runs f and answers the message of the panic that f raises, or the empty string where f
// returns.
func panicMessage(f func()) (msg string) {
	defer func() {
		if r := recover(); r != nil {
			msg = fmt.Sprint(r)
		}
	}()
	f()
	return ""
}

// recordInlineLimit is the longest run of bytes that a file stores whole. A longer run is stored as
// its SHA-256 digest, which keeps the committed file small.
const recordInlineLimit = 512

// The tags of a blob, which is a run of bytes that a file stores whole or as its digest.
const (
	recordTagInline byte = iota
	recordTagDigest
)

// recordDigest is the SHA-256 digest of p.
func recordDigest(p []byte) []byte {
	sum := sha256.Sum256(p)
	return sum[:]
}

// recordWriter builds a record file in memory, every integer low byte first. counts holds the number
// of records per name, for the report of the run.
type recordWriter struct {
	buf    []byte
	counts map[string]int
	marks  []recordMark
}

// recordMark is where a record starts and the case it holds.
type recordMark struct {
	at   int
	name string
}

// begin starts the record of the case that name says.
func (w *recordWriter) begin(name string) {
	w.marks = append(w.marks, recordMark{at: len(w.buf), name: name})
}

// finish saves the records to out where the run names it, which is how a copy of upstream writes a record file. Every
// other run compares them with the committed file, and names the first record that differs.
func (w *recordWriter) finish(t *testing.T, out, committed string) {
	t.Helper()
	if out != "" {
		w.save(t, out)
		return
	}
	want, err := os.ReadFile(filepath.FromSlash(committed))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(w.buf, want) {
		t.Logf("%d records match %s", len(w.marks), committed)
		return
	}
	at := 0
	for at < min(len(want), len(w.buf)) && want[at] == w.buf[at] {
		at++
	}
	first := recordMark{name: "the header"}
	for _, m := range w.marks {
		if m.at <= at {
			first = m
		}
	}
	t.Fatalf("%s: the record of %s differs from byte %d on: this package answers %.32x, the file holds %.32x",
		committed, first.name, at-first.at, w.buf[at:], want[at:])
}

func (w *recordWriter) u8(v byte)      { w.buf = append(w.buf, v) }
func (w *recordWriter) u16(v int)      { w.buf = binary.LittleEndian.AppendUint16(w.buf, uint16(v)) }
func (w *recordWriter) u32(v int)      { w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(v)) }
func (w *recordWriter) u64(v uint64)   { w.buf = binary.LittleEndian.AppendUint64(w.buf, v) }
func (w *recordWriter) bytes(p []byte) { w.buf = append(w.buf, p...) }

// flag writes a yes or a no as the byte 1 or 0.
func (w *recordWriter) flag(v bool) {
	if v {
		w.u8(1)
		return
	}
	w.u8(0)
}

// text writes a message behind its 16-bit length.
func (w *recordWriter) text(s string) {
	w.u16(len(s))
	w.bytes([]byte(s))
}

// blob writes a tagged run of bytes: the length and the bytes, or the digest of a long run.
func (w *recordWriter) blob(p []byte) {
	if len(p) <= recordInlineLimit {
		w.u8(recordTagInline)
		w.u32(len(p))
		w.bytes(p)
		return
	}
	w.u8(recordTagDigest)
	w.bytes(recordDigest(p))
}

// count adds one record under name to the report.
func (w *recordWriter) count(name string) {
	if w.counts == nil {
		w.counts = map[string]int{}
	}
	w.counts[name]++
}

// save writes the file to path and logs what it holds. The digest identifies the file on a machine
// that has no copy to compare with.
func (w *recordWriter) save(t *testing.T, path string) {
	t.Helper()
	path = filepath.FromSlash(path)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, w.buf, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, name := range slices.Sorted(maps.Keys(w.counts)) {
		t.Logf("%-60s %6d records", name, w.counts[name])
	}
	t.Logf("wrote %s: %d bytes, sha256 %x", path, len(w.buf), sha256.Sum256(w.buf))
}
