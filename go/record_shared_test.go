// The record tests compare this package with upstream. Each file *_shared_test.go makes a fixed list of calls. A copy
// of the file in upstream wrote down the answers there. Here, the test compares its own answers with them.
//
// These files therefore compile in both packages. They use only names that both have, and define none that upstream
// has. docs/testing.md lists them and describes how to write a record again.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"hash/fnv"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// splitmix is splitmix64. It makes the inputs, so that a record holds only answers.
type splitmix struct{ state uint64 }

func (r *splitmix) next() uint64 {
	r.state += 0x9E3779B97F4A7C15
	z := r.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (r *splitmix) fill(p []byte) {
	var word [8]byte
	for len(p) > 0 {
		binary.LittleEndian.PutUint64(word[:], r.next())
		p = p[copy(p, word[:]):]
	}
}

// distinct returns count different numbers below total.
func (r *splitmix) distinct(count, total int) []int {
	out := make([]int, 0, count)
	for len(out) < count {
		if v := int(r.next() % uint64(total)); !slices.Contains(out, v) {
			out = append(out, v)
		}
	}
	return out
}

// drawBytes returns n random bytes that seed fixes.
func drawBytes(seed uint64, n int) []byte {
	out := make([]byte, n)
	(&splitmix{state: seed}).fill(out)
	return out
}

// recordSeed turns a description of an input into a seed.
func recordSeed(label []byte) uint64 {
	h := fnv.New64a()
	h.Write(label)
	return h.Sum64()
}

func allTrue(n int) []bool { return slices.Repeat([]bool{true}, n) }

// recordErrs numbers the errors of both packages for the records.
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

// recordErrOther stands for any other error. The record then holds its text.
const recordErrOther = 255

// recordErrCode uses errors.Is, so it finds the error inside of a longer one.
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

func recordErrName(table []error, code int) string {
	switch {
	case code == 0:
		return "no error"
	case code < len(table):
		return table[code].Error()
	}
	return "an error the table does not name"
}

func errMessage(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// panicMessage returns what f panics with, or an empty string.
func panicMessage(f func()) (msg string) {
	defer func() {
		if r := recover(); r != nil {
			msg = fmt.Sprint(r)
		}
	}()
	f()
	return ""
}

// recordInlineLimit is the longest answer that a record holds in full. Of a longer one it holds a digest.
const recordInlineLimit = 512

const (
	recordTagInline byte = iota
	recordTagDigest
)

func recordDigest(p []byte) []byte {
	sum := sha256.Sum256(p)
	return sum[:]
}

// recordWriter makes a record that the Rust tests read too. All numbers are little endian.
type recordWriter struct {
	buf    []byte
	counts map[string]int
	marks  []recordMark
}

type recordMark struct {
	at   int
	name string
}

// begin starts the record of a call. name appears in a failure.
func (w *recordWriter) begin(name string) {
	w.marks = append(w.marks, recordMark{at: len(w.buf), name: name})
}

// finish writes the record to out, or without out compares it with the committed file.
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

func (w *recordWriter) flag(v bool) {
	if v {
		w.u8(1)
		return
	}
	w.u8(0)
}

func (w *recordWriter) text(s string) {
	w.u16(len(s))
	w.bytes([]byte(s))
}

// blob writes an answer in full or as a digest, with a tag that says which.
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

func (w *recordWriter) count(name string) {
	if w.counts == nil {
		w.counts = map[string]int{}
	}
	w.counts[name]++
}

// save also logs the digest of the file, to compare it with a file on another machine.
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

var recordsOut = flag.String("records", "", "the directory to write the record files into")

// recordCalls makes a record that only the Go tests use: 8 bytes of a digest per call.
type recordCalls struct {
	hashes []byte
	names  []string
}

// add takes everything that a caller can see of one call.
func (r *recordCalls) add(name string, err error, shards [][]byte, rest ...any) {
	h := sha256.New()
	fmt.Fprintf(h, "%T %v %d %v %d", err, err, recordErrCode(recordErrs, err), rest, len(shards))
	for _, shard := range shards {
		fmt.Fprint(h, " ", shard == nil, len(shard), " ")
		h.Write(shard)
	}
	r.hashes = append(r.hashes, h.Sum(nil)[:8]...)
	r.names = append(r.names, name)
}

// finish writes the record, or compares it with the committed file.
func (r *recordCalls) finish(t *testing.T, file string) {
	t.Helper()
	if *recordsOut != "" {
		if err := os.WriteFile(filepath.Join(*recordsOut, file), r.hashes, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(filepath.Join("testdata", file))
	if err != nil || len(want) != len(r.hashes) {
		t.Fatalf("%s holds %d bytes for %d calls: %v", file, len(want), len(r.names), err)
	}
	for i, name := range r.names {
		if !bytes.Equal(r.hashes[8*i:][:8], want[8*i:][:8]) {
			t.Fatalf("%s: %s answers otherwise than upstream", file, name)
		}
	}
}
