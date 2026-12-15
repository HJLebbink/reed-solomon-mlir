package reedsolomon

// The helpers that every replay of a record file shares. recordCursor reads the fields of a file
// one at a time. recordBytes holds the value of a run of bytes that a record stores whole or as a
// digest. cappedFails reports the first failures of a replay, and panicMessage answers the message
// of a call that panics.

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"testing"
)

// readRecordFile answers the bytes of the record file at path. A file that is not there skips the
// test where skipMissing is set, because a copy of the module that travels alone does not carry the
// files under testdata. Any other failure to read the file fails the test.
func readRecordFile(t *testing.T, path string, skipMissing bool) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if skipMissing && errors.Is(err, os.ErrNotExist) {
		t.Skipf("%s is not beside this copy of the module, so the replay has nothing to compare with", path)
	}
	if err != nil {
		t.Fatalf("the record file %s: %v", path, err)
	}
	return data
}

// recordCursor reads the fields of a record file one at a time, every integer low byte first. The
// first read past the end of the file, and the first call of failf, keep their error in err. Every
// later read answers a zero value and moves nothing, so a parser reads a whole record and checks err
// once.
type recordCursor struct {
	// name starts every error message, so that a failure names the file it came from.
	name string
	data []byte
	pos  int
	err  error
}

// done reports whether the cursor has read the whole file or holds an error.
func (c *recordCursor) done() bool { return c.err != nil || c.pos >= len(c.data) }

// failf keeps the error that format describes, unless the cursor already holds one.
func (c *recordCursor) failf(format string, args ...any) {
	if c.err == nil {
		c.err = fmt.Errorf(c.name+": "+format, args...)
	}
}

// take answers the next n bytes of the file. The slice shares the memory of the file. take answers
// nil when the file holds fewer than n bytes after the cursor.
func (c *recordCursor) take(n int) []byte {
	if c.err != nil {
		return nil
	}
	if n < 0 || n > len(c.data)-c.pos {
		c.failf("the file ends at %d bytes, and the field at offset %d asks for %d", len(c.data), c.pos, n)
		return nil
	}
	p := c.data[c.pos : c.pos+n]
	c.pos += n
	return p
}

func (c *recordCursor) u8() byte {
	if p := c.take(1); p != nil {
		return p[0]
	}
	return 0
}

func (c *recordCursor) u16() int {
	if p := c.take(2); p != nil {
		return int(binary.LittleEndian.Uint16(p))
	}
	return 0
}

func (c *recordCursor) u32() int {
	if p := c.take(4); p != nil {
		return int(binary.LittleEndian.Uint32(p))
	}
	return 0
}

// i32 reads a 32-bit value that the file can hold as a negative number.
func (c *recordCursor) i32() int {
	if p := c.take(4); p != nil {
		return int(int32(binary.LittleEndian.Uint32(p)))
	}
	return 0
}

func (c *recordCursor) u64() uint64 {
	if p := c.take(8); p != nil {
		return binary.LittleEndian.Uint64(p)
	}
	return 0
}

// literal reads the next len(want) bytes and fails the cursor unless they are want.
func (c *recordCursor) literal(want string) {
	if got := c.take(len(want)); got != nil && string(got) != want {
		c.failf("the file starts %q, want %q", got, want)
	}
}

// recordBytes is a run of bytes that a record stores: the bytes themselves, or their SHA-256 digest
// where digest is set.
type recordBytes struct {
	digest bool
	bytes  []byte
}

// matches reports whether got is the run of bytes that the record stores.
func (b recordBytes) matches(got []byte) bool {
	if b.digest {
		sum := sha256.Sum256(got)
		return bytes.Equal(sum[:], b.bytes)
	}
	return bytes.Equal(got, b.bytes)
}

// preview shows what the record stores, for a failure message: the head of the digest, or the head
// of the bytes.
func (b recordBytes) preview() string {
	if b.digest {
		return fmt.Sprintf("digest %x", b.bytes[:min(len(b.bytes), 8)])
	}
	return recordPreview(b.bytes)
}

// recordPreview shows the head of a run of bytes in a failure message: at most 16 bytes as hex, and
// the length of the run where it is longer.
func recordPreview(p []byte) string {
	keep := min(len(p), 16)
	if len(p) > keep {
		return fmt.Sprintf("%x.. (%d bytes)", p[:keep], len(p))
	}
	return fmt.Sprintf("%x", p)
}

// cappedFails reports the first failures of a replay and counts the rest. A wrong byte changes every
// digest that follows it, so the failures after the first few report nothing new.
type cappedFails struct {
	reported int
}

func (f *cappedFails) errorf(t *testing.T, format string, args ...any) {
	t.Helper()
	if f.reported < 12 {
		t.Errorf(format, args...)
	}
	f.reported++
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
