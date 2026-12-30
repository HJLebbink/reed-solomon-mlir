package reedsolomon

// The helpers that every replay of a record file shares. recordCursor reads the fields of a file
// one at a time. recordBytes holds the value of a run of bytes that a record stores whole or as a
// digest. cappedFails reports the first failures of a replay.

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

// openRecordFile answers a cursor behind the header of the record file at path. The file has to start
// with header, which is the magic of the format and, for one format, the tables behind it.
func openRecordFile(t *testing.T, path, header string, skipMissing bool) *recordCursor {
	t.Helper()
	c := &recordCursor{name: path, data: readRecordFile(t, path, skipMissing)}
	if got := string(c.take(len(header))); c.err == nil && got != header {
		c.failf("the file starts %.16q and does not hold the header of %.16q", got, header)
	}
	if c.err != nil {
		t.Fatal(c.err)
	}
	return c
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

// finish fails the test where the file is shorter than the records that the test read, or longer.
func (c *recordCursor) finish(t *testing.T) {
	t.Helper()
	if c.err != nil {
		t.Fatal(c.err)
	}
	if c.pos != len(c.data) {
		t.Errorf("%s: %d bytes of records were never replayed", c.name, len(c.data)-c.pos)
	}
}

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

// text reads a message that the file stores behind its 16-bit length.
func (c *recordCursor) text() string { return string(c.take(c.u16())) }

// digest reads a SHA-256 digest.
func (c *recordCursor) digest() []byte { return c.take(sha256.Size) }

// blob reads a tagged run of bytes, as recordWriter.blob writes it.
func (c *recordCursor) blob() recordBytes {
	switch tag := c.u8(); tag {
	case recordTagInline:
		n := c.u32()
		if n > recordInlineLimit {
			c.failf("offset %d: a run of %d bytes is stored as bytes, above the limit of %d",
				c.pos, n, recordInlineLimit)
		}
		return recordBytes{bytes: c.take(n)}
	case recordTagDigest:
		return recordBytes{digest: true, bytes: c.digest()}
	default:
		c.failf("offset %d: unknown blob tag %d", c.pos-1, tag)
		return recordBytes{}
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
		return bytes.Equal(recordDigest(got), b.bytes)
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
