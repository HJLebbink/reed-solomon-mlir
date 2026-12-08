package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// This file writes the record file that the tests of the Go package of the kernels repository
// replay: testdata/lowlevel/records.bin there. It sits under testdata, where the go command builds
// nothing, so a run copies it into a writable copy of the reference package and runs it there:
//
//	cp lowlevel_records_test.go <copy>/lowlevel_records_test.go
//	cd <copy> && go test -run TestWriteLowLevelRecords -count=1 -v . -args -lowlevel-records=<path>
//
// The file states what the low level calls answer: the bytes GalMulSlice and GalMulSliceXor write
// for every coefficient and every input length, what Inv returns for every element, and the
// message every call of a short out panics with. A case starts with an out that is longer than its
// in and filled with pseudo-random bytes, so that a record also states which bytes of out past
// len(in) a call left alone.
//
// The bytes a call read do not sit in the file. lowLevelRecordFill fills in and out the same way
// in this writer and in the replay test, so the file carries only the expected answer of a case,
// and that answer as a digest: the bytes of the big inputs would make the file many times bigger
// than it is now.
//
// The layout, with every integer 4 bytes long and written low byte first:
//
//	"RSLLEAD1"                       the magic
//	u32 kinds                        the count of call kinds: 2
//	u32 coefs                        the count of coefficients per kind: 256
//	u32 lengths, lengths x u32       the input lengths of a case, in bytes
//	u32 tail                         the bytes of out past len(in)
//	u32 fine                         the bytes kept of a per-case digest: 3
//
// Then, for every kind and every coefficient, the per-case digests of that pair:
//
//	lengths x (fine x byte)          the low bytes of SHA-256 of the out of one case
//	32 x byte                        SHA-256 of the whole out of every case of the pair
//
// Then the same calls repeated on a LowLevel that holds options, which state the matrix and the
// goroutine count of an encoder and nothing that these calls read:
//
//	u32 optCoefs, optCoefs x u32     the coefficients the option pass covers
//	kinds x optCoefs x 32 x byte     SHA-256 of the whole out of every case of the pair
//
// Then the cases whose answer the file holds as bytes instead of as a digest, which are the
// coefficients and the lengths a reader wants to see spelled out:
//
//	u32 corners
//	corners x (u32 kind, u32 coef, u32 inLen, u32 outLen, outLen x byte)
//
// Then the inverse of every element and the panics:
//
//	256 x byte                       Inv of every element
//	u32 panics
//	panics x (u32 kind, u32 coef, u32 inLen, u32 outLen, u32 msgLen, msgLen x byte)

// lowLevelRecordOut is the path of the record file to write. A plain go test leaves it empty and
// skips the test, so no normal run rewrites a file.
var lowLevelRecordOut = flag.String("lowlevel-records", "",
	"the path of the low level record file to write")

// The magic of the file, the width of a per-case digest, the count of bytes of out past len(in),
// and the two call kinds.
const (
	lowLevelRecordMagic   = "RSLLEAD1"
	lowLevelRecordFine    = 3
	lowLevelRecordTail    = 61
	lowLevelRecordMul     = 0
	lowLevelRecordXor     = 1
	lowLevelRecordKinds   = 2
	lowLevelRecordPattern = 7
)

// The coefficients and the input lengths of the cases whose answer the file holds as bytes.
var (
	lowLevelRecordCornerCoefs = []int{0, 1, 2, 255}
	lowLevelRecordCornerLens  = []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 33, 64, 65, 128, 129, 130}
)

// The coefficients of the option pass, which covers the two ends of the field and the values whose
// binary form is not a run of ones.
var lowLevelRecordOptCoefs = []int{0, 1, 2, 3, 4, 5, 16, 32, 63, 64, 127, 128, 171, 200, 254, 255}

// The short out of a panic case: every pair names the length of in and the length of out.
var lowLevelRecordPanics = []struct{ inLen, outLen int }{
	{1, 0}, {3, 2}, {8, 7}, {64, 63}, {130, 129}, {131, 130},
	{255, 1}, {2048, 0}, {4096, 4095}, {4096, 2048}, {4096, 0}, {1, 0},
}

// lowLevelRecordLengths are the input lengths of a case: every length below the first size that
// the kernels of the reference package cut into blocks, and one length above it.
func lowLevelRecordLengths() []int {
	l := make([]int, 0, 132)
	for n := 0; n <= 130; n++ {
		l = append(l, n)
	}
	return append(l, 4096)
}

// lowLevelRecordOptions are the options of the second pass. They name the matrix of an encoder and
// the goroutine count a coding call may use, which the low level calls read in no case.
func lowLevelRecordOptions() []Option {
	return []Option{WithMaxGoroutines(3), WithCauchyMatrix(), WithAutoGoroutines(65536)}
}

// TestWriteLowLevelRecords writes the record file named by the flag -lowlevel-records, and only
// when that flag holds a path. The replay test of the Go package of the kernels repository reads
// that file and must answer every case with the same bytes.
//
// The invariant the test guards: an option that does not apply to a low level call changes nothing
// it writes, so every case of the option pass must answer with the bytes of the same case of the
// plain pass, and the coarse digest of a pair of the option pass must equal that of the plain pass.
func TestWriteLowLevelRecords(t *testing.T) {
	if *lowLevelRecordOut == "" {
		t.Skip("pass -args -lowlevel-records=<path> to write the record file")
	}
	lengths := lowLevelRecordLengths()
	var plain, opts LowLevel
	opts.WithOptions(lowLevelRecordOptions()...)

	var b lowLevelRecordBuf
	b.raw([]byte(lowLevelRecordMagic))
	b.u32(lowLevelRecordKinds)
	b.u32(256)
	b.u32(len(lengths))
	for _, n := range lengths {
		b.u32(n)
	}
	b.u32(lowLevelRecordTail)
	b.u32(lowLevelRecordFine)

	// The plain pass: the per-case digest of every answer, and the digest of the whole answers of
	// one kind and coefficient.
	cases := 0
	coarse := make([][]byte, 0, lowLevelRecordKinds*256)
	for kind := 0; kind < lowLevelRecordKinds; kind++ {
		for c := 0; c < 256; c++ {
			h := sha256.New()
			for _, n := range lengths {
				got := lowLevelRecordCase(&plain, kind, c, n)
				sum := sha256.Sum256(got)
				b.raw(sum[:lowLevelRecordFine])
				h.Write(got)
				cases++
			}
			one := h.Sum(nil)
			b.raw(one)
			coarse = append(coarse, one)
		}
	}

	// The option pass over the same cases, which must answer with the same bytes.
	optCases := 0
	b.u32(len(lowLevelRecordOptCoefs))
	for _, c := range lowLevelRecordOptCoefs {
		b.u32(c)
	}
	for kind := 0; kind < lowLevelRecordKinds; kind++ {
		for _, c := range lowLevelRecordOptCoefs {
			h := sha256.New()
			for _, n := range lengths {
				h.Write(lowLevelRecordCase(&opts, kind, c, n))
				optCases++
			}
			one := h.Sum(nil)
			if want := coarse[kind*256+c]; !bytes.Equal(one, want) {
				t.Errorf("kind %d, coefficient %d: the options changed the bytes the calls wrote", kind, c)
			}
			b.raw(one)
		}
	}

	// The corner cases, whose answer the file holds as bytes.
	corners := 0
	b.u32(len(lowLevelRecordCornerCoefs) * len(lowLevelRecordCornerLens) * lowLevelRecordKinds)
	for kind := 0; kind < lowLevelRecordKinds; kind++ {
		for _, c := range lowLevelRecordCornerCoefs {
			for _, n := range lowLevelRecordCornerLens {
				got := lowLevelRecordCase(&plain, kind, c, n)
				b.u32(kind)
				b.u32(c)
				b.u32(n)
				b.u32(len(got))
				b.raw(got)
				corners++
			}
		}
	}

	// The inverse of every element.
	var inv [256]byte
	for e := range inv {
		inv[e] = Inv(byte(e))
	}
	b.raw(inv[:])

	// The message every short out raises.
	b.u32(len(lowLevelRecordPanics) * lowLevelRecordKinds)
	for kind := 0; kind < lowLevelRecordKinds; kind++ {
		for _, p := range lowLevelRecordPanics {
			msg := lowLevelRecordPanic(&plain, kind, 3, p.inLen, p.outLen)
			if msg == "" {
				t.Errorf("kind %d: a call of len(out)=%d and len(in)=%d did not panic",
					kind, p.outLen, p.inLen)
			}
			b.u32(kind)
			b.u32(3)
			b.u32(p.inLen)
			b.u32(p.outLen)
			b.u32(len(msg))
			b.raw([]byte(msg))
		}
	}

	path := filepath.FromSlash(*lowLevelRecordOut)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b.b, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("magic %s, kinds %d, coefficients 256, input lengths %d",
		lowLevelRecordMagic, lowLevelRecordKinds, len(lengths))
	t.Logf("digest records %d, option records %d, byte records %d, inverse records %d, panic records %d",
		cases, optCases, corners, len(inv), len(lowLevelRecordPanics)*lowLevelRecordKinds)
	t.Logf("%s: %d bytes", path, len(b.b))
	// The digest of the whole file, so that a run on a machine that keeps no copy of the file can
	// still say what it wrote.
	t.Logf("sha256 %x", sha256.Sum256(b.b))
}

// lowLevelRecordCase returns the bytes out holds after the call of kind with coefficient c over an
// in of n bytes. The out of the case is longer than its in and holds pseudo-random bytes before
// the call.
func lowLevelRecordCase(l *LowLevel, kind, c, n int) []byte {
	in := make([]byte, n)
	lowLevelRecordFill(in, kind, c, n)
	out := make([]byte, n+lowLevelRecordTail)
	lowLevelRecordFill(out, lowLevelRecordPattern, c, n)
	lowLevelRecordCall(l, kind, byte(c), in, out)
	return out
}

// lowLevelRecordCall runs the low level call of kind.
func lowLevelRecordCall(l *LowLevel, kind int, c byte, in, out []byte) {
	if kind == lowLevelRecordMul {
		l.GalMulSlice(c, in, out)
		return
	}
	l.GalMulSliceXor(c, in, out)
}

// lowLevelRecordPanic returns the message of the panic that the call of kind raises with an in of
// inLen bytes and an out of outLen bytes, or an empty string where the call returned.
func lowLevelRecordPanic(l *LowLevel, kind, c, inLen, outLen int) (msg string) {
	in := make([]byte, inLen)
	lowLevelRecordFill(in, kind, c, inLen)
	out := make([]byte, outLen)
	lowLevelRecordFill(out, lowLevelRecordPattern, c, inLen)
	defer func() {
		if r := recover(); r != nil {
			msg = fmt.Sprint(r)
		}
	}()
	lowLevelRecordCall(l, kind, byte(c), in, out)
	return ""
}

// lowLevelRecordFill fills dst with the pseudo-random bytes of the case named by kind, c and n,
// one SHA-256 block per 32 bytes of dst. The writer of the record file and its replay test fill
// the same way, which is why the file carries no input bytes.
func lowLevelRecordFill(dst []byte, kind, c, n int) {
	var blk [20]byte
	binary.LittleEndian.PutUint32(blk[0:], uint32(kind))
	binary.LittleEndian.PutUint32(blk[4:], uint32(c))
	binary.LittleEndian.PutUint32(blk[8:], uint32(n))
	for block := 0; len(dst) > 0; block++ {
		binary.LittleEndian.PutUint32(blk[16:], uint32(block))
		sum := sha256.Sum256(blk[:])
		dst = dst[copy(dst, sum[:]):]
	}
}

// lowLevelRecordBuf builds the record file: it appends the integers of the layout low byte first.
type lowLevelRecordBuf struct {
	b []byte
}

func (w *lowLevelRecordBuf) u32(v int) {
	var t [4]byte
	binary.LittleEndian.PutUint32(t[:], uint32(v))
	w.b = append(w.b, t[:]...)
}

func (w *lowLevelRecordBuf) raw(p []byte) {
	w.b = append(w.b, p...)
}
