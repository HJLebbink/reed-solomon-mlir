// The records of GalMulSlice, GalMulSliceXor and Inv. record_shared_test.go says how this file runs.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"testing"
)

// refMagic starts the record file, so that a reader can tell it from any other file.
const refMagic = "RSLLEAD1"

// The call kinds of the file, the count of them, and the fill kind of the bytes a case leaves in out.
const (
	refKindMul = 0
	refKindXor = 1
	refKinds   = 2
	refPattern = 7
)

// refOptions are the options of the second pass over the cases. They name the matrix of an encoder and
// the goroutine count a coding call may use, which the low level calls read in no case.
func refOptions() []Option {
	return []Option{WithMaxGoroutines(3), WithCauchyMatrix(), WithAutoGoroutines(65536)}
}

// refCase returns the bytes out holds after the call of kind with coefficient c over an in of n
// bytes. The out of the case is longer than its in by tail bytes and holds pseudo-random bytes
// before the call.
func refCase(l *LowLevel, kind, c, n, tail int) []byte {
	in := make([]byte, n)
	refFill(in, kind, c, n)
	out := make([]byte, n+tail)
	refFill(out, refPattern, c, n)
	refCall(l, kind, byte(c), in, out)
	return out
}

// refCall runs the low level call of kind.
func refCall(l *LowLevel, kind int, c byte, in, out []byte) {
	if kind == refKindMul {
		l.GalMulSlice(c, in, out)
		return
	}
	l.GalMulSliceXor(c, in, out)
}

// refCallPanic runs the low level call of kind and returns the message of the panic that it raises,
// or an empty string where the call returned.
func refCallPanic(l *LowLevel, kind int, c byte, in, out []byte) string {
	return panicMessage(func() { refCall(l, kind, c, in, out) })
}

// refPanic returns the message of the panic that the call of kind raises with an in of inLen bytes
// and an out of outLen bytes.
func refPanic(l *LowLevel, kind, c, inLen, outLen int) string {
	in := make([]byte, inLen)
	refFill(in, kind, c, inLen)
	out := make([]byte, outLen)
	refFill(out, refPattern, c, inLen)
	return refCallPanic(l, kind, byte(c), in, out)
}

// refFill fills dst with the pseudo-random bytes of the case named by kind, c and n, one SHA-256
// block per 32 bytes of dst.
func refFill(dst []byte, kind, c, n int) {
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

// lowLevelRecordOut is the path of the record file to write. A plain go test leaves it empty and
// skips the test, so no normal run rewrites a file.
var lowLevelRecordOut = flag.String("lowlevel-records", "",
	"the path of the low level record file to write")

// The width of a per-case digest and the count of bytes of out past len(in).
const (
	lowLevelRecordFine = 3
	lowLevelRecordTail = 61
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

// TestLowLevelRecords makes the low level calls of every case and compares the bytes with those of upstream.
//
// The invariant the test guards: an option that does not apply to a low level call changes nothing
// it writes, so every case of the option pass must answer with the bytes of the same case of the
// plain pass, and the coarse digest of a pair of the option pass must equal that of the plain pass.
func TestLowLevelRecords(t *testing.T) {
	lengths := lowLevelRecordLengths()
	var plain, opts LowLevel
	opts.WithOptions(refOptions()...)

	var b recordWriter
	b.bytes([]byte(refMagic))
	b.u32(refKinds)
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
	coarse := make([][]byte, 0, refKinds*256)
	for kind := range refKinds {
		for c := range 256 {
			b.begin(fmt.Sprintf("kind %d, coefficient %d", kind, c))
			h := sha256.New()
			for _, n := range lengths {
				got := refCase(&plain, kind, c, n, lowLevelRecordTail)
				sum := sha256.Sum256(got)
				b.bytes(sum[:lowLevelRecordFine])
				h.Write(got)
				cases++
			}
			one := h.Sum(nil)
			b.bytes(one)
			coarse = append(coarse, one)
		}
	}

	// The option pass over the same cases, which must answer with the same bytes.
	optCases := 0
	b.u32(len(lowLevelRecordOptCoefs))
	for _, c := range lowLevelRecordOptCoefs {
		b.u32(c)
	}
	for kind := range refKinds {
		for _, c := range lowLevelRecordOptCoefs {
			h := sha256.New()
			for _, n := range lengths {
				h.Write(refCase(&opts, kind, c, n, lowLevelRecordTail))
				optCases++
			}
			one := h.Sum(nil)
			if want := coarse[kind*256+c]; !bytes.Equal(one, want) {
				t.Errorf("kind %d, coefficient %d: the options changed the bytes the calls wrote", kind, c)
			}
			b.bytes(one)
		}
	}

	// The corner cases, whose answer the file holds as bytes.
	corners := 0
	b.u32(len(lowLevelRecordCornerCoefs) * len(lowLevelRecordCornerLens) * refKinds)
	for kind := range refKinds {
		for _, c := range lowLevelRecordCornerCoefs {
			for _, n := range lowLevelRecordCornerLens {
				got := refCase(&plain, kind, c, n, lowLevelRecordTail)
				b.u32(kind)
				b.u32(c)
				b.u32(n)
				b.u32(len(got))
				b.bytes(got)
				corners++
			}
		}
	}

	// The inverse of every element.
	var inv [256]byte
	for e := range inv {
		inv[e] = Inv(byte(e))
	}
	b.bytes(inv[:])

	// The message every short out raises.
	b.u32(len(lowLevelRecordPanics) * refKinds)
	for kind := range refKinds {
		for _, p := range lowLevelRecordPanics {
			msg := refPanic(&plain, kind, 3, p.inLen, p.outLen)
			if msg == "" {
				t.Errorf("kind %d: a call of len(out)=%d and len(in)=%d did not panic",
					kind, p.outLen, p.inLen)
			}
			b.u32(kind)
			b.u32(3)
			b.u32(p.inLen)
			b.u32(p.outLen)
			b.u32(len(msg))
			b.bytes([]byte(msg))
		}
	}

	t.Logf("%d digest cases, %d cases with options, %d cases of whole bytes", cases, optCases, corners)
	b.finish(t, *lowLevelRecordOut, "testdata/lowlevel/records.bin")
}
