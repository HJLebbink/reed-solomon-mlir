// The answers of upstream to GalMulSlice, GalMulSliceXor and Inv. record_shared_test.go explains the record tests.

package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"slices"
	"testing"
)

const (
	refKindMul = 0
	refKindXor = 1
	refKinds   = 2
	refPattern = 7
)

// refOptions have no effect on these calls.
func refOptions() []Option {
	return []Option{WithMaxGoroutines(3), WithCauchyMatrix(), WithAutoGoroutines(65536)}
}

// refCase returns out after a call. out is tail bytes longer than in and holds random bytes before, which shows whether
// the call writes behind its end.
func refCase(l *LowLevel, kind, c, n, tail int) []byte {
	in := make([]byte, n)
	refFill(in, kind, c, n)
	out := make([]byte, n+tail)
	refFill(out, refPattern, c, n)
	refCall(l, kind, byte(c), in, out)
	return out
}

func refCall(l *LowLevel, kind int, c byte, in, out []byte) {
	if kind == refKindMul {
		l.GalMulSlice(c, in, out)
		return
	}
	l.GalMulSliceXor(c, in, out)
}

func refCallPanic(l *LowLevel, kind int, c byte, in, out []byte) string {
	return panicMessage(func() { refCall(l, kind, c, in, out) })
}

func refPanic(l *LowLevel, kind, c, inLen, outLen int) string {
	in := make([]byte, inLen)
	refFill(in, kind, c, inLen)
	out := make([]byte, outLen)
	refFill(out, refPattern, c, inLen)
	return refCallPanic(l, kind, byte(c), in, out)
}

// refFill fills dst with random bytes that the other arguments fix.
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

const lowLevelRecordTail = 61

// The coefficients for the calls with options.
var lowLevelRecordOptCoefs = []int{0, 1, 2, 3, 4, 5, 16, 32, 63, 64, 127, 128, 171, 200, 254, 255}

// An out that is shorter than in is a panic. Its text is part of the record.
var lowLevelRecordPanics = []struct{ inLen, outLen int }{
	{1, 0}, {3, 2}, {8, 7}, {64, 63}, {130, 129}, {131, 130},
	{255, 1}, {2048, 0}, {4096, 4095}, {4096, 2048}, {4096, 0}, {1, 0},
}

// lowLevelRecordLengths covers every length up to two of the largest passes, and a long one.
func lowLevelRecordLengths() []int {
	l := make([]int, 0, 132)
	for n := 0; n <= 130; n++ {
		l = append(l, n)
	}
	return append(l, 4096)
}

// TestLowLevelRecords also checks that options which do not apply to these calls change nothing.
func TestLowLevelRecords(t *testing.T) {
	var plain, opts LowLevel
	opts.WithOptions(refOptions()...)
	answers := func(l *LowLevel, kind, c int) (outs [][]byte) {
		for _, n := range lowLevelRecordLengths() {
			outs = append(outs, refCase(l, kind, c, n, lowLevelRecordTail))
		}
		return outs
	}
	r := &recordCalls{}
	for kind := range refKinds {
		for c := range 256 {
			got := answers(&plain, kind, c)
			r.add(fmt.Sprintf("kind %d, coefficient %d", kind, c), nil, got, Inv(byte(c)))
			if slices.Contains(lowLevelRecordOptCoefs, c) && !slices.EqualFunc(got, answers(&opts, kind, c), bytes.Equal) {
				t.Errorf("kind %d, coefficient %d: the options changed the bytes the calls wrote", kind, c)
			}
		}
		for _, p := range lowLevelRecordPanics {
			name := fmt.Sprintf("kind %d with an out of %d and an in of %d bytes", kind, p.outLen, p.inLen)
			r.add(name, nil, nil, refPanic(&plain, kind, 3, p.inLen, p.outLen))
		}
	}
	r.finish(t, "lowlevel.sum")
}
