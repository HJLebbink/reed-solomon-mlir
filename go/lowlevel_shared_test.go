// The shared half of the low level comparison: the calls of a case and the bytes the calls read. Two
// tests compile this file: the replay test in lowlevel_test.go and the writer in
// testdata/lowlevel/lowlevel_records_test.go. The writer copies this file and record_shared_test.go
// into the upstream package, so the file uses only the exported API and names that upstream does not
// use.

package reedsolomon

import (
	"crypto/sha256"
	"encoding/binary"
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
