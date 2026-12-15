package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"testing"
)

// The records of the low level calls. Upstream wrote the file with the writer that sits in
// testdata/lowlevel beside its file.
//
// testdata/lowlevel/records.bin holds a record for every coefficient and every input length of the
// record set, for GalMulSlice and GalMulSliceXor. A case starts from an out that is longer than its
// in and filled with pseudo-random bytes. The file holds Inv of every element and the message of
// every panic that a short out raises. The bytes a call reads are not in the file. refFill builds
// them here and in the writer the same way. A record holds only the answer: the digest of the whole
// out of a case, next to the first bytes of that digest.
//
// The file lies under testdata of this directory, so no build of the package compiles anything
// there. A copy of the package that travels without the file skips these tests.

// refFile is the record file, relative to this directory, and refMagic the bytes that start it.
const (
	refFile  = "testdata/lowlevel/records.bin"
	refMagic = "RSLLEAD1"
)

// The call kinds of the file, the count of them, the fill kind of the bytes a case leaves in out,
// and the count of bytes a per-case digest keeps.
const (
	refMul     = 0
	refXor     = 1
	refKinds   = 2
	refPattern = 7
	refFine    = 3
)

// TestLowLevelRecordsMatchUpstream replays every record of the file: the same input, the
// same out before the call, the same call, and the same digest of what the call wrote.
//
// The invariant is that a call writes the products of the field. The first len(in) bytes of out
// hold those products for one coefficient and one input length. The bytes of out past len(in) stay
// the bytes the caller left there.
func TestLowLevelRecordsMatchUpstream(t *testing.T) {
	r := &recordCursor{name: refFile, data: readRecordFile(t, refFile, true)}
	var fails cappedFails
	if r.literal(refMagic); r.err != nil {
		t.Fatal(r.err)
	}
	kinds := r.u32()
	coefs := r.u32()
	lengths := make([]int, r.u32())
	for i := range lengths {
		lengths[i] = r.u32()
	}
	tail := r.u32()
	fine := r.u32()

	// The per-case digest of every answer and the digest of the whole answers of one kind and
	// coefficient.
	var l LowLevel
	coarse := make([][]byte, kinds*coefs)
	cases := 0
	for kind := 0; kind < kinds; kind++ {
		for c := 0; c < int(coefs); c++ {
			h := sha256.New()
			for _, n := range lengths {
				got := refCase(&l, kind, c, n, tail)
				sum := sha256.Sum256(got)
				if want := r.take(fine); !bytes.Equal(want, sum[:fine]) {
					fails.errorf(t, "kind %d, coefficient %d, len(in)=%d: the call wrote %s, whose "+
						"digest starts %x; the record holds %x", kind, c, n, recordPreview(got), sum[:fine], want)
				}
				h.Write(got)
				cases++
			}
			one := h.Sum(nil)
			coarse[kind*int(coefs)+c] = one
			if want := r.take(sha256.Size); !bytes.Equal(want, one) {
				fails.errorf(t, "kind %d, coefficient %d: the calls wrote %x in all, the record holds %x",
					kind, c, one, want)
			}
		}
	}

	// The same calls on a LowLevel that holds options, which name the matrix of an encoder and the
	// goroutine count a coding call may use and nothing these calls read. The answers must not move.
	optCoefs := make([]int, r.u32())
	for i := range optCoefs {
		optCoefs[i] = r.u32()
	}
	var opts LowLevel
	opts.WithOptions(WithMaxGoroutines(3), WithCauchyMatrix(), WithAutoGoroutines(65536))
	optCases := 0
	for kind := 0; kind < kinds; kind++ {
		for _, c := range optCoefs {
			h := sha256.New()
			for _, n := range lengths {
				h.Write(refCase(&opts, kind, c, n, tail))
				optCases++
			}
			one := h.Sum(nil)
			if plain := coarse[kind*int(coefs)+c]; !bytes.Equal(plain, one) {
				fails.errorf(t, "kind %d, coefficient %d: the options changed the bytes the calls wrote: "+
					"%x, %x", kind, c, plain, one)
			}
			if want := r.take(sha256.Size); !bytes.Equal(want, one) {
				fails.errorf(t, "kind %d, coefficient %d: the calls with options wrote %x, the record "+
					"holds %x", kind, c, one, want)
			}
		}
	}

	// The cases whose answer the file holds as bytes.
	corners := r.u32()
	for count := corners; count > 0; count-- {
		kind := r.u32()
		c := r.u32()
		inLen := r.u32()
		outLen := r.u32()
		want := r.take(outLen)
		got := refCase(&l, kind, c, inLen, tail)
		if !bytes.Equal(got, want) {
			fails.errorf(t, "kind %d, coefficient %d, len(in)=%d: the call wrote %s, the record holds %s",
				kind, c, inLen, recordPreview(got), recordPreview(want))
		}
	}

	// The inverse of every element.
	for e := 0; e < 256; e++ {
		if want := r.u8(); Inv(byte(e)) != want {
			fails.errorf(t, "Inv(%d) = %d, the record holds %d", e, Inv(byte(e)), want)
		}
	}

	// The message of every panic that a short out raises.
	panics := r.u32()
	for count := panics; count > 0; count-- {
		kind := r.u32()
		c := r.u32()
		inLen := r.u32()
		outLen := r.u32()
		want := string(r.take(r.u32()))
		if got := refPanic(&l, kind, c, inLen, outLen); got != want {
			fails.errorf(t, "kind %d, len(in)=%d, len(out)=%d: the call reported %q, the record holds %q",
				kind, inLen, outLen, got, want)
		}
	}
	if r.err != nil {
		t.Fatalf("the record file is shorter than its layout: %v", r.err)
	}
	t.Logf("records replayed: %d digest cases, %d cases with options, %d cases of whole bytes, "+
		"256 inverses, %d panics", cases, optCases, corners, panics)
	t.Logf("kernel: %s", lowLevelKernelName())
}

// TestLowLevelTableLoopsMatchTheFieldTable checks the portable loops of lowlevel.go against the
// field table the loops multiply with. The lengths of the test make the eight-byte steps of the
// loops start and stop.
//
// The invariant is that the bytes the loops wrote are the products of the field. The bytes that a
// step of eight bytes leaves behind the last whole step are multiplied the same way as the bytes
// the step covers.
func TestLowLevelTableLoopsMatchTheFieldTable(t *testing.T) {
	for c := 0; c < 256; c++ {
		for n := 0; n <= 200; n++ {
			in := make([]byte, n)
			refFill(in, refMul, c, n)
			want := make([]byte, n)
			for i := range in {
				want[i] = fieldMultiply(byte(c), in[i])
			}
			got := make([]byte, n)
			galMulTable(byte(c), in, got)
			if !bytes.Equal(got, want) {
				t.Fatalf("coefficient %d over %d bytes: the table loop wrote %s, expected %s",
					c, n, recordPreview(got), recordPreview(want))
			}

			// The XOR form adds the same products into the bytes that stood in out.
			base := make([]byte, n)
			refFill(base, refPattern, c, n)
			got = append([]byte(nil), base...)
			galMulTableXor(byte(c), in, got)
			for i := range want {
				if got[i] != base[i]^want[i] {
					t.Fatalf("coefficient %d over %d bytes: the xor loop left byte %d as %02x, expected %02x",
						c, n, i, got[i], base[i]^want[i])
				}
			}
		}
	}
}

// TestLowLevelXorIntoEmptyBytesWritesThePlainProduct checks one call against the other: the XOR
// form into bytes that hold nothing writes what the plain form writes.
//
// The invariant is that the two calls add the same products to the same bytes. An out that started
// empty holds the product of every input byte and the coefficient. The call the caller chose makes
// no difference.
func TestLowLevelXorIntoEmptyBytesWritesThePlainProduct(t *testing.T) {
	var l LowLevel
	for c := 0; c < 256; c++ {
		for _, n := range []int{0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 130, 4096} {
			in := make([]byte, n)
			refFill(in, refMul, c, n)
			plain := make([]byte, n)
			xored := make([]byte, n)
			l.GalMulSlice(byte(c), in, plain)
			l.GalMulSliceXor(byte(c), in, xored)
			if !bytes.Equal(plain, xored) {
				t.Fatalf("coefficient %d over %d bytes: GalMulSlice wrote %s and GalMulSliceXor into "+
					"empty bytes wrote %s", c, n, recordPreview(plain), recordPreview(xored))
			}
		}
	}
}

// TestLowLevelInvIsTheFieldInverse checks Inv against the multiply of the field.
//
// The invariant is that the inverse of an element multiplied with that element is 1. Only 0 answers
// with 0, because 0 has no inverse.
func TestLowLevelInvIsTheFieldInverse(t *testing.T) {
	if Inv(0) != 0 {
		t.Errorf("Inv(0) = %d, expected 0", Inv(0))
	}
	for e := 1; e < 256; e++ {
		if got := fieldMultiply(byte(e), Inv(byte(e))); got != 1 {
			t.Errorf("the inverse of %d multiplied with it gives %d, expected 1", e, got)
		}
	}
}

// TestLowLevelWritesNoBytePastTheInput checks the two calls on an out that is a window of a bigger
// buffer. No record of the file covers such an out.
//
// The invariant is that a call touches the len(in) first bytes of out and no other byte of the
// memory the caller handed it. The length and the capacity of out make no difference.
func TestLowLevelWritesNoBytePastTheInput(t *testing.T) {
	const margin = 4096
	buf := make([]byte, 4*margin)
	refFill(buf, refPattern, 5, len(buf))
	var l LowLevel
	for _, n := range []int{0, 1, 7, 8, 9, 63, 64, 65, 4095, 4096} {
		for c := 0; c < 256; c += 7 {
			for _, tail := range []int{0, 1, 63, margin} {
				in := make([]byte, n)
				refFill(in, refMul, c, n)
				keep := append([]byte(nil), buf...)
				// out is a window of buf, so that the bytes on both sides of it are checked too.
				out := buf[margin : margin+n+tail]
				xor := c%2 != 0
				if xor {
					l.GalMulSliceXor(byte(c), in, out)
				} else {
					l.GalMulSlice(byte(c), in, out)
				}
				if !bytes.Equal(keep[:margin], buf[:margin]) {
					t.Fatalf("coefficient %d, len(in)=%d: the call wrote before out", c, n)
				}
				if !bytes.Equal(keep[margin+n+tail:], buf[margin+n+tail:]) {
					t.Fatalf("coefficient %d, len(in)=%d: the call wrote past len(out)=%d", c, n, len(out))
				}
				for i := range in {
					want := fieldMultiply(byte(c), in[i])
					if xor {
						want ^= keep[margin+i]
					}
					if out[i] != want {
						t.Fatalf("coefficient %d, len(in)=%d: out[%d] is %02x, expected %02x",
							c, n, i, out[i], want)
					}
				}
			}
		}
	}
}

// TestLowLevelEmptyInputWritesNothing checks the two calls of an in that holds no byte.
//
// The invariant is that an empty in leaves every byte of out alone. An empty out gives the call
// nothing to write. Neither call reports a panic for the pair of an empty in and an empty out.
func TestLowLevelEmptyInputWritesNothing(t *testing.T) {
	var l LowLevel
	out := []byte{1, 2, 3, 4}
	l.GalMulSlice(7, nil, out)
	l.GalMulSliceXor(7, nil, out)
	l.GalMulSlice(0, []byte{}, nil)
	l.GalMulSliceXor(0, []byte{}, nil)
	if want := []byte{1, 2, 3, 4}; !bytes.Equal(out, want) {
		t.Errorf("a call of an empty in wrote %x, expected %x", out, want)
	}
}

// TestLowLevelCallsAllocateNothing checks that the two calls build no value per call.
//
// The invariant is that the calls of a LowLevel run on a buffer of any size without asking the
// allocator for anything. A storage server can therefore make one call for every shard of every
// block it serves. The table of a coefficient is the one value a call builds. That table is built
// once per coefficient, so the calls below pay for it before the counting starts.
//
// testing.AllocsPerRun charges the window between its two readings of the allocator counters to the
// call it measures. A race build charges values of its own to the same window whatever the call
// builds. The count is therefore a claim of the builds without the race detector. Every build
// compares the bytes the calls wrote.
func TestLowLevelCallsAllocateNothing(t *testing.T) {
	const size = 4096
	in := make([]byte, size)
	refFill(in, refMul, 9, size)
	out := make([]byte, size)
	var l LowLevel
	l.GalMulSlice(9, in, out)
	for i := range in {
		if want := fieldMultiply(9, in[i]); out[i] != want {
			t.Fatalf("GalMulSlice wrote %02x at %d of out, want %02x", out[i], i, want)
		}
	}
	l.GalMulSliceXor(9, in, out)
	for i := range in {
		if out[i] != 0 {
			t.Fatalf("GalMulSliceXor left %02x at %d of out, want 0: the product was added into the byte that already held it",
				out[i], i)
		}
	}
	for _, call := range []struct {
		name string
		run  func()
	}{
		{"GalMulSlice", func() { l.GalMulSlice(9, in, out) }},
		{"GalMulSliceXor", func() { l.GalMulSliceXor(9, in, out) }},
		{"GalMulSlice of a short in", func() { l.GalMulSlice(9, in[:7], out) }},
	} {
		n := testing.AllocsPerRun(50, call.run)
		if raceDetectorOn {
			t.Logf("%s: %g values per call, which a race build does not hold as a claim of the call",
				call.name, n)
			continue
		}
		if n != 0 {
			t.Errorf("%s allocated %g values per call", call.name, n)
		}
	}
}

// TestLowLevelShortOutPanics checks the message of the two calls of an out that is shorter than its
// in. The out of the case has the capacity for the input but not the length.
//
// The invariant is that the calls judge an out by its length. An out whose capacity reaches the
// input but whose length does not still raises the panic. The message names both lengths.
func TestLowLevelShortOutPanics(t *testing.T) {
	buf := make([]byte, 64)
	in := make([]byte, 40)
	var l LowLevel
	got := refCallPanic(&l, refMul, 3, in, buf[:30])
	if want := "reedsolomon: GalMulSlice: len(out)=30, must be >= len(in)=40"; got != want {
		t.Errorf("GalMulSlice reported %q, expected %q", got, want)
	}
	got = refCallPanic(&l, refXor, 3, in, buf[:30])
	if want := "reedsolomon: GalMulSliceXor: len(out)=30, must be >= len(in)=40"; got != want {
		t.Errorf("GalMulSliceXor reported %q, expected %q", got, want)
	}
	// The same memory with its full length has the room the calls need, and no panic follows.
	l.GalMulSlice(3, in, buf)
	l.GalMulSliceXor(3, in, buf)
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
	if kind == refMul {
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
// block per 32 bytes of dst. The writer of the record file fills the same way. The file therefore
// carries no input bytes.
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
