//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"slices"
	"sync/atomic"
	"testing"
)

// The tests of the copy hold two things. This file holds the second: the codings a matrix of ones
// answer without a multiply reach the copy, and every other coding reaches the kernel of its shape.
// Only the shapes that a generated kernel of this machine codes prove either. The portable kernel of
// a shape kept out of the way multiplies through a table and stays silent whatever the coding call
// asks of it. The gate of this file is that of the generated kernels themselves, and a shape those
// kernels do not hold a row of is skipped below.

// TestOnesCodingRunsNoMultiplyKernel installs a kernel that counts what it is asked to code and makes
// the calls of every shape whose coding is a copy. The invariant it guards is two-sided. The codings
// that copy their one input answer their bytes without a call through the kernel. These codings are
// [reedSolomon.Encode], [reedSolomon.Verify], and the rebuild of a shard of such a shape from one
// other shard. The calls that add into what stands in their outputs still run the kernel.
// [reedSolomon.EncodeIdx] and [reedSolomon.Update] are those calls, because a copy is not the answer
// to a coding that adds.
func TestOnesCodingRunsNoMultiplyKernel(t *testing.T) {
	for _, sh := range copyShapes {
		t.Run(sh.name, func(t *testing.T) {
			onesCheckNoKernel(t, sh, 4096)
			onesCheckNoKernel(t, sh, 1000)
		})
	}
}

// onesCheckNoKernel makes the calls of one shape at one shard length over a kernel that codes nothing but
// counts.
func onesCheckNoKernel(t *testing.T, sh onesShape, size int) {
	t.Helper()
	rs := codecOf(t, mustNew(t, sh.data, sh.parity,
		append(slices.Clone(sh.opts), WithMaxGoroutines(4), WithMinSplitSize(64))...))
	if _, ok := rs.kern.(*gf256Kernel); !ok {
		t.Skipf("%dx%d runs the portable kernel on this machine, so no multiply kernel is kept out",
			sh.data, sh.parity)
	}
	rnd := &xorshift{state: uint64(size)*0x51ED2701 + uint64(sh.data*16+sh.parity)}
	shards := block(sh.data, sh.parity, size, rnd)
	want := portableParity(rs, shards)

	// Every coding below clears its outputs, so each of them is the copy of the one input of the
	// call. The kernel that counts has to stay untouched throughout.
	coded := &countingKernel{spreadOf: rs.kern.spread()}
	rs.kern = coded

	if err := rs.Encode(shards); err != nil {
		t.Fatalf("encode: %v", err)
	}
	onesCompare(t, "Encode", size, shards[sh.data:], want)

	if ok, err := rs.Verify(shards); err != nil || !ok {
		t.Fatalf("verify: %v, ok %t", err, ok)
	}

	dropped := cloneShards(shards)
	for i := range dropped[sh.data:] {
		dropped[sh.data+i] = nil
	}
	if err := rs.Reconstruct(dropped); err != nil {
		t.Fatalf("reconstruct the parity shards: %v", err)
	}
	onesCompare(t, "Reconstruct of the parity shards", size, dropped[sh.data:], want)

	if sh.data == 1 {
		rebuilt := cloneShards(shards)
		rebuilt[0] = nil
		if err := rs.ReconstructData(rebuilt); err != nil {
			t.Fatalf("reconstruct the data shard: %v", err)
		}
		if !bytes.Equal(rebuilt[0], shards[0]) {
			t.Fatalf("ReconstructData of %dx%d: the data shard is not what the block held", sh.data, sh.parity)
		}
	}

	if codes, others := coded.codes.Load(), coded.others.Load(); codes != 0 || others != 0 {
		t.Fatalf("%dx%d coded %d calls through the kernel and %d through codeOther, want none",
			sh.data, sh.parity, codes, others)
	}

	// The two calls that add into what stands in their outputs are not codings of the copy. Update
	// adds the difference of two versions of a data shard into the old parity, so that coding has to
	// stay with the kernel. What the kernel of the shape writes is the bytes of the case above, so
	// only the count is of interest here, over calls that code nothing.
	added := &countingKernel{spreadOf: coded.spreadOf}
	rs.kern = added

	indexed := make([][]byte, sh.parity)
	for i := range indexed {
		indexed[i] = make([]byte, size)
	}
	for i := range sh.data {
		if err := rs.EncodeIdx(shards[i], i, indexed); err != nil {
			t.Fatalf("encodeidx of data shard %d: %v", i, err)
		}
	}

	newData := make([][]byte, sh.data)
	newData[0] = rnd.bytes(size)
	updated := cloneShards(shards)
	if err := rs.Update(updated, newData); err != nil {
		t.Fatalf("update: %v", err)
	}
	if codes, others := added.codes.Load(), added.others.Load(); codes == 0 && others == 0 {
		t.Fatalf("%dx%d coded its EncodeIdx and Update calls without one call through the kernel of the shape",
			sh.data, sh.parity)
	}
}

// TestOnesCodingRunsTheKernelOfOtherMatrices guards the boundary from the other side. A coding that
// the copy is not the answer for runs its generated kernel, whatever its matrix looks like. The
// invariant of the test is that the fast path answers only what [onesCoding] answers it for. That
// keeps a matrix of ones from taking a coding down a copy that the coding is not the answer to. The
// whole matrix of a shape whose parity row holds the coefficient 1 for every data shard is such a
// matrix. The first parity row of a PAR1 or Jerasure matrix is such a matrix too. The rows of that
// matrix under the first parity row are not ones.
func TestOnesCodingRunsTheKernelOfOtherMatrices(t *testing.T) {
	for _, sh := range kernelShapes {
		t.Run(sh.name, func(t *testing.T) {
			onesCheckKernel(t, sh, 4096)
		})
	}
}

// onesCheckKernel encodes one shape of one shard length over a kernel that codes nothing but counts, and
// fails where the coding of the shape never reached that kernel.
func onesCheckKernel(t *testing.T, sh onesShape, size int) {
	t.Helper()
	rs := codecOf(t, mustNew(t, sh.data, sh.parity,
		append(slices.Clone(sh.opts), WithMaxGoroutines(4), WithMinSplitSize(64))...))
	if _, ok := rs.kern.(*gf256Kernel); !ok {
		t.Skipf("%dx%d runs the portable kernel on this machine, so a kernel that ran would say nothing",
			sh.data, sh.parity)
	}
	rnd := &xorshift{state: uint64(size)*0x2545F491 + uint64(sh.data*16+sh.parity)}
	shards := block(sh.data, sh.parity, size, rnd)
	// The premise of the case: this is a coding [onesCoding] answers false for. Were it not so, the
	// coding below would take the copy and the count would name the copy rather than a kernel.
	if onesCoding(rs.parityCoefs, shards[:sh.data], shards[sh.data:], true) {
		t.Fatalf("%dx%d of these options is a coding of the copy, which belongs to the case above",
			sh.data, sh.parity)
	}
	coded := &countingKernel{spreadOf: rs.kern.spread()}
	rs.kern = coded
	if err := rs.Encode(shards); err != nil {
		t.Fatalf("encode: %v", err)
	}
	if coded.codes.Load() == 0 {
		t.Fatalf("%dx%d coded its parity without one call through the kernel of the shape",
			sh.data, sh.parity)
	}
}

// countingKernel is the kernel of a codec that is told what to code and says what it was asked. The
// counters are atomic because a coding call shares its ranges out over goroutines.
type countingKernel struct {
	codes, others atomic.Int64
	// spreadOf is the sharing out of the kernel this one stands for. A coding call of the codec
	// still reads spreadOf when it decides whether one more goroutine codes a range of its own.
	spreadOf kernelSpread
}

// name is the name of the kernel the copy stands in front of.
func (*countingKernel) name() string { return "counting kernel" }

// code counts a coding call that ran a kernel.
func (k *countingKernel) code(coefs []byte, inputs, outputs [][]byte, start, stop int, clear bool) {
	k.codes.Add(1)
}

// codeOther counts a coding call of another matrix that ran a kernel.
func (k *countingKernel) codeOther(coefs []byte, inputs, outputs [][]byte, start, stop int, clear bool) {
	k.others.Add(1)
}

// spread is the sharing out the codec was built with, so that replacing the kernel changes what a call
// runs and not how it splits.
func (k *countingKernel) spread() kernelSpread { return k.spreadOf }
