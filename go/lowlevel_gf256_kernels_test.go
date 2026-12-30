//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"testing"
)

// lowLevelSliceLens are the byte counts a slice entry is compared over. The test adds one whole
// iteration of the block loop of the kernel each count belongs to. The counts step up from no byte
// to the shard of a server of 12 data shards. The list holds no byte, one byte, a buffer a small
// core keeps in its first level cache, one byte more than that, and that shard. Where the count is
// below one whole iteration of the kernel, the kernel returns without writing anything, which is
// the answer the comparison covers as well.
var lowLevelSliceLens = []int{0, 1, 4096, 4097, 87360}

// lowLevelSliceCoefs are the coefficients a slice entry is compared over. A low level call answers
// the coefficient 0 and the coefficient 1 without reaching a kernel. The coefficients of the test
// are neither of them. Every one of them names the coefficient argument the kernel reads.
var lowLevelSliceCoefs = []byte{0x5d, 0xdb}

// TestLowLevelSliceEntryOfEveryTable guards the slice entry beside every generated kernel of the shape
// 1x1. A dispatch table of this architecture hands such a kernel to a low level call. The guard asks
// that the kernel holds the entry the lowering wrote beside it. The guard asks too that the entry
// writes the same bytes as the list entry of the same kernel. The invariant of the test is that a low
// level call reaches its kernel through the table the lowering writes. The setting of the shape a
// dispatch table pins therefore needs no name kept by hand anywhere in the package. The entry hands
// the machine code of its kernel two shard lists. The entry builds those two lists out of the
// arguments of the entry itself, which is the layout the whole idea of the entry rests on.
func TestLowLevelSliceEntryOfEveryTable(t *testing.T) {
	kernels := lowLevelKernels()
	checked := 0
	for i := range gf256Dispatches {
		d := &gf256Dispatches[i]
		k := &kernels[i]
		s := gf256SmallOf(d, 1, 1)
		if s == nil {
			continue
		}
		checked++
		gf256CheckSliceEntry(t, d, k, "kernel", s.kernel, k.call)
		gf256CheckSliceEntry(t, d, k, "add kernel", s.addKernel, k.addCall)
		if len(k.args) != 256 {
			t.Errorf("%s: %d coefficient arguments were built, want one per coefficient",
				d.name, len(k.args))
		}
	}
	if checked == 0 {
		t.Fatalf("no dispatch table of this architecture holds a kernel of the shape 1x1, so nothing was guarded")
	}
	t.Logf("%d kernel pairs of the dispatch tables reach a slice entry", checked)
}

// gf256CheckSliceEntry compares the bytes the slice entry of one generated kernel of the shape 1x1
// writes with the bytes the list entry of that kernel writes. The comparison covers every length of
// [lowLevelSliceLens] plus one whole iteration of the kernel, and fails where that kernel holds no
// entry at all. what names the kernel in a message. A nil kernel needs no entry. A kernel of the
// build that binary XORs into its output is compared the same way as the overwrite build. Both
// builds are handed bytes their output already held, so a wrong byte shows either way.
func gf256CheckSliceEntry(t *testing.T, d *gf256Dispatch, k *lowLevelKernel, what string,
	kernel gf256KernelFunc, entry gf256SliceFunc) {
	t.Helper()
	if entry == nil {
		t.Errorf("%s: %s %s holds no slice entry, so every low level call of it multiplies its bytes by "+
			"table", d.name, what, gf256KernelFuncName(kernel))
		return
	}
	rnd := &xorshift{state: 0x2545F4914F6CDD1D}
	lens := append(append([]int{}, lowLevelSliceLens...), k.bytes)
	for _, n := range lens {
		for _, coef := range lowLevelSliceCoefs {
			in := rnd.bytes(n)
			// Both outputs start at the same bytes. The bytes a kernel leaves below its last
			// whole iteration and the bytes the XOR build reads out of its own output are
			// therefore part of the comparison.
			want := rnd.bytes(n)
			got := make([]byte, n)
			copy(got, want)
			kernel(k.args[coef], [][]byte{in}, [][]byte{want}, 0, n)
			entry(k.args[coef], in, got, n)
			if left := firstDiff(got, want); left < n {
				t.Errorf("%s: %s %s and its list entry disagree at byte %d of %d for the coefficient %#x",
					d.name, what, gf256KernelFuncName(kernel), left, n, coef)
			}
		}
	}
}
