package reedsolomon

import (
	"bytes"
	"fmt"
	"sort"
	"strings"
	"testing"
)

// The checks of the binary XOR family: every kernel this CPU runs against the loop of xor_kernel.go,
// and the choice the instruction set options make.

// xorGuardBytes is the count of bytes a check leaves untouched on either side of the range a call
// writes. A kernel that runs past the length it is handed leaves a trace there.
const xorGuardBytes = 64

// xorMaxChecked is the largest length of the plain run of a check, which reaches past the first group of
// every target this package writes kernels for.
const xorMaxChecked = 300

// xorMaxOffset is the largest offset a check starts its range at inside a buffer. Every kernel of the
// family reads its buffers unaligned, so a range that starts off the alignment of the target is a case
// like any other. The offsets below 64 are the ones a shard of a chunked call hands a kernel. A chunk of
// a shard starts on the unit of the codec, and the range inside the chunk does not.
const xorMaxOffset = 63

// xorForm names one of the two forms the family writes kernels for.
type xorForm int

const (
	// xorIntoForm adds the second buffer of a call into the first.
	xorIntoForm xorForm = iota
	// xorToForm writes the sum of the second and the third buffer into the first.
	xorToForm
)

// name is the word a failure message uses for the form.
func (f xorForm) name() string {
	if f == xorIntoForm {
		return "xorSlices"
	}
	return "xorSlicesTo"
}

// run calls the entry of the form with the set of kernels the check forces, over the bytes [0, n) of
// the buffers. The destination of both forms is dst. The one source of the form that adds into a
// buffer is left. The second source of the form that writes into a third buffer is right.
func (f xorForm) run(kernels *xorKernelSet, dst, left, right []byte, n int) {
	if f == xorIntoForm {
		xorSlices(kernels, dst[:n], left[:n])
		return
	}
	xorSlicesTo(kernels, dst[:n], left[:n], right[:n])
}

// xorWay is one way this package adds two buffers: the name a check reports and the set to hand the
// entry. No set names the loop of xor_kernel.go.
type xorWay struct {
	name string
	set  *xorKernelSet
}

// xorWaysOfAdding lists the loop and every set this CPU can run. A build that installs no set has the
// loop alone, which is the way a build without the tags the generated files ask for runs.
func xorWaysOfAdding() []xorWay {
	ways := []xorWay{{name: "portable"}}
	for i := range xorKernelSetsOfCPU {
		ways = append(ways, xorWay{name: xorKernelSetsOfCPU[i].name, set: &xorKernelSetsOfCPU[i]})
	}
	return ways
}

// xorCheckedLengths are the byte counts a check covers. It covers every count from 0 to
// xorMaxChecked, and beside them the counts that leave a tail behind the last whole group of every
// set this CPU runs. A kernel whose loop ends one group early shows up on both sides of the boundary
// of its own target. The same holds for a kernel that runs one group past the length it is handed.
func xorCheckedLengths() []int {
	seen := make(map[int]bool)
	var out []int
	add := func(n int) {
		if !seen[n] {
			seen[n] = true
			out = append(out, n)
		}
	}
	for n := 0; n <= xorMaxChecked; n++ {
		add(n)
	}
	for _, set := range xorKernelSetsOfCPU {
		for blocks := 1; blocks <= 3; blocks++ {
			head := blocks * set.group
			add(head + 1)
			add(head + set.group/2)
			add(head + set.group - 1)
		}
	}
	sort.Ints(out)
	return out
}

// xorBuffers are the buffers of one call of a check, each with its range at the offset the case names and
// xorGuardBytes of untouched bytes on either side of it.
type xorBuffers struct {
	// at is the offset the range of the call starts at inside every buffer.
	at int
	// n is the count of bytes the call writes.
	n int
	// dst, left and right are the buffers of the call. The form that adds a buffer into a destination
	// leaves right alone, and every buffer is long enough for the range and both guards.
	dst, left, right []byte
}

// xorBuffersOf fills the buffers of one case, drawing every byte from the seed so that the two runs of
// the case start from the same bytes.
func xorBuffersOf(n, at int, seed uint64) *xorBuffers {
	size := at + n + xorGuardBytes
	draw := &splitmix{state: seed}
	take := func() []byte {
		b := make([]byte, size)
		draw.fill(b)
		return b
	}
	return &xorBuffers{at: at, n: n, dst: take(), left: take(), right: take()}
}

// run runs the entry of the form over the range of the case with the set of kernels the check forces.
func (b *xorBuffers) run(form xorForm, kernels *xorKernelSet) {
	form.run(kernels, b.dst[b.at:], b.left[b.at:], b.right[b.at:], b.n)
}

// clone copies every buffer of the case, guards included.
func (b *xorBuffers) clone() *xorBuffers {
	return &xorBuffers{at: b.at, n: b.n,
		dst: bytes.Clone(b.dst), left: bytes.Clone(b.left), right: bytes.Clone(b.right)}
}

// check guards that the run of the case with the set of kernels wrote the bytes the loop wrote, over
// the range the call covers. The run writes no byte outside that range. A failure names the set the
// entry reached.
func (b *xorBuffers) check(t *testing.T, way xorWay, form xorForm, pristine *xorBuffers) {
	t.Helper()
	want := pristine.clone()
	want.run(form, nil)
	got := pristine.clone()
	got.run(form, way.set)
	if first := firstDiff(got.dst[b.at:b.at+b.n], want.dst[b.at:b.at+b.n]); first < b.n {
		t.Errorf("%s of %s over %d bytes at offset %d writes the destination to byte %d as %#02x, the loop has %#02x",
			way.name, form.name(), b.n, b.at, first, got.dst[b.at+first], want.dst[b.at+first])
	}
	if first := firstDiff(got.dst[:b.at], pristine.dst[:b.at]); first < b.at {
		t.Errorf("%s of %s over %d bytes at offset %d writes below the range, where byte %d was %#02x and is now %#02x",
			way.name, form.name(), b.n, b.at, first, pristine.dst[first], got.dst[first])
	}
	if first := firstDiff(got.dst[b.at+b.n:], pristine.dst[b.at+b.n:]); first < len(got.dst)-b.at-b.n {
		t.Errorf("%s of %s over %d bytes at offset %d writes past the range, where the byte %d bytes behind its end was %#02x and is now %#02x",
			way.name, form.name(), b.n, b.at, first, pristine.dst[b.at+b.n+first], got.dst[b.at+b.n+first])
	}
	for _, src := range []struct {
		name  string
		got   []byte
		given []byte
	}{{"left source", got.left, pristine.left}, {"right source", got.right, pristine.right}} {
		if form == xorIntoForm && src.name == "right source" {
			continue
		}
		if first := firstDiff(src.got, src.given); first < len(src.got) {
			t.Errorf("%s of %s over %d bytes at offset %d writes its %s, where byte %d was %#02x and is now %#02x",
				way.name, form.name(), b.n, b.at, src.name, first, src.given[first], src.got[first])
		}
	}
}

// TestXorKernelsMatchTheGoLoop guards the invariant that every kernel of every set this CPU runs writes
// the bytes the loop of xor_kernel.go writes. A check covers every length a call comes with and every
// offset a chunk of a shard hands a kernel. A kernel writes no byte outside the range of its call. The
// bytes of the two guards stay as they were, and so do the bytes of the source buffers a kernel is only
// given to read. Each set is forced at a time, and the name a failure carries is the name of the set the
// entry reached.
func TestXorKernelsMatchTheGoLoop(t *testing.T) {
	ways := xorWaysOfAdding()
	names := make([]string, 0, len(ways))
	for _, way := range ways {
		names = append(names, way.name)
	}
	t.Logf("this CPU runs %d ways of adding two buffers: %s", len(ways), strings.Join(names, ", "))

	lengths := xorCheckedLengths()
	calls := 0
	for _, way := range ways[1:] {
		for _, form := range []xorForm{xorIntoForm, xorToForm} {
			for _, n := range lengths {
				for at := 0; at <= xorMaxOffset; at++ {
					pristine := xorBuffersOf(n, at, uint64(n)*4093+uint64(at)*257+uint64(form))
					b := pristine.clone()
					b.check(t, way, form, pristine)
					calls++
				}
			}
		}
	}
	t.Logf("%d calls of the two forms over %d lengths, %d offsets and %d sets",
		calls, len(lengths), xorMaxOffset+1, len(ways)-1)
}

// TestXorEntryHandsTheKernelItsWholeGroups guards the promise a set of kernels is built on. The entry
// hands the kernel of the set the bytes of the call that fill whole groups and nothing else. A kernel
// that writes whole groups therefore never reaches a byte the loop is not left to finish. A kernel is
// given nothing at all for a call shorter than one group of its set.
func TestXorEntryHandsTheKernelItsWholeGroups(t *testing.T) {
	cases := []int{0, 1, 7, 8, 15, 16, 31, 63, 64, 65, 127, 128, 129, 255, 256, 257, 383, 512, 1023, 1024}
	for i := range xorKernelSetsOfCPU {
		set := xorKernelSetsOfCPU[i]
		// The set of the check is a copy of the one this CPU runs. Each of its own kernels records
		// what the entry handed to it and then runs the kernel it stands for.
		into, to := set.into, set.to
		handed, calls := 0, 0
		set.into = func(dst, src []byte) {
			handed, calls = len(dst), calls+1
			into(dst, src)
		}
		set.to = func(dst, left, right []byte) {
			handed, calls = len(dst), calls+1
			to(dst, left, right)
		}
		forced := xorWay{name: set.name, set: &set}
		for _, form := range []xorForm{xorIntoForm, xorToForm} {
			for _, n := range cases {
				pristine := xorBuffersOf(n, n%(xorMaxOffset+1), uint64(n)*7919)
				b := pristine.clone()
				b.run(form, forced.set)
				whole := n &^ (set.group - 1)
				wantCalls := 0
				if whole > 0 {
					wantCalls = 1
				}
				if handed != whole || calls != wantCalls {
					t.Errorf("%s of %s over %d bytes handed the kernel %d bytes %d times, where the whole groups of a group of %d are %d bytes",
						set.name, form.name(), n, handed, calls, set.group, whole)
				}
				b.check(t, forced, form, pristine)
				handed, calls = 0, 0
			}
		}
	}
}

// TestXorKernelOfFollowsTheInstructionSetOptions guards the choice the entry makes for a codec. A set of
// an architecture whose option the codec turned off is no candidate. The widest set the CPU runs is the
// candidate where no option stands in its way. A call that hands the choice no options at all gets the
// fastest kernel of the CPU, and that is the case of a call with no codec. The options of this package
// leave the sets of an architecture that needs nothing for them alone, which is the case of arm64.
func TestXorKernelOfFollowsTheInstructionSetOptions(t *testing.T) {
	// The fastest set of the CPU, which is the one a codec built without options and a call with no
	// codec both reach.
	fastest := xorKernelOf(0)
	if len(xorKernelSetsOfCPU) == 0 {
		if fastest != nil {
			t.Errorf("a build that installs no set answers %v, expected the loop", fastest)
		}
		return
	}
	last := &xorKernelSetsOfCPU[len(xorKernelSetsOfCPU)-1]
	if fastest != last {
		t.Errorf("a call with no options reached %s, expected %s, the widest set of this CPU",
			fastest.name, last.name)
	}

	// Every choice an option can make: the walk of the entry has to answer the widest set that no
	// option took away. This check walks to that set from the other end of the list.
	bits := []isaMask{0, isaSSE2, isaSSSE3, isaAVX2, isaAVX512, isaAVX2 | isaAVX512, isaNEON, isaSVE}
	for _, off := range bits {
		want := (*xorKernelSet)(nil)
		for i := len(xorKernelSetsOfCPU) - 1; i >= 0; i-- {
			if set := &xorKernelSetsOfCPU[i]; set.needs&off == 0 {
				want = set
				break
			}
		}
		got := xorKernelOf(off)
		if got != want {
			t.Errorf("the options that took %#x away reached %v, expected %v", off, nameOf(got), nameOf(want))
		}
		if want == nil {
			continue
		}
		if want.needs&off != 0 {
			t.Errorf("the options that took %#x away left %s standing, which needs %#x", off, want.name, want.needs)
		}
	}

	// A set whose option is turned off is gone, and the set below it is what a codec is left with. For
	// each set of the architecture, turning the instruction set it needs off has to take that set out.
	for i := range xorKernelSetsOfCPU {
		set := &xorKernelSetsOfCPU[i]
		if set.needs == 0 {
			if got := xorKernelOf(isaAVX2 | isaAVX512 | isaSSE2 | isaSSSE3 | isaNEON | isaSVE); got != set {
				t.Errorf("%s of an architecture whose options leave it alone was replaced by %v",
					set.name, nameOf(got))
			}
			continue
		}
		if got := xorKernelOf(set.needs); got == set {
			t.Errorf("the options that took %#x away left %s standing", set.needs, set.name)
		}
	}
}

// nameOf is the name a failure message uses for a set, or for the loop a nil set stands for.
func nameOf(set *xorKernelSet) string {
	if set == nil {
		return "the loop of xor_kernel.go"
	}
	return fmt.Sprintf("the set %s", set.name)
}

// TestXorCodecCarriesTheChosenSet guards that a codec holds the set the options left standing. The two
// Leopard constructors store the set xorKernelOf answers for their options, and the codec of GF(2^8)
// stores the set New answers for them. A call of a codec therefore adds two buffers with the kernel the
// caller asked for and not with the kernel of the CPU.
func TestXorCodecCarriesTheChosenSet(t *testing.T) {
	enc16, err := newFF16(10, 10, nil, isaAVX2)
	if err != nil {
		t.Fatalf("newFF16: %v", err)
	}
	if want := xorKernelOf(isaAVX2); enc16.xors != want {
		t.Errorf("a codec of GF(2^16) of the options that took AVX2 away carries %v, expected %v",
			nameOf(enc16.xors), nameOf(want))
	}
	enc8, err := newLeopardFF8(10, 10, nil, isaAVX2)
	if err != nil {
		t.Fatalf("newLeopardFF8: %v", err)
	}
	if want := xorKernelOf(isaAVX2); enc8.xors != want {
		t.Errorf("a codec of GF(2^8) of the options that took AVX2 away carries %v, expected %v",
			nameOf(enc8.xors), nameOf(want))
	}
	rs, err := New(7, 3, WithAVX512(false))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if want := xorKernelOf(isaAVX512); rs.(*reedSolomon).xors != want {
		t.Errorf("a codec of the options that took AVX-512 away carries %v, expected %v",
			nameOf(rs.(*reedSolomon).xors), nameOf(want))
	}
	built, err := New(7, 3, WithAVX2(false))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if want := xorKernelOf(isaAVX2); built.(*reedSolomon).xors != want {
		t.Errorf("a codec of the options that took AVX2 away carries %v, expected %v",
			nameOf(built.(*reedSolomon).xors), nameOf(want))
	}
	plain, err := New(7, 3)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if want := xorKernelOf(0); plain.(*reedSolomon).xors != want {
		t.Errorf("a codec built without options carries %v, expected %v",
			nameOf(plain.(*reedSolomon).xors), nameOf(want))
	}
}
