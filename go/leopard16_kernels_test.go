package reedsolomon

// The generated kernels of GF(2^16) compared with the Go loops of the same four operations.
//
// A build installs the sets of kernels its CPU offers. On amd64 with GFNI those sets are the set
// of the 512-bit registers and the one of the 256-bit registers. On arm64 with the SHA3 extension
// they are the set that folds three registers into one instruction and the set of the plain binary
// XOR. Only the preferred set of the CPU is the one a codec runs, so the other sets of this CPU are
// reached here by naming them to the operation. Each set is put through the two butterflies and the
// two multiplies, one operation at a time. The bytes the kernels write have to be the bytes the Go
// loop of the same operation writes over the same bytes. A set that covers 128-byte blocks is also
// checked at the widths that leave a unit of a shard below its last block. That boundary is where the
// Go loop of the operation and the kernel hand the shard over to each other.
//
// The bytes of a check are cut out of a run that holds every element value of the field once, laid out
// in the split form a shard uses. A width shorter than that run is walked over the windows of the run.
// Every element value of the field then reaches every kernel at every width. A matrix or a nibble
// table laid out in the wrong order shows up as a wrong byte among those runs. The constants of a
// check are the two whose row is the multiplier one plus a draw of distinct others.
//
// The record file of the codec is replayed with each forced set too. The checks above take one
// operation at a time, and a transform runs them over the buffers of a shard in one pass.

import (
	"bytes"
	"reflect"
	"strings"
	"testing"
)

// leo16KernelSeed starts the generators of the bytes a check multiplies.
const leo16KernelSeed = 0x4c6f167a5ed00000

// leo16KernelRandom is the count of constants a check draws, besides the two whose row is the
// multiplier one.
const leo16KernelRandom = 64

// leo16KernelRun is the count of elements the bytes of a check are cut out of: every element value of
// the field exactly once.
const leo16KernelRun = order16

// leo16KernelExtra is the count of units of a shard a check may ask for beside that run. One width is
// the whole run plus the unit a 128-byte block leaves behind. The window of that width starts behind
// the run.
const leo16KernelExtra = 8

// leo16KernelBytes is the byte count of the buffer one check cuts its pair of shards out of: two bytes
// per element of the run, plus the units beside it.
const leo16KernelBytes = leo16KernelRun*2 + leo16KernelExtra*shardUnit16

// leo16KernelLengths are the byte counts of one call: one unit of a shard, two, three, five and seven
// of them. Every length but the one of two units is an odd count of units. Each leaves a unit of tail
// behind the last 128-byte block. The last length is the whole run of element values plus one unit.
// That buffer holds every element value of the field and still leaves a tail.
var leo16KernelLengths = []int{
	shardUnit16,
	2 * shardUnit16,
	3 * shardUnit16,
	5 * shardUnit16,
	7 * shardUnit16,
	leo16KernelRun*2 + shardUnit16,
}

// leo16Ops are the four operations a set of kernels stands for, named by the call of the codec that
// runs them. A butterfly takes a pair of buffers and writes both. A multiply reads the buffer it is
// given second; leoMul16To writes its product over the buffer it is given first, and leoMul16Xor adds
// the product into it. Each operation takes the set of kernels to multiply with as its first argument,
// where nil names the Go loops. The second argument names the set that the binary XOR of a layer which
// multiplies nothing runs on. These checks leave that argument nil, because TestXorKernelsMatchTheGoLoop
// guards the sets of the binary XOR.
var leo16Ops = []struct {
	name string
	call func(kernels *leoKernelSet16, xs *xorKernelSet, x, y []byte, s ffe16, width int)
}{
	{name: "leoIFFT16", call: leoIFFT16},
	{name: "leoFFT16", call: leoFFT16},
	// leoMul16To adds no pair of buffers. It takes no set of XOR kernels.
	{name: "leoMul16To", call: func(kernels *leoKernelSet16, _ *xorKernelSet, x, y []byte, s ffe16, width int) {
		leoMul16To(kernels, x, y, s, width)
	}},
	{name: "leoMul16Xor", call: leoMul16Xor},
}

// leo16Way is one way the package has of multiplying a shard by a constant: the name a check reports
// and the set to hand the operation. No set names the Go loops of the package.
type leo16Way struct {
	name string
	set  *leoKernelSet16
}

// leo16WaysOfMultiplying lists the Go loop and every set this CPU can run. A build that
// installs no set has the Go loop alone.
func leo16WaysOfMultiplying() []leo16Way {
	ways := []leo16Way{{name: "portable"}}
	for i := range leoKernelSetsOf16 {
		ways = append(ways, leo16Way{name: leoKernelSetsOf16[i].name, set: &leoKernelSetsOf16[i]})
	}
	return ways
}

// TestLeopard16KernelsMatchTheGoLoops guards the invariant that every kernel of every set this CPU
// can run writes the bytes the Go loop of the same operation writes. The comparison covers every
// length a shard comes in at and every constant a call can name. The test also guards that the record
// file of the codec replays byte for byte with each of those sets installed.
func TestLeopard16KernelsMatchTheGoLoops(t *testing.T) {
	initFF16()
	ways := leo16WaysOfMultiplying()
	names := make([]string, 0, len(ways))
	for _, way := range ways {
		names = append(names, way.name)
	}
	t.Logf("this CPU runs %d ways of multiplying GF(2^16): %s", len(ways), strings.Join(names, ", "))

	constants := leo16KernelExponents()
	calls := 0
	for _, op := range leo16Ops {
		for _, width := range leo16KernelLengths {
			for _, at := range leo16KernelWindows(width) {
				for _, s := range constants {
					x0, y0 := leo16KernelInputs(at, width)
					// The Go loops of the operation, which every set has to answer the same of.
					xa, ya := bytes.Clone(x0), bytes.Clone(y0)
					op.call(nil, nil, xa, ya, s, width)
					calls++
					for _, way := range ways[1:] {
						xb, yb := bytes.Clone(x0), bytes.Clone(y0)
						op.call(way.set, nil, xb, yb, s, width)
						calls++
						if first := firstDiff(xa, xb); first < len(xa) {
							t.Errorf("%s: %s of the constant of exponent %d over %d bytes at offset %d writes x to byte %d as %#02x, the kernel has %#02x",
								way.name, op.name, s, width, at, first, xa[first], xb[first])
						}
						if first := firstDiff(ya, yb); first < len(ya) {
							t.Errorf("%s: %s of the constant of exponent %d over %d bytes at offset %d writes y to byte %d as %#02x, the kernel has %#02x",
								way.name, op.name, s, width, at, first, ya[first], yb[first])
						}
					}
				}
			}
		}
	}
	t.Logf("%d calls over %d constants, %d lengths and %d operations", calls, len(constants),
		len(leo16KernelLengths), len(leo16Ops))

	for _, way := range ways {
		t.Run(way.name, func(t *testing.T) {
			restore := leo16ForceCodecs(way.set)
			defer restore()
			// The codec as a whole over the record file, with this set installed. The replay of
			// leopard16_vectors_test.go is the half that reaches the bytes a transform hands from
			// one operation to the next.
			TestLeopard16CallsMatchTheGoCodec(t)
		})
	}
}

// leo16ForceCodecs makes every later codec of GF(2^16) that newFF16 answers multiply with the kernels
// of set. Where set names nothing, leo16ForceCodecs selects the Go loops. The returned function hands
// the choice back to what the build installs.
func leo16ForceCodecs(set *leoKernelSet16) func() {
	kernels, forced := leo16CodecKernels, leo16CodecForced
	leo16CodecKernels, leo16CodecForced = set, true
	return func() {
		leo16CodecKernels, leo16CodecForced = kernels, forced
	}
}

// leo16CodecKernels is the set of kernels a check forced upon the codecs newFF16 answers, and
// leo16CodecForced says whether a check forced one at all. leo16ApplyForcedSet gives the set to a
// codec the replay of the record file just built.
var (
	leo16CodecKernels *leoKernelSet16
	leo16CodecForced  bool
)

// leo16ApplyForcedSet gives built the set of kernels a check forced upon newFF16, where a check forced
// one. The record file replay builds its codecs itself, and this is how the check of one set reaches
// them.
func leo16ApplyForcedSet(built *leopardFF16) {
	if leo16CodecForced {
		built.kernels = leo16CodecKernels
	}
}

// leo16KernelInputs returns the two buffers one call is checked over. The first buffer is the window
// that starts at offset at of the run of element values. The second buffer is the same window of the
// second run, whose draw differs from the draw of the first run. The bytes are drawn, because a shard
// of zeros hides a table that is read in the wrong order.
func leo16KernelInputs(at, width int) (x, y []byte) {
	return leo16KernelRunX[at : at+width], leo16KernelRunY[at : at+width]
}

// leo16KernelWindows answers the byte offsets one check at a given width walks. The offsets step the
// whole width across the run of element values, and a final window ends on the last unit of that run.
// Every byte of the run is therefore inside one window of every width.
func leo16KernelWindows(width int) []int {
	last := leo16KernelBytes - width
	out := make([]int, 0, last/width+1)
	for at := 0; at <= last; at += width {
		out = append(out, at)
	}
	if out[len(out)-1] != last {
		out = append(out, last)
	}
	return out
}

// The two runs of element values a check cuts its buffers out of.
var (
	leo16KernelRunX = leo16KernelPermutation(leo16KernelSeed)
	leo16KernelRunY = leo16KernelPermutation(leo16KernelSeed + 1)
)

// leo16KernelPermutation answers a buffer of bytes that holds every element value of GF(2^16) once.
// The buffer is in the split layout a shard uses. In the unit at offset base, the low byte of the
// element at coordinate j sits at base+j and the high byte at base+32+j. The order of the elements is
// drawn, and the units beside the run repeat that order. A kernel reads both bytes of an element, so a
// run in numeric order would let a table that mixes the two byte rows of one constant hide.
func leo16KernelPermutation(seed uint64) []byte {
	draw := &splitmix{state: seed}
	order := make([]ffe16, leo16KernelRun)
	for v := range order {
		order[v] = ffe16(v)
	}
	for v := len(order) - 1; v > 0; v-- {
		j := int(draw.next() % uint64(v+1))
		order[v], order[j] = order[j], order[v]
	}
	buf := make([]byte, leo16KernelBytes)
	for v := 0; v < len(buf)/2; v++ {
		e := order[v%leo16KernelRun]
		base := (v / leoSide16) * shardUnit16
		at := v % leoSide16
		buf[base+at] = byte(e)
		buf[base+leoSide16+at] = byte(e >> 8)
	}
	return buf
}

// leo16KernelExponents names the constants one check multiplies with: the two whose row is the
// multiplier one, plus leo16KernelRandom distinct others, none of them one of those two. The two
// multiplies answer both of those constants before any kernel is reached, with a copy in leoMul16To
// and a plain binary XOR in leoMul16Xor. The two butterflies answer q16 with a plain binary XOR and
// run the multiply of the exponent 0.
func leo16KernelExponents() []ffe16 {
	out := []ffe16{0, q16}
	seen := map[ffe16]bool{0: true, q16: true}
	draw := &splitmix{state: leo16KernelSeed + 1}
	for len(out) < leo16KernelRandom+2 {
		s := ffe16(draw.next()%uint64(q16-1)) + 1
		if seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}

// TestLeopard16KernelSetsFollowTheOptions guards the invariant that the instruction set options of a
// codec decide the set of kernels that codec multiplies with. Every one of those sets must code the
// same bytes. The codecs are built through New, the way a caller builds them. The steps name no
// option, take one instruction set away, or take several of them together. The instruction sets they
// take away are the affine transform of GFNI, the byte shuffle, and the vector instructions. One
// combination of those options leaves the codec no set at all. leo16ExpectedSet names the set this CPU
// and those options leave the codec, and nil, the Go loops, where they leave it none.
func TestLeopard16KernelSetsFollowTheOptions(t *testing.T) {
	const data, parity, size = 12, 4, 4096
	steps := []struct {
		name string
		off  isaMask
		opts []Option
	}{
		{name: "no option"},
		{name: "WithGFNI(false)", off: isaGFNI512, opts: []Option{WithGFNI(false)}},
		{name: "WithAVXGFNI(false)", off: isaGFNI256, opts: []Option{WithAVXGFNI(false)}},
		{
			name: "WithGFNI(false) and WithAVXGFNI(false)", off: isaGFNI512 | isaGFNI256,
			opts: []Option{WithGFNI(false), WithAVXGFNI(false)},
		},
		{name: "WithAVX512(false)", off: isaAVX512, opts: []Option{WithAVX512(false)}},
		{name: "WithAVX2(false)", off: isaAVX2, opts: []Option{WithAVX2(false)}},
		{
			name: "WithGFNI(false), WithAVXGFNI(false) and WithAVX2(false)",
			off:  isaGFNI512 | isaGFNI256 | isaAVX2,
			opts: []Option{WithGFNI(false), WithAVXGFNI(false), WithAVX2(false)},
		},
		{name: "WithNEON(false)", off: isaNEON, opts: []Option{WithNEON(false)}},
	}
	var want [][]byte
	for _, step := range steps {
		opts := append([]Option{WithLeopardGF16(true)}, step.opts...)
		enc, err := New(data, parity, opts...)
		if err != nil {
			t.Fatalf("%s: New(%d, %d): %v", step.name, data, parity, err)
		}
		codec, ok := enc.(*leopardFF16)
		if !ok {
			t.Fatalf("%s: New(%d, %d) answered a %T, want the codec of GF(2^16)", step.name, data, parity, enc)
		}
		want2 := leo16ExpectedSet(step.off)
		if codec.kernels != want2 {
			t.Errorf("%s: the codec runs %s, want %s", step.name, leo16SetName(codec.kernels), leo16SetName(want2))
		}
		name := "<unset>"
		if codec.kernels != nil {
			name = codec.kernels.name
		}
		t.Logf("%-36s %#04x: %s", step.name, step.off, name)

		leoCheckSetCodesAlike(t, step.name, enc, data, parity, size, leo16KernelSeed, &want)
	}
	if len(leoKernelSetsOf16) == 0 {
		t.Log("this CPU runs no set of kernels: every codec above multiplies with the Go loops")
	}
}

// leo16SetName is the name a failure reports for a set of kernels, which is the empty set's own name
// where a codec has no set at all.
func leo16SetName(set *leoKernelSet16) string {
	if set == nil {
		return "the Go loops"
	}
	return set.name
}

// leo16GroupTriples are the three skew entries of one group of a transform. A check of the kernel of
// four buffers walks them. The check covers the two combinations of the zero element a transform
// reaches: none of the three, and the first two of them. The pair of layers of a group reads the three
// entries of the window at indices d-1, 2d-1 and 3d-1. The stride d of the first of the two layers is
// a power of four or twice one. The skew table holds the zero element at exactly the indices that are
// a power of two minus one. Of the three entries, d-1 and 2d-1 are such indices and 3d-1 is not. That
// leaves the two combinations above. The triples are built from the constants of
// leo16KernelExponents, cycled over the slots. Each cycled triple holds three distinct constants, and
// every constant reaches all three slots.
func leo16GroupTriples(stride int) [][3]ffe16 {
	drawn := leo16KernelExponents()[2:]
	out := make([][3]ffe16, 0, len(drawn)/stride*2+3)
	for i := 0; i < len(drawn); i += stride {
		s1 := drawn[i]
		s2 := drawn[(i+1)%len(drawn)]
		s3 := drawn[(i+7)%len(drawn)]
		out = append(out, [3]ffe16{s1, s2, s3}, [3]ffe16{q16, q16, s3})
	}
	out = append(out,
		[3]ffe16{0, 0, drawn[0]},        // the two constants of the multiplier one
		[3]ffe16{drawn[0], drawn[0], 0}, // and the third of them
		[3]ffe16{q16, q16, 0},           // with the zero element of the pair below them
	)
	return out
}

// leo16GroupRuns is one run of element values per buffer of a group, each drawn in its own order.
var leo16GroupRuns = [4][]byte{
	leo16KernelPermutation(leo16KernelSeed + 2),
	leo16KernelPermutation(leo16KernelSeed + 3),
	leo16KernelPermutation(leo16KernelSeed + 4),
	leo16KernelPermutation(leo16KernelSeed + 5),
}

// leo16GroupInputs answers the window that starts at offset at of the four runs of element values, one
// run per buffer of the group. The four runs hold the same bytes in four orders, so no two buffers of a
// call hold the same bytes. A kernel that reads the slice headers of the block of four in the wrong
// order is caught. A kernel that hands a constant of the group to the wrong pair of buffers is caught
// too.
func leo16GroupInputs(at, width int) [4][]byte {
	var out [4][]byte
	for i := range out {
		out[i] = leo16GroupRuns[i][at : at+width]
	}
	return out
}

// leo16GroupLoops is the reference every kernel of four buffers has to answer the bytes of. The
// function runs the four butterflies of two buffers with the Go loops of the package, which is what
// the kernel of four buffers stands for. The four buffers of the group are bufs[0], bufs[1], bufs[2]
// and bufs[3]. The order of the four calls is the order of one group of the inverse transform or of
// the forward transform.
func leo16GroupLoops(bufs [][]byte, s1, s2, s3 ffe16, width int, inverse bool) {
	if inverse {
		leoIFFT16(nil, nil, bufs[0], bufs[1], s1, width)
		leoIFFT16(nil, nil, bufs[2], bufs[3], s3, width)
		leoIFFT16(nil, nil, bufs[0], bufs[2], s2, width)
		leoIFFT16(nil, nil, bufs[1], bufs[3], s2, width)
		return
	}
	leoFFT16(nil, nil, bufs[0], bufs[2], s2, width)
	leoFFT16(nil, nil, bufs[1], bufs[3], s2, width)
	leoFFT16(nil, nil, bufs[0], bufs[1], s1, width)
	leoFFT16(nil, nil, bufs[2], bufs[3], s3, width)
}

// TestLeopard16GroupKernelsMatchTheGoLoops guards the invariant that every kernel of four buffers of
// every set this CPU can run writes the bytes the four butterflies of two buffers write. Both
// transforms are covered, at every length a shard comes in. The check walks the three skew entries of a
// group in both of the combinations of the zero element a transform reaches. A set that covers 128-byte
// blocks is also checked at the widths that leave a unit of a shard below its last block. That boundary
// is where the Go butterflies of leoGroup16 hand the four buffers over from the kernel to the loop.
//
// The check names the four buffers as the slice headers of a block of four. The check names the pair of
// layers as one call of leoGroup16, which is how the two transforms of a codec reach the kernel. The
// reference runs the four butterflies of the same order with the Go loops of the package. A kernel that
// reads the three constants of the group in the wrong order shows up as a byte of disagreement. A
// kernel that leaves one of the four buffers half written shows up the same way.
func TestLeopard16GroupKernelsMatchTheGoLoops(t *testing.T) {
	initFF16()
	ways := leo16WaysOfMultiplying()[1:]
	if len(ways) == 0 {
		t.Log("this build installs no set of kernels: the butterflies of four buffers run no kernel")
		return
	}
	calls := 0
	for _, way := range ways {
		set := way.set
		installed := set.ifft4 != nil || set.fft4 != nil || set.ifft4No12 != nil || set.fft4No12 != nil
		if installed && (set.ifft4 == nil || set.fft4 == nil || set.ifft4No12 == nil ||
			set.fft4No12 == nil || set.consts4 == nil) {
			t.Errorf("%s: the set installs part of the kernels of four buffers, which the transforms cannot use", way.name)
			continue
		}
		if !installed {
			// A set that installs no kernel of four buffers has to answer none for any group of the
			// two kinds a transform reaches. The caller reads the answer of leoGroupKernel16 as the
			// sign to call the kernel leoGroupKernel16 names.
			for _, tr := range leo16GroupTriples(16) {
				for _, inverse := range []bool{true, false} {
					if group := leoGroupKernel16(set, tr[0], tr[1], tr[2], inverse); group != nil {
						t.Errorf("%s: the set installs no kernel of four buffers yet answers one for the entries %d, %d, %d of the %s transform",
							way.name, tr[0], tr[1], tr[2], leo16GroupKind(inverse))
					}
				}
			}
			t.Logf("%s: installs no kernel of four buffers: its transforms run the four butterflies of two buffers", way.name)
			continue
		}
		// A group whose three entries mix the zero element in a way the transforms of the package
		// never reach has no kernel of its own. That is the sign to the caller to run the four
		// butterflies over the whole width. Of the eight mixes of the zero element the three entries
		// allow, leo16GroupTriples names the two that have a kernel.
		one := leo16KernelExponents()[2]
		for _, tr := range [][3]ffe16{
			{q16, one, one}, {one, q16, one}, {one, one, q16},
			{q16, one, q16}, {one, q16, q16}, {q16, q16, q16},
		} {
			for _, inverse := range []bool{true, false} {
				if group := leoGroupKernel16(set, tr[0], tr[1], tr[2], inverse); group != nil {
					t.Errorf("%s: the entries %d, %d, %d of the %s transform reach a kernel, which no transform of the package asks for",
						way.name, tr[0], tr[1], tr[2], leo16GroupKind(inverse))
				}
			}
		}
		if group := leoGroupKernel16(nil, one, one, one, true); group != nil {
			t.Errorf("%s: no set of kernels answers a kernel of four buffers, %v", way.name, group != nil)
		}

		for _, inverse := range []bool{true, false} {
			whole, no12 := set.ifft4, set.ifft4No12
			if !inverse {
				whole, no12 = set.fft4, set.fft4No12
			}
			// A function value names no type that Go allows comparing with another, so the check
			// compares the entry point each of the two answers stands for. A kernel field that
			// names the wrong generated function of the set shows up here.
			wholeAt, no12At := reflect.ValueOf(whole).Pointer(), reflect.ValueOf(no12).Pointer()
			for _, width := range leo16KernelLengths {
				// The widest length is a whole run of element values, which no set of checks
				// needs under every constant; the narrow ones carry all of them.
				stride := 1
				if width > 4*shardUnit16 {
					stride = 8
				}
				for _, at := range leo16KernelWindows(width) {
					for _, tr := range leo16GroupTriples(stride) {
						group := leoGroupKernel16(set, tr[0], tr[1], tr[2], inverse)
						if group == nil {
							t.Errorf("%s: no kernel of four buffers for the entries %d, %d, %d of the %s transform",
								way.name, tr[0], tr[1], tr[2], leo16GroupKind(inverse))
							continue
						}
						if at := reflect.ValueOf(group).Pointer(); at != wholeAt && at != no12At {
							t.Errorf("%s: the entries %d, %d, %d of the %s transform name a kernel of four buffers that is none of the four of the set",
								way.name, tr[0], tr[1], tr[2], leo16GroupKind(inverse))
							continue
						}
						ref := leo16GroupBuffers(at, width)
						got := leo16GroupBuffers(at, width)
						leo16GroupLoops(ref[:], tr[0], tr[1], tr[2], width, inverse)
						leoGroup16(set, nil, got[:], 0, 1, tr[0], tr[1], tr[2], width, group, inverse)
						calls++
						for i := range ref {
							if first := firstDiff(ref[i], got[i]); first < len(ref[i]) {
								t.Errorf("%s: the kernel of four buffers of the %s transform over %d bytes at offset %d, entries %d, %d, %d, writes buffer %d to byte %d as %#02x, the four butterflies have %#02x",
									way.name, leo16GroupKind(inverse), width, at,
									tr[0], tr[1], tr[2], i, first, ref[i][first], got[i][first])
							}
						}
					}
				}
			}
		}
	}
	t.Logf("%d calls of the kernel of four buffers over %d sets", calls, len(ways))
}

// leo16GroupKind names the transform one check of the kernel of four buffers runs.
func leo16GroupKind(inverse bool) string {
	if inverse {
		return "inverse"
	}
	return "forward"
}

// leo16GroupBuffers answers the four buffers of one check. Each buffer is a fresh copy of the window
// that starts at offset at of one of the four runs of element values. No two buffers of a call then
// hold the same bytes, and a kernel that reads or writes the wrong one of them is caught.
func leo16GroupBuffers(at, width int) [4][]byte {
	in := leo16GroupInputs(at, width)
	var out [4][]byte
	for i := range out {
		out[i] = bytes.Clone(in[i])
	}
	return out
}

// leo16SetNamed is the set of kernels this CPU runs whose kernels share the name, or nil where this CPU
// runs no such set.
func leo16SetNamed(name string) *leoKernelSet16 {
	for i := range leoKernelSetsOf16 {
		if leoKernelSetsOf16[i].name == name {
			return &leoKernelSetsOf16[i]
		}
	}
	return nil
}
