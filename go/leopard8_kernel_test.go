package reedsolomon

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
)

// The checks of this file cover every kernel set of the GF(2^8) Leopard codec and the portable path.
// A kernel set and the portable path must leave the same bytes in the buffers of the calls that
// multiply a buffer by one field constant. Three of those calls hold one kernel each. The fourth call
// is the fused load of the first layer of a group. That call runs the multiply kernel and then the
// binary XOR of two buffers, so a check of its own compares the fused load.
//
// The expected bytes are what the same call leaves with no kernel installed. The comparison needs no
// second copy of the arithmetic. TestLeopard8EncodeMatchesTheGoCodec and
// TestLeopard8RebuildMatchesTheGoCodec cover the portable path on its own, and both tests answer
// against the tables of the reference codec of the Go package. The replay check of this file runs both
// tests again for every set.
//
// A call takes the set it multiplies with as its argument. A check therefore names a set to the call,
// which reaches the sets a codec of this CPU would never pick. The two butterflies of a set that reads
// the pair of nibble tables differ from the two butterflies of a set that reads the bit matrix. The two
// kinds of set differ by the shape of that read alone. A check of one kind never reaches the butterflies
// of the other kind unless the check names them.

// leo8KernelLengths are the buffer lengths of a comparison, counted in bytes. The lengths cover how the
// two paths of a call hand a buffer over to each other. 40 is below one unit of [leo8Unit] bytes, so only
// the portable path runs a call on it. 64 is one unit and the block of the narrow kernels. 128 is the
// block of the widest kernels. 192 and 320 are counts of an odd number of units. 216 is not a multiple of
// a unit at all. On such a length a call runs its kernel over the whole blocks of the buffer, and the call
// runs its own loop over the bytes the last block leaves.
var leo8KernelLengths = []int{40, 64, 128, 192, 320, 216}

// leo8KernelOffsets shift the bytes of a test pair. The bytes of one buffer of one length reach as far
// as its length, so the offsets of a length together carry every byte value through both buffers.
var leo8KernelOffsets = []int{0, 64, 128, 192}

// leo8Way is one way the package has of multiplying a buffer by a constant: the name a check reports and
// the set to hand the call. No set names the portable path.
type leo8Way struct {
	name string
	set  *leoKernelSet8
}

// leo8WaysOfMultiplying lists the portable path and every set this CPU can run. A build that installs no
// set has the portable path alone.
func leo8WaysOfMultiplying() []leo8Way {
	ways := []leo8Way{{name: "portable"}}
	for i := range leoKernelSetsOf8 {
		ways = append(ways, leo8Way{name: leoKernelSetsOf8[i].name, set: &leoKernelSetsOf8[i]})
	}
	return ways
}

// leo8WayNames names the ways of multiplying in a line a check logs, which is where a run on a machine
// says which of the sets it reached.
func leo8WayNames(ways []leo8Way) string {
	names := make([]string, 0, len(ways))
	for _, way := range ways {
		names = append(names, way.name)
	}
	return strings.Join(names, ", ")
}

// leo8ForceCodecs makes every later codec of GF(2^8) that newLeopardFF8 answers multiply with the
// kernels of set. Where set names nothing, leo8ForceCodecs selects the portable path. The returned
// function hands the choice back to what the build installs. A codec keeps its set from the moment
// newLeopardFF8 builds the codec. A check of one set through a codec therefore needs this instead of
// naming the set to a call.
func leo8ForceCodecs(set *leoKernelSet8) func() {
	leopard8InitConstants()
	kernels, forced := leo8CodecKernels, leo8CodecForced
	leo8CodecKernels, leo8CodecForced = set, true
	return func() {
		leo8CodecKernels, leo8CodecForced = kernels, forced
	}
}

// leo8CodecKernels is the set of kernels a check forced upon the codecs newLeopardFF8 answers, and
// leo8CodecForced says whether a check forced one at all. leo8ApplyForcedSet gives the set to a codec
// the replay of the record file just built.
var (
	leo8CodecKernels *leoKernelSet8
	leo8CodecForced  bool
)

// leo8ApplyForcedSet gives built the set of kernels a check forced upon newLeopardFF8, where a check
// forced one. The record file replay builds its codecs itself, and this is how the check of one set
// reaches them.
func leo8ApplyForcedSet(built *leopardFF8) {
	if leo8CodecForced {
		built.kernels = leo8CodecKernels
	}
}

// leo8Call is one of the three calls that multiply a buffer of the GF(2^8) codec by one field constant.
type leo8Call int

const (
	// leo8InverseCall is the butterfly of the inverse transform, leo8ForwardCall that of the forward
	// one, and leo8MultiplyCall the multiply of a whole buffer by one constant.
	leo8InverseCall leo8Call = iota
	leo8ForwardCall
	leo8MultiplyCall
)

// leo8Calls names the three calls in the order a comparison runs them.
var leo8Calls = []leo8Call{leo8InverseCall, leo8ForwardCall, leo8MultiplyCall}

// apply runs the call over the two buffers. The call multiplies with the multiplier of the exponent the
// test names and with the kernels of the set the way names. A nil set leaves every byte of the call to
// the portable loops. A multiply of a whole buffer has no case of the multiplier zero, so the multiply
// takes no exponent below zero. The binary XOR of a butterfly runs the Go loop of xor_kernel.go. That
// Go loop is what a codec without a set of that family runs, and TestXorKernelsMatchTheGoLoop compares
// the kernels of that family with the Go loop.
func (c leo8Call) apply(kernels *leoKernelSet8, lower, higher []byte, exponent int) {
	switch c {
	case leo8InverseCall:
		leo8InvButterfly(kernels, nil, lower, higher, leo8TestCoef(kernels, exponent))
	case leo8ForwardCall:
		leo8FwdButterfly(kernels, nil, lower, higher, leo8TestCoef(kernels, exponent))
	case leo8MultiplyCall:
		leo8MulSet(kernels, lower, higher, leo8TestCoef(kernels, exponent))
	}
}

// hasZeroCase reports whether the call has a case of the multiplier zero, which is the one case a
// butterfly has that a multiply of a whole buffer does not.
func (c leo8Call) hasZeroCase() bool { return c != leo8MultiplyCall }

// leo8TestCoef is the multiplier of one case of a comparison. Every coefficient holds the multiply row
// of the exponent. A set of kernels names two further reads of the constant its own kernels were built
// to look at. The coefficient of such a set holds those two reads beside the row. The negative exponent
// is the case that names the multiplier zero, which has no row and no read of a constant at all.
func leo8TestCoef(kernels *leoKernelSet8, exponent int) leo8Coef {
	if exponent < 0 {
		return leo8Row(kernels, leo8Cycle)
	}
	return leo8CoefOf(kernels, byte(exponent))
}

// leo8KernelPair returns the two buffers of one run. The lower buffer holds a run of field elements
// that starts at the offset. The higher buffer holds the same run half a field further on. The two
// buffers of a run therefore hold different bytes, and the offsets of one length hand every byte value
// to both buffers. Every byte the call handed back is marked in seen.
func leo8KernelPair(length, offset int, seen *[leo8Elements]bool) ([]byte, []byte) {
	lower, higher := make([]byte, length), make([]byte, length)
	for i := range lower {
		lower[i] = byte(i + offset)
		higher[i] = byte(i + offset + leo8Elements/2)
		seen[lower[i]] = true
		seen[higher[i]] = true
	}
	return lower, higher
}

// leo8RunPair runs one call over copies of the pair and returns what the two copies hold afterwards, so
// that the next run starts from the same bytes.
func leo8RunPair(call leo8Call, kernels *leoKernelSet8, lower, higher []byte, exponent int) ([]byte, []byte) {
	gotLower, gotHigher := bytes.Clone(lower), bytes.Clone(higher)
	call.apply(kernels, gotLower, gotHigher, exponent)
	return gotLower, gotHigher
}

// TestLeopard8KernelSetsMatchThePortableCalls compares each kernel set this CPU can run with the
// portable path, one call at a time. The invariant it guards is that a kernel of the GF(2^8) codec
// multiplies by the products of the multiply row of the same constant, byte for byte. A call is asked
// for any length and any bytes, and the kernel multiplies over both. The buffers of a run therefore
// hold every byte value across the offsets. The cases cover the multiplier zero, the multiplier one of
// exponent 0, the multiplier one of exponent [leo8Cycle], and every other exponent of the field.
func TestLeopard8KernelSetsMatchThePortableCalls(t *testing.T) {
	leopard8InitConstants()
	leo8EnsureTabs()
	if len(leoKernelSetsOf8) == 0 {
		t.Skip("this build installs no set of kernels of GF(2^8), so no multiply kernel is kept out and nothing is compared")
	}
	for i := range leoKernelSetsOf8 {
		set := &leoKernelSetsOf8[i]
		t.Logf("set %s: block %d, needs %#04x, tabs %#02x, pass %d, multiply step %d",
			set.name, set.block, set.needs, set.tabs, set.block, set.mulStep)
	}
	ways := leo8WaysOfMultiplying()
	t.Logf("this CPU runs %d ways of multiplying GF(2^8): %s", len(ways), leo8WayNames(ways))
	var seen [leo8Elements]bool
	calls := 0
	for _, way := range ways[1:] {
		t.Run(way.name, func(t *testing.T) {
			for _, length := range leo8KernelLengths {
				for _, offset := range leo8KernelOffsets {
					lower, higher := leo8KernelPair(length, offset, &seen)
					for _, call := range leo8Calls {
						first := -1
						if !call.hasZeroCase() {
							first = 0
						}
						for exponent := first; exponent < leo8Elements; exponent++ {
							wantLower, wantHigher := leo8RunPair(call, nil, lower, higher, exponent)
							gotLower, gotHigher := leo8RunPair(call, way.set, lower, higher, exponent)
							calls++
							if !bytes.Equal(gotLower, wantLower) || !bytes.Equal(gotHigher, wantHigher) {
								// A pair that holds the same bytes names its last byte, which is the same in both.
								atLower := min(firstDiff(gotLower, wantLower), len(gotLower)-1)
								atHigher := min(firstDiff(gotHigher, wantHigher), len(gotHigher)-1)
								t.Fatalf("%s, %d bytes at offset %d, %s by exponent %d: byte %d of the lower buffer is %02x, where the portable path leaves %02x; byte %d of the higher buffer is %02x, where the portable path leaves %02x",
									way.name, length, offset, leo8CallName(call), exponent,
									atLower, gotLower[atLower], wantLower[atLower],
									atHigher, gotHigher[atHigher], wantHigher[atHigher])
							}
						}
					}
				}
			}
		})
	}
	t.Logf("%d pairs of calls over %d lengths, %d offsets and %d calls", calls,
		len(leo8KernelLengths), len(leo8KernelOffsets), len(leo8Calls))
	for value, hit := range seen {
		if !hit {
			t.Fatalf("no run ever handed byte value %#x to a call, so the comparison of the buffers says nothing about it", value)
		}
	}
}

// leo8CallName names one call in the message of a failure.
func leo8CallName(call leo8Call) string {
	switch call {
	case leo8InverseCall:
		return "the inverse butterfly"
	case leo8ForwardCall:
		return "the forward butterfly"
	case leo8MultiplyCall:
		return "the multiply of a buffer"
	}
	return "an unknown call"
}

// leo8LoadQuartet returns the four buffers of one run of the fused load. The two inputs hold a run of
// field elements that starts at the offset and the same run half a field further on. The two outputs
// hold two other runs, which the load overwrites. Every byte the load was handed is marked in seen. The
// load takes the two lists as separate buffers rather than as one run cut in two. The load writes one
// output while reading the other, and the two kernels of the multiply rely on that.
func leo8LoadQuartet(length, offset int, seen *[leo8Elements]bool) (lowerOut, higherOut, lowerIn, higherIn []byte) {
	lowerOut, higherOut = make([]byte, length), make([]byte, length)
	lowerIn, higherIn = make([]byte, length), make([]byte, length)
	for i := range lowerIn {
		lowerIn[i] = byte(i + offset)
		higherIn[i] = byte(i + offset + leo8Elements/2)
		lowerOut[i] = byte(i + offset + leo8Elements/4)
		higherOut[i] = byte(i + offset + 3*leo8Elements/4)
		seen[lowerIn[i]] = true
		seen[higherIn[i]] = true
		seen[lowerOut[i]] = true
		seen[higherOut[i]] = true
	}
	return lowerOut, higherOut, lowerIn, higherIn
}

// leo8RunLoad runs the fused load of the first layer over copies of the two outputs. leo8RunLoad
// returns what the copies hold afterwards, so the next run starts from the same bytes. The two inputs
// are read only and need no copy. The binary XOR of the load runs the Go loop of xor_kernel.go, as in
// [leo8Call.apply].
func leo8RunLoad(kernels *leoKernelSet8, lowerOut, higherOut, lowerIn, higherIn []byte, exponent int) ([]byte, []byte) {
	gotLower, gotHigher := bytes.Clone(lowerOut), bytes.Clone(higherOut)
	leo8InvLoad(kernels, nil, gotLower, gotHigher, lowerIn, higherIn, leo8TestCoef(kernels, exponent))
	return gotLower, gotHigher
}

// TestLeopard8KernelSetsMatchThePortableLoad compares each kernel set this CPU can run with the portable
// path over the fourth call that multiplies a buffer of the codec by one field constant. That call is the
// fused load of the first layer of a group. The load writes the sum of the two inputs into the higher
// output, and the lower input plus the product of that sum with the constant into the lower output. Where
// the codec runs a set, that multiply runs as the multiply kernel of the set followed by the binary XOR
// of two buffers. The pair of passes stands in for the one loop of the portable path. The composition of
// the two needs a check of its own beside the check of the calls that hold one kernel each.
func TestLeopard8KernelSetsMatchThePortableLoad(t *testing.T) {
	leopard8InitConstants()
	leo8EnsureTabs()
	if len(leoKernelSetsOf8) == 0 {
		t.Skip("this build installs no set of kernels of GF(2^8), so no multiply kernel is kept out and nothing is compared")
	}
	var seen [leo8Elements]bool
	calls := 0
	for i := range leoKernelSetsOf8 {
		set := &leoKernelSetsOf8[i]
		t.Run(set.name, func(t *testing.T) {
			for _, length := range leo8KernelLengths {
				for _, offset := range leo8KernelOffsets {
					lowerOut, higherOut, lowerIn, higherIn := leo8LoadQuartet(length, offset, &seen)
					for exponent := -1; exponent < leo8Elements; exponent++ {
						wantLower, wantHigher := leo8RunLoad(nil, lowerOut, higherOut, lowerIn, higherIn, exponent)
						gotLower, gotHigher := leo8RunLoad(set, lowerOut, higherOut, lowerIn, higherIn, exponent)
						calls++
						if !bytes.Equal(gotLower, wantLower) || !bytes.Equal(gotHigher, wantHigher) {
							// A pair that holds the same bytes names its last byte, which is the same in both.
							atLower := min(firstDiff(gotLower, wantLower), len(gotLower)-1)
							atHigher := min(firstDiff(gotHigher, wantHigher), len(gotHigher)-1)
							t.Fatalf("%s, %d bytes at offset %d, the load of the first layer by exponent %d: byte %d of the lower output is %02x, where the portable path leaves %02x; byte %d of the higher output is %02x, where the portable path leaves %02x",
								set.name, length, offset, exponent,
								atLower, gotLower[atLower], wantLower[atLower],
								atHigher, gotHigher[atHigher], wantHigher[atHigher])
						}
					}
				}
			}
		})
	}
	t.Logf("%d pairs of loads over %d lengths and %d offsets", calls,
		len(leo8KernelLengths), len(leo8KernelOffsets))
	for value, hit := range seen {
		if !hit {
			t.Fatalf("no run ever handed byte value %#x to the load, so the comparison of the buffers says nothing about it", value)
		}
	}
}

// TestLeopard8KernelSetsReplayTheVectors runs the replay of the records of the reference codec through
// every kernel set this CPU can run. The replay checks each set over a whole transform of a whole block
// instead of over one call at a time. The replay gives each codec it builds the set that the check
// forced, which reaches a set the codec of this CPU would never pick.
func TestLeopard8KernelSetsReplayTheVectors(t *testing.T) {
	ways := leo8WaysOfMultiplying()
	t.Logf("this CPU runs %d ways of multiplying GF(2^8): %s", len(ways), leo8WayNames(ways))
	for _, way := range ways {
		t.Run(way.name, func(t *testing.T) {
			restore := leo8ForceCodecs(way.set)
			defer restore()
			TestLeopard8EncodeMatchesTheGoCodec(t)
			TestLeopard8RebuildMatchesTheGoCodec(t)
		})
	}
}

// leo8BenchWays returns the ways of multiplying that the benchmark of the kernels compares. The ways are
// every entry of [leo8WaysOfMultiplying], plus each kernel set again with the multiply of a buffer taken
// away. The row of a set without the multiply shows what the two butterflies alone earn. The row of the
// same set whole shows what the multiply kernel adds on top of that.
func leo8BenchWays() []leo8Way {
	ways := leo8WaysOfMultiplying()
	bench := make([]leo8Way, 0, 2*len(ways))
	for _, way := range ways {
		bench = append(bench, way)
		if way.set == nil {
			continue
		}
		trimmed := *way.set
		trimmed.mul, trimmed.mulStep = nil, 0
		bench = append(bench, leo8Way{name: way.name + "-no-multiply", set: &trimmed})
	}
	return bench
}

// BenchmarkLeopard8KernelCodes times the encode and the rebuild of the shapes of the family. The
// benchmark covers every way this build can multiply a buffer, in one run of one test binary. The rows
// of [BenchmarkLeopard16Encode] and [BenchmarkLeopard16Reconstruct] are the control. No call of the
// GF(2^16) codec reads a table or a kernel of the family of the GF(2^8) codec, so those rows must not
// move.
func BenchmarkLeopard8KernelCodes(b *testing.B) {
	for _, way := range leo8BenchWays() {
		b.Run(way.name, func(b *testing.B) {
			restore := leo8ForceCodecs(way.set)
			defer restore()
			for _, shape := range leopard8BenchShapes {
				name := fmt.Sprintf("%dx%d", shape[0], shape[1])
				b.Run("encode/"+name, func(b *testing.B) {
					enc := leo8Codec(b, shape[0], shape[1])
					shards := leo8Block(b, enc, shape[0], shape[1], leopard8BenchSize, 0)
					leo8BenchEncode(b, enc, shards, shape)
				})
				b.Run("rebuild/"+name, func(b *testing.B) {
					enc := leo8Codec(b, shape[0], shape[1])
					whole := leo8Block(b, enc, shape[0], shape[1], leopard8BenchSize, 0)
					leo8BenchRebuild(b, enc, whole, shape)
				})
			}
		})
	}
}

// leo8GroupTriples are the three skew entries of a group that a comparison of the butterfly of four
// buffers hands the kernel. The first five triples hold no entry of the multiplier zero, which is the
// case the kernel of all three multiplies takes. The last three triples hold the multiplier zero in the
// first two entries, which is the case of the kernel that leaves those two multiplies out. The entries
// that name a multiplier of the field are drawn, and the multiplier one of exponent 0 and that of
// exponent 254 stand among them.
var leo8GroupTriples = [][3]byte{
	{0, 0, 0},
	{1, 2, 3},
	{40, 90, 137},
	{254, 1, 7},
	{17, 200, 63},
	{leo8Cycle, leo8Cycle, 0},
	{leo8Cycle, leo8Cycle, 137},
	{leo8Cycle, leo8Cycle, 254},
}

// leo8GroupMixes hold the entries of a group in the combinations no transform of the package reaches.
// Such a mix joins an entry of the multiplier zero with an entry that does not name the multiplier zero.
// No kernel exists for such a mix, so leo8GroupKernel8 answers nil to the caller. The caller then runs
// the four butterflies of two buffers over the group.
var leo8GroupMixes = [][3]byte{
	{leo8Cycle, 1, 2},
	{1, leo8Cycle, 2},
	{1, 2, leo8Cycle},
	{leo8Cycle, 1, leo8Cycle},
	{leo8Cycle, leo8Cycle, leo8Cycle},
}

// leo8GroupQuartet returns the four buffers of one run of the butterfly of four buffers. Each buffer
// holds a run of field elements a quarter of the field further on than the buffer before it. The four
// buffers of a run therefore hold different bytes, and the offsets of one length hand every byte value
// to all four of them. The buffers stand beside each other, and none of them is the other's half. The
// kernel reads the four buffers and writes the four buffers. Every byte a run was handed is marked in
// seen.
func leo8GroupQuartet(length, offset int, seen *[leo8Elements]bool) [][]byte {
	buf := make([][]byte, 4)
	for i := range buf {
		buf[i] = make([]byte, length)
		for j := range buf[i] {
			buf[i][j] = byte(j + offset + i*leo8Elements/4)
			seen[buf[i][j]] = true
		}
	}
	return buf
}

// leo8RunGroup runs the kernel of four buffers over a copy of the four buffers. leo8RunGroup returns
// what the copy holds afterwards, so the next run starts from the same bytes. The binary XOR of the
// butterflies that finish the bytes the kernel leaves behind runs the Go loop of xor_kernel.go, as in
// [leo8Call.apply].
func leo8RunGroup(kernels *leoKernelSet8, buf [][]byte, e1, e2, e3 byte, group func(shards [][]byte, n int, consts *leoTab48), inverse bool) [][]byte {
	got := make([][]byte, 4)
	for i := range got {
		got[i] = bytes.Clone(buf[i])
	}
	leo8Group8(kernels, nil, got, 0, 1, e1, e2, e3, group, inverse)
	return got
}

// TestLeopard8GroupKernelsMatchThePortableGroups compares the butterfly of four buffers of every set
// this CPU can run with the four butterflies of two buffers of the same order over the same bytes. The
// invariant it guards is that one pass over the four buffers of a group leaves the bytes the four
// butterflies leave. The pass leaves those bytes whatever the three skew entries of the group are and
// whatever the length of a buffer. The lengths of [leo8KernelLengths] cover three cases. The first case
// is a length with whole passes of the kernel. The second is the bytes below the last whole pass of the
// kernel, which the butterflies of two buffers finish. The third is a length below one pass of the
// kernel, where the butterflies of two buffers run the whole width. The two kinds of the three entries
// that the transforms reach are run for both directions, and every byte value of the field reaches every
// one of the four buffers.
func TestLeopard8GroupKernelsMatchThePortableGroups(t *testing.T) {
	leopard8InitConstants()
	leo8EnsureTabs()
	if len(leoKernelSetsOf8) == 0 {
		t.Skip("this build installs no set of kernels of GF(2^8), so no butterfly of four buffers is built and nothing is compared")
	}
	var seen [leo8Elements]bool
	runs := 0
	for i := range leoKernelSetsOf8 {
		set := &leoKernelSetsOf8[i]
		installed := set.ifft4 != nil || set.fft4 != nil || set.ifft4No12 != nil || set.fft4No12 != nil
		if !installed {
			t.Logf("set %s installs no butterfly of four buffers", set.name)
			continue
		}
		if set.ifft4 == nil || set.fft4 == nil || set.ifft4No12 == nil || set.fft4No12 == nil || set.consts4 == nil {
			t.Fatalf("set %s installs the butterfly of four buffers with a kernel or the read of the three constants missing", set.name)
		}
		for _, inverse := range []bool{true, false} {
			direction := "forward"
			if inverse {
				direction = "inverse"
			}
			t.Run(set.name+"-"+direction, func(t *testing.T) {
				for _, triple := range leo8GroupTriples {
					group := leoGroupKernel8(set, triple[0], triple[1], triple[2], inverse)
					if group == nil {
						t.Fatalf("%s, %s transform: the set answers no kernel of the entries %v, which hold no mix of the two kinds",
							set.name, direction, triple)
					}
					for _, length := range leo8KernelLengths {
						for _, offset := range leo8KernelOffsets {
							buf := leo8GroupQuartet(length, offset, &seen)
							want := make([][]byte, 4)
							for i := range want {
								want[i] = bytes.Clone(buf[i])
							}
							leo8GroupButterflies(nil, nil, want[0], want[1], want[2], want[3],
								leo8Row(nil, triple[0]), leo8Row(nil, triple[1]), leo8Row(nil, triple[2]), inverse)
							got := leo8RunGroup(set, buf, triple[0], triple[1], triple[2], group, inverse)
							runs++
							for i := range got {
								if !bytes.Equal(got[i], want[i]) {
									t.Fatalf("%s, %s transform, entries %v, %d bytes at offset %d: buffer %d holds % x at the first difference, where the four butterflies leave % x",
										set.name, direction, triple, length, offset, i,
										got[i][firstDiff(got[i], want[i]):min(firstDiff(got[i], want[i])+8, length)],
										want[i][firstDiff(got[i], want[i]):min(firstDiff(got[i], want[i])+8, length)])
								}
							}
						}
					}
				}
				for _, triple := range leo8GroupMixes {
					if group := leoGroupKernel8(set, triple[0], triple[1], triple[2], inverse); group != nil {
						t.Fatalf("%s, %s transform: the set answers a kernel of the entries %v, which mix the two kinds",
							set.name, direction, triple)
					}
				}
			})
		}
	}
	if runs == 0 {
		t.Skip("no set this build installs installs the butterfly of four buffers, so there is nothing to compare")
	}
	t.Logf("%d runs of the butterfly of four buffers over %d lengths and %d offsets", runs,
		len(leo8KernelLengths), len(leo8KernelOffsets))
	for value, hit := range seen {
		if !hit {
			t.Fatalf("no run ever handed byte value %#x to the butterfly of four buffers, so the comparison of the buffers says nothing about it", value)
		}
	}
}

// TestLeopard8GroupEntriesHaveTheTwoKindsTheTransformsReach walks the three skew entries of every block
// of every transform of the package. The test checks that each block is one of the two kinds the family
// writes a kernel for. The invariant the test guards is that no transform ever asks for a kernel of a
// mix of the two kinds. The skew table holds the multiplier zero at the positions of a power of two
// minus one. The three entries of a block are spaced by the stride of the layer below the block. Either
// the front pair of the three entries sits on such a position together or none of the three does.
// leo8GroupKernel8 answers nil for every other combination, which would send the group to the butterflies
// of two buffers. A kind outside those two would leave whole groups of a transform to the butterflies of
// two buffers.
func TestLeopard8GroupEntriesHaveTheTwoKindsTheTransformsReach(t *testing.T) {
	leopard8InitConstants()
	whole, front := 0, 0
	for _, size := range leo8TestSizes() {
		for _, base := range leo8TestWindows(size) {
			for limit := 1; limit <= size; limit++ {
				// The transform reads the entries at base+r+d, base+r+2d and base+r+3d of a block
				// whose start stays below limit, and the highest of those is below base+limit.
				if base+limit-1 >= len(leopard8Skew) {
					continue
				}
				for d := 1; 4*d <= size; d *= 4 {
					for r := 0; r < limit; r += 4 * d {
						mask := 0
						if leopard8Skew[base+r+d] == leo8Cycle {
							mask |= 1
						}
						if leopard8Skew[base+r+2*d] == leo8Cycle {
							mask |= 2
						}
						if leopard8Skew[base+r+3*d] == leo8Cycle {
							mask |= 4
						}
						switch mask {
						case 0:
							whole++
						case 3:
							front++
						default:
							t.Fatalf("size %d, window %d, limit %d: the block at r = %d and stride %d holds the skew entries %d, %d and %d, whose mask %d is neither of the two kinds",
								size, base, limit, r, d,
								leopard8Skew[base+r+d], leopard8Skew[base+r+2*d], leopard8Skew[base+r+3*d], mask)
						}
					}
				}
			}
		}
	}
	if whole == 0 || front == 0 {
		t.Fatalf("the walk of %d blocks of the whole multiplies and %d of the front pair found one kind only", whole, front)
	}
	t.Logf("%d blocks multiply with all three constants, %d leave the front pair out", whole, front)
}

// leo8TestSizes answers the transform sizes of the package. A size is a power of two that a transform
// of either field of eight bits runs. The sizes run from the smallest size that runs a pair of layers
// up to the widest size the field holds.
func leo8TestSizes() []int {
	sizes := make([]int, 0, 8)
	for size := 4; size <= leo8Elements; size *= 2 {
		sizes = append(sizes, size)
	}
	return sizes
}

// leo8TestWindows answers the windows a transform of the given size reads. The first window is the
// front of the skew table, the window of a rebuild and of the forward transform of an encode. Each
// later window sits one below the end of the group before it, which is the window of one data group of
// an encode.
func leo8TestWindows(size int) []int {
	windows := []int{-1}
	for group := size; group*2 <= leo8Elements; group += size {
		windows = append(windows, group-1)
	}
	return windows
}
