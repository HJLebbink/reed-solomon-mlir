package reedsolomon

import "encoding/binary"

// The kernels of the binary XOR of two buffers, and the one entry every call of that XOR goes
// through.
//
// A codec needs the XOR of two buffers where it merges a difference into a shard, where a butterfly
// layer of a transform leaves the sum of a pair in one of the two buffers, and where it writes the sum
// of two buffers into a third one. The places are [reedSolomon.updateRange] of an update,
// [reedSolomon.mergeDecoded] of a rebuild that joins two partial decodings, and the transforms of the
// two Leopard codecs. Beside them, two calls of the low level view of the fields reach the same entry
// without naming a codec at all: the two of [LowLevel.GF16MulSliceXor], whose constant may name the
// multiplier that leaves a butterfly nothing to multiply, and [LowLevel.GalMulSliceXor] with the
// coefficient 1, whose product is the plain sum of the two slices. Such a call names no codec, so the
// set it hands the entry is the one the CPU runs, which is what [xorKernelOf] answers for no options.
//
// A set of kernels covers whole groups of bytes and leaves the bytes a call holds below its last group
// behind, which the eight-byte loop of this file then finishes. A set is therefore free of any
// knowledge of the length of a shard: the entry cuts the call at the last whole group, hands the two
// slices of that count to the kernel, and runs the loop over what is left.
//
// The kernels are declared by the generated files of their processor. The file beside those names the
// sets of the architecture and installs the ones this CPU runs. Where a build carries no kernel, the
// list of sets stays empty and every call runs the loop, which is also the way a build without the
// tags the generated files ask for runs.

// xorKernelSet is the set of kernels of the binary XOR family one instruction set gives: the kernel
// that adds a buffer into what it writes, the kernel that writes the binary XOR of two buffers into a
// third one, and the count of bytes a group of the two covers. A build that carries no kernel of a
// call leaves the field of that call nil.
type xorKernelSet struct {
	// name is the prefix the kernels of the set share, which is what a check that forces the set
	// reports.
	name string

	// group is the count of bytes one iteration of the kernels covers. The kernels write whole groups
	// and leave the bytes below the last one as they were, so the caller finishes such a tail with the
	// loop of this file.
	group int

	// needs names the instruction sets that leave this set no candidate for a codec once an option of
	// this package has taken one of them away. The sets of an architecture whose options leave them
	// alone name nothing, which is the case of arm64.
	needs isaMask

	// into adds the buffer it is given second into the buffer it is given first, over the whole groups
	// of the length of the destination.
	into func(dst, src []byte)

	// to writes the binary XOR of the two buffers it is given second and third over the whole groups
	// of the length of the destination.
	to func(dst, left, right []byte)
}

// wholeGroups is the count of bytes of width the kernels of set cover as whole groups. The bytes of
// the width behind that count are the tail one call leaves below its last group, which the loop of
// this file finishes.
func (k *xorKernelSet) wholeGroups(width int) int {
	return width &^ (k.group - 1)
}

// xorKernelSetsOfCPU holds every set this CPU can run, the one it prefers last, so that a check can
// force one of them at a time and name the one it reached. The file that installs the kernels of an
// instruction set fills it. A build that installs no set leaves it empty, and every call runs the
// loop of this file.
var xorKernelSetsOfCPU []xorKernelSet

// xorKernelOf is the set of kernels the binary XOR of a codec runs once the instruction set options
// took the sets named by off away. The walk starts at the end of xorKernelSetsOfCPU, where the set
// this CPU prefers stands, and answers the first set that no option took away. A build that installed
// no set, and a codec that has every set of its CPU taken away, is answered with nil, which is the
// sign to run the loop of this file over every byte of the call.
func xorKernelOf(off isaMask) *xorKernelSet {
	for i := len(xorKernelSetsOfCPU) - 1; i >= 0; i-- {
		if set := &xorKernelSetsOfCPU[i]; set.needs&off == 0 {
			return set
		}
	}
	return nil
}

// xorSlices adds the bytes src holds into the bytes of the same length that dst holds, where adding is
// the binary XOR. Where kernels names a set, its kernel adds the two buffers over the whole groups of
// the shorter of the two and the loop below finishes the bytes the last group left behind, which is
// what a codec without a set runs over the whole length.
func xorSlices(kernels *xorKernelSet, dst, src []byte) {
	n := min(len(dst), len(src))
	if kernels == nil {
		xorInto(dst[:n], src[:n])
		return
	}
	whole := kernels.wholeGroups(n)
	if whole > 0 {
		kernels.into(dst[:whole], src[:whole])
	}
	xorInto(dst[whole:n], src[whole:n])
}

// xorSlicesTo writes the binary XOR of the bytes that left and right hold over the bytes of the same
// length that dst holds. Where kernels names a set, its kernel writes the sum over the whole groups of
// the shortest of the three buffers, and the loop below finishes the bytes the last group left behind.
func xorSlicesTo(kernels *xorKernelSet, dst, left, right []byte) {
	n := min(len(dst), min(len(left), len(right)))
	if kernels == nil {
		xorTo(dst[:n], left[:n], right[:n])
		return
	}
	whole := kernels.wholeGroups(n)
	if whole > 0 {
		kernels.to(dst[:whole], left[:whole], right[:whole])
	}
	xorTo(dst[whole:n], left[whole:n], right[whole:n])
}

// xorInto adds the bytes src holds into the bytes of the same length that dst holds. It runs the loop
// of xorTo with dst as the left operand. xorTo reads each word of dst before it writes that word.
func xorInto(dst, src []byte) {
	xorTo(dst, dst, src)
}

// xorTo writes the binary XOR of the bytes that left and right hold over the bytes of the same
// length that dst holds, eight bytes at a time, and finishes the bytes below the last whole count of
// eight one byte at a time. It is the loop a build without a kernel of the family runs over a whole
// call.
func xorTo(dst, left, right []byte) {
	n := min(len(dst), min(len(left), len(right)))
	d, l, r := dst[:n], left[:n], right[:n]
	for i := 0; i+8 <= n; i += 8 {
		binary.LittleEndian.PutUint64(d[i:i+8],
			binary.LittleEndian.Uint64(l[i:i+8])^binary.LittleEndian.Uint64(r[i:i+8]))
	}
	for i := n &^ 7; i < n; i++ {
		d[i] = l[i] ^ r[i]
	}
}
