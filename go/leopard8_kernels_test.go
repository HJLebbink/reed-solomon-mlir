package reedsolomon

import (
	"bytes"
	"testing"
)

// TestLeopard8KernelSetsFollowTheOptions guards the invariant that the instruction set options of a
// codec decide the set of kernels that codec multiplies with. Every one of those sets must code the
// same bytes. The codecs are built through New, the way a caller builds them. The steps take the
// affine transform of GFNI, the byte shuffle of AVX2, or the 512-bit registers away, one at a time and
// in every combination of those. leo8ExpectedSet names the set that this CPU and those options leave
// the codec with. leo8ExpectedSet answers nil, the portable loops, where the codec is left no set.
func TestLeopard8KernelSetsFollowTheOptions(t *testing.T) {
	const data, parity, size = 12, 4, 4096
	steps := []struct {
		name string
		off  isaMask
		opt  Option
	}{
		{name: "WithGFNI(false)", off: isaGFNI512, opt: WithGFNI(false)},
		{name: "WithAVXGFNI(false)", off: isaGFNI256, opt: WithAVXGFNI(false)},
		{name: "WithAVX2(false)", off: isaAVX2, opt: WithAVX2(false)},
		{name: "WithAVX512(false)", off: isaAVX512, opt: WithAVX512(false)},
	}
	var want [][]byte
	for pick := range 1 << len(steps) {
		name := "no option"
		var off isaMask
		opts := []Option{WithLeopardGF(true)}
		for i, step := range steps {
			if pick&(1<<i) == 0 {
				continue
			}
			name += " + " + step.name
			off |= step.off
			opts = append(opts, step.opt)
		}
		enc, err := New(data, parity, opts...)
		if err != nil {
			t.Fatalf("%s: New(%d, %d): %v", name, data, parity, err)
		}
		codec, ok := enc.(*leopardFF8)
		if !ok {
			t.Fatalf("%s: New(%d, %d) answered a %T, want the codec of GF(2^8)", name, data, parity, enc)
		}
		if wantSet, want2 := leo8SetName(codec.kernels), leo8SetName(leo8ExpectedSet(off)); wantSet != want2 {
			t.Errorf("%s: the codec multiplies with %s, want %s", name, wantSet, want2)
		}
		t.Logf("%-72s %#04x: %s", name, off, leo8SetName(codec.kernels))

		leoCheckSetCodesAlike(t, name, enc, data, parity, size, leo8KernelSeed, &want)
	}
	if len(leoKernelSetsOf8) == 0 {
		t.Log("this CPU runs no set of kernels: every codec above multiplies with the portable loops")
	}
}

// leo8SetName is the name a failure reports for a set of kernels, which names the portable path where a
// codec has no set at all.
func leo8SetName(set *leoKernelSet8) string {
	if set == nil {
		return "the portable path"
	}
	return set.name
}

// leo8SetNamed is the set of kernels this CPU runs whose kernels share the name, or nil where this CPU
// runs no such set.
func leo8SetNamed(name string) *leoKernelSet8 {
	for i := range leoKernelSetsOf8 {
		if leoKernelSetsOf8[i].name == name {
			return &leoKernelSetsOf8[i]
		}
	}
	return nil
}

// leoKernelBlock returns the shard list of a block of the shape with shards of size bytes, filled with
// the bytes that the generator draws from seed.
func leoKernelBlock(seed uint64, data, parity, size int) [][]byte {
	shards := make([][]byte, data+parity)
	for i := range shards {
		shards[i] = make([]byte, size)
		(&splitmix{state: seed + uint64(i)*7919}).fill(shards[i])
	}
	return shards
}

// leoCheckSetCodesAlike encodes a block drawn from seed on enc, the codec of one set of kernels. The
// first codec of a check stores its block in want. Every later codec must write the same parity, and
// it must rebuild its last data shard to the bytes that shard held. Both Leopard fields run this
// check, because both codecs answer through the Encoder interface.
func leoCheckSetCodesAlike(t *testing.T, name string, enc Encoder, data, parity, size int, seed uint64,
	want *[][]byte) {
	t.Helper()
	block := leoKernelBlock(seed, data, parity, size)
	if err := enc.Encode(block); err != nil {
		t.Fatalf("%s: Encode: %v", name, err)
	}
	if *want == nil {
		*want = cloneShards(block)
		return
	}
	for i, shard := range block[data:] {
		if !bytes.Equal(shard, (*want)[data+i]) {
			t.Errorf("%s: the parity shard %d of the codec differs from the one the first codec wrote at byte %d",
				name, i, firstDiff(shard, (*want)[data+i]))
		}
	}
	// The rebuild of the same block under the same set has to give the lost data shard back as every
	// other set gives it.
	lost := data - 1
	keep := bytes.Clone(block[lost])
	block[lost] = nil
	if err := enc.Reconstruct(block); err != nil {
		t.Fatalf("%s: Reconstruct: %v", name, err)
	}
	if !bytes.Equal(block[lost], keep) {
		t.Errorf("%s: the rebuild wrote data shard %d wrong at byte %d", name, lost, firstDiff(block[lost], keep))
	}
}

// leo8KernelSeed starts the generator of the bytes a block of a check is filled with.
const leo8KernelSeed = 0x4c6f8ea5ed0000
