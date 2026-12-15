package reedsolomon

import (
	"bytes"
	"errors"
	"reflect"
	"slices"
	"testing"
)

// These tests cover the methods that only the upstream API has: EncodeIdx, ReconstructSome, Update
// and DecodeIdx. The tests cover the memory that AllocAligned hands a caller too. Each test checks the
// method against the call that a caller would otherwise make. A bug in the incremental path shows as a
// difference from the path every reader already takes.

// TestCodecOfTheShapeAnswersToBothInterfaces checks that the value New builds answers to every method
// of [Encoder] and of [Extensions]. A caller can therefore ask for the extensions of a codec it was
// handed as an encoder.
func TestCodecOfTheShapeAnswersToBothInterfaces(t *testing.T) {
	var enc Encoder = mustNew(t, 6, 2)
	ext, ok := enc.(Extensions)
	if !ok {
		t.Fatal("the codec of a shape does not answer to Extensions")
	}
	if ext.DataShards() != 6 || ext.ParityShards() != 2 || ext.TotalShards() != 8 {
		t.Fatalf("the shape reads back as %d+%d=%d", ext.DataShards(), ext.ParityShards(), ext.TotalShards())
	}
	if got := ext.ShardSizeMultiple(); got != 1 {
		t.Fatalf("the codec limits a shard length to a multiple of %d", got)
	}
	// The case checks the method sets themselves. A method that this package drops from an interface,
	// or a method this package adds on top of the upstream set, shows here. Otherwise the difference
	// shows only in a diff of the documentation.
	kinds := []struct {
		// iface is the interface whose method set the case checks.
		iface any
		// want names the methods upstream declares on it.
		want []string
	}{
		{(*Encoder)(nil), []string{
			"Encode", "EncodeIdx", "Verify", "Reconstruct", "ReconstructData",
			"ReconstructSome", "Update", "Split", "Join",
		}},
		{(*Extensions)(nil), []string{
			"ShardSizeMultiple", "DataShards", "ParityShards", "TotalShards",
			"AllocAligned", "DecodeIdx",
		}},
	}
	for _, kind := range kinds {
		typ := reflect.TypeOf(kind.iface).Elem()
		if typ.NumMethod() != len(kind.want) {
			t.Fatalf("%s has %d methods, upstream has %d", typ.Name(), typ.NumMethod(), len(kind.want))
		}
		for i := 0; i < typ.NumMethod(); i++ {
			name := typ.Method(i).Name
			if !slices.Contains(kind.want, name) {
				t.Fatalf("%s names %s, which upstream does not", typ.Name(), name)
			}
		}
	}
}

// TestEncodeIdxAddsUpToTheParityOfEncode checks that adding the parity of one data shard at a time
// gives the parity that Encode writes in one call, for every shape and size of the table.
func TestEncodeIdxAddsUpToTheParityOfEncode(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		for _, size := range sizes {
			rs := mustNew(t, data, parity)
			r := &xorshift{0x10E11 ^ uint64(size*17+data*31+parity)}
			original := block(data, parity, size, r)
			want := cloneShards(original)
			if err := rs.Encode(want); err != nil {
				t.Fatalf("%dx%d size %d: encode: %v", data, parity, size, err)
			}

			// The parity shards start zeroed, and every data shard is handed exactly once.
			got := make([][]byte, data+parity)
			for i := range got {
				got[i] = original[i]
			}
			for i := data; i < len(got); i++ {
				got[i] = make([]byte, size)
			}
			for index := 0; index < data; index++ {
				if err := rs.EncodeIdx(original[index], index, got[data:]); err != nil {
					t.Fatalf("%dx%d size %d: encode index %d: %v", data, parity, size, index, err)
				}
			}
			for index := range want {
				if !bytes.Equal(got[index], want[index]) {
					t.Fatalf("%dx%d size %d: shard %d differs between EncodeIdx and Encode", data, parity, size, index)
				}
			}
			ok, err := rs.Verify(got)
			if err != nil || !ok {
				t.Fatalf("%dx%d size %d: the parity of the incremental encode does not verify (err %v)",
					data, parity, size, err)
			}
		}
	}
}

// TestEncodeIdxRefusesWhatTheCallerCannotFix checks the errors of EncodeIdx, which a caller of the
// incremental path cannot work around.
func TestEncodeIdxRefusesWhatTheCallerCannotFix(t *testing.T) {
	const data, parity = 5, 3
	rs := mustNew(t, data, parity)
	parityList := func(n, size int) [][]byte {
		out := make([][]byte, n)
		for i := range out {
			out[i] = make([]byte, size)
		}
		return out
	}
	shard := make([]byte, 32)

	if err := rs.EncodeIdx(shard, 0, parityList(parity-1, 32)); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("a parity list one shard short (err %v)", err)
	}
	if err := rs.EncodeIdx(shard, 0, parityList(parity+1, 32)); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("a parity list one shard too long (err %v)", err)
	}
	if err := rs.EncodeIdx(shard, data, parityList(parity, 32)); !errors.Is(err, ErrInvShardNum) {
		t.Fatalf("the index of a parity shard (err %v)", err)
	}
	if err := rs.EncodeIdx(shard, -1, parityList(parity, 32)); !errors.Is(err, ErrInvShardNum) {
		t.Fatalf("a negative index (err %v)", err)
	}
	uneven := parityList(parity, 32)
	uneven[1] = make([]byte, 31)
	if err := rs.EncodeIdx(shard, 0, uneven); !errors.Is(err, ErrShardSize) {
		t.Fatalf("a parity shard of another length (err %v)", err)
	}
	if err := rs.EncodeIdx(make([]byte, 33), 0, parityList(parity, 32)); !errors.Is(err, ErrShardSize) {
		t.Fatalf("a data shard of another length (err %v)", err)
	}
	// A shape without a parity shard has nothing to add, whatever the index.
	bare := mustNew(t, 3, 0)
	if err := bare.EncodeIdx(shard, 9, nil); err != nil {
		t.Fatalf("a shape without a parity shard (err %v)", err)
	}
}

// TestReconstructSomeBuildsOnlyWhatTheCallerAskedFor checks ReconstructSome against the two calls it
// stands between: the reconstruction of the data shards and that of every shard.
func TestReconstructSomeBuildsOnlyWhatTheCallerAskedFor(t *testing.T) {
	for _, sp := range rebuildShapes {
		data, parity := sp[0], sp[1]
		size := 2000
		rs := mustNew(t, data, parity)
		original := block(data, parity, size, &xorshift{0x5EED5 ^ uint64(data*31+parity)})
		if err := rs.Encode(original); err != nil {
			t.Fatalf("%dx%d: encode: %v", data, parity, err)
		}

		// The lost set drops one data shard and one parity shard, so both halves of the shape hold a
		// shard that a call can be told to leave alone.
		lost := []int{1, data}
		for _, tc := range []struct {
			// name says which required list the case hands.
			name string
			// required builds the list the case hands next to the shard list.
			required func(data, parity int) []bool
			// built names the lost indices the call has to fill.
			built []int
		}{
			{"data only, the lost data shard wanted", func(data, parity int) []bool {
				list := make([]bool, data)
				list[1] = true
				return list
			}, []int{1}},
			{"data only, none wanted", func(data, parity int) []bool {
				return make([]bool, data)
			}, nil},
			{"every shard, only the parity wanted", func(data, parity int) []bool {
				list := make([]bool, data+parity)
				list[data] = true
				return list
			}, []int{data}},
			{"every shard, both wanted", func(data, parity int) []bool {
				list := make([]bool, data+parity)
				list[1] = true
				list[data] = true
				return list
			}, []int{1, data}},
		} {
			where := "lost shard"
			shards := cloneShards(original)
			for _, index := range lost {
				shards[index] = nil
			}
			if err := rs.ReconstructSome(shards, tc.required(data, parity)); err != nil {
				t.Fatalf("%dx%d %s: %v", data, parity, tc.name, err)
			}
			for _, index := range lost {
				got := shards[index]
				if !slices.Contains(tc.built, index) {
					if got != nil {
						t.Fatalf("%dx%d %s: shard %d was rebuilt although the caller did not ask", data, parity, tc.name, index)
					}
					continue
				}
				if len(got) != size {
					t.Fatalf("%dx%d %s: %s %d came back %d bytes short", data, parity, tc.name, where, index, size-len(got))
				}
				if !bytes.Equal(got, original[index]) {
					t.Fatalf("%dx%d %s: %s %d is not what the block held", data, parity, tc.name, where, index)
				}
			}
			for index := range original {
				if slices.Contains(lost, index) {
					continue
				}
				if !bytes.Equal(shards[index], original[index]) {
					t.Fatalf("%dx%d %s: shard %d changed", data, parity, tc.name, index)
				}
			}
		}

		// A required list of another length than the data shards and than the shards of the shape is
		// the input error.
		shards := cloneShards(original)
		shards[1] = nil
		if err := rs.ReconstructSome(shards, make([]bool, data+1)); !errors.Is(err, ErrInvalidInput) {
			t.Fatalf("%dx%d: a required list of the wrong length (err %v)", data, parity, err)
		}
	}
}

// TestUpdateMatchesAFullEncodeOfTheNewData checks that changing the parity through Update gives the
// parity that a full Encode of the new data writes. The test checks that Update consumes the old data
// shard it reads, as the upstream method does.
func TestUpdateMatchesAFullEncodeOfTheNewData(t *testing.T) {
	for _, sp := range shapes {
		data, parity := sp[0], sp[1]
		size := 1024
		rs := mustNew(t, data, parity)
		seed := uint64(data*31+parity) ^ 0x5ADA7
		old := block(data, parity, size, &xorshift{seed})
		if err := rs.Encode(old); err != nil {
			t.Fatalf("%dx%d: encode: %v", data, parity, err)
		}

		// The new block differs in the data shards that the case changes; the shards it leaves alone
		// are handed to Update empty, which says "unchanged".
		changed := []int{data / 2}
		if data/2 != 0 {
			changed = append(changed, 0)
		}
		fresh := block(data, parity, size, &xorshift{seed ^ 0xBEEF})

		// The answer is a full encode of the block that the update leaves behind. The shards the case
		// changed hold their new bytes. The rest of the shards still hold the old block.
		want := make([][]byte, data+parity)
		for index := 0; index < data; index++ {
			if slices.Contains(changed, index) {
				want[index] = fresh[index]
			} else {
				want[index] = old[index]
			}
		}
		for i := data; i < len(want); i++ {
			want[i] = make([]byte, size)
		}
		if err := rs.Encode(want); err != nil {
			t.Fatalf("%dx%d: encode the new data: %v", data, parity, err)
		}

		shards := cloneShards(old)
		newData := make([][]byte, data)
		for _, index := range changed {
			newData[index] = fresh[index]
		}
		if err := rs.Update(shards, newData); err != nil {
			t.Fatalf("%dx%d: update: %v", data, parity, err)
		}
		for index := data; index < data+parity; index++ {
			if !bytes.Equal(shards[index], want[index]) {
				t.Fatalf("%dx%d: parity shard %d is not the parity of the new data", data, parity, index)
			}
		}
		// The old shard of a changed data shard holds the difference the update coded with, which is
		// what makes the call single-pass and what a caller must not read afterwards.
		for _, index := range changed {
			if !bytes.Equal(shards[index], xorBytes(old[index], fresh[index])) {
				t.Fatalf("%dx%d: data shard %d does not hold the difference of the two blocks", data, parity, index)
			}
		}
		// The parity of the update is the parity of the block that the call leaves behind. The caller
		// does not get that block back for nothing. Update left the data shard of every changed index
		// holding the difference it coded with instead.
		check := make([][]byte, data+parity)
		copy(check, want[:data])
		copy(check[data:], shards[data:])
		ok, err := rs.Verify(check)
		if err != nil || !ok {
			t.Fatalf("%dx%d: the parity of the update does not verify (err %v)", data, parity, err)
		}
	}
}

// TestUpdateRefusesListsThatDoNotFit checks the errors of Update, which a caller cannot diagnose from
// the result.
func TestUpdateRefusesListsThatDoNotFit(t *testing.T) {
	const data, parity = 4, 2
	rs := mustNew(t, data, parity)
	full := func(n, size int) [][]byte {
		out := make([][]byte, n)
		for i := range out {
			out[i] = make([]byte, size)
		}
		return out
	}
	const size = 64
	shards := full(data+parity, size)
	newData := full(data, size)

	if err := rs.Update(full(data+parity-1, size), newData); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("a shard list one shard short (err %v)", err)
	}
	if err := rs.Update(full(data+parity+1, size), newData); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("a shard list one shard too long (err %v)", err)
	}
	if err := rs.Update(shards, full(data-1, size)); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("a new data list one shard short (err %v)", err)
	}

	// A new shard of another length than the block is the size error.
	mismatch := full(data, size)
	mismatch[1] = make([]byte, size-1)
	if err := rs.Update(shards, mismatch); !errors.Is(err, ErrShardSize) {
		t.Fatalf("a new shard one byte short (err %v)", err)
	}
	mismatch[1] = make([]byte, size+1)
	if err := rs.Update(shards, mismatch); !errors.Is(err, ErrShardSize) {
		t.Fatalf("a new shard one byte long (err %v)", err)
	}
	// A parity shard that the caller left out is the input error, because the kernel has to write the
	// whole of it and has nowhere to put the bytes.
	badParity := full(data+parity, size)
	badParity[data+1] = nil
	if err := rs.Update(badParity, newData); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("a parity shard the caller left out (err %v)", err)
	}
	// The old shard of a changed index that the caller did not hand is the input error.
	lostOld := full(data+parity, size)
	lostOld[1] = nil
	changedOne := full(data, size)
	if err := rs.Update(lostOld, changedOne); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("a changed index whose old shard is missing (err %v)", err)
	}
	// A new data list that holds nothing at all is no block to work on. The size check of the call
	// reports that before the call looks for a shard that changed.
	if err := rs.Update(full(data+parity, size), make([][]byte, data)); !errors.Is(err, ErrShardNoData) {
		t.Fatalf("an update with no changed shard (err %v)", err)
	}
}

// xorBytes is the byte by byte sum of two slices of the same length, where adding is the exclusive-or.
func xorBytes(a, b []byte) []byte {
	out := make([]byte, len(a))
	for i := range out {
		out[i] = a[i] ^ b[i]
	}
	return out
}

// TestAllocAlignedStartsEachShardOnItsOwnLine checks the layout that the package function and the
// method of the codec hand out. Every shard is as long as the caller asked for. The capacity of a
// shard is rounded up to a full cache line. Where the build can align, every shard starts on an
// address that 64 divides.
func TestAllocAlignedStartsEachShardOnItsOwnLine(t *testing.T) {
	for _, each := range []int{1, 63, 64, 65, 1000, 4096, 4160} {
		for _, shards := range []int{1, 2, 12} {
			got := AllocAligned(shards, each)
			if len(got) != shards {
				t.Fatalf("%d shards came back as %d", shards, len(got))
			}
			for i, shard := range got {
				if len(shard) != each {
					t.Fatalf("%d shards of %d: shard %d holds %d bytes", shards, each, i, len(shard))
				}
				if want := alignUp(each, alignEach); cap(shard) != want {
					t.Fatalf("%d shards of %d: shard %d has capacity %d, want %d", shards, each, i, cap(shard), want)
				}
				if !alignsStart {
					continue
				}
				if addr := addressOf(shard); addr%alignStart != 0 {
					t.Fatalf("%d shards of %d: shard %d starts at %d, which 64 does not divide", shards, each, i, addr)
				}
			}
			// Writing the whole capacity of one shard must not reach the shard that follows it.
			if shards > 1 {
				room := got[0][:cap(got[0])]
				for i := range room {
					room[i] = 0xA5
				}
				for i, b := range got[1][:each] {
					if b == 0xA5 {
						t.Fatalf("%d shards of %d: the room past shard 0 is shard 1 at %d", shards, each, i)
					}
				}
			}
		}
	}
	// The method of the codec gives the layout of the package function, one shard per shard of the
	// shape.
	ext := mustNew(t, 6, 2).(Extensions)
	fromMethod := ext.AllocAligned(100)
	if len(fromMethod) != 8 {
		t.Fatalf("the codec of 6+2 handed %d shards", len(fromMethod))
	}
	for i, shard := range fromMethod {
		if len(shard) != 100 || cap(shard) != 128 {
			t.Fatalf("the codec handed shard %d as %d bytes in %d", i, len(shard), cap(shard))
		}
	}
}

// addressOf is the address of the first byte of a shard, which is where the allocator placed it.
func addressOf(shard []byte) uintptr {
	return uintptr(reflect.ValueOf(shard).Pointer())
}

// TestDecodeIdxBuildsTheBlockAsItsShardsArrive checks the progressive path against the one call: a
// reader that hands the codec one shard at a time gets the block that Reconstruct gives back.
func TestDecodeIdxBuildsTheBlockAsItsShardsArrive(t *testing.T) {
	for _, sp := range rebuildShapes {
		data, parity := sp[0], sp[1]
		for _, size := range []int{1, 1000, 4096} {
			rs := mustNew(t, data, parity)
			ext := rs.(Extensions)
			r := &xorshift{0xDECEA57 ^ uint64(size*7+data*31+parity)}
			original := block(data, parity, size, r)
			if err := rs.Encode(original); err != nil {
				t.Fatalf("%dx%d: encode: %v", data, parity, err)
			}

			// The reader has every shard but the first data shard and the last parity shard, and
			// rebuilds the two it lost.
			lost := []int{0, data + parity - 1}
			expect := make([]bool, data+parity)
			order := make([]int, 0, data+parity)
			for i := range expect {
				expect[i] = !slices.Contains(lost, i)
				if expect[i] {
					order = append(order, i)
				}
			}
			// Every call hands one shard of the block and names none of the others. dst holds room only
			// for the shards the reader lost, and nil elsewhere.
			decode := func(hand []int, dst [][]byte) {
				t.Helper()
				input := make([][]byte, data+parity)
				for _, index := range hand {
					for i := range input {
						input[i] = nil
					}
					input[index] = original[index]
					if err := ext.DecodeIdx(dst, expect, input); err != nil {
						t.Fatalf("%dx%d size %d: decode of shard %d: %v", data, parity, size, index, err)
					}
				}
			}
			fresh := func() [][]byte {
				dst := make([][]byte, data+parity)
				for _, index := range lost {
					dst[index] = make([]byte, size)
				}
				return dst
			}

			// One shard per call, in order and in a rotated order, so no call is the first of the
			// block for both halves at once.
			rotated := append([]int{}, order[len(order)/2:]...)
			rotated = append(rotated, order[:len(order)/2]...)
			for _, hand := range [][]int{order, rotated} {
				dst := fresh()
				decode(hand, dst)
				for _, index := range lost {
					if !bytes.Equal(dst[index], original[index]) {
						t.Fatalf("%dx%d size %d: shard %d is not what the block held after %v",
							data, parity, size, index, hand)
					}
				}
				for _, index := range hand {
					if expect[index] && dst[index] != nil {
						t.Fatalf("%dx%d size %d: shard %d was written as an output", data, parity, size, index)
					}
				}
			}

			// Two partial decodings that each carry half of the inputs merge into the block, which is
			// what DecodeIdx with no expectInput list is for.
			left, right := fresh(), fresh()
			half := len(order) / 2
			decode(order[:half], left)
			decode(order[half:], right)
			if err := ext.DecodeIdx(left, nil, right); err != nil {
				t.Fatalf("%dx%d size %d: merge: %v", data, parity, size, err)
			}
			for _, index := range lost {
				if !bytes.Equal(left[index], original[index]) {
					t.Fatalf("%dx%d size %d: the merge of two halves did not give the block back", data, parity, size)
				}
			}
		}
	}
}

// TestDecodeIdxRefusesAListThatDoesNotFit checks the errors of the progressive path, which a caller
// that drives it by hand cannot diagnose without them.
func TestDecodeIdxRefusesAListThatDoesNotFit(t *testing.T) {
	const data, parity = 4, 2
	rs := mustNew(t, data, parity)
	ext := rs.(Extensions)
	const size = 32

	// shards is a list of n shards, each holding the whole block.
	shards := func(n int) [][]byte {
		out := make([][]byte, n)
		for i := range out {
			out[i] = make([]byte, size)
		}
		return out
	}
	// allIn names every shard of the shape an input of the call.
	allIn := func() []bool {
		list := make([]bool, data+parity)
		for i := range list {
			list[i] = true
		}
		return list
	}
	// aCall is the dst and input list that a call with the given expectInput list may hand. dst holds
	// nothing for an expected input and the room of an output elsewhere. input holds a shard only where
	// one is expected.
	aCall := func(expect []bool) ([][]byte, [][]byte) {
		dst := make([][]byte, len(expect))
		input := make([][]byte, len(expect))
		for i, expected := range expect {
			if expected {
				input[i] = make([]byte, size)
				continue
			}
			dst[i] = make([]byte, size)
		}
		return dst, input
	}

	if err := ext.DecodeIdx(shards(data+parity), allIn()[:data+parity-1], shards(data+parity)); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("an expectInput list of the wrong length (err %v)", err)
	}
	if err := ext.DecodeIdx(shards(data + parity)[:data+parity-1], allIn(), shards(data+parity)); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("a dst list of the wrong length (err %v)", err)
	}
	if err := ext.DecodeIdx(shards(data+parity), allIn(), shards(data + parity)[:data+parity-1]); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("an input list of the wrong length (err %v)", err)
	}

	// A shard that the input list carries although the expectInput list does not name it.
	notFirst := allIn()
	notFirst[0] = false
	dst, input := aCall(notFirst)
	input[0] = make([]byte, size)
	if err := ext.DecodeIdx(dst, notFirst, input); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("an input the expectInput list does not name (err %v)", err)
	}
	// A shard that dst already holds although the expectInput list asks for it as an input.
	dst, input = aCall(allIn())
	dst[1] = make([]byte, size)
	if err := ext.DecodeIdx(dst, allIn(), input); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("an input the dst list already holds (err %v)", err)
	}

	// Too few expected shards to determine the block.
	thin := make([]bool, data+parity)
	thin[0], thin[1], thin[2] = true, true, true
	dst, input = aCall(thin)
	if err := ext.DecodeIdx(dst, thin, input); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("three expected shards for a shape of four data shards (err %v)", err)
	}

	// Inputs of two different lengths.
	dst, input = aCall(allIn())
	input[1] = make([]byte, size+1)
	if err := ext.DecodeIdx(dst, allIn(), input); !errors.Is(err, ErrInvalidShardSize) {
		t.Fatalf("inputs of two lengths (err %v)", err)
	}
	// A dst shard of another length than the inputs of the call. The call rebuilds the first parity
	// shard and takes the four data shards and the other parity shard as its inputs.
	parityOut := allIn()
	parityOut[data] = false
	dst, input = aCall(parityOut)
	dst[data] = make([]byte, size-1)
	if err := ext.DecodeIdx(dst, parityOut, input); !errors.Is(err, ErrInvalidShardSize) {
		t.Fatalf("a dst shard of another length (err %v)", err)
	}

	// The merge of two lists of different length.
	if err := ext.DecodeIdx(shards(data+parity), nil, shards(data + parity)[:data+parity-1]); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("a merge of two lists of different length (err %v)", err)
	}
	// The merge of a pair where only the input side holds a shard.
	dst = shards(data + parity)
	dst[0] = nil
	if err := ext.DecodeIdx(dst, nil, shards(data+parity)); !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("a merge where dst holds nothing (err %v)", err)
	}
	// The merge of a pair of two different lengths.
	uneven := shards(data + parity)
	uneven[1] = make([]byte, size+1)
	if err := ext.DecodeIdx(shards(data+parity), nil, uneven); !errors.Is(err, ErrInvalidShardSize) {
		t.Fatalf("a merge of a pair of two lengths (err %v)", err)
	}
}
