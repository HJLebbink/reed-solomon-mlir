package reedsolomon

// The behavior of the GF(2^16) Leopard codec as a caller sees it.
//
// The byte-for-byte comparison of the codec lives in leopard16_vectors_test.go, which replays the
// record file the Go codec wrote. The checks here cover the part a record cannot show. The buffers the
// codec hands out are the buffers the codec promised. The shared buffer pool of the codec keeps
// concurrent callers apart.

import (
	"bytes"
	"errors"
	"sync"
	"testing"
	"unsafe"
)

// leo16Codec builds a codec of a shape, or fails the test.
func leo16Codec(t *testing.T, data, parity int) *leopardFF16 {
	t.Helper()
	enc, err := newFF16(data, parity, nil, 0)
	if err != nil {
		t.Fatalf("newFF16(%d, %d): %v", data, parity, err)
	}
	return enc
}

// leo16Data returns the shard list a caller hands Encode: data shards of drawn bytes, the same for every
// call of one shape and size, and empty parity shards.
func leo16Data(data, parity, size int) [][]byte {
	return block(data, parity, size, &xorshift{uint64(data*1000+parity) ^ uint64(size)<<32})
}

func TestLeopard16ShardSizeMultipleAndCounts(t *testing.T) {
	for _, shape := range [][2]int{{4, 3}, {12, 4}, {64, 33}, {300, 100}} {
		enc := leo16Codec(t, shape[0], shape[1])
		if got := enc.ShardSizeMultiple(); got != 64 {
			t.Errorf("%dx%d: ShardSizeMultiple is %d, want 64", shape[0], shape[1], got)
		}
		if got := enc.DataShards(); got != shape[0] {
			t.Errorf("%dx%d: DataShards is %d", shape[0], shape[1], got)
		}
		if got := enc.ParityShards(); got != shape[1] {
			t.Errorf("%dx%d: ParityShards is %d", shape[0], shape[1], got)
		}
		if got := enc.TotalShards(); got != shape[0]+shape[1] {
			t.Errorf("%dx%d: TotalShards is %d, want %d", shape[0], shape[1], got, shape[0]+shape[1])
		}
	}
}

// TestLeopard16AllocAligned checks the buffers AllocAligned hands a caller. AllocAligned answers the
// total shard count of the codec out of one allocation. Every shard has the length asked for. Every
// shard has capacity with room for the whole 64-byte unit the elements of the codec come in. Each
// shard starts where the capacity of the shard before it ends.
func TestLeopard16AllocAligned(t *testing.T) {
	for _, shape := range [][2]int{{4, 3}, {12, 4}, {300, 100}} {
		enc := leo16Codec(t, shape[0], shape[1])
		for _, each := range []int{64, 100, 4096, 87360} {
			shards := enc.AllocAligned(each)
			if len(shards) != shape[0]+shape[1] {
				t.Fatalf("%dx%d each %d: AllocAligned returns %d shards", shape[0], shape[1], each, len(shards))
			}
			unit := (each + shardUnit16 - 1) / shardUnit16 * shardUnit16
			for i, shard := range shards {
				if len(shard) != each {
					t.Errorf("%dx%d each %d: shard %d has len %d", shape[0], shape[1], each, i, len(shard))
				}
				if cap(shard) != unit {
					t.Errorf("%dx%d each %d: shard %d has cap %d, want room for a whole unit %d", shape[0], shape[1], each, i, cap(shard), unit)
				}
				if i == 0 {
					continue
				}
				// The shards are one buffer, so each starts where the one before it ends.
				before := uintptr(unsafe.Pointer(&shards[i-1][0]))
				if got, want := uintptr(unsafe.Pointer(&shard[0])), before+uintptr(cap(shards[i-1])); got != want {
					t.Errorf("%dx%d each %d: shard %d starts %d bytes in, want %d", shape[0], shape[1], each, i, int(got-before), int(want-before))
				}
			}
		}
	}
}

// TestLeopard16UnsupportedMethods checks that the calls this codec does not answer report the error
// the Go package reports for them, whatever the arguments are.
func TestLeopard16UnsupportedMethods(t *testing.T) {
	enc := leo16Codec(t, 4, 3)
	calls := map[string]error{
		"EncodeIdx":  enc.EncodeIdx(make([]byte, 64), 0, make([][]byte, 3)),
		"EncodeIdx0": enc.EncodeIdx(nil, -1, nil),
		"DecodeIdx":  enc.DecodeIdx(make([][]byte, 7), make([]bool, 7), make([][]byte, 7)),
		"DecodeIdx0": enc.DecodeIdx(nil, nil, nil),
		"Update":     enc.Update(make([][]byte, 7), make([][]byte, 4)),
		"Update0":    enc.Update(nil, nil),
	}
	for name, err := range calls {
		if !errors.Is(err, ErrNotSupported) {
			t.Errorf("%s reports %v, want %q", name, err, ErrNotSupported)
		}
	}
	if _, err := enc.Split(nil); !errors.Is(err, ErrShortData) {
		t.Errorf("Split of nothing reports %v, want %q", err, ErrShortData)
	}
	if err := enc.Join(nil, nil, 0); !errors.Is(err, ErrTooFewShards) {
		t.Errorf("Join of too few shards reports %v, want %q", err, ErrTooFewShards)
	}
}

// TestLeopard16EncodeVerifyReconstruct walks a caller's whole use of one shape: encode, check the
// parity, lose shards, rebuild them, and check that the block is the block it was. The same check
// runs over a shard size that crosses the chunk a transform pass works on, where the codec splits
// its work into passes.
func TestLeopard16EncodeVerifyReconstruct(t *testing.T) {
	shapes := [][2]int{{4, 3}, {12, 4}, {17, 14}}
	if !testing.Short() {
		shapes = append(shapes, [2]int{300, 100})
	}
	sizes := []int{64, 4096}
	if !testing.Short() {
		sizes = append(sizes, 87360)
	}
	for _, shape := range shapes {
		data, parity := shape[0], shape[1]
		enc := leo16Codec(t, data, parity)
		for _, size := range sizes {
			shards := leo16Data(data, parity, size)
			if err := enc.Encode(shards); err != nil {
				t.Fatalf("%dx%d size %d: Encode: %v", data, parity, size, err)
			}
			ok, err := enc.Verify(shards)
			if err != nil {
				t.Fatalf("%dx%d size %d: Verify: %v", data, parity, size, err)
			}
			if !ok {
				t.Fatalf("%dx%d size %d: Verify answers false for the parity Encode wrote", data, parity, size)
			}

			// The parity of the same data has to come out the same twice, which is the work buffers
			// of the pool coming back clean.
			again := leo16Data(data, parity, size)
			if err := enc.Encode(again); err != nil {
				t.Fatalf("%dx%d size %d: second Encode: %v", data, parity, size, err)
			}
			for i := range parity {
				if !bytes.Equal(shards[data+i], again[data+i]) {
					t.Fatalf("%dx%d size %d: parity shard %d of a second Encode differs", data, parity, size, i)
				}
			}

			// Lose as many shards as there is parity for, spread over the block, and expect it back.
			lost := make([]int, parity)
			for i := range lost {
				lost[i] = i * (data + parity) / parity
			}
			if why := rebuildDiffers(enc, shards, lost...); why != "" {
				t.Errorf("%dx%d size %d: %s", data, parity, size, why)
			}
		}
	}
}

// TestLeopard16ConcurrentCallers runs one whole block per goroutine over the same codec. Concurrent
// calls share the buffer pool of the default allocator of the codec. More than one caller takes
// buffers from that pool and hands them back at the same time. Every goroutine must reach the parity
// the single-threaded encode reached. Running the test with -race checks those buffers for a data
// race.
func TestLeopard16ConcurrentCallers(t *testing.T) {
	const data, parity, size = 12, 4, 4096
	enc := leo16Codec(t, data, parity)
	want := leo16Data(data, parity, size)
	if err := enc.Encode(want); err != nil {
		t.Fatalf("Encode: %v", err)
	}

	const goroutines = 8
	var wg sync.WaitGroup
	errs := make([]error, goroutines)
	mismatches := make([]int, goroutines)
	for i := range errs {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			shards := leo16Data(data, parity, size)
			if err := enc.Encode(shards); err != nil {
				errs[i] = err
				return
			}
			for j := range parity {
				if !bytes.Equal(want[data+j], shards[data+j]) {
					mismatches[i] = j + 1
					return
				}
			}
		}(i)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Errorf("goroutine %d: Encode: %v", i, err)
		}
		if mismatches[i] != 0 {
			t.Errorf("goroutine %d: parity shard %d differs from the single-threaded encode", i, mismatches[i]-1)
		}
	}
}

// TestLeopard16SplitLayout checks the shards Split returns for each of five block lengths. The data
// shards hold the block, with the last data shard padded with zeros. Every parity shard is zeroed.
// Every shard has a capacity equal to its length, so an append to one shard cannot reach the next.
// The test hands Split buffers with no spare room, half the room of a whole block, and a whole block
// of spare room. With no spare room and with half the room of a whole block, some shards come from
// memory the codec allocates itself. With a whole block of spare room, every shard stays inside the
// buffer of the caller.
func TestLeopard16SplitLayout(t *testing.T) {
	const data, parity = 4, 3
	enc := leo16Codec(t, data, parity)
	for _, length := range []int{1, 63, 64, 1000, 4097} {
		// The shard a caller gets holds a whole number of the 64-byte units the field works on.
		perShard := alignUp((length+data-1)/data, shardUnit16)
		need := perShard * (data + parity)
		for _, spare := range []int{0, need / 2, need} {
			buf := make([]byte, length+spare)[:length]
			leoFill(leoCall{fillMethod: leoMethodSplit, fillSize: length}, 0, buf)

			shards, err := enc.Split(buf)
			if err != nil {
				t.Fatalf("length %d spare %d: Split: %v", length, spare, err)
			}
			if len(shards) != data+parity {
				t.Fatalf("length %d spare %d: Split returns %d shards", length, spare, len(shards))
			}
			for i, shard := range shards {
				if len(shard) != perShard {
					t.Errorf("length %d spare %d: shard %d has len %d, want %d", length, spare, i, len(shard), perShard)
				}
				if cap(shard) != len(shard) {
					t.Errorf("length %d spare %d: shard %d has cap %d, want its len %d", length, spare, i, cap(shard), len(shard))
				}
			}
			// The data of the buffer is the start of the data shards, byte for byte; what follows it
			// in the last shard is the padding the caller did not fill.
			if got := bytes.Join(shards[:data], nil); !bytes.Equal(got[:length], buf) {
				t.Errorf("length %d spare %d: the data shards do not hold the buffer", length, spare)
			}
			for i, shard := range shards[data:] {
				if countNonZero(shard) != 0 {
					t.Errorf("length %d spare %d: parity shard %d is not zeroed", length, spare, i)
				}
			}
			var joined bytes.Buffer
			if err := enc.Join(&joined, shards, length); err != nil {
				t.Fatalf("length %d spare %d: Join: %v", length, spare, err)
			}
			if !bytes.Equal(buf, joined.Bytes()) {
				t.Errorf("length %d spare %d: Join does not write the buffer back", length, spare)
			}
		}
	}
}
