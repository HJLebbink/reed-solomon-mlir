package reedsolomon

// The behavior of the GF(2^16) Leopard codec as a caller sees it.
//
// The byte-for-byte comparison of the codec lives in leopard16_shared_test.go, which replays the
// record file the Go codec wrote. The checks here cover the part a record cannot show. The buffers the
// codec hands out are the buffers the codec promised. The shared buffer pool of the codec keeps
// concurrent callers apart.

import (
	"bytes"
	"sync"
	"testing"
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

// leo16New builds the codec that the records call.
func leo16New(data, parity int) (Encoder, error) {
	enc, err := newFF16(data, parity, nil, 0)
	if err != nil {
		return nil, err
	}
	leo16ApplyForcedSet(enc)
	return enc, nil
}

// leo16FieldTables are the field tables in the order of their kinds in the record file.
func leo16FieldTables() [][]ffe16 {
	initFF16()
	return [][]ffe16{logLUT16[:], expLUT16[:], fftSkew16[:], logWalsh16[:]}
}

// leo16Data returns the shard list a caller hands Encode: data shards of drawn bytes, the same for every
// call of one shape and size, and empty parity shards.
func leo16Data(data, parity, size int) [][]byte {
	return block(data, parity, size, &xorshift{uint64(data*1000+parity) ^ uint64(size)<<32})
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
