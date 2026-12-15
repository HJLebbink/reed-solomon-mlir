package reedsolomon

import (
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
)

// This file covers the work allocator of the two Leopard codecs. The file covers the scratch a call
// transforms in and the allocator that hands that scratch out. The file covers what a codec answers when
// an allocator of its own breaks the contract of that interface. The record file of the route holds the
// answers of both packages for the broken allocators of its cases. The tests here cover the calls of a
// codec beside those records, and the allocator that a codec of no option keeps for itself.

// leoProbeAsks is one call of [WorkAllocator.Get] and what it asked for.
type leoProbeAsks struct {
	n    int
	size int
}

// leoProbeAllocator is the allocator of the tests below. The probe hands out buffers of its own and keeps
// the lists that finished calls handed back. The probe records both. A test can therefore say that a call
// took its scratch from the allocator that the option named and gave the scratch back.
type leoProbeAllocator struct {
	mu     sync.Mutex
	gets   []leoProbeAsks
	puts   int
	posted [][]uintptr // the buffers of every list that came back, by their memory
	given  map[uintptr]bool
	broken byte
}

// The ways the probe breaks the contract of [WorkAllocator].
const (
	leoProbeHonest byte = iota
	leoProbeNoBuffers
	leoProbeShortList
	leoProbeShortBuffer
)

// Get answers with the buffers of a call, or with the list that breaks the contract of the interface.
func (a *leoProbeAllocator) Get(n, size int) [][]byte {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.gets = append(a.gets, leoProbeAsks{n: n, size: size})
	switch a.broken {
	case leoProbeNoBuffers:
		return nil
	case leoProbeShortList:
		n--
	}
	work := make([][]byte, n)
	for i := range work {
		work[i] = make([]byte, size)
		if a.broken == leoProbeShortBuffer && i == 2 {
			work[i] = work[i][:size/2]
		}
	}
	return work
}

// Put takes back the buffers of a call that finished with them and remembers which memory they were.
func (a *leoProbeAllocator) Put(work [][]byte) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.puts++
	if a.given == nil {
		a.given = map[uintptr]bool{}
	}
	mem := make([]uintptr, 0, len(work))
	for _, buf := range work {
		if len(buf) == 0 {
			continue
		}
		addr := reflect.ValueOf(buf).Pointer()
		a.given[addr] = true
		mem = append(mem, addr)
	}
	a.posted = append(a.posted, mem)
}

// balanced answers the reason that the calls did not hand back what they took, or the empty string where
// every list a call took came back to it.
func (a *leoProbeAllocator) balanced() string {
	if len(a.gets) != a.puts {
		return "a call left scratch that it did not hand back"
	}
	for _, mem := range a.posted {
		for _, addr := range mem {
			if !a.given[addr] {
				return "a call handed back a buffer it was never given"
			}
		}
	}
	return ""
}

// leoProbeShapes are the codecs of the allocator tests. The list holds one codec of each Leopard field,
// reached through the option that names the field. Each shape has a transform more than one group deep.
var leoProbeShapes = []struct {
	name   string
	data   int
	parity int
	opts   []Option
}{
	{name: "GF(2^16)", data: 12, parity: 4, opts: []Option{WithLeopardGF16(true)}},
	{name: "GF(2^8)", data: 60, parity: 20, opts: []Option{WithLeopardGF(true)}},
}

// TestLeopardCodecsTakeTheirScratchFromTheAllocatorNamedByAnOption codes and rebuilds a block of each
// Leopard codec with an allocator that the option named for it.
//
// The invariant the test guards: a codec of an allocator takes its scratch from that allocator. The
// codec hands the scratch back before it answers, and asks for buffers whose length is a whole count
// of the units of its transform. The calls of one codec share the allocator without confusing each
// other, since every list that came back is one that a call was given.
func TestLeopardCodecsTakeTheirScratchFromTheAllocatorNamedByAnOption(t *testing.T) {
	const size = 4096
	for _, shape := range leoProbeShapes {
		alloc := &leoProbeAllocator{}
		enc, err := New(shape.data, shape.parity, append(shape.opts, WithWorkAllocator(alloc))...)
		if err != nil {
			t.Errorf("New of %s: %v", shape.name, err)
			continue
		}
		shards := leoProbeBlock(shape.data, shape.parity, size)
		if err := enc.Encode(shards); err != nil {
			t.Errorf("Encode of %s: %v", shape.name, err)
			continue
		}
		ok, err := enc.Verify(shards)
		if err != nil || !ok {
			t.Errorf("Verify of %s refused its own block (ok %t, err %v)", shape.name, ok, err)
		}
		for _, shard := range []int{1, shape.data, shape.data + shape.parity - 1} {
			shards[shard] = nil
		}
		if err := enc.Reconstruct(shards); err != nil {
			t.Errorf("Reconstruct of %s: %v", shape.name, err)
			continue
		}
		if len(alloc.gets) == 0 {
			t.Errorf("%s coded and rebuilt without asking its allocator for scratch", shape.name)
		}
		for _, ask := range alloc.gets {
			if ask.n < 1 {
				t.Errorf("%s asked for %d buffers of %d bytes", shape.name, ask.n, ask.size)
			}
			if ask.size%shardUnit16 != 0 {
				t.Errorf("%s asked for buffers of %d bytes, which is not a whole count of units",
					shape.name, ask.size)
			}
		}
		if reason := alloc.balanced(); reason != "" {
			t.Errorf("%s: %s (%d gets, %d puts)", shape.name, reason, len(alloc.gets), alloc.puts)
		}
	}
}

// TestLeopardCodecsReportABrokenAllocator checks what each Leopard codec answers for an allocator that
// does not keep the contract of the interface. Three breaks are tested: a list of buffers too few, no list
// at all, and a buffer too short for the width it was asked to hold.
//
// The invariant: both break reports are [ErrInvalidInput], and each report names the answer of the
// allocator beside the count the call needed. A transform writes every byte of the buffers it is given.
// The transform cannot carry on inside a buffer that is shorter than the chunk.
func TestLeopardCodecsReportABrokenAllocator(t *testing.T) {
	const size = 4096
	kinds := []struct {
		broken byte
		want   func(ask leoProbeAsks) string
	}{
		{leoProbeNoBuffers, func(ask leoProbeAsks) string {
			return fmt.Sprintf("invalid input: WorkAllocator returned 0 buffers, need %d", ask.n)
		}},
		{leoProbeShortList, func(ask leoProbeAsks) string {
			return fmt.Sprintf("invalid input: WorkAllocator returned %d buffers, need %d", ask.n-1, ask.n)
		}},
		{leoProbeShortBuffer, func(ask leoProbeAsks) string {
			return fmt.Sprintf("invalid input: WorkAllocator buffer 2 has %d bytes, need %d",
				ask.size/2, ask.size)
		}},
	}
	for _, shape := range leoProbeShapes {
		for _, kind := range kinds {
			for _, rebuild := range []bool{false, true} {
				name := "Encode"
				if rebuild {
					name = "Reconstruct"
				}
				alloc := &leoProbeAllocator{broken: kind.broken}
				enc, err := New(shape.data, shape.parity, append(shape.opts, WithWorkAllocator(alloc))...)
				if err != nil {
					t.Errorf("New of %s: %v", shape.name, err)
					continue
				}
				shards := leoProbeBlock(shape.data, shape.parity, size)
				if rebuild {
					for _, shard := range []int{1, shape.data, shape.data + shape.parity - 1} {
						shards[shard] = nil
					}
					err = enc.Reconstruct(shards)
				} else {
					err = enc.Encode(shards)
				}
				if !errors.Is(err, ErrInvalidInput) {
					t.Errorf("%s of %s with a broken allocator answered %v, want ErrInvalidInput",
						name, shape.name, err)
					continue
				}
				if len(alloc.gets) == 0 {
					t.Errorf("%s of %s answered an allocator error without asking it for scratch",
						name, shape.name)
					continue
				}
				// The message names what the allocator answered with beside what the call needed, both
				// of them counts that follow from the ask the call made.
				ask := alloc.gets[len(alloc.gets)-1]
				if want := kind.want(ask); err.Error() != want {
					t.Errorf("%s of %s with a broken allocator answered %q, want %q",
						name, shape.name, err.Error(), want)
				}
			}
		}
	}
}

// TestMatrixCodecOfAWorkAllocatorIgnoresTheOption builds the matrix codec with an allocator and checks
// that no coding call of it asks that allocator for anything.
//
// The invariant: the option says nothing about a codec of the matrix family. Such a codec codes in the
// shards of its caller and keeps no scratch of this kind.
func TestMatrixCodecOfAWorkAllocatorIgnoresTheOption(t *testing.T) {
	const size = 4096
	alloc := &leoProbeAllocator{}
	enc, err := New(12, 4, WithWorkAllocator(alloc))
	if err != nil {
		t.Fatal(err)
	}
	shards := leoProbeBlock(12, 4, size)
	if err := enc.Encode(shards); err != nil {
		t.Fatal(err)
	}
	ok, err := enc.Verify(shards)
	if err != nil || !ok {
		t.Fatalf("the matrix codec refused its own block (ok %t, err %v)", ok, err)
	}
	shards[1], shards[12], shards[15] = nil, nil, nil
	if err := enc.Reconstruct(shards); err != nil {
		t.Fatal(err)
	}
	if len(alloc.gets) != 0 || alloc.puts != 0 {
		t.Errorf("the matrix codec asked its allocator %d times and handed back %d lists",
			len(alloc.gets), alloc.puts)
	}
}

// TestLeopardCodecOfNoAllocatorKeepsTheDefaultOne checks the allocator of a codec that no option named,
// and that the default allocator serves a run of calls out of what earlier calls handed back.
//
// The invariant: [New] gives a Leopard codec the allocator of the package when no option named one. That
// allocator keeps the lists it was given, so a call finds buffers of the width it wants where an earlier
// call left them. The allocator allocates only what the pool does not hold.
//
// The race detector makes [sync.Pool.Put] drop a share of the lists it is handed on purpose. The memory
// that the next call answers with is therefore not a claim of a race build. The count, the length and the
// capacity of those buffers are the claims of every build.
func TestLeopardCodecOfNoAllocatorKeepsTheDefaultOne(t *testing.T) {
	for _, shape := range leoProbeShapes {
		enc, err := New(shape.data, shape.parity, shape.opts...)
		if err != nil {
			t.Errorf("New of %s: %v", shape.name, err)
			continue
		}
		var alloc WorkAllocator
		switch codec := enc.(type) {
		case *leopardFF16:
			alloc = codec.workAlloc
		case *leopardFF8:
			alloc = codec.workAlloc
		default:
			t.Errorf("the %s codec is neither of the two the route answers with", shape.name)
			continue
		}
		if _, ok := alloc.(*defaultWorkAllocator); !ok {
			t.Errorf("the %s codec of no option carries %T, want the default allocator", shape.name, alloc)
		}
	}

	// The default allocator itself. A list that came back is the list of the next call, and a list of
	// four grows to six. A wider call gets buffers of its own width rather than the pool's.
	var pool defaultWorkAllocator
	first := pool.Get(4, 1024)
	if len(first) != 4 {
		t.Fatalf("the pool answered %d buffers, want 4", len(first))
	}
	for i, buf := range first {
		if len(buf) != 1024 {
			t.Fatalf("buffer %d of the pool holds %d bytes, want 1024", i, len(buf))
		}
	}
	mem := make([]uintptr, len(first))
	for i, buf := range first {
		mem[i] = reflect.ValueOf(buf).Pointer()
	}
	pool.Put(first)
	again := pool.Get(4, 1024)
	if len(again) != 4 {
		t.Fatalf("the pool answered %d buffers of the call after the list came back, want 4", len(again))
	}
	for i, buf := range again {
		if len(buf) != 1024 || cap(buf) < 1024 {
			t.Errorf("buffer %d of the reused list holds %d bytes of a capacity %d, want 1024",
				i, len(buf), cap(buf))
		}
		if !raceDetectorOn {
			if got := reflect.ValueOf(buf).Pointer(); got != mem[i] {
				t.Errorf("buffer %d of the reused list is other memory than the one that came back, %x against %x",
					i, got, mem[i])
			}
		}
	}
	if longer := pool.Get(6, 1024); len(longer) != 6 {
		t.Errorf("the pool grew a list of 4 to %d buffers, want 6", len(longer))
	} else {
		for i, buf := range longer {
			if len(buf) != 1024 || cap(buf) < 1024 {
				t.Errorf("buffer %d of the grown list holds %d of a capacity %d, want 1024",
					i, len(buf), cap(buf))
			}
		}
	}
	if wider := pool.Get(2, 2048); len(wider) != 2 {
		t.Errorf("the pool answered %d buffers of a wider call, want 2", len(wider))
	} else {
		for i, buf := range wider {
			if len(buf) != 2048 {
				t.Errorf("buffer %d of the wider call holds %d bytes, want 2048", i, len(buf))
			}
		}
	}
	pool.Put(nil)
	if some := pool.Get(1, 64); len(some) != 1 || len(some[0]) != 64 {
		t.Errorf("the pool answered %d buffers of %d bytes after a list of nothing",
			len(some), len(some[0]))
	}
}

// TestDefaultWorkAllocatorServesManyGoroutines takes and hands back lists from eight goroutines at once,
// which is what the race detector of a run sees.
//
// The invariant: Get and Put of one allocator are correct under several coding calls of one codec. One
// codec serves any count of goroutines, and every call takes its own list.
func TestDefaultWorkAllocatorServesManyGoroutines(t *testing.T) {
	var pool defaultWorkAllocator
	const goroutines, rounds = 8, 64
	var wg sync.WaitGroup
	for i := 0; i < goroutines; i++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for round := 0; round < rounds; round++ {
				n := 2 + ((worker + round) % 5)
				size := 64 * (1 + ((worker*3 + round) % 8))
				work := pool.Get(n, size)
				for j, buf := range work {
					if len(buf) != size {
						t.Errorf("worker %d round %d: buffer %d holds %d bytes, want %d",
							worker, round, j, len(buf), size)
						break
					}
					buf[0] = byte(worker)
				}
				pool.Put(work)
			}
		}(i)
	}
	wg.Wait()
}

// leoProbeBlock is the shard list of a block: the data shards filled from a spread of bytes and the
// parity shards empty of what a caller wrote.
func leoProbeBlock(data, parity, size int) [][]byte {
	shards := make([][]byte, data+parity)
	for i := range shards {
		shards[i] = make([]byte, size)
	}
	for i := 0; i < data; i++ {
		for j := range shards[i] {
			shards[i][j] = byte(i*131 + j*17 + 5)
		}
	}
	return shards
}
