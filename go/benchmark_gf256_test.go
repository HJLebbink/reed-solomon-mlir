package reedsolomon

import (
	"fmt"
	"runtime"
	"testing"
)

// The benchmarks of the generated kernels: the calls of a storage server, timed per dispatch table of
// the running architecture.
//
// A sub-benchmark of this file is named <op>/<shape>/<table>/<goroutines> or <shape>/<table>/
// <goroutines>, where the op is encode or reconstruct, the shape is the data x parity shard counts with
// the count of lost shards appended where the call rebuilds any, the table names the dispatch table the
// encoder was pinned to, and the goroutines field is g1 for one goroutine or auto for the count
// WithAutoGoroutines asks for with the shard size.
//
// Every encoder is built with the options of the table and the goroutine option only, so the call
// follows what a storage server does. A table whose features the CPU does not have is skipped with the
// message of that table.

// The operations a gf256Shape names.
const (
	opEncode      = "encode"
	opReconstruct = "reconstruct"

	// storageShardSize is 1 MiB divided by 12 data shards, rounded up: the shard size a storage
	// server of that shape encodes.
	storageShardSize = 87382

	// serverShardSize is the shard size the rows of a dispatch table are ranked on: 1365 times the 64
	// bytes one iteration of the narrowest kernel of the table covers.
	serverShardSize = 87360

	// gf256BlockSize is the size of the block a storage server encodes at a time.
	gf256BlockSize = 1 << 20
)

// gf256Shape is one benchmark input: an operation over one shard layout of a block.
type gf256Shape struct {
	op     string
	name   string
	data   int
	parity int
	size   int
	lost   int
}

// gf256Shapes returns the layouts a storage server runs: the 16 drive layout with 1 MiB blocks for
// encode and for reconstruct with one to four shards lost, the 8 drive and 4 drive layouts for encode,
// the sets of 2 and 3 parity shards over every data count up to 14, and the sets of 5 to 11 data shards
// with 4 parity shards, each at the shard size a 1 MiB block gives it.
func gf256Shapes() []gf256Shape {
	shapes := []gf256Shape{
		{op: opEncode, name: "12x4", data: 12, parity: 4, size: storageShardSize},
		{op: opEncode, name: "4x4", data: 4, parity: 4, size: 256 << 10},
		{op: opEncode, name: "8x8", data: 8, parity: 8, size: storageShardSize},
	}
	for _, parity := range []int{2, 3} {
		for data := 2; data <= 14; data++ {
			shapes = append(shapes, gf256Shape{
				op:     opEncode,
				name:   fmt.Sprintf("%dx%d", data, parity),
				data:   data,
				parity: parity,
				size:   storageShardSize,
			})
		}
	}
	for _, data := range []int{5, 6, 7, 8, 9, 10, 11} {
		shapes = append(shapes, gf256Shape{
			op:     opEncode,
			name:   fmt.Sprintf("%dx4", data),
			data:   data,
			parity: 4,
			size:   blockShardSize(data),
		})
	}
	for _, lost := range []int{1, 2, 3, 4} {
		shapes = append(shapes, gf256Shape{
			op:     opReconstruct,
			name:   fmt.Sprintf("12x4-lost%d", lost),
			data:   12,
			parity: 4,
			size:   storageShardSize,
			lost:   lost,
		})
	}
	return shapes
}

// blockShardSize is the shard size a 1 MiB block gives an encoder of data data shards: 1 MiB divided by
// them and rounded up to a multiple of 64, the bytes one iteration of a 64-byte kernel covers.
func blockShardSize(data int) int {
	return ceil64((gf256BlockSize + data - 1) / data)
}

// ceil64 rounds size up to a multiple of 64.
func ceil64(size int) int {
	return (size + 63) &^ 63
}

// gf256Family is one dispatch table of the package that a benchmark times, reached through the test hook
// that pins the choice of New.
type gf256Family struct {
	// name is the name of the dispatch table, which is the table part of a sub-benchmark name.
	name string
	// runnable reports whether the CPU of this machine has the features the kernels of the table are
	// built with.
	runnable func() bool
	// absent is the message of a sub-benchmark that skips because this CPU has no such table.
	absent string
	// table is the value the choice of New is pinned to while this table is timed.
	table int
}

// gf256Worker is one goroutine setting of a sub-benchmark.
type gf256Worker struct {
	name   string
	option func(shardSize int) Option
}

// gf256Workers are the goroutine settings every sub-benchmark runs at.
var gf256Workers = []gf256Worker{
	{name: "g1", option: func(int) Option { return WithMaxGoroutines(1) }},
	{name: "auto", option: func(shardSize int) Option { return WithAutoGoroutines(shardSize) }},
}

// BenchmarkGF256 times Encode and Reconstruct at the shard sizes a storage server uses, over every
// dispatch table of the running architecture, both goroutine settings and the shapes of gf256Shapes.
func BenchmarkGF256(b *testing.B) {
	families := gf256Families()
	if len(families) == 0 {
		b.Skipf("no kernel table of %s is wired up in this package yet", runtime.GOARCH)
	}
	for _, shape := range gf256Shapes() {
		for _, family := range families {
			for _, workers := range gf256Workers {
				b.Run(shape.op+"/"+shape.name+"/"+family.name+"/"+workers.name, func(b *testing.B) {
					if !family.runnable() {
						b.Skip(family.absent)
					}
					defer family.pin()()
					opts := make([]Option, 0, 1)
					opts = append(opts, workers.option(shape.size))
					r, err := New(shape.data, shape.parity, opts...)
					if err != nil {
						b.Fatal(err)
					}
					if shape.op == opEncode {
						benchmarkGF256Encode(b, r, shape)
					} else {
						benchmarkGF256Reconstruct(b, r, shape)
					}
				})
			}
		}
	}
}

// BenchmarkGF256Reconstruct times Reconstruct of the layouts of 4 to 12 data shards with 4 parity
// shards and 1, 2 or 3 shards lost, at the shard size a storage server runs and with one goroutine, on
// the table the CPU gets by default. A rebuild of lost shards multiplies the shards that survived by
// one row of the decode matrix per lost shard, whatever kind of shard was lost, which is the multiply a
// row of a table of that shape is ranked on.
func BenchmarkGF256Reconstruct(b *testing.B) {
	if len(gf256Families()) == 0 {
		b.Skipf("no kernel table of %s is wired up in this package yet", runtime.GOARCH)
	}
	for _, data := range []int{4, 5, 6, 7, 8, 9, 10, 11, 12} {
		for _, lost := range []int{1, 2, 3} {
			shape := gf256Shape{
				op:     opReconstruct,
				name:   fmt.Sprintf("%dx4-lost%d", data, lost),
				data:   data,
				parity: 4,
				size:   serverShardSize,
				lost:   lost,
			}
			b.Run(shape.name, func(b *testing.B) {
				r, err := New(shape.data, shape.parity, WithMaxGoroutines(1))
				if err != nil {
					b.Fatal(err)
				}
				benchmarkGF256Reconstruct(b, r, shape)
			})
		}
	}
}

// gf256AddBenchSizes are the shard sizes the two calls that add into their outputs are timed at: the one
// a 1 MiB block gives a server of 12 data shards, and a shard of 1 MiB itself.
var gf256AddBenchSizes = []int{storageShardSize, 1 << 20}

// gf256AddLost are the shards a server of 12 data shards and 4 parity shards loses to those calls: the
// four it hands back, so that the twelve that stay are the twelve the call multiplies by.
var gf256AddLost = []int{0, 1, 2, 3}

// BenchmarkGF256EncodeIdx times the parity of a server of 12 data shards and 4 parity shards added one
// data shard at a time with EncodeIdx, at both sizes of gf256AddBenchSizes and with both goroutine
// settings. One iteration makes the twelve calls that together produce what Encode writes, and the bytes
// counted are those of that multiply. The parity keeps what the calls of the iteration before added to
// it, which no call reads, so that only the calls run in the loop.
func BenchmarkGF256EncodeIdx(b *testing.B) {
	const data, parity = 12, 4
	for _, size := range gf256AddBenchSizes {
		for _, workers := range gf256Workers {
			b.Run(fmt.Sprintf("12x4/%d/%s", size, workers.name), func(b *testing.B) {
				r, err := New(data, parity, workers.option(size))
				if err != nil {
					b.Fatal(err)
				}
				shards := r.(Extensions).AllocAligned(size)
				for s := range data {
					fillRandom(shards[s])
				}
				if err := r.Encode(shards); err != nil {
					b.Fatal(err)
				}
				par := shards[data:]

				b.SetBytes(int64(size * (data + parity)))
				b.ResetTimer()
				b.ReportAllocs()
				for range b.N {
					for j := range data {
						if err := r.EncodeIdx(shards[j], j, par); err != nil {
							b.Fatal(err)
						}
					}
				}
			})
		}
	}
}

// BenchmarkGF256DecodeIdx times DecodeIdx of a server of 12 data shards and 4 parity shards that lost
// the first shards of gf256AddLost and rebuilds that many of them from the twelve that survived, at both
// sizes of gf256AddBenchSizes and with both goroutine settings. The call multiplies the twelve shards it
// is given by one row of the decode matrix per shard it rebuilds and adds the result into those shards;
// the bytes counted are those of that multiply. The shards it rebuilds keep what the call before added
// to them.
func BenchmarkGF256DecodeIdx(b *testing.B) {
	const data, parity = 12, 4
	for _, size := range gf256AddBenchSizes {
		for _, rebuild := range []int{1, 2, 3} {
			for _, workers := range gf256Workers {
				b.Run(fmt.Sprintf("12x4/lost%d/%d/%s", rebuild, size, workers.name), func(b *testing.B) {
					r, err := New(data, parity, workers.option(size))
					if err != nil {
						b.Fatal(err)
					}
					shards := r.(Extensions).AllocAligned(size)
					for s := range data {
						fillRandom(shards[s])
					}
					if err := r.Encode(shards); err != nil {
						b.Fatal(err)
					}
					expectInput := make([]bool, data+parity)
					input := make([][]byte, data+parity)
					for i := range expectInput {
						// The shards the reader lost are the first data shards of the block.
						if i < len(gf256AddLost) {
							continue
						}
						expectInput[i] = true
						input[i] = shards[i]
					}
					ext := r.(Extensions)
					dst := make([][]byte, data+parity)
					// The shards the call rebuilds come from the allocator of the package too, because
					// they would share the cache sets of the twelve inputs otherwise, and that alone
					// decides how a run of the 1 MiB case turns out.
					rebuilds := ext.AllocAligned(size)
					for i, l := range gf256AddLost[:rebuild] {
						dst[l] = rebuilds[i]
					}
					if err := ext.DecodeIdx(dst, expectInput, input); err != nil {
						b.Fatal(err)
					}

					b.SetBytes(int64(size * (data + rebuild)))
					b.ResetTimer()
					b.ReportAllocs()
					for range b.N {
						if err := ext.DecodeIdx(dst, expectInput, input); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}

// gf256BlockShapes returns the encode shapes of gf256Shapes followed by the encode shapes of every set
// of 1 to 10 data shards with 1 to 10 parity shards whose shard count reaches the smallest shape a
// generated kernel is built for, each at the shard size a 1 MiB block gives it, the two shapes whose
// row of a table lies outside that box, and the two shapes of 16 and 20 data shards with 4 parity shards,
// which no row covers and which are coded by the kernel pairs of the grid.
func gf256BlockShapes() []gf256Shape {
	shapes := make([]gf256Shape, 0, 128)
	seen := make(map[string]bool, 128)
	add := func(s gf256Shape) {
		if s.op != opEncode || seen[s.name] {
			return
		}
		seen[s.name] = true
		shapes = append(shapes, s)
	}
	for _, s := range gf256Shapes() {
		add(s)
	}
	for data := 1; data <= 10; data++ {
		for parity := 1; parity <= 10; parity++ {
			if data+parity < gf256MinKernelShards {
				continue
			}
			add(gf256Shape{
				op:     opEncode,
				name:   fmt.Sprintf("%dx%d", data, parity),
				data:   data,
				parity: parity,
				size:   blockShardSize(data),
			})
		}
	}
	add(gf256Shape{op: opEncode, name: "11x1", data: 11, parity: 1, size: blockShardSize(11)})
	add(gf256Shape{op: opEncode, name: "12x1", data: 12, parity: 1, size: blockShardSize(12)})
	// The two shapes no row of a table covers, which time the coding of the kernel pairs of the grid.
	add(gf256Shape{op: opEncode, name: "16x4", data: 16, parity: 4, size: blockShardSize(16)})
	add(gf256Shape{op: opEncode, name: "20x4", data: 20, parity: 4, size: blockShardSize(20)})
	return shapes
}

// gf256MinKernelShards is the smallest count of data and parity shards together that a row of a dispatch
// table of this package covers, which is the shape of 2 inputs and 1 output. A smaller shape has no row
// in any table, so its benchmark row would only time the portable kernel twice.
const gf256MinKernelShards = 3

// BenchmarkGF256Block times the encode of one 1 MiB block the way a storage server encodes every block of
// an object, which is the path the generated kernels are optimized for: Split cuts a reused buffer into
// the shards of the shape, and Encode fills the parity shards. The buffer has room for twice the block
// plus 16 bytes, as it has in a storage server, so Split takes the parity shards out of that room.
//
// Each sub-benchmark is named <shape>/<table>/<goroutines> over the shapes of gf256BlockShapes, the
// tables of the running architecture and both goroutine settings. The bytes counted are those of all the
// shards of the block, data and parity.
func BenchmarkGF256Block(b *testing.B) {
	families := gf256Families()
	if len(families) == 0 {
		b.Skipf("no kernel table of %s is wired up in this package yet", runtime.GOARCH)
	}
	for _, shape := range gf256BlockShapes() {
		shardSize := (gf256BlockSize + shape.data - 1) / shape.data
		for _, family := range families {
			for _, workers := range gf256Workers {
				b.Run(shape.name+"/"+family.name+"/"+workers.name, func(b *testing.B) {
					if !family.runnable() {
						b.Skip(family.absent)
					}
					defer family.pin()()
					opts := make([]Option, 0, 1)
					opts = append(opts, workers.option(shardSize))
					r, err := New(shape.data, shape.parity, opts...)
					if err != nil {
						b.Fatal(err)
					}
					buf := make([]byte, gf256BlockSize, 2*gf256BlockSize+16)
					fillRandom(buf)

					b.SetBytes(int64(shardSize * (shape.data + shape.parity)))
					b.ReportAllocs()
					b.ResetTimer()
					for range b.N {
						shards, err := r.Split(buf)
						if err != nil {
							b.Fatal(err)
						}
						if err := r.Encode(shards); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}

// gf256SpacingShapes are the encode shapes of a 1 MiB block that the benchmarks of the shard layout run:
// the shapes whose shard size is a multiple of the page size, where the distance of strideGap matters,
// and the shapes whose shard size is not, which serve as the control. 4x4 stands for the shapes whose
// block fills the buffer, leaving no room a shard could move into.
var gf256SpacingShapes = [][2]int{{8, 4}, {8, 3}, {4, 3}, {4, 4}, {12, 4}, {5, 4}}

// BenchmarkGF256SpacedBlock times the block encode of BenchmarkGF256Block with Split asked to lay every
// shard apart in the buffer, which is what WithSpacedShards turns on. The data shards above the first one
// are copied onto their start, and that copy is inside the timed loop, as it is for a caller that asked
// for the layout. Each sub-benchmark is named <shape>/<table>/<goroutines>, as in BenchmarkGF256Block.
func BenchmarkGF256SpacedBlock(b *testing.B) {
	families := gf256Families()
	if len(families) == 0 {
		b.Skipf("no kernel table of %s is wired up in this package yet", runtime.GOARCH)
	}
	for _, sp := range gf256SpacingShapes {
		data, parity := sp[0], sp[1]
		shardSize := (gf256BlockSize + data - 1) / data
		for _, family := range families {
			for _, workers := range gf256Workers {
				b.Run(fmt.Sprintf("%dx%d/%s/%s", data, parity, family.name, workers.name), func(b *testing.B) {
					if !family.runnable() {
						b.Skip(family.absent)
					}
					defer family.pin()()
					opts := make([]Option, 0, 2)
					opts = append(opts, workers.option(shardSize), WithSpacedShards(true))
					r, err := New(data, parity, opts...)
					if err != nil {
						b.Fatal(err)
					}
					buf := make([]byte, gf256BlockSize, 2*gf256BlockSize+16)
					fillRandom(buf)

					b.SetBytes(int64(shardSize * (data + parity)))
					b.ReportAllocs()
					b.ResetTimer()
					for range b.N {
						shards, err := r.Split(buf)
						if err != nil {
							b.Fatal(err)
						}
						if err := r.Encode(shards); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}

// BenchmarkGF256SplitOnly times Split on the reused block buffer, which is the whole cost of laying the
// shards of a block out: the parity shards are emptied, and with WithSpacedShards the data shards above
// the first one are copied onto their start too. The difference between the two rows of a shape is that
// copy.
//
// Each sub-benchmark is named <shape>/<layout>, where the layout is plain for the shards that follow each
// other and spaced for those of WithSpacedShards.
func BenchmarkGF256SplitOnly(b *testing.B) {
	for _, sp := range gf256SpacingShapes {
		data, parity := sp[0], sp[1]
		shardSize := (gf256BlockSize + data - 1) / data
		for _, layout := range []struct {
			name   string
			spaced bool
		}{{name: "plain"}, {name: "spaced", spaced: true}} {
			b.Run(fmt.Sprintf("%dx%d/%s", data, parity, layout.name), func(b *testing.B) {
				r, err := New(data, parity, WithMaxGoroutines(1), WithSpacedShards(layout.spaced))
				if err != nil {
					b.Fatal(err)
				}
				buf := make([]byte, gf256BlockSize, 2*gf256BlockSize+16)
				fillRandom(buf)

				b.SetBytes(int64(shardSize * (data + parity)))
				b.ReportAllocs()
				b.ResetTimer()
				for range b.N {
					if _, err := r.Split(buf); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// BenchmarkGF256SplitLayout times Split and Encode of one 1 MiB block in each of the three layouts of the
// shards, on a reused buffer with room for twice the block plus 16 bytes. Only one goroutine is timed,
// which is where the kernel of a shape runs alone.
//
// Each sub-benchmark is named <shape>/<table>/g1/<layout> over the shapes of gf256SpacingShapes.
func BenchmarkGF256SplitLayout(b *testing.B) {
	families := gf256Families()
	if len(families) == 0 {
		b.Skipf("no kernel table of %s is wired up in this package yet", runtime.GOARCH)
	}
	for _, sp := range gf256SpacingShapes {
		data, parity := sp[0], sp[1]
		shardSize := (gf256BlockSize + data - 1) / data
		for _, family := range families {
			for _, layout := range blockLayouts {
				b.Run(fmt.Sprintf("%dx%d/%s/g1/%s", data, parity, family.name, layout.name), func(b *testing.B) {
					if !family.runnable() {
						b.Skip(family.absent)
					}
					defer family.pin()()
					opts := make([]Option, 0, 2)
					opts = append(opts, WithMaxGoroutines(1), layout.opt)
					r, err := New(data, parity, opts...)
					if err != nil {
						b.Fatal(err)
					}
					buf := make([]byte, gf256BlockSize, 2*gf256BlockSize+16)
					fillRandom(buf)

					b.SetBytes(int64(shardSize * (data + parity)))
					b.ReportAllocs()
					b.ResetTimer()
					for range b.N {
						shards, err := r.Split(buf)
						if err != nil {
							b.Fatal(err)
						}
						if err := r.Encode(shards); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}

// benchmarkGF256Encode times Encode on shards that hold their data for the whole run.
func benchmarkGF256Encode(b *testing.B, r Encoder, shape gf256Shape) {
	shards := r.(Extensions).AllocAligned(shape.size)
	for s := range shape.data {
		fillRandom(shards[s])
	}
	// One call before the timer fills the parity shards, so that the loop below codes bytes the kernels
	// have already seen.
	if err := r.Encode(shards); err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(shape.size * (shape.data + shape.parity)))
	b.ResetTimer()
	b.ReportAllocs()
	for range b.N {
		if err := r.Encode(shards); err != nil {
			b.Fatal(err)
		}
	}
}

// benchmarkGF256Reconstruct times Reconstruct with the shape.lost first shards of the block set to nil
// before every call, so that each iteration rebuilds them.
func benchmarkGF256Reconstruct(b *testing.B, r Encoder, shape gf256Shape) {
	shards := r.(Extensions).AllocAligned(shape.size)
	for s := range shape.data {
		fillRandom(shards[s])
	}
	if err := r.Encode(shards); err != nil {
		b.Fatal(err)
	}
	lost := make([]int, shape.lost)
	for i := range lost {
		lost[i] = i
	}
	b.SetBytes(int64(shape.size * (shape.data + shape.parity)))
	benchmarkRebuildLoop(b, r, shards, lost)
}

// benchmarkRebuildLoop is the timed loop of a rebuild benchmark. Every pass copies the shard list of
// the whole block, sets each shard that lost names to nil, and rebuilds the block. The function makes
// the list once before the timer starts, so the loop allocates only what Reconstruct allocates. The
// caller sets the byte count of a pass before the call.
func benchmarkRebuildLoop(b *testing.B, enc Encoder, whole [][]byte, lost []int) {
	shards := make([][]byte, len(whole))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		copy(shards, whole)
		for _, idx := range lost {
			shards[idx] = nil
		}
		if err := enc.Reconstruct(shards); err != nil {
			b.Fatalf("Reconstruct of a block that lost %v: %v", lost, err)
		}
	}
}

// fillRandom fills b with the bytes of one fixed stream, so that every benchmark times the same bytes
// wherever it runs.
func fillRandom(b []byte) {
	r := &xorshift{state: 0x9E3779B97F4A7C15}
	copy(b, r.bytes(len(b)))
}
