package reedsolomon

import (
	"bytes"
	"errors"
	"flag"
	"io"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"
)

// The benchmarks of the calls that this package shares with upstream. `cargo xtask bench --base upstream` adds this file
// to a copy of upstream and times both packages. The file therefore calls the exported API alone, and names nothing that
// upstream names.
//
// MinIO reads an object one block of 1 MiB at a time into a reused buffer of 2 MiB + 16. Split cuts the block out of that
// buffer, and Encode writes the parity shards into the room behind it. Every row counts the bytes of all shards of its
// block, so the rows compare with each other.

const (
	benchBlock  = 1 << 20
	benchBuffer = 2*benchBlock + 16
)

// benchShapes are the two shapes that a storage server uses.
var benchShapes = [][2]int{{8, 4}, {12, 4}}

// benchGrid makes [BenchmarkBlock], [BenchmarkReconstruct] and [BenchmarkISA] walk the shapes of a MinIO erasure set, on
// one goroutine.
var benchGrid = flag.Bool("grid", false,
	"walk the 64 shapes of a MinIO erasure set instead of the shapes of a storage server")

// benchGridShapes are the 64 shapes of a MinIO erasure set: 2 to 16 drives, at most half of them for parity. See
// docs/workload.md.
var benchGridShapes = func() (shapes [][2]int) {
	for data := 1; data <= 15; data++ {
		for parity := 1; parity <= min(8, data, 16-data); parity++ {
			shapes = append(shapes, [2]int{data, parity})
		}
	}
	return shapes
}()

// benchShapeList is the shapes of a run: those of the grid where the flag asks for them.
func benchShapeList(shapes [][2]int) [][2]int {
	if *benchGrid {
		return benchGridShapes
	}
	return shapes
}

func benchShapeName(data, parity int) string { return strconv.Itoa(data) + "x" + strconv.Itoa(parity) }

// benchShardSize is the bytes one shard of a block holds.
func benchShardSize(dataShards int) int { return (benchBlock + dataShards - 1) / dataShards }

// benchGoroutines are the two goroutine settings of a row: one, and those that the tuning picks for the shard size.
var benchGoroutines = []struct {
	name, suffix string
	opt          func(data int) Option
}{
	{"g1", "", func(int) Option { return WithMaxGoroutines(1) }},
	{"auto", "_auto", func(data int) Option { return WithAutoGoroutines(benchShardSize(data)) }},
}

// benchCall makes the call that a row repeats. buf is the reused buffer with the block at its head, and full is the coded
// shards of that block.
type benchCall func(enc Encoder, buf []byte, full [][]byte) func() error

// benchRow times one call on one shape.
func benchRow(b *testing.B, name string, data, parity int, call benchCall, opts ...Option) {
	b.Run(name, func(b *testing.B) {
		enc, err := New(data, parity, opts...)
		if err != nil {
			b.Fatal(err)
		}
		buf := make([]byte, benchBuffer)
		rand.NewChaCha8([32]byte{}).Read(buf[:benchBlock])
		full, err := enc.Split(buf[:benchBlock])
		if err != nil {
			b.Fatal(err)
		}
		if err := enc.Encode(full); err != nil {
			b.Fatal(err)
		}
		benchLoop(b, len(full)*len(full[0]), call(enc, buf, full))
	})
}

// benchLoop repeats run, which codes count bytes.
func benchLoop(b *testing.B, count int, run func() error) {
	b.SetBytes(int64(count))
	b.ReportAllocs()
	for b.Loop() {
		if err := run(); err != nil {
			b.Fatal(err)
		}
	}
}

// benchSplitEncode is the write path of a block.
func benchSplitEncode(enc Encoder, buf []byte, _ [][]byte) func() error {
	return func() error {
		shards, err := enc.Split(buf[:benchBlock])
		if err != nil {
			return err
		}
		return enc.Encode(shards)
	}
}

func benchEncode(enc Encoder, _ []byte, full [][]byte) func() error {
	return func() error { return enc.Encode(full) }
}

func benchVerify(enc Encoder, _ []byte, full [][]byte) func() error {
	return func() error {
		if ok, err := enc.Verify(full); !ok {
			return errors.Join(err, errors.New("the block does not verify"))
		}
		return nil
	}
}

// benchRebuild rebuilds the lost shards, each in the memory it had.
func benchRebuild(rebuild func(enc Encoder, shards [][]byte) error, lost ...int) benchCall {
	return func(enc Encoder, _ []byte, full [][]byte) func() error {
		shards := make([][]byte, len(full))
		return func() error {
			copy(shards, full)
			for _, i := range lost {
				shards[i] = shards[i][:0]
			}
			return rebuild(enc, shards)
		}
	}
}

// BenchmarkBlock times the write path of one block. The shape 1x1 is the set of two drives.
func BenchmarkBlock(b *testing.B) {
	for _, sp := range benchShapeList([][2]int{{8, 4}, {12, 4}, {1, 1}}) {
		for _, g := range benchGoroutines {
			if g.name == "g1" || !*benchGrid {
				benchRow(b, benchShapeName(sp[0], sp[1])+g.suffix, sp[0], sp[1], benchSplitEncode, g.opt(sp[0]))
			}
		}
	}
}

// BenchmarkObject times what MinIO does to write one small object: a new encoder codes one block.
func BenchmarkObject(b *testing.B) {
	const data, parity = 12, 4
	for _, size := range []int{4 << 10, 128 << 10} {
		b.Run(benchShapeName(data, parity)+"/"+strconv.Itoa(size), func(b *testing.B) {
			buf := make([]byte, 2*size+16)
			benchLoop(b, size, func() error {
				enc, err := New(data, parity, WithAutoGoroutines((size+data-1)/data))
				if err != nil {
					return err
				}
				shards, err := enc.Split(buf[:size])
				if err != nil {
					return err
				}
				return enc.Encode(shards)
			})
		})
	}
}

// BenchmarkReconstruct times the read path of one block. data1 loses one data shard, dataP as many as the shape has
// parity shards, heal1 one parity shard, and heal2 one shard of both kinds. With one parity shard, dataP repeats data1 and
// heal2 loses too much.
func BenchmarkReconstruct(b *testing.B) {
	for _, sp := range benchShapeList(benchShapes) {
		data, parity := sp[0], sp[1]
		lost := make([]int, parity)
		for i := range lost {
			lost[i] = i
		}
		for _, g := range benchGoroutines {
			if g.name != "g1" && *benchGrid {
				continue
			}
			b.Run(benchShapeName(data, parity)+g.suffix, func(b *testing.B) {
				benchRow(b, "data1", data, parity, benchRebuild(Encoder.ReconstructData, 0), g.opt(data))
				benchRow(b, "heal1", data, parity, benchRebuild(Encoder.Reconstruct, data), g.opt(data))
				if parity > 1 {
					benchRow(b, "dataP", data, parity, benchRebuild(Encoder.ReconstructData, lost...), g.opt(data))
					benchRow(b, "heal2", data, parity, benchRebuild(Encoder.Reconstruct, 0, data), g.opt(data))
				}
			})
		}
	}
}

// BenchmarkISA times the calls of a storage server with the instruction sets that other x86 CPUs have. Both packages take
// the options, so the rows of a set show the code that each of them runs on such a CPU.
func BenchmarkISA(b *testing.B) {
	for _, set := range []struct {
		name string
		opts []Option
	}{
		{"gfni512", nil},
		{"avx512bw", []Option{WithGFNI(false), WithAVXGFNI(false)}},
		{"avx2", []Option{WithAVX512(false), WithGFNI(false), WithAVXGFNI(false)}},
		{"gfni256", []Option{WithAVX512(false), WithGFNI(false)}},
	} {
		for _, call := range []struct {
			name string
			lost int
			run  benchCall
		}{
			{"encode", 0, benchEncode},
			{"reconstruct", 1, benchRebuild(Encoder.Reconstruct, 0)},
			{"reconstructdata", 4, benchRebuild(Encoder.ReconstructData, 0, 1, 2, 3)},
		} {
			for _, sp := range benchShapeList(benchShapes) {
				for _, g := range benchGoroutines {
					if call.lost <= sp[1] && (g.name == "g1" || !*benchGrid) {
						name := set.name + "/" + call.name + "/" + benchShapeName(sp[0], sp[1]) + "/" + g.name
						benchRow(b, name, sp[0], sp[1], call.run, append(slices.Clip(set.opts), g.opt(sp[0]))...)
					}
				}
			}
		}
	}
}

// BenchmarkAPI times the calls that the benchmarks above leave out, on one goroutine except for the rows with _auto. A row
// is named BenchmarkAPI/<call>/<shape>. A shard of a row of the stream encoder holds 1 MiB.
func BenchmarkAPI(b *testing.B) {
	some := func(enc Encoder, shards [][]byte) error {
		required := make([]bool, len(shards))
		required[0] = true
		return enc.ReconstructSome(shards, required)
	}
	one := WithMaxGoroutines(1)
	for _, sp := range [][2]int{{4, 2}, {8, 4}, {12, 4}} {
		data, parity := sp[0], sp[1]
		auto := WithAutoGoroutines(benchShardSize(data))
		row := func(name string, call benchCall, opts ...Option) {
			benchRow(b, name+"/"+benchShapeName(data, parity), data, parity, call, opts...)
		}
		row("verify", benchVerify, one)
		row("verify_auto", benchVerify, auto)
		row("reconstruct_some", benchRebuild(some, 0), one)
		row("reconstruct_nocache", benchRebuild(Encoder.Reconstruct, 0), one, WithInversionCache(false))
		row("update", benchUpdate, one)
		row("update_auto", benchUpdate, auto)
		row("encodeidx", func(enc Encoder, _ []byte, full [][]byte) func() error {
			return func() error { return enc.EncodeIdx(full[0], 0, full[data:]) }
		}, one)
		row("decodeidx", benchDecodeIdx, one)
		row("join", func(enc Encoder, _ []byte, full [][]byte) func() error {
			out := bytes.NewBuffer(make([]byte, 0, benchBlock))
			return func() error {
				out.Reset()
				return enc.Join(out, full, benchBlock)
			}
		}, one)
		if data == 4 {
			continue
		}
		for _, conc := range []bool{false, true} {
			benchStreams(b, data, parity, conc)
		}
		if data == 8 {
			row("leopard8_encode", benchEncode, one, WithLeopardGF(true))
			row("leopard8_reconstruct", benchRebuild(Encoder.Reconstruct, 0), one, WithLeopardGF(true))
			row("leopard16_encode", benchEncode, one, WithLeopardGF16(true))
			row("leopard16_reconstruct", benchRebuild(Encoder.Reconstruct, 0), one, WithLeopardGF16(true))
		}
	}
}

// benchUpdate replaces the first data shard, over and over.
func benchUpdate(enc Encoder, _ []byte, full [][]byte) func() error {
	changed := make([][]byte, enc.(Extensions).DataShards())
	changed[0] = slices.Repeat([]byte{0x5A}, len(full[0]))
	return func() error { return enc.Update(full, changed) }
}

// benchDecodeIdx adds every shard but the first one to the decoding of that one.
func benchDecodeIdx(enc Encoder, _ []byte, full [][]byte) func() error {
	dst, input, expect := make([][]byte, len(full)), slices.Clone(full), make([]bool, len(full))
	for i := range expect {
		expect[i] = i != 0
	}
	dst[0], input[0] = make([]byte, len(full[0])), nil
	return func() error { return enc.(Extensions).DecodeIdx(dst, expect, input) }
}

// benchStreams times the calls of a stream encoder.
func benchStreams(b *testing.B, data, parity int, conc bool) {
	suffix := "/" + benchShapeName(data, parity)
	if conc {
		suffix = "_conc" + suffix
	}
	readers := func(shards [][]byte) (in []io.Reader) {
		for _, shard := range shards {
			in = append(in, bytes.NewReader(shard))
		}
		return in
	}
	for name, call := range map[string]func(enc StreamEncoder, shards [][]byte) error{
		"stream_encode": func(enc StreamEncoder, shards [][]byte) error {
			return enc.Encode(readers(shards[:data]), slices.Repeat([]io.Writer{io.Discard}, parity))
		},
		"stream_verify": func(enc StreamEncoder, shards [][]byte) error {
			_, err := enc.Verify(readers(shards))
			return err
		},
		"stream_reconstruct": func(enc StreamEncoder, shards [][]byte) error {
			in, out := readers(shards), make([]io.Writer, len(shards))
			in[0], out[0] = nil, io.Discard
			return enc.Reconstruct(in, out)
		},
	} {
		b.Run(name+suffix, func(b *testing.B) {
			enc, err := NewStream(data, parity, WithMaxGoroutines(1), WithConcurrentStreams(conc))
			if err != nil {
				b.Fatal(err)
			}
			// The parity of shards that hold only zeros is zeros.
			shards := make([][]byte, data+parity)
			for i := range shards {
				shards[i] = make([]byte, benchBlock)
			}
			benchLoop(b, len(shards)*benchBlock, func() error { return call(enc, shards) })
		})
	}
}
