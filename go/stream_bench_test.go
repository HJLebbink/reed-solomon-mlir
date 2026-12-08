package reedsolomon

import (
	"bytes"
	"io"
	"testing"
)

// The benchmarks of the streaming encoder, one shape per benchmark and one sub-benchmark per option
// set, so that a set that runs goroutines per shard is compared against the set that reads and writes
// a round one shard after the other. The file is written against the streaming API alone and is run
// unchanged inside a copy of the upstream package as well, which is where the speed of the two
// streaming encoders is compared on identical bodies.

// stbPerShard is the size of a shard of the stream benchmarks, which is the size the comparison of the
// streaming encoder is asked for and the size of the block benchmarks of the package.
const stbPerShard = 16 << 20

// stbSets are the option sets of a stream benchmark: the plain encoder, then the reads, the writes and
// both together run by a goroutine per shard.
var stbSets = []struct {
	name string
	opts []Option
}{
	{name: "plain"},
	{name: "reads", opts: []Option{WithConcurrentStreamReads(true)}},
	{name: "writes", opts: []Option{WithConcurrentStreamWrites(true)}},
	{name: "both", opts: []Option{WithConcurrentStreams(true)}},
}

// stbShapes are the shapes of the stream benchmarks, both of them a set of MinIO with four parity
// shards and the shard count of the block benchmarks of the package.
var stbShapes = []struct {
	name         string
	data, parity int
}{
	{name: "8x4", data: 8, parity: 4},
	{name: "12x4", data: 12, parity: 4},
}

// stbFill fills p with the bytes of a stream drawn from a seed, which keeps the inputs of a benchmark
// case the same in both trees that run it.
func stbFill(p []byte, seed uint64) {
	s := seed
	for i := range p {
		if i&7 == 0 {
			s += 0x9e3779b97f4a7c15
			z := s
			z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
			z = (z ^ (z >> 27)) * 0x94d049bb133111eb
			s = z ^ (z >> 31)
		}
		p[i] = byte(s >> ((i & 7) * 8))
	}
}

// stbHas reports whether a shard index is one of the shards a case loses.
func stbHas(lost []int, index int) bool {
	for _, e := range lost {
		if e == index {
			return true
		}
	}
	return false
}

// stbShards is the shard buffers of a shape: the data shards drawn from a generator keyed by the shape
// alone, and the parity that the codec of the shape computes over them, which is what a Reconstruct of
// the benchmark has to rebuild from the shards that its case keeps.
func stbShards(data, parity int) [][]byte {
	all := make([][]byte, data+parity)
	for i := range all[:data] {
		all[i] = make([]byte, stbPerShard)
		stbFill(all[i], uint64(data)*131+uint64(parity)*977+uint64(i)+1)
	}
	for i := range all[data:] {
		all[data+i] = make([]byte, stbPerShard)
	}
	rs, err := New(data, parity)
	if err != nil {
		panic("the codec of a benchmark shape does not build")
	}
	if err := rs.Encode(all); err != nil {
		panic("a benchmark shape does not encode")
	}
	return all
}

// stbCase runs one benchmark over the option sets of a shape, the shard buffers of that shape shared by
// all of them so that a set measures the encoder and not the allocation of its inputs.
func stbCase(b *testing.B, data, parity int, run func(*testing.B, [][]byte, []Option)) {
	all := stbShards(data, parity)
	for _, set := range stbSets {
		b.Run(set.name, func(b *testing.B) {
			run(b, all, set.opts)
		})
	}
}

// stbLost are the shards a Reconstruct case rebuilds: one data shard and the last parity shard of the
// shape, which is the pair a set with four parity shards loses at once.
func stbLost(data, parity int) []int {
	return []int{1, data + parity - 1}
}

// BenchmarkGoStreamEncode times stream Encode over the data readers of a shape into the discard writers
// of its parity, which is the encoder of a stream call without the cost of a file behind either side.
func BenchmarkGoStreamEncode(b *testing.B) {
	for _, shape := range stbShapes {
		data, parity := shape.data, shape.parity
		b.Run(shape.name, func(b *testing.B) {
			stbCase(b, data, parity, func(b *testing.B, all [][]byte, opts []Option) {
				enc, err := NewStream(data, parity, opts...)
				if err != nil {
					b.Fatal(err)
				}
				readers := make([]*bytes.Reader, data)
				in := make([]io.Reader, data)
				for i := range readers {
					readers[i] = bytes.NewReader(all[i])
					in[i] = readers[i]
				}
				out := make([]io.Writer, parity)
				for i := range out {
					out[i] = io.Discard
				}
				b.SetBytes(int64(data) * stbPerShard)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					for j := range readers {
						readers[j].Reset(all[j])
					}
					if err := enc.Encode(in, out); err != nil {
						b.Fatal(err)
					}
				}
			})
		})
	}
}

// BenchmarkGoStreamVerify times stream Verify over every shard of a shape, which reads the parity that
// the shape holds and codes nothing.
func BenchmarkGoStreamVerify(b *testing.B) {
	for _, shape := range stbShapes {
		data, parity := shape.data, shape.parity
		b.Run(shape.name, func(b *testing.B) {
			stbCase(b, data, parity, func(b *testing.B, all [][]byte, opts []Option) {
				enc, err := NewStream(data, parity, opts...)
				if err != nil {
					b.Fatal(err)
				}
				readers := make([]*bytes.Reader, len(all))
				in := make([]io.Reader, len(all))
				for i := range readers {
					readers[i] = bytes.NewReader(all[i])
					in[i] = readers[i]
				}
				b.SetBytes(int64(len(all)) * stbPerShard)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					for j := range readers {
						readers[j].Reset(all[j])
					}
					ok, err := enc.Verify(in)
					if err != nil {
						b.Fatal(err)
					}
					if !ok {
						b.Fatal("a benchmark shape does not verify")
					}
				}
			})
		})
	}
}

// BenchmarkGoStreamReconstruct times stream Reconstruct over a shape that lost a data shard and a parity
// shard, which is the call that reads the shards it has and codes the two it is missing.
func BenchmarkGoStreamReconstruct(b *testing.B) {
	for _, shape := range stbShapes {
		data, parity := shape.data, shape.parity
		b.Run(shape.name, func(b *testing.B) {
			stbCase(b, data, parity, func(b *testing.B, all [][]byte, opts []Option) {
				enc, err := NewStream(data, parity, opts...)
				if err != nil {
					b.Fatal(err)
				}
				lost := stbLost(data, parity)
				readers := make([]*bytes.Reader, len(all))
				in := make([]io.Reader, len(all))
				out := make([]io.Writer, len(all))
				for i := range all {
					switch {
					case stbHas(lost, i):
						out[i] = io.Discard
					default:
						readers[i] = bytes.NewReader(all[i])
						in[i] = readers[i]
					}
				}
				b.SetBytes(int64(data) * stbPerShard)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					for j := range readers {
						if readers[j] != nil {
							readers[j].Reset(all[j])
						}
					}
					if err := enc.Reconstruct(in, out); err != nil {
						b.Fatal(err)
					}
				}
			})
		})
	}
}
