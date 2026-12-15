package reedsolomon

// The cost of the two calls a caller of the GF(2^16) Leopard codec waits on. The first call is the
// encode of a block. The second is the rebuild of a block that lost as many shards as the block has
// parity.
//
// The shapes are a small one that fits a single transform group and one above 256 shards. The codec
// spreads the wider shape over several groups and over several chunks of a shard. Both the plain path
// and the chunked path of the transform are therefore measured.
//
// Every shape is timed under each of the ways of multiplying of leo16BenchWays. A caller reaches those
// ways with the instruction set options of go/options_isa.go, so each row names what the codec was
// told to run. The codec is built through New, the way a caller builds it.

import (
	"strconv"
	"testing"
)

// leo16BenchShapes is the shapes of the benchmarks: the shard counts and the shard sizes in bytes.
// The second shape is above 256 shards, which is where the codec starts more than one group.
var leo16BenchShapes = []struct {
	data, parity int
	sizes        []int
}{
	{data: 12, parity: 4, sizes: []int{4096, 65536}},
	{data: 300, parity: 100, sizes: []int{4096, 65536}},
}

// leo16BenchWays are the instruction sets a row leaves the codec to multiply with, named by the options
// that take the others away. The first way names no option, which leaves the widest set the CPU runs:
// the set of GFNI kernels on a CPU that has the affine transform. The second takes the 512-bit register
// set away, which leaves the set that multiplies with the affine transform on the 256-bit registers. The
// third way takes both GFNI sets away. That leaves the set of AVX2 kernels on a CPU that has AVX2, and
// the Go loops of the package on a CPU that has neither. A build that installs no set runs the Go loops
// under every way. On arm64 the options name none of the sets of its kernels, because the CPU decides
// between its two sets. So arm64 runs the same set under all three ways.
var leo16BenchWays = []struct {
	name string
	opts []Option
}{
	{name: "default"},
	{name: "gfni256", opts: []Option{WithAVX512(false)}},
	{name: "avx2", opts: []Option{WithGFNI(false), WithAVXGFNI(false)}},
}

// BenchmarkLeopard16Encode measures the encode of a whole block.
func BenchmarkLeopard16Encode(b *testing.B) {
	for _, shape := range leo16BenchShapes {
		for _, size := range shape.sizes {
			for _, way := range leo16BenchWays {
				name := leo16BenchName(shape.data, shape.parity, size) + "/" + way.name
				b.Run(name, func(b *testing.B) {
					enc := leo16BenchCodec(b, shape.data, shape.parity, way.opts)
					data := leo16Data(shape.data, shape.parity, size)
					b.ReportAllocs()
					b.SetBytes(int64(shape.data * size))
					b.ResetTimer()
					for range b.N {
						if err := enc.Encode(data); err != nil {
							b.Fatalf("Encode: %v", err)
						}
					}
				})
			}
		}
	}
}

// BenchmarkLeopard16Reconstruct measures the rebuild of the shards a block lost. The block starts
// whole, the lost shards are dropped before every call, and the shard list is the list a caller that
// knows which shards went missing hands over.
func BenchmarkLeopard16Reconstruct(b *testing.B) {
	for _, shape := range leo16BenchShapes {
		for _, size := range shape.sizes {
			for _, way := range leo16BenchWays {
				name := leo16BenchName(shape.data, shape.parity, size) + "/" + way.name
				b.Run(name, func(b *testing.B) {
					enc := leo16BenchCodec(b, shape.data, shape.parity, way.opts)
					block := leo16Data(shape.data, shape.parity, size)
					if err := enc.Encode(block); err != nil {
						b.Fatalf("Encode: %v", err)
					}
					// The shards the call rebuilds are spread over the block and are as many as there
					// is parity for. That is the most a block can lose and still be recoverable.
					lost := make([]int, shape.parity)
					for i := range lost {
						lost[i] = i * (shape.data + shape.parity) / shape.parity % (shape.data + shape.parity)
					}
					b.SetBytes(int64(len(lost) * size))
					benchmarkRebuildLoop(b, enc, block, lost)
				})
			}
		}
	}
}

// leo16BenchCodec answers the codec of GF(2^16) of the shape that New answers a caller under opts.
// New is the way a caller asks for the field and for the instruction sets the codec of the caller may
// run.
func leo16BenchCodec(b *testing.B, data, parity int, opts []Option) Encoder {
	b.Helper()
	enc, err := New(data, parity, append([]Option{WithLeopardGF16(true)}, opts...)...)
	if err != nil {
		b.Fatalf("New(%d, %d): %v", data, parity, err)
	}
	return enc
}

// leo16BenchName names one case of the benchmarks: the shape and the shard size.
func leo16BenchName(data, parity, size int) string {
	return strconv.Itoa(data) + "x" + strconv.Itoa(parity) + "@" + strconv.Itoa(size) + "B"
}
