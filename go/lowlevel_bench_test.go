package reedsolomon

import (
	"fmt"
	"testing"
)

// The benchmark of the two low level calls on one buffer.
//
// The sizes are the three a storage server meets. The first is a buffer that lives in the first
// level cache of a core, and the second is one that lives in its second level. The third is one
// shard of the 1 MiB block of MinIO with eight data shards. The bytes that a call multiplies are
// its len(in), as SetBytes counts them.

// benchLowLevelSizes are the input lengths of the two benchmarks, in bytes.
var benchLowLevelSizes = []int{4 * 1024, 64 * 1024, 1024 * 1024}

func BenchmarkLowLevelGalMulSlice(b *testing.B) {
	benchmarkLowLevel(b, false)
}

func BenchmarkLowLevelGalMulSliceXor(b *testing.B) {
	benchmarkLowLevel(b, true)
}

// benchmarkLowLevel times one low level call over a buffer of every size, with a coefficient that
// is neither of the two a call answers without multiplying.
func benchmarkLowLevel(b *testing.B, xor bool) {
	b.Logf("kernel: %s", lowLevelKernelName())
	for _, size := range benchLowLevelSizes {
		b.Run(fmt.Sprintf("%d", size), func(b *testing.B) {
			in := make([]byte, size)
			refFill(in, refMul, 11, size)
			out := make([]byte, size)
			var l LowLevel
			// The first call of a coefficient builds the table that its loop reads. That build is
			// not part of what a caller of a warm server pays, so it stays out of the timing.
			l.GalMulSlice(11, in[:1], out[:1])
			l.GalMulSliceXor(11, in[:1], out[:1])
			b.SetBytes(int64(size))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if xor {
					l.GalMulSliceXor(11, in, out)
				} else {
					l.GalMulSlice(11, in, out)
				}
			}
		})
	}
}
