package reedsolomon

import (
	"fmt"
	"testing"
)

// tailBaseSize is the shard size of BenchmarkGF256Tail. It is 682 times the 128 bytes one iteration
// of the widest kernels of the dispatch tables covers. A call of that size leaves nothing below its
// last whole iteration.
const tailBaseSize = 87296

// tailBenchSizes are the bytes above tailBaseSize that BenchmarkGF256Tail times. The first leaves
// nothing below the last whole iteration and hands those bytes to no kernel at all. The rest are
// the remainders a call can leave, with the whole iterations among them. A masked kernel must not
// be slower at these remainders than the portable kernel. The last of them, 86, is what a call over
// the 87382 bytes of a 1 MiB block leaves below its last whole iteration of 128 bytes.
var tailBenchSizes = []int{0, 1, 17, 63, 64, 65, 86, 127}

// BenchmarkGF256Tail times Encode of the shapes whose row of a dispatch table has a masked kernel,
// at the remainders of tailBenchSizes. The benchmark runs with one goroutine so that one call
// covers the whole shard. The name of a sub-benchmark carries the remainder rather than the size. A
// tree that runs the portable kernel over those bytes measures the same bytes under the same name
// in this benchmark too.
func BenchmarkGF256Tail(b *testing.B) {
	for _, sh := range []struct {
		name   string
		data   int
		parity int
	}{
		{name: "12x4", data: 12, parity: 4},
		{name: "11x4", data: 11, parity: 4},
		{name: "4x4", data: 4, parity: 4},
	} {
		for _, tail := range tailBenchSizes {
			b.Run(fmt.Sprintf("encode/%s/tail%d", sh.name, tail), func(b *testing.B) {
				e, err := New(sh.data, sh.parity, WithMaxGoroutines(1))
				if err != nil {
					b.Fatal(err)
				}
				benchmarkGF256Encode(b, e, gf256Shape{
					op:     opEncode,
					name:   sh.name,
					data:   sh.data,
					parity: sh.parity,
					size:   tailBaseSize + tail,
				})
			})
		}
	}
}
