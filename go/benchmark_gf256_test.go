//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import "testing"

// gf256BlockShapes returns the encode shapes of BenchmarkGF256Block. The list holds every shape of up to
// 10 data shards and 10 parity shards that a kernel codes, and the shapes of 11 to 14 data shards that a
// row of a table covers. No row covers the two shapes of 16 and 20 data shards, so the kernel pairs of
// the grid code them.
func gf256BlockShapes() [][2]int {
	shapes := [][2]int{{13, 2}, {13, 3}, {14, 2}, {14, 3}, {16, 4}, {20, 4}}
	for data := 1; data <= 12; data++ {
		for parity := 1; parity <= 10; parity++ {
			// A shape of one shard each side has no row in any table, and the tables hold rows of up to
			// 4 outputs above 10 inputs.
			if data+parity > 2 && (data <= 10 || parity <= 4) {
				shapes = append(shapes, [2]int{data, parity})
			}
		}
	}
	return shapes
}

// BenchmarkGF256Block times the write path of BenchmarkBlock once per dispatch table of the architecture. A run is named
// BenchmarkGF256Block/<shape>/<table>/<goroutines>. A table whose features the CPU lacks is skipped.
func BenchmarkGF256Block(b *testing.B) {
	for _, sp := range gf256BlockShapes() {
		b.Run(benchShapeName(sp[0], sp[1]), func(b *testing.B) {
			for _, tt := range gf256TestTables() {
				b.Run(tt.d.name, func(b *testing.B) {
					tt.use(b)
					for _, g := range benchGoroutines {
						benchRow(b, g.name, sp[0], sp[1], benchSplitEncode, g.opt(sp[0]))
					}
				})
			}
		})
	}
}
