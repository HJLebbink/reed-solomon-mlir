//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import "testing"

// gf256BlockShapes returns every shape that has a kernel of its own or a kernel pair, and two wide ones that take
// several pairs.
func gf256BlockShapes() [][2]int {
	shapes := [][2]int{{13, 2}, {13, 3}, {14, 2}, {14, 3}, {16, 4}, {20, 4}}
	for data := 1; data <= 12; data++ {
		for parity := 1; parity <= 10; parity++ {
			// 1x1 has no row, and above 10 inputs the rows have at most 4 outputs.
			if data+parity > 2 && (data <= 10 || parity <= 4) {
				shapes = append(shapes, [2]int{data, parity})
			}
		}
	}
	return shapes
}

// BenchmarkGF256Block is [BenchmarkBlock] on each table of the CPU. A row has the name
// BenchmarkGF256Block/<shape>/<table>/<goroutines>.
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
