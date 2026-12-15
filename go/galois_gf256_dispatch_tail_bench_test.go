//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"fmt"
	"testing"
)

// gf256RowTailShapes are the shapes BenchmarkGF256RowTail times: 8 and 12 inputs, each with one to four
// outputs. These are the shapes of the rows of the avx512bw table.
var gf256RowTailShapes = [][2]int{{8, 1}, {8, 2}, {8, 3}, {8, 4}, {12, 1}, {12, 2}, {12, 3}, {12, 4}}

// gf256CbitRowTailShape is the shape BenchmarkGF256CbitRowTail times: the encode of 12 data shards and 4
// parity shards, which runs a coefficient-bit row.
var gf256CbitRowTailShape = [2]int{12, 4}

// gf256RowWholeSize is a shard size that every row covers in whole loop iterations. At this size a masked
// kernel writes no byte.
const gf256RowWholeSize = 4096

// gf256RowTailSize returns a shard size that leaves bytes after the last whole loop iteration of a row
// with the given number of inputs. It is the shard of a 1 MiB block. A row covers the 131072-byte shard of
// 8 inputs in whole iterations, so the function takes 64 bytes off a shard that divides the block evenly.
func gf256RowTailSize(inputs int) int {
	size := (gf256BlockSize + inputs - 1) / inputs
	if size*inputs == gf256BlockSize {
		size -= 64
	}
	return size
}

// BenchmarkGF256RowTail times one coding call of the row of each shape in gf256RowTailShapes, for every
// dispatch table of the architecture. It times each row at gf256RowTailSize and at gf256RowWholeSize. A
// masked kernel is worth keeping only when its row is at least as fast as with the portable kernel at
// both sizes. The benchmark names a row by its table and its shape, so a tree without the masked kernel
// times the same row under the same name.
func BenchmarkGF256RowTail(b *testing.B) {
	for _, family := range gf256Families() {
		b.Run(family.name, func(b *testing.B) {
			if !family.runnable() {
				b.Skip(family.absent)
			}
			defer family.pin()()
			d := gf256DispatchOfPin(family.table)
			for _, sh := range gf256RowTailShapes {
				inputs, outputs := sh[0], sh[1]
				for _, size := range []int{gf256RowTailSize(inputs), gf256RowWholeSize} {
					b.Run(fmt.Sprintf("%dx%d/%d", inputs, outputs, size), func(b *testing.B) {
						r := gf256PlanRow(d, inputs, outputs)
						if r == nil {
							b.Skipf("the %s table holds no table row of %dx%d", d.name, inputs, outputs)
						}
						benchmarkGF256RowTail(b, d, r, size, gf256RandomRows(inputs, outputs))
					})
				}
			}
		})
	}
}

// BenchmarkGF256CbitRowTail times the coefficient-bit row of 12x4 of every dispatch table that holds one,
// at gf256RowTailSize and at gf256RowWholeSize. The row codes only the parity rows of the default matrix,
// so it runs with those. The table row of the same shape runs beside it as a control. The code of the
// table row does not change with the masked kernel of the coefficient-bit row. The MB/s of that row
// therefore shows how steady the machine was.
func BenchmarkGF256CbitRowTail(b *testing.B) {
	inputs, outputs := gf256CbitRowTailShape[0], gf256CbitRowTailShape[1]
	for _, family := range gf256Families() {
		b.Run(family.name, func(b *testing.B) {
			if !family.runnable() {
				b.Skip(family.absent)
			}
			defer family.pin()()
			d := gf256DispatchOfPin(family.table)
			cbit := gf256RowOfShape(d, gf256CbitRowTailShape, true)
			table := gf256RowOfShape(d, gf256CbitRowTailShape, false)
			parity := gf256CbitTable(inputs, outputs)
			if cbit == nil || table == nil || parity == nil {
				b.Skipf("the %s table holds no coefficient-bit row and table row of %dx%d", d.name, inputs, outputs)
			}
			forms := []struct {
				name string
				row  *gf256Row
				rows [][]byte
			}{
				{"cbit", cbit, parity},
				{"table", table, gf256RandomRows(inputs, outputs)},
			}
			for _, form := range forms {
				for _, size := range []int{gf256RowTailSize(inputs), gf256RowWholeSize} {
					b.Run(fmt.Sprintf("%s/%d", form.name, size), func(b *testing.B) {
						benchmarkGF256RowTail(b, d, form.row, size, form.rows)
					})
				}
			}
		})
	}
}

// gf256RandomRows returns outputs coefficient rows of inputs random bytes each. The seed depends only on
// the shape, so every tree times a row with the same coefficients.
func gf256RandomRows(inputs, outputs int) [][]byte {
	rnd := &xorshift{state: 0x2545F4914F6CDD1D + uint64(inputs<<8+outputs)}
	rows := make([][]byte, outputs)
	for i := range rows {
		rows[i] = rnd.bytes(inputs)
	}
	return rows
}

// benchmarkGF256RowTail times one coding call of the row r over the bytes [0, size) of every shard, with
// the coefficient rows rows. gf256Argument builds the argument from them as an encoder would. The shards
// come from AllocAligned, the allocator of the package.
func benchmarkGF256RowTail(b *testing.B, d *gf256Dispatch, r *gf256Row, size int, rows [][]byte) {
	inputs, outputs := r.inputs, r.outputs
	coefs := make([]byte, 0, inputs*outputs)
	for _, row := range rows {
		coefs = append(coefs, row...)
	}
	rs, err := New(inputs, outputs, WithMaxGoroutines(1))
	if err != nil {
		b.Fatal(err)
	}
	shards := rs.(Extensions).AllocAligned(size)
	k := &gf256Kernel{
		row: r, coefs: coefs, matrix: gf256Argument(d, r, rows),
		inputs: inputs, outputs: outputs, bytes: r.bytes,
	}
	if name := gf256KernelName(r.kernel); name != r.name {
		b.Fatalf("the row %s of the %s table runs %s", r.name, d.name, name)
	}
	b.SetBytes(int64(size * (inputs + outputs)))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		k.code(coefs, shards[:inputs], shards[inputs:], 0, size, true)
	}
}
