//go:build gf256search && !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"fmt"
	"slices"
	"strconv"
	"testing"
)

// The harness of the kernel search: the test that checks the kernel variants that
// `cargo xtask search gen` lowered and the benchmark that times them on the machine that is to be
// timed. gen writes the table of variants into galois_gf256search_<arch>_test.go of this package, and
// `cargo xtask search pick` reads the benchmark output that this file writes. The name of this file
// stays clear of the galois_gf256search_ prefix, because the .gitignore of the package keeps every
// file of that prefix out of it, and the harness of the search is committed.
//
// A variant is checked against the portable kernel of the same coefficients: over the whole iterations
// that the block loop of the variant covers it has to write what the portable kernel writes, and every
// other byte of every shard the call hands it has to stay as it was.
//
// The benchmark times every variant of a shape beside the code this package runs for that shape without
// the variant, which is the kernel that the dispatch table of this machine chose for the shape, or the
// portable kernel where no table holds a row of it. A variant takes a shape only by beating that code.

// gf256SearchVariant is one kernel variant of the table that gen writes: the name the test and the
// benchmark give it, the bytes one iteration of its block loop covers, the vector length the nibble
// blocks of its coefficient argument are built at, the gate of the CPU features the target of the kernel
// is built with, and the kernel. A variant of a target that reads the GFNI word of a coefficient instead
// of a nibble block names no vector length, and a variant of a target that needs no CPU feature beyond
// the base of the architecture names no gate. A variant of the coefficient-bit family names cbit and no
// vector length: the coefficients of the default encode matrix of its shape stand in the code of its
// kernel, which therefore reads no coefficient argument.
type gf256SearchVariant struct {
	name   string
	bytes  int
	nibble int
	cbit   bool
	ready  func() bool
	kernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)
}

// gf256SearchShape is one shape of the multiply with the variants that gen kept for it, in the order gen
// lowered them. The base of the shape is none of them: the harness takes it from the dispatch table of
// the machine that runs the benchmark, so that every variant is timed against the code this package
// runs for the shape today.
type gf256SearchShape struct {
	name     string
	inputs   int
	outputs  int
	variants []gf256SearchVariant
}

// gf256SearchServerShard is the large shard size of the search: 1365 times the 64 bytes of a cache line,
// which is the shard that a 1 MiB block gives the server of 12 data shards, rounded down to a whole
// count of cache lines.
const gf256SearchServerShard = 87360

// gf256SearchShortShard is the short call of the search: one shard of 4096 bytes, which the small cores
// of a machine keep inside their L1 cache.
const gf256SearchShortShard = 4096

// gf256SearchSizes are the shard sizes that BenchmarkGF256Search times a variant at. The list holds one
// shard of 4096 bytes, which the small cores of a machine keep inside their L1 cache. The list holds the
// shard of one block of an object on a server of 12 data shards. The list holds the whole of one block
// as one shard, which is the shard of the set of two drives.
var gf256SearchSizes = []int{gf256SearchShortShard, gf256SearchServerShard, 1 << 20}

// gf256SearchBlockSizes are the two sizes BenchmarkGF256SearchBlock times a shape at: the short call, and
// the shard that a block of 1 MiB of the shape gives every shard of the block, which is the size a
// storage server of that layout codes at a time and the size a row of a dispatch table is pinned for.
// The shard is that of the block path itself, so the two benchmarks of the search and BenchmarkBlock
// round one and the same byte count.
func gf256SearchBlockSizes(sh gf256SearchShape) []int {
	return []int{gf256SearchShortShard, benchShardSize(sh.inputs)}
}

// gf256SearchBase is the code that this package runs for a searched shape when no variant of the search
// replaces it, with the coefficients an encoder of the shape codes with.
type gf256SearchBase struct {
	// kernel is the kernel that an encoder of the shape runs, which is a row of the dispatch table of
	// this machine where the table holds a row of the shape and the portable kernel otherwise.
	kernel kernel
	// rows are the parity rows of the default matrix of the shape, the rows that produce the parity
	// shards an encoder of the shape writes.
	rows matrix
	// coefs holds the same rows flat and row-major as a kernel takes them.
	coefs []byte
}

// TestGF256Search runs every variant of every searched shape against the portable kernel, at the
// lengths and the offsets of gf256RowLengths and gf256RowStarts, on the parity rows of the default
// matrix of the shape and on a random matrix beside them, and runs the base of the shape over the whole
// range. The invariant it guards is that a variant writes the whole iterations of its own block loop as
// the portable kernel writes them and leaves every byte below the range and above the last whole
// iteration alone. The base codes the tail of the range too, with the masked kernel of its row or with
// the portable kernel, so its range is coded whole. The check is the widest of the tests of the package
// by a wide margin: nine shapes, every variant kept for each of them, every length and every offset of
// the row check, and two matrices per variant. A variant of the coefficient-bit family carries the
// default parity rows of its shape in its code and reads no matrix, so it is checked against those rows
// alone: a random matrix would be handed to a kernel that never looks at one. A short run of the package
// leaves it to a run that takes the flag away, the way the other long checks of the package do.
func TestGF256Search(t *testing.T) {
	if testing.Short() {
		t.Skip("the check of the variants of the search is left to a run without -short")
	}
	rnd := &xorshift{state: 0x9E3779B97F4A7C15}
	for _, sh := range searchShapes {
		t.Run(sh.name, func(t *testing.T) {
			base := gf256SearchBaseOf(t, sh)
			lengths := gf256RowLengths(gf256SearchBlock(t, sh, base))
			checked := 0
			t.Run("base", func(t *testing.T) {
				gf256SearchCheck(t, sh, "base", base, nil, base.rows, base.coefs, lengths)
				checked++
			})
			for _, v := range sh.variants {
				t.Run(v.name, func(t *testing.T) {
					if v.ready != nil && !v.ready() {
						t.Skipf("%s is built with a CPU feature this machine does not report", v.name)
					}
					gf256SearchCheck(t, sh, v.name, base, &v, base.rows, base.coefs, lengths)
					if v.cbit {
						// The coefficients of the default matrix of the shape are the ones the levels of
						// the kernel were built for, so a matrix that is not that matrix is no code path
						// of it: the check of the default rows is the whole of its check.
						t.Logf("%s: the kernel carries the default parity rows of %s", v.name, sh.name)
					} else {
						rows, coefs := gf256SearchRandomRows(rnd, sh)
						gf256SearchCheck(t, sh, v.name+" of a random matrix", base, &v, rows, coefs, lengths)
					}
					checked++
				})
			}
			t.Logf("%s: %d kernels checked against the portable kernel, beside the base, which runs %s",
				sh.name, checked, base.kernel.name())
		})
	}
}

// BenchmarkGF256Search times every variant of every searched shape beside the base of the shape, at the
// shard sizes of gf256SearchSizes, under the name BenchmarkGF256Search/<shape>/<variant>/<size>. The
// invariant it guards is that the runs `cargo xtask search pick` reads are runs of one byte count per
// shape: every call of a shape covers the bytes of the shard that the widest block loop of the shape
// fills, so a variant is never timed over fewer bytes than the code it has to beat.
func BenchmarkGF256Search(b *testing.B) {
	for _, sh := range searchShapes {
		b.Run(sh.name, func(b *testing.B) { gf256SearchBenchShape(b, sh) })
	}
}

// gf256SearchBenchShape times the base of one shape and every variant kept for it, each of them at every
// shard size, on inputs that never change and on outputs that the call overwrites.
func gf256SearchBenchShape(b *testing.B, sh gf256SearchShape) {
	base := gf256SearchBaseOf(b, sh)
	block := gf256SearchBlock(b, sh, base)
	b.Run("base", func(b *testing.B) {
		gf256SearchBenchBase(b, sh, block, gf256SearchSizes, base)
	})
	for i := range sh.variants {
		v := sh.variants[i]
		b.Run(v.name, func(b *testing.B) {
			if v.ready != nil && !v.ready() {
				b.Skipf("%s is built with a CPU feature this machine does not report", v.name)
			}
			gf256SearchBenchCall(b, sh, block, gf256SearchSizes, gf256SearchCallOf(sh, &v, base.rows))
		})
	}
}

// gf256SearchBenchBase times the code this package runs for a shape today at every size of sizes: the
// kernel the dispatch of this machine chose for the shape, with the coefficients of the default matrix of
// that shape, which is the code every variant of the shape is timed against.
func gf256SearchBenchBase(b *testing.B, sh gf256SearchShape, block int, sizes []int,
	base *gf256SearchBase) {
	code := base.kernel.code
	coefs := base.coefs
	gf256SearchBenchCall(b, sh, block, sizes, func(in, out [][]byte, start, n int) {
		code(coefs, in, out, start, start+n, true)
	})
}

// gf256SearchBenchCall times one call of a shape at every shard size of sizes, under the name of the
// shard size, and counts the bytes of every shard of the shape, so that the MB/s of the sizes of one
// variant are numbers of the same work. The call covers the range that starts at 0 of the shards it is
// handed.
func gf256SearchBenchCall(b *testing.B, sh gf256SearchShape, block int, sizes []int,
	call func(in, out [][]byte, start, n int)) {
	for _, size := range sizes {
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			in, out, n := gf256SearchCase(b, sh, size, block)
			b.SetBytes(int64(size * (sh.inputs + sh.outputs)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				call(in, out, 0, n)
			}
		})
	}
}

// gf256SearchShard12 is the shard that a 1 MiB block of a server of 12 data shards gives every shard of
// the block: 1048576 divided by 12, rounded up.
const gf256SearchShard12 = 87382

// gf256SearchShard8 is the shard that a 1 MiB block of a server of 8 data shards gives every shard of the
// block.
const gf256SearchShard8 = 131072

// gf256SearchTableSizes are the shard sizes that BenchmarkGF256SearchTableBase times the code of a
// dispatch table at: one shard of 4096 bytes, which is the short call; the shard of a block of 12 data
// shards; the shard of a block of 8 data shards; and the whole of one block as one shard, which is the
// long call. The two middle sizes are the sizes that the codings of a storage server run.
var gf256SearchTableSizes = []int{4096, gf256SearchShard12, gf256SearchShard8, 1 << 20}

// BenchmarkGF256SearchTableBase times the code that one dispatch table of this architecture runs for a
// searched shape, at the sizes of gf256SearchTableSizesOf, under the name
// BenchmarkGF256SearchTableBase/<table>/<shape>/<form>/<size>. The table stands first, because the
// benchmark pins one table per branch of its walk, so one benchmark filter names the whole of a table.
// BenchmarkGF256Search takes the base of a shape from the table that the machine chose by itself, which
// is one table for every shape of the run, so a variant of a narrower table has no row of its own table
// beside it. This benchmark pins one table, takes the code that an encoder of the shape runs on that
// table, and times it. A shape that the pinned table has no row for runs the kernel pairs of the grid or
// the grouped coding that the dispatch answers for it, so the row of that table is the code that the
// package runs for the shape today.
//
// The form names the entry of the coding that is timed. The row form is the kernel of the encoder, which
// is the row that the table holds for the parity matrix, including a row of the coefficient-bit family.
// The plan form is the entry that a coding of another matrix takes, timed on the parity rows of the
// Cauchy matrix of the shape: it reaches a row of the shape that is not of the coefficient-bit family,
// and the grouped coding of the grid pairs where the table holds no such row. A table whose row of the
// shape is not of the coefficient-bit family answers both entries with that row, and a table with no row
// of the shape answers both of them with the grouped coding, so only a row of the coefficient-bit family
// has a plan form beside its row form.
//
// The range of every call is rounded down to a whole count of the widest block loop of the shape. That
// rounding is the same for every code of one shape of one run. The rounding comes from the variants that
// gen kept for the shape and from the table that the machine chose by itself. The rounding never comes
// from the code that is timed.
func BenchmarkGF256SearchTableBase(b *testing.B) {
	families := gf256Families()
	for _, f := range families {
		b.Run(f.name, func(b *testing.B) {
			if !f.runnable() {
				b.Skip(f.absent)
			}
			gf256Pinned = f.table
			defer func() { gf256Pinned = gf256PinAuto }()
			for _, sh := range searchShapes {
				b.Run(sh.name, func(b *testing.B) {
					block := gf256SearchBlock(b, sh, gf256SearchBaseOf(b, sh))
					base := gf256SearchBaseOf(b, sh)
					code := base.kernel.code
					coefs := base.coefs
					cbit := false
					if k, ok := base.kernel.(*gf256Kernel); ok && k.row != nil {
						cbit = k.row.cbit
					}
					gf256SearchBenchSizes(b, sh, block, "row", func(in, out [][]byte, n int) {
						code(coefs, in, out, 0, n, true)
					})
					if cbit {
						other := gf256SearchOtherOf(b, sh)
						codeOther := other.kernel.code
						otherCoefs := other.coefs
						gf256SearchBenchSizes(b, sh, block, "plan", func(in, out [][]byte, n int) {
							codeOther(otherCoefs, in, out, 0, n, true)
						})
					}
				})
			}
		})
	}
}

// gf256SearchTableSizesOf answers the sizes BenchmarkGF256SearchTableBase times a shape at: those of
// gf256SearchTableSizes, and the shard that a block of 1 MiB gives the shape where that shard is none of
// them. A row of a pinned table then has a time at the size BenchmarkGF256SearchBlock times the variants
// of the shape at, which is the size a storage server of that layout codes at.
func gf256SearchTableSizesOf(sh gf256SearchShape) []int {
	shard := benchShardSize(sh.inputs)
	if slices.Contains(gf256SearchTableSizes, shard) {
		return gf256SearchTableSizes
	}
	return append(slices.Clone(gf256SearchTableSizes), shard)
}

// gf256SearchBenchSizes times one call of a shape at every size of gf256SearchTableSizesOf, under the
// name of the form and the size, and counts the bytes of every shard of the shape, so that the MB/s of
// the sizes of one code are numbers of the same work.
func gf256SearchBenchSizes(b *testing.B, sh gf256SearchShape, block int, form string,
	call func(in, out [][]byte, n int)) {
	for _, size := range gf256SearchTableSizesOf(sh) {
		b.Run(form+"/"+strconv.Itoa(size), func(b *testing.B) {
			in, out, n := gf256SearchCase(b, sh, size, block)
			b.SetBytes(int64(size * (sh.inputs + sh.outputs)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				call(in, out, n)
			}
		})
	}
}

// gf256SearchBaseOf returns the code that this package runs for a searched shape, which is the kernel
// that New chose for an encoder of the shape, with the parity rows of the default matrix those
// coefficients are made of.
func gf256SearchBaseOf(t testing.TB, sh gf256SearchShape) *gf256SearchBase {
	t.Helper()
	rs := codecOf(t, mustNew(t, sh.inputs, sh.outputs, WithMaxGoroutines(1)))
	return &gf256SearchBase{kernel: rs.kern, rows: rs.m[sh.inputs:], coefs: rs.parityCoefs}
}

// gf256SearchOtherOf returns the code that the table this benchmark pinned runs for a searched shape
// for a matrix that no coefficient-bit row holds, with the parity rows those coefficients are made of.
// The Cauchy matrix of the shape is the one a rebuild of the shape carries when it is not the default
// one, and it is the same matrix in every tree of a comparison, so the two trees time one coding.
func gf256SearchOtherOf(t testing.TB, sh gf256SearchShape) *gf256SearchBase {
	t.Helper()
	rs := codecOf(t, mustNew(t, sh.inputs, sh.outputs, WithCauchyMatrix(), WithMaxGoroutines(1)))
	return &gf256SearchBase{kernel: rs.kern, rows: rs.m[sh.inputs:], coefs: rs.parityCoefs}
}

// gf256SearchBlock is the bytes one iteration of the widest block loop of a shape covers, which is the
// length that the call of every kernel of the shape is rounded down to. Every iteration count is a power
// of two at least 1, because a kernel rounds the length of its own call down by dropping the low bits of
// it, and the dispatch of a row does the same.
func gf256SearchBlock(t testing.TB, sh gf256SearchShape, base *gf256SearchBase) int {
	t.Helper()
	block := 0
	for _, v := range sh.variants {
		if !isIterationBytes(v.bytes) {
			t.Fatalf("%s: one iteration of the variant covers %d bytes, want a power of two at least 1",
				v.name, v.bytes)
		}
		if v.bytes > block {
			block = v.bytes
		}
	}
	if k, ok := base.kernel.(*gf256Kernel); ok {
		// The bytes of the kernel are those of its row, and, for a grouped coding that has no row,
		// the widest of its groups.
		if !isIterationBytes(k.bytes) {
			t.Fatalf("%s: one iteration of the base covers %d bytes, want a power of two at least 1",
				k.name(), k.bytes)
		}
		if k.bytes > block {
			block = k.bytes
		}
	}
	return block
}

// isIterationBytes reports whether n is a power of two at least 1, which is what lets a kernel round the
// length of a call down to whole iterations of its block loop.
func isIterationBytes(n int) bool {
	return n >= 1 && n&(n-1) == 0
}

// gf256SearchCase returns the shards of one timed call of a shape over a shard of size bytes and the
// length of its range: the inputs filled with the same bytes every run draws, the outputs ready for the
// call, and the range rounded down to a whole count of the widest block loop of the shape.
func gf256SearchCase(t testing.TB, sh gf256SearchShape, size, block int) (in, out [][]byte, n int) {
	t.Helper()
	rnd := &xorshift{state: uint64(size)*8 + uint64(sh.inputs*16+sh.outputs) + 0x5eed}
	in = make([][]byte, sh.inputs)
	for j := range in {
		in[j] = rnd.bytes(size)
	}
	out = make([][]byte, sh.outputs)
	for o := range out {
		out[o] = make([]byte, size)
	}
	return in, out, size &^ (block - 1)
}

// gf256SearchCheck runs one kernel of a shape at every length and at every offset of the check on the
// coefficient rows it is given. With a variant the call covers the whole iterations of the block loop of
// that variant and leaves the bytes those iterations do not reach as they were; without one the base of
// the shape codes the whole range.
func gf256SearchCheck(t *testing.T, sh gf256SearchShape, what string, base *gf256SearchBase,
	v *gf256SearchVariant, rows matrix, coefs []byte, lengths []int) {
	t.Helper()
	// The kernel of a variant reads its coefficient argument for every byte of the range, so the
	// argument of the rows of this call is built once, before the loop. A kernel of the coefficient-bit
	// family reads no argument, and gf256SearchCallOf builds none for it.
	var call func(in, out [][]byte, start, n int)
	if v != nil {
		call = gf256SearchCallOf(sh, v, rows)
	}
	for _, n := range lengths {
		for _, start := range gf256RowStarts {
			size := start + n + gf256Guard
			rnd := &xorshift{state: uint64(n)*257 + uint64(start) + 0x9E37}
			inputs := make([][]byte, sh.inputs)
			for j := range inputs {
				inputs[j] = rnd.bytes(size)
			}
			outputs := make([][]byte, sh.outputs)
			for o := range outputs {
				outputs[o] = rnd.bytes(size)
			}
			inputCopy := cloneShards(inputs)
			outputCopy := cloneShards(outputs)
			want := cloneShards(outputs)
			whole := n
			if v != nil {
				whole = n &^ (v.bytes - 1)
			}
			tableKernel{}.code(coefs, inputs, want, start, start+whole, true)
			if v != nil {
				call(inputs, outputs, start, n)
			} else {
				base.kernel.code(coefs, inputs, outputs, start, start+n, true)
			}
			// The check covers the part that the kernel codes in whole steps. Every byte of an output past
			// that part must keep what the output came with.
			name := fmt.Sprintf("%s of %dx%d, a call of %d bytes", what, sh.inputs, sh.outputs, n)
			gf256CheckShards(t, name, inputs, inputCopy, outputs, outputCopy, want, start, whole)
		}
	}
}

// gf256SearchRandomRows returns the parity rows of a matrix of the shape that no dispatch row holds,
// with the same rows flat and row-major as a kernel takes them.
func gf256SearchRandomRows(rnd *xorshift, sh gf256SearchShape) (rows matrix, coefs []byte) {
	rows = make(matrix, sh.outputs)
	for i := range rows {
		rows[i] = rnd.bytes(sh.inputs)
	}
	coefs = make([]byte, 0, sh.inputs*sh.outputs)
	for _, row := range rows {
		coefs = append(coefs, row...)
	}
	return rows, coefs
}

// gf256SearchArgument builds the coefficient argument that the kernel of a variant reads, in the form its
// target wants: the nibble blocks built at the vector length of the target, or the GFNI word of every
// coefficient where the variant names no vector length. The rows are the parity rows the call codes with.
func gf256SearchArgument(sh gf256SearchShape, v *gf256SearchVariant, rows matrix) []gf256Matrix {
	d := &gf256Dispatch{nibble: v.nibble}
	r := &gf256Row{inputs: sh.inputs, outputs: sh.outputs}
	return gf256Argument(d, r, rows)
}

// gf256SearchCallOf returns the call of one variant of a shape over a range of the shards it is handed:
// the kernel of the variant with the coefficient argument its target reads, built at the rows the call
// codes with. A variant of the coefficient-bit family is handed no argument at all, because the
// coefficients of the default encode matrix of its shape are the ones its levels were built for and its
// kernel reads none. The argument of the rows of a shape is built once here, before the loop of the check
// or of the timing that calls the kernel.
func gf256SearchCallOf(sh gf256SearchShape, v *gf256SearchVariant, rows matrix) func(in, out [][]byte,
	start, n int) {
	kernel := v.kernel
	if v.cbit {
		return func(in, out [][]byte, start, n int) { kernel(nil, in, out, start, n) }
	}
	matrix := gf256SearchArgument(sh, v, rows)
	return func(in, out [][]byte, start, n int) { kernel(matrix, in, out, start, n) }
}
