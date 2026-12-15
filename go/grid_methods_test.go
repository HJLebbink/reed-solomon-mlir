//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"testing"
)

// What the dispatch of this package runs for every shape of the MinIO grid, and the test flag that
// puts every codec of the binary on one dispatch table.
//
// The tool `cargo xtask bench --base upstream` copies the three benchmark files of go/ into its copy of
// upstream. Those three files therefore call nothing but the API the two packages share. This file is
// no benchmark file of that set, and the tool never copies it. The file reads the internals of the
// package, so the file can report the kernels a codec chose instead of a second statement of the rule
// that chose them.
//
// TestGF256GridMethods walks the 64 shapes of [benchGridShapes]. For every row name that the grid of
// [BenchmarkBlock], [BenchmarkReconstruct] and [BenchmarkISA] writes, the test prints what the dispatch
// runs for the coding behind that row. The answer names one of these:
//
//   - a coefficient-bit row
//   - a table row with the name of its kernel
//   - the groups of kernel pairs that cover a wider shape
//   - the portable kernel
//
// The test reads the answer out of the kernels the codec of that row was built with, through the same
// functions a coding call uses.
//
// A row whose shard is no whole count of iterations of its block loop carries a marker naming the code
// that writes the bytes the loop leaves behind. The marker reads +masked where the row has a masked
// kernel for those bytes, and +portable where the portable kernel writes them.
//
// The flag -no-sha3 has the name of the upstream test flag that turns off its NEON kernels with the
// ternary XOR. The flag pins the choice of [New] to the dispatch table of the cores without SHA3. The
// pin happens before the benchmark of a row builds a codec, so every codec of the binary runs that
// table. The flag exists on both architectures and takes a table away on arm64 only, because no table
// of amd64 is gated on that extension.

// gridNoSHA3 is the test flag that keeps the ternary XOR of the SHA3 extension out of the run. Upstream
// has a test flag of the same name for its NEON kernels with the ternary XOR.
var gridNoSHA3 = flag.Bool("no-sha3", false,
	"run every codec on the dispatch table of the cores without the SHA3 extension")

// gridMethods is the test flag that prints the listing of [TestGF256GridMethods]. The listing is for the
// bench tool and for a person reading the table; a plain run of the test suite checks the listing without
// writing it.
var gridMethods = flag.Bool("grid-methods", false, "print the method of every row of the MinIO grid")

// gridMethodPrefix heads the line [TestGF256GridMethods] writes for one row, so that the bench tool reads
// its lines back out of the output of the test binary.
const gridMethodPrefix = "xtask-method\t"

// TestMain applies the flags that choose package-wide kernels before a benchmark builds a codec. That
// order is the state a timing comparison needs, because a codec holds the kernels it chose at [New].
func TestMain(m *testing.M) {
	flag.Parse()
	if *gridNoSHA3 {
		gf256Pinned = gridNoSHA3Pin()
	}
	os.Exit(m.Run())
}

// gridNoSHA3Pin is the pin of the dispatch table whose kernels hold no ternary XOR. That table is what
// the cores without the SHA3 extension run. The pin is [gf256PinAuto] where the architecture holds no
// such table. The pin leaves the choice of [New] to that table alone.
func gridNoSHA3Pin() int {
	for i := range gf256Dispatches {
		if gf256Dispatches[i].name == gridNoSHA3Table {
			return gf256PinFirst + i
		}
	}
	return gf256PinAuto
}

// gridNoSHA3Table is the name the dispatch file of arm64 gives the table of the cores without SHA3. No
// table of amd64 carries the name. The readiness of the four tables of amd64 asks GFNI, AVX512BW or
// AVX2, and no table of that architecture is split on the ternary XOR.
const gridNoSHA3Table = "nosha3"

// gridMethodLine is one line of the listing: the name a row of the grid runs under and the method behind
// it. [gridMethodRows] collects every line before the test writes any, so that a shape that cannot build
// fails the run instead of leaving the bench tool a half table.
type gridMethodLine struct {
	name   string
	method string
}

// TestGF256GridMethods checks the listing of [gridMethodRows] and writes it when -grid-methods asks for
// it. The listing covers every shape of [benchGridShapes], the encode and every rebuild case of every
// shape, and the rows of every option set of [isaBenchSets].
func TestGF256GridMethods(t *testing.T) {
	if len(benchGridShapes) != gridShapeCount {
		t.Errorf("the grid holds %d shapes, not %d", len(benchGridShapes), gridShapeCount)
	}
	// The grid and the records of the shapes state the same shapes apart from each other. The grid
	// lives in the benchmark file that travels to the copy of upstream, and the records do not travel
	// with it. Here the two lists meet, and a drift between them is a fault of one of them.
	if want := minioShapeShapes(); len(want) == len(benchGridShapes) {
		for i, got := range benchGridShapes {
			if want[i] != got {
				t.Errorf("shape %d of the grid is %dx%d, the records of the shapes hold %dx%d",
					i, got[0], got[1], want[i][0], want[i][1])
			}
		}
	} else {
		t.Errorf("the records of the shapes hold %d shapes, the grid holds %d",
			len(want), len(benchGridShapes))
	}
	rows := gridMethodRows(t)
	seen := make(map[string]bool, len(rows))
	for _, row := range rows {
		if seen[row.name] {
			t.Errorf("the row %s is listed twice", row.name)
		}
		seen[row.name] = true
		if row.method == "" {
			t.Errorf("the row %s names no method", row.name)
		}
	}
	for _, shapePair := range benchGridShapes {
		data, parity := shapePair[0], shapePair[1]
		shape := benchShapeName(data, parity)
		if !seen["BenchmarkBlock/"+shape] {
			t.Errorf("the shape %s holds no encode row", shape)
		}
		if cases := benchRebuildCases(data, parity); len(cases) == 0 {
			t.Errorf("the shape %s holds no rebuild case", shape)
		} else if !seen["BenchmarkReconstruct/"+shape+"/"+cases[0].name] {
			t.Errorf("the shape %s holds no row for its first rebuild case", shape)
		}
	}
	if !*gridMethods {
		return
	}
	// The test lists the tables that the CPU of the run serves. The bench tool reads those names to
	// learn which instruction sets the machine has, before the tool answers what upstream runs there.
	for i := range gf256Dispatches {
		if table := &gf256Dispatches[i]; table.ready() {
			fmt.Println(gridTablePrefix + table.name)
		}
	}
	for _, row := range rows {
		fmt.Println(gridMethodPrefix + row.name + "\t" + row.method)
	}
}

// gridTablePrefix heads the line [TestGF256GridMethods] writes for one dispatch table that the CPU of
// the run serves. The name behind the prefix is the name the dispatch file of the architecture gives
// that table.
const gridTablePrefix = "xtask-table\t"

// gridShapeCount is the count of shapes a MinIO erasure set gives the grid. A shape obeys all of these:
//
//   - 1 to 15 data shards
//   - 1 to 8 parity shards
//   - no more parity shards than data shards
//   - at most 16 shards in all
const gridShapeCount = 64

// gridMethodRows answers one line per row of the grid:
//
//   - the encode of every shape, under the name [BenchmarkBlock] gives it
//   - the rebuild cases of every shape, under the names of [BenchmarkReconstruct]
//   - the calls of every option set of every shape, under the names of [BenchmarkISA]
func gridMethodRows(t *testing.T) []gridMethodLine {
	var rows []gridMethodLine
	add := func(name, method string) {
		rows = append(rows, gridMethodLine{name: name, method: method})
	}
	for _, shapePair := range benchGridShapes {
		data, parity := shapePair[0], shapePair[1]
		shape := benchShapeName(data, parity)
		shard := benchShardSize(data)
		// The rows of BenchmarkBlock and BenchmarkReconstruct carry no instruction set option. That is
		// the state of a codec built with none of the instruction set options.
		codec := gridCodec(t, nil, data, parity)
		add("BenchmarkBlock/"+shape, gridEncodeMethod(codec, shard))
		for _, c := range benchRebuildCases(data, parity) {
			add("BenchmarkReconstruct/"+shape+"/"+c.name, gridRebuildMethod(codec, data, parity, c, shard))
		}
		for _, set := range isaBenchSets {
			head := "BenchmarkISA/" + set.name + "/"
			setCodec := gridCodec(t, set.opts, data, parity)
			add(head+"split/"+shape+"/g1", gridNoCoding)
			add(head+"encode/"+shape+"/g1", gridEncodeMethod(setCodec, shard))
			for _, call := range isaBenchCalls {
				if !isaBenchFits(call, data, parity) || call.lost == 0 {
					continue
				}
				lost := make([]int, call.lost)
				for i := range lost {
					lost[i] = i
				}
				dataOnly := call.mode == isaBenchReconstructData
				add(head+call.name+"/"+shape+"/g1",
					gridRebuildCodingMethod(setCodec, data, parity, lost, dataOnly, shard))
			}
		}
	}
	return rows
}

// gridShapeOf is the shape a codec was built for.
func gridShapeOf(codec *reedSolomon) (data, parity int) {
	return codec.dataShards, codec.parityShards
}

// gridCodec builds the codec of a row. The codec takes the shape, the single-goroutine option every
// grid row carries, and the instruction set options the caller hands over.
func gridCodec(t *testing.T, opts []Option, data, parity int) *reedSolomon {
	all := make([]Option, 0, len(opts)+1)
	all = append(all, opts...)
	all = append(all, WithMaxGoroutines(1))
	encoder, err := New(data, parity, all...)
	if err != nil {
		t.Fatalf("the shape %dx%d does not build: %v", data, parity, err)
	}
	codec, ok := encoder.(*reedSolomon)
	if !ok {
		t.Fatalf("the codec of %dx%d is no *reedSolomon", data, parity)
	}
	return codec
}

// gridEncodeMethod is the method of an encode of the codec. The method names one of these:
//
//   - the row [New] chose for the shape
//   - the groups of kernel pairs that cover the shape, where no row serves the shape
//   - the copy that a coding of nothing but ones is
//   - the portable kernel, where no dispatch table serves the CPU
//
// shard is the bytes one shard of the block of the row holds. A coding of a grid row covers that range
// in one call.
func gridEncodeMethod(codec *reedSolomon, shard int) string {
	data, parity := gridShapeOf(codec)
	if onesCoding(codec.parityCoefs, make([][]byte, data), make([][]byte, parity), true) {
		return gridOnesCoding
	}
	kernel, ok := codec.kern.(*gf256Kernel)
	if !ok {
		return gridPortable
	}
	if kernel.row != nil {
		kind := "table"
		if kernel.row.cbit {
			kind = "cbit"
		}
		return gridRowMethod(gridTableNameOfRow(kernel.tables, kernel.row), kind, kernel.row.name,
			kernel.row.bytes, kernel.row.tail != nil, shard)
	}
	return gridGroupedMethod(kernel.tables, matrix(codec.parity), data, parity, codec.parityCoefs,
		true, shard)
}

// gridRebuildMethod is the method of one rebuild case of the codec.
func gridRebuildMethod(codec *reedSolomon, data, parity int, c benchRebuildCase, shard int) string {
	return gridRebuildCodingMethod(codec, data, parity, c.lost(data, parity), c.dataOnly, shard)
}

// gridRebuildCodingMethod is the method of the coding that a rebuild of the lost shards makes. The
// method names the plan that the call of that matrix builds, or the portable kernel where no table holds
// the kernels that coding needs.
func gridRebuildCodingMethod(codec *reedSolomon, data, parity int, lost []int, dataOnly bool,
	shard int) string {
	coefs, outputs, err := gridRebuildCoefs(codec, lost, dataOnly)
	if err != nil {
		return "unrebuildable"
	}
	if onesCoding(coefs, make([][]byte, data), make([][]byte, outputs), true) {
		return gridOnesCoding
	}
	kernel, ok := codec.kern.(*gf256Kernel)
	if !ok {
		return gridPortable
	}
	return gridGroupedMethod(kernel.tables, gridCoefRows(coefs, data, outputs), data, outputs, coefs,
		true, shard)
}

// gridGroupedMethod asks what the tables run for one coding of a matrix. The first table that holds the
// kernels answers, with a row of the shape or with the groups of kernel pairs that cover the shape.
// tables are the tables of the codec that codes the call: the tables that a coding call looks its plan
// up in.
func gridGroupedMethod(tables []*gf256Dispatch, rows matrix, inputs, outputs int, coefs []byte,
	clear bool, shard int) string {
	for _, table := range tables {
		plan := gf256CallPlanOfTable(table, rows, inputs, outputs, coefs, clear)
		if plan == nil {
			continue
		}
		if row := gf256PlanRow(table, inputs, outputs); row != nil && plan.name == row.name {
			return gridRowMethod(table.name, "table", plan.name, plan.bytes, plan.tail != nil, shard)
		}
		return gridGroupsMethod(table.name, plan, shard)
	}
	return gridPortable
}

// gridRowMethod is the method line of a coding that one row of a dispatch table codes.
func gridRowMethod(table, kind, kernel string, block int, masked bool, shard int) string {
	return table + " " + kind + " " + kernel + gridTail(shard, block, masked)
}

// gridTail is the marker of the bytes the block loop of a coding leaves below its last whole iteration of
// a range of shard bytes. The masked kernel of the row writes those bytes where the row has one, and the
// portable kernel writes them where the coding has none. A range of a whole count of iterations is left
// unmarked, because then no byte is left behind. block is the bytes one iteration of the block loop
// covers.
func gridTail(shard, block int, masked bool) string {
	if block == 0 || shard&(block-1) == 0 {
		return ""
	}
	if masked {
		return " +masked"
	}
	return " +portable"
}

// gridGroupsMethod is the method line of a coding that the kernel pairs of the grid code. The line names
// the shape of every part of the plan, the corner of the coding that part covers.
func gridGroupsMethod(table string, plan *gf256Plan, shard int) string {
	corners := make([]string, 0, len(plan.parts))
	wide := false
	for i := range plan.parts {
		part := &plan.parts[i]
		corners = append(corners, fmt.Sprintf("%dx%d", part.inputs, part.outputs))
		if part.wideKernel != nil {
			wide = true
		}
	}
	if len(plan.parts) == 0 {
		return table + " adds nothing"
	}
	line := table + " groups " + strings.Join(corners, "+")
	if wide {
		line += " +wide"
	}
	return line + gridTail(shard, plan.bytes, plan.tail != nil)
}

// gridTableNameOfRow answers the table that holds a row of a dispatch table. The rows of a codec point
// into the table they came from, which is what names the table without another walk of the rule.
func gridTableNameOfRow(tables []*gf256Dispatch, row *gf256Row) string {
	for _, table := range tables {
		for i := range table.rows {
			if &table.rows[i] == row {
				return table.name
			}
		}
	}
	return "?"
}

// gridCoefRows cuts the flat coefficients of a coding into one row per output, which is the form the
// planner of a coding call reads.
func gridCoefRows(coefs []byte, inputs, outputs int) matrix {
	rows := make(matrix, outputs)
	for i := range rows {
		rows[i] = coefs[i*inputs : (i+1)*inputs]
	}
	return rows
}

// gridRebuildCoefs lays out the coefficients of the coding that a rebuild of the lost shards makes. The
// layout follows [reedSolomon.reconstruct]:
//
//   - a lost data shard takes the row of the inverted data matrix
//   - a lost parity shard takes its parity row multiplied by that inverted matrix
//
// gridRebuildCoefs answers the flat coefficients and the count of outputs the call writes.
func gridRebuildCoefs(codec *reedSolomon, lost []int, dataOnly bool) ([]byte, int, error) {
	data, _ := gridShapeOf(codec)
	missing := make([]bool, codec.totalShards)
	for _, index := range lost {
		if index < 0 || index >= codec.totalShards || (dataOnly && index >= data) {
			return nil, 0, fmt.Errorf("the shard %d is no shard to rebuild", index)
		}
		missing[index] = true
	}
	// The first data shards that hold bytes are the rows the decoder inverts, as in the call.
	valid := make([]int, data)
	filled := 0
	for index := 0; index < codec.totalShards && filled < data; index++ {
		if missing[index] {
			continue
		}
		valid[filled] = index
		filled++
	}
	if filled < data {
		return nil, 0, fmt.Errorf("too few shards stand to rebuild %v", lost)
	}
	decode, err := codec.decodeMatrix(valid)
	if err != nil {
		return nil, 0, err
	}
	coefs := make([]byte, 0, len(lost)*data)
	for index := 0; index < data; index++ {
		if missing[index] {
			coefs = append(coefs, decode[index]...)
		}
	}
	if !dataOnly {
		for index := data; index < codec.totalShards; index++ {
			if !missing[index] {
				continue
			}
			row := make([]byte, data)
			multiplyRowWithMatrix(row, codec.parity[index-data], decode)
			coefs = append(coefs, row...)
		}
	}
	written := len(coefs) / data
	if written == 0 || len(coefs)%data != 0 {
		return nil, 0, fmt.Errorf("the rebuild of %v writes no shard", lost)
	}
	return coefs, written, nil
}

// The three methods that name no kernel of a dispatch table.
const (
	// gridPortable is the portable kernel of kernel.go, which codes what no generated kernel codes.
	gridPortable = "portable"
	// gridOnesCoding is the copy of the coding whose every coefficient is 1; see [onesCoding].
	gridOnesCoding = "copies"
	// gridNoCoding is a call that codes nothing, which is the Split of a block.
	gridNoCoding = "no coding"
)
