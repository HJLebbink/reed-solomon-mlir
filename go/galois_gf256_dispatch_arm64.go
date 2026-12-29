//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The dispatch tables of the GF(2^8) matrix kernels that the MLIR lowering writes for arm64. The table
// sve256 holds kernels for a CPU whose SVE registers hold exactly 256 bits. The other two tables hold NEON
// kernels. The kernels of the table neon are built for the Cortex-X925 with the SHA3 extension on, so they
// hold the ternary XOR of that extension. The kernels of the table nosha3 are the same kernels built for a
// core without that extension, so they hold plain XORs. An encoder runs the first of the three whose
// features the CPU has, so the tables never compete.
//
// The generated file galois_gf256_dispatch_rows_arm64.go holds the rows, which the files of rows/ list.
// The shared rules of galois_gf256_dispatch.go decide which row of a table an encoder gets.
//
// Each row of the NEON tables names the setting of its shape that measured fastest on a Cortex-X925 and on
// a Cortex-A725, at the shard sizes a storage server uses. The rows of the sve256 table rest on the
// scheduling model of the Neoverse V1 alone: no timing on a CPU of that table stands behind them. No
// arm64 row has a masked tail kernel. The bytes that a kernel of these tables leaves below its last whole
// iteration go to the portable kernel.

// gf256Matrix is one element of the coefficient argument that a kernel of these tables reads. It is one
// byte of the 64-byte block of nibble tables that genNeonMatrix writes for one input and one output.
type gf256Matrix = byte

// gf256NeonVector is the vector length in bytes that the table kernels of the three tables build a nibble
// block at. A kernel looks each nibble of a byte up in the 16 bytes at the head of one half of that block.
// The block carries a second copy of each table beside the first. An SVE kernel loads both copies, because
// its register holds 32 bytes. A NEON kernel loads the first copy alone.
const gf256NeonVector = 32

// gf256Dispatches lists the three dispatch tables of arm64 in the order of preference. An encoder runs
// the first of them whose features the CPU has, so the tables never compete. The table of the 256-bit SVE
// registers comes first. The NEON table whose kernels hold the ternary XOR of the SHA3 extension comes
// next. One eor3 folds what two plain XORs fold. The block loop of such a kernel therefore needs fewer
// instructions than a loop that folds with two plain XORs.
//
// The isa field of a table names the instruction sets that the kernels of that table are built with. The
// instruction set options of this package name those sets the same way. The readiness of a table asks the
// CPU for those same sets. An option therefore only ever takes a table away from an encoder. Whether the
// CPU can run a table is a question for the readiness check. The sve256 table names NEON too, because
// some of its rows run NEON kernels. The two NEON tables differ in the ternary XOR of the SHA3 extension.
// No option names that extension, so the CPU decides between those two tables.
//
// The sve256 table names no kernel pairs. A grouped coding of its CPU runs the pairs of the neon table.
var gf256Dispatches = [3]gf256Dispatch{
	{name: "sve256", ready: func() bool { return cpuSVE256 },
		isa:  isaNEON | isaSVE,
		rows: gf256Sve256Rows, nibble: gf256NeonVector,
		goroutineLimit: gf256TableGoroutines},
	{name: "neon", ready: func() bool { return cpuSHA3 },
		isa:  isaNEON,
		rows: gf256NeonRows, nibble: gf256NeonVector, small: gf256NeonSmall,
		goroutineLimit: gf256TableGoroutines},
	{name: "nosha3", ready: func() bool { return true },
		isa:  isaNEON,
		rows: gf256NeonNoSHA3Rows, nibble: gf256NeonVector, small: gf256NeonNoSHA3Small,
		goroutineLimit: gf256TableGoroutines},
}

// gf256TableGoroutines is the largest count of goroutines one coding call of the kernels of the target
// starts. The tuning of a codec caps its goroutine count at this count. See kernelSpread.
const gf256TableGoroutines = 16

// The dispatch table that a test pins the choice of New to. The pin lets one machine reach every table.
// The test is responsible for pinning a table that the CPU of the machine can run. The ready function of a
// table tells whether the CPU can run that table. gf256PinAuto leaves the choice to the order of
// preference above.
const (
	gf256PinSve256 = iota + 1
	gf256PinNeon
	gf256PinNoSHA3
)

// gf256Pinned is the pinned dispatch table of this run of the package. A test writes the pin before that
// test builds an encoder. Every New reads the pin. The pin therefore holds no state that a coding call
// depends on.
var gf256Pinned = gf256PinAuto

// gf256PinFirst is the pin of the first table of the architecture, the one that gf256Dispatches holds
// at index zero. A pin counts the tables from this constant, so a pin converts to an index of that
// array by subtracting this constant.
const gf256PinFirst = gf256PinSve256

// gf256DispatchOfPin answers the dispatch table that pin names. The pins follow the order of
// gf256Dispatches. A caller names a table by its pin and needs no index into that array.
func gf256DispatchOfPin(pin int) *gf256Dispatch {
	return &gf256Dispatches[pin-gf256PinFirst]
}

// gf256Argument builds the coefficient argument that the kernel of a table row reads. The argument is the
// nibble blocks of the vector length that the table names. A coefficient-bit row holds its coefficients
// inside itself and has no argument.
func gf256Argument(d *gf256Dispatch, r *gf256Row, rows matrix) []gf256Matrix {
	if r.cbit {
		return nil
	}
	return genNeonMatrix(rows, r.inputs, 0, r.outputs, d.nibble,
		make([]gf256Matrix, r.inputs*r.outputs*gf256Block))
}

// genNeonMatrix fills matrix with the coefficient argument that the table kernels of the arm64 targets
// read. The pair of nibble tables of the coefficient of inputs[j] in outputs[i] sits in the block of 64
// bytes that begins at byte 64*(j*outputs+i). The block is the one that gf256NibbleBlock fills.
//
// rows holds one coefficient row per output. add is the input where the coefficients of the call start.
// vectorLen is the vector length of the target, which is 32 for every table of arm64. The caller gives room for inputs
// times outputs blocks.
func genNeonMatrix(rows [][]byte, inputs, add, outputs, vectorLen int, matrix []gf256Matrix) []gf256Matrix {
	matrix = matrix[:inputs*outputs*gf256Block]
	for i := 0; i < outputs; i++ {
		row := rows[i]
		for j := 0; j < inputs; j++ {
			var block [gf256Block]byte
			gf256NibbleBlock(row[j+add], vectorLen, &block)
			copy(matrix[(j*outputs+i)*gf256Block:], block[:])
		}
	}
	return matrix
}

// gf256GroupArgument builds the coefficient argument that one group of a grouped coding reads. The
// argument holds the blocks of the coefficients of the inputs from inFrom on and of the outputs from
// outFrom on. rows holds one coefficient row per output of the shape, as the coding matrix holds them.
// The argument of a group of outputs therefore starts at the row of the first output of that group.
func gf256GroupArgument(d *gf256Dispatch, rows matrix, inputs, inFrom, outputs, outFrom int) []gf256Matrix {
	return genNeonMatrix(rows[outFrom:], inputs, inFrom, outputs, d.nibble,
		make([]gf256Matrix, inputs*outputs*gf256Block))
}
