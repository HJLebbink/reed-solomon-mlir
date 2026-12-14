//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The dispatch tables of the GF(2^8) matrix kernels that the MLIR lowering writes for NEON. The
// kernels of the first table are built for the Cortex X925 with the SHA3 extension on, so they hold the
// ternary XOR of that extension; the kernels of the second are the same kernels built for a core
// without it, so they hold plain XORs. An encoder runs the first of the two whose features the CPU has,
// so the tables never compete, and the shared rules of galois_gf256_dispatch.go decide which row of the
// table an encoder gets. The types the rows fill and the choice of the row are in that file.
//
// Each row names the setting of its shape that measured fastest on a Cortex X925 and on a Cortex A725
// at the shard sizes a storage server uses. A shape whose generated kernels stayed below that bar has
// no row, and a call of that shape runs the portable kernel.
//
// The rows of a table stand in the order of preference, so the coefficient-bit row of a shape comes
// before the table row of the same shape. The kernels of a row write the outputs and never read them,
// because every coding call of this package clears them. No arm64 row has a masked tail kernel: the
// bytes a kernel of these tables leaves below its last whole iteration go to the portable kernel.

// gf256Matrix is one element of the coefficient argument a kernel of these tables reads: one byte of
// the 64-byte block of nibble tables that genNeonMatrix writes for one input and one output.
type gf256Matrix = byte

// gf256NeonVector is the vector length in bytes that the table kernels of the two NEON tables build
// their nibble blocks at. A kernel looks each nibble of a byte up in the 16 bytes at the head of one
// half of its block, and the block carries a second copy of each table beside the first because the
// shuffle a nibble lookup uses works on the two halves of its operand on its own.
const gf256NeonVector = 32

// gf256NeonRows are the rows of the table of a CPU with SHA3, whose kernels fold three vector registers
// into one with the eor3 of that extension. The widest iteration of a row covers the bytes of a call in
// one pass over the shape. KernelName reports the name of a row. The kernels of the rows of 8x2 and
// 12x2 carry _a725 in their names: LLVM ordered their instructions for the Cortex-A725, while the
// other rows follow the Cortex-X925 that the target names.
var gf256NeonRows = []gf256Row{
	// The coefficient-bit rows of the shapes where such a kernel encodes at least 2% faster than the
	// table kernel on both the Cortex-X925 and the Cortex-A725. An encoder whose matrix is not the
	// default one skips them.
	{name: "mulNeon_2x1_cbit2_u4", inputs: 2, outputs: 1, bytes: 64, cbit: true, kernel: mulNeon_2x1_cbit2_u4},
	{name: "mulNeon_2x2_cbit2_u4", inputs: 2, outputs: 2, bytes: 64, cbit: true, kernel: mulNeon_2x2_cbit2_u4},
	{name: "mulNeon_3x1_cbit2_u4", inputs: 3, outputs: 1, bytes: 64, cbit: true, kernel: mulNeon_3x1_cbit2_u4},
	{name: "mulNeon_3x2_cbit2_u4", inputs: 3, outputs: 2, bytes: 64, cbit: true, kernel: mulNeon_3x2_cbit2_u4},
	{name: "mulNeon_3x3_cbit2_u2", inputs: 3, outputs: 3, bytes: 32, cbit: true, kernel: mulNeon_3x3_cbit2_u2},
	{name: "mulNeon_5x1_cbit2_u4", inputs: 5, outputs: 1, bytes: 64, cbit: true, kernel: mulNeon_5x1_cbit2_u4},
	{name: "mulNeon_5x2_cbit2_u4", inputs: 5, outputs: 2, bytes: 64, cbit: true, kernel: mulNeon_5x2_cbit2_u4},
	{name: "mulNeon_5x3_cbit2_u4", inputs: 5, outputs: 3, bytes: 64, cbit: true, kernel: mulNeon_5x3_cbit2_u4},
	{name: "mulNeon_6x1_cbit2_u2", inputs: 6, outputs: 1, bytes: 32, cbit: true, kernel: mulNeon_6x1_cbit2_u2},
	{name: "mulNeon_6x2_cbit2_u4", inputs: 6, outputs: 2, bytes: 64, cbit: true, kernel: mulNeon_6x2_cbit2_u4},
	{name: "mulNeon_7x1_cbit2_u4", inputs: 7, outputs: 1, bytes: 64, cbit: true, kernel: mulNeon_7x1_cbit2_u4},
	{name: "mulNeon_11x1_cbit2_u4", inputs: 11, outputs: 1, bytes: 64, cbit: true, kernel: mulNeon_11x1_cbit2_u4},
	{name: "mulNeon_11x3_cbit2_u1", inputs: 11, outputs: 3, bytes: 16, cbit: true, kernel: mulNeon_11x3_cbit2_u1},
	{name: "mulNeon_11x5_cbit2_u1", inputs: 11, outputs: 5, bytes: 16, cbit: true, kernel: mulNeon_11x5_cbit2_u1},
	{name: "mulNeon_12x3_cbit2_u1", inputs: 12, outputs: 3, bytes: 16, cbit: true, kernel: mulNeon_12x3_cbit2_u1},
	{name: "mulNeon_13x1_cbit2_u1", inputs: 13, outputs: 1, bytes: 16, cbit: true, kernel: mulNeon_13x1_cbit2_u1},
	{name: "mulNeon_13x2_cbit2_u1", inputs: 13, outputs: 2, bytes: 16, cbit: true, kernel: mulNeon_13x2_cbit2_u1},
	{name: "mulNeon_14x1_cbit2_u1", inputs: 14, outputs: 1, bytes: 16, cbit: true, kernel: mulNeon_14x1_cbit2_u1},
	{name: "mulNeon_15x1_cbit2_u1", inputs: 15, outputs: 1, bytes: 16, cbit: true, kernel: mulNeon_15x1_cbit2_u1},
	{name: "mulNeon_12x4_cbit_u1", inputs: 12, outputs: 4, bytes: 16, cbit: true, kernel: mulNeon_12x4_cbit_u1},
	{name: "mulNeon_12x4_mlir_u1l", inputs: 12, outputs: 4, bytes: 16, kernel: mulNeon_12x4_mlir_u1l},
	{name: "mulNeon_12x3_mlir_u1l", inputs: 12, outputs: 3, bytes: 16, kernel: mulNeon_12x3_mlir_u1l,
		addKernel: mulNeon_12x3_mlir_u1l_xor},
	{name: "mulNeon_12x2_mlir_u1h", inputs: 12, outputs: 2, bytes: 16, kernel: mulNeon_12x2_mlir_u1h_a725,
		addKernel: mulNeon_12x2_mlir_u1h_a725_xor},
	{name: "mulNeon_12x1_mlir_u1h", inputs: 12, outputs: 1, bytes: 16, kernel: mulNeon_12x1_mlir_u1h,
		addKernel: mulNeon_12x1_mlir_u1h_xor},
	{name: "mulNeon_4x4_mlir_u2h", inputs: 4, outputs: 4, bytes: 32, kernel: mulNeon_4x4_mlir_u2h},
	{name: "mulNeon_5x4_mlir_u1h", inputs: 5, outputs: 4, bytes: 16, kernel: mulNeon_5x4_mlir_u1h},
	{name: "mulNeon_6x4_mlir_u1h", inputs: 6, outputs: 4, bytes: 16, kernel: mulNeon_6x4_mlir_u1h},
	{name: "mulNeon_7x4_mlir_u1h", inputs: 7, outputs: 4, bytes: 16, kernel: mulNeon_7x4_mlir_u1h},
	{name: "mulNeon_8x4_mlir_u1h", inputs: 8, outputs: 4, bytes: 16, kernel: mulNeon_8x4_mlir_u1h},
	{name: "mulNeon_9x4_mlir_u1l", inputs: 9, outputs: 4, bytes: 16, kernel: mulNeon_9x4_mlir_u1l},
	{name: "mulNeon_11x4_mlir_u2l", inputs: 11, outputs: 4, bytes: 32, kernel: mulNeon_11x4_mlir_u2l},
	// The narrow sets of two and three parity shards, where one kernel of the shape's own width does
	// the work of a wide kernel today.
	{name: "mulNeon_2x2_mlir_u2l", inputs: 2, outputs: 2, bytes: 32, kernel: mulNeon_2x2_mlir_u2l},
	{name: "mulNeon_3x2_mlir_u2l", inputs: 3, outputs: 2, bytes: 32, kernel: mulNeon_3x2_mlir_u2l},
	{name: "mulNeon_11x2_mlir_u1h", inputs: 11, outputs: 2, bytes: 16, kernel: mulNeon_11x2_mlir_u1h},
	{name: "mulNeon_13x2_mlir_u2l", inputs: 13, outputs: 2, bytes: 32, kernel: mulNeon_13x2_mlir_u2l},
	// The two shapes whose coefficient-bit kernel saves the most on this target, because their table
	// kernel reads a coefficient block per byte of the block where these hold the coefficients of the
	// default matrix of the shape inside their own code.
	{name: "mulNeon_14x2_cbit_u1", inputs: 14, outputs: 2, bytes: 16, cbit: true, kernel: mulNeon_14x2_cbit_u1},
	{name: "mulNeon_14x2_mlir_u2l", inputs: 14, outputs: 2, bytes: 32, kernel: mulNeon_14x2_mlir_u2l},
	{name: "mulNeon_2x3_mlir_u1h", inputs: 2, outputs: 3, bytes: 16, kernel: mulNeon_2x3_mlir_u1h},
	{name: "mulNeon_3x3_mlir_u1h", inputs: 3, outputs: 3, bytes: 16, kernel: mulNeon_3x3_mlir_u1h},
	{name: "mulNeon_11x3_mlir_u1l", inputs: 11, outputs: 3, bytes: 16, kernel: mulNeon_11x3_mlir_u1l},
	{name: "mulNeon_13x3_cbit_u1", inputs: 13, outputs: 3, bytes: 16, cbit: true, kernel: mulNeon_13x3_cbit_u1},
	{name: "mulNeon_13x3_mlir_u1l", inputs: 13, outputs: 3, bytes: 16, kernel: mulNeon_13x3_mlir_u1l},
	{name: "mulNeon_14x3_mlir_u2l", inputs: 14, outputs: 3, bytes: 32, kernel: mulNeon_14x3_mlir_u2l},
	{name: "mulNeon_8x8_mlir_u1l", inputs: 8, outputs: 8, bytes: 16, kernel: mulNeon_8x8_mlir_u1l},
	// The rebuild of a server of 4 to 11 data shards that lost one to three shards, at the shard size a
	// 1 MiB block gives that server. The 66 coefficient blocks of 11x3 do not fit in the 32 vector
	// registers of the target, so that shape has no kernel with the coefficients read before the block
	// loop.
	{name: "mulNeon_4x1_mlir_u2l", inputs: 4, outputs: 1, bytes: 32, kernel: mulNeon_4x1_mlir_u2l},
	{name: "mulNeon_4x2_mlir_u2h", inputs: 4, outputs: 2, bytes: 32, kernel: mulNeon_4x2_mlir_u2h},
	{name: "mulNeon_4x3_mlir_u2h", inputs: 4, outputs: 3, bytes: 32, kernel: mulNeon_4x3_mlir_u2h},
	{name: "mulNeon_5x1_mlir_u2h", inputs: 5, outputs: 1, bytes: 32, kernel: mulNeon_5x1_mlir_u2h},
	{name: "mulNeon_5x2_mlir_u2h", inputs: 5, outputs: 2, bytes: 32, kernel: mulNeon_5x2_mlir_u2h},
	{name: "mulNeon_5x3_mlir_u2h", inputs: 5, outputs: 3, bytes: 32, kernel: mulNeon_5x3_mlir_u2h},
	{name: "mulNeon_6x1_mlir_u2h", inputs: 6, outputs: 1, bytes: 32, kernel: mulNeon_6x1_mlir_u2h},
	{name: "mulNeon_6x2_mlir_u2h", inputs: 6, outputs: 2, bytes: 32, kernel: mulNeon_6x2_mlir_u2h},
	{name: "mulNeon_6x3_mlir_u1h", inputs: 6, outputs: 3, bytes: 16, kernel: mulNeon_6x3_mlir_u1h},
	{name: "mulNeon_7x1_mlir_u2h", inputs: 7, outputs: 1, bytes: 32, kernel: mulNeon_7x1_mlir_u2h},
	{name: "mulNeon_7x2_mlir_u2h", inputs: 7, outputs: 2, bytes: 32, kernel: mulNeon_7x2_mlir_u2h},
	{name: "mulNeon_7x3_mlir_u1h", inputs: 7, outputs: 3, bytes: 16, kernel: mulNeon_7x3_mlir_u1h},
	{name: "mulNeon_8x1_mlir_u1h", inputs: 8, outputs: 1, bytes: 16, kernel: mulNeon_8x1_mlir_u1h},
	{name: "mulNeon_8x2_mlir_u1h", inputs: 8, outputs: 2, bytes: 16, kernel: mulNeon_8x2_mlir_u1h_a725},
	{name: "mulNeon_8x3_mlir_u1h", inputs: 8, outputs: 3, bytes: 16, kernel: mulNeon_8x3_mlir_u1h},
	{name: "mulNeon_9x1_mlir_u2h", inputs: 9, outputs: 1, bytes: 32, kernel: mulNeon_9x1_mlir_u2h},
	{name: "mulNeon_9x2_mlir_u2h", inputs: 9, outputs: 2, bytes: 32, kernel: mulNeon_9x2_mlir_u2h},
	{name: "mulNeon_9x3_mlir_u1h", inputs: 9, outputs: 3, bytes: 16, kernel: mulNeon_9x3_mlir_u1h},
	{name: "mulNeon_10x1_mlir_u2h", inputs: 10, outputs: 1, bytes: 32, kernel: mulNeon_10x1_mlir_u2h},
	{name: "mulNeon_10x2_mlir_u2h", inputs: 10, outputs: 2, bytes: 32, kernel: mulNeon_10x2_mlir_u2h},
	{name: "mulNeon_10x3_mlir_u1h", inputs: 10, outputs: 3, bytes: 16, kernel: mulNeon_10x3_mlir_u1h},
	{name: "mulNeon_11x1_mlir_u1h", inputs: 11, outputs: 1, bytes: 16, kernel: mulNeon_11x1_mlir_u1h},
	// Every other shape of up to 10 inputs and 10 outputs.
	{name: "mulNeon_2x1_mlir_u2l", inputs: 2, outputs: 1, bytes: 32, kernel: mulNeon_2x1_mlir_u2l},
	{name: "mulNeon_3x1_mlir_u2l", inputs: 3, outputs: 1, bytes: 32, kernel: mulNeon_3x1_mlir_u2l},
	{name: "mulNeon_1x2_mlir_u2l", inputs: 1, outputs: 2, bytes: 32, kernel: mulNeon_1x2_mlir_u2l},
	{name: "mulNeon_1x3_mlir_u2l", inputs: 1, outputs: 3, bytes: 32, kernel: mulNeon_1x3_mlir_u2l},
	{name: "mulNeon_1x4_mlir_u2h", inputs: 1, outputs: 4, bytes: 32, kernel: mulNeon_1x4_mlir_u2h},
	{name: "mulNeon_2x4_mlir_u2l", inputs: 2, outputs: 4, bytes: 32, kernel: mulNeon_2x4_mlir_u2l},
	{name: "mulNeon_3x4_mlir_u2l", inputs: 3, outputs: 4, bytes: 32, kernel: mulNeon_3x4_mlir_u2l},
	{name: "mulNeon_10x4_mlir_u1l", inputs: 10, outputs: 4, bytes: 16, kernel: mulNeon_10x4_mlir_u1l},
	{name: "mulNeon_1x5_mlir_u2h", inputs: 1, outputs: 5, bytes: 32, kernel: mulNeon_1x5_mlir_u2h},
	{name: "mulNeon_2x5_mlir_u2l", inputs: 2, outputs: 5, bytes: 32, kernel: mulNeon_2x5_mlir_u2l},
	{name: "mulNeon_3x5_mlir_u2l", inputs: 3, outputs: 5, bytes: 32, kernel: mulNeon_3x5_mlir_u2l},
	{name: "mulNeon_4x5_mlir_u1h", inputs: 4, outputs: 5, bytes: 16, kernel: mulNeon_4x5_mlir_u1h},
	{name: "mulNeon_5x5_mlir_u1h", inputs: 5, outputs: 5, bytes: 16, kernel: mulNeon_5x5_mlir_u1h},
	{name: "mulNeon_6x5_mlir_u1h", inputs: 6, outputs: 5, bytes: 16, kernel: mulNeon_6x5_mlir_u1h},
	{name: "mulNeon_7x5_mlir_u1l", inputs: 7, outputs: 5, bytes: 16, kernel: mulNeon_7x5_mlir_u1l},
	{name: "mulNeon_8x5_mlir_u1l", inputs: 8, outputs: 5, bytes: 16, kernel: mulNeon_8x5_mlir_u1l},
	{name: "mulNeon_9x5_mlir_u1l", inputs: 9, outputs: 5, bytes: 16, kernel: mulNeon_9x5_mlir_u1l},
	{name: "mulNeon_10x5_mlir_u1l", inputs: 10, outputs: 5, bytes: 16, kernel: mulNeon_10x5_mlir_u1l},
	{name: "mulNeon_1x6_mlir_u2h", inputs: 1, outputs: 6, bytes: 32, kernel: mulNeon_1x6_mlir_u2h},
	{name: "mulNeon_2x6_mlir_u2h", inputs: 2, outputs: 6, bytes: 32, kernel: mulNeon_2x6_mlir_u2h},
	{name: "mulNeon_3x6_mlir_u2l", inputs: 3, outputs: 6, bytes: 32, kernel: mulNeon_3x6_mlir_u2l},
	{name: "mulNeon_4x6_mlir_u1h", inputs: 4, outputs: 6, bytes: 16, kernel: mulNeon_4x6_mlir_u1h},
	{name: "mulNeon_5x6_mlir_u1h", inputs: 5, outputs: 6, bytes: 16, kernel: mulNeon_5x6_mlir_u1h},
	{name: "mulNeon_6x6_mlir_u1l", inputs: 6, outputs: 6, bytes: 16, kernel: mulNeon_6x6_mlir_u1l},
	{name: "mulNeon_7x6_mlir_u1l", inputs: 7, outputs: 6, bytes: 16, kernel: mulNeon_7x6_mlir_u1l},
	{name: "mulNeon_8x6_mlir_u1l", inputs: 8, outputs: 6, bytes: 16, kernel: mulNeon_8x6_mlir_u1l},
	{name: "mulNeon_9x6_mlir_u1l", inputs: 9, outputs: 6, bytes: 16, kernel: mulNeon_9x6_mlir_u1l},
	{name: "mulNeon_10x6_mlir_u1l", inputs: 10, outputs: 6, bytes: 16, kernel: mulNeon_10x6_mlir_u1l},
	{name: "mulNeon_1x7_mlir_u2h", inputs: 1, outputs: 7, bytes: 32, kernel: mulNeon_1x7_mlir_u2h},
	{name: "mulNeon_2x7_mlir_u2l", inputs: 2, outputs: 7, bytes: 32, kernel: mulNeon_2x7_mlir_u2l},
	{name: "mulNeon_3x7_mlir_u1h", inputs: 3, outputs: 7, bytes: 16, kernel: mulNeon_3x7_mlir_u1h},
	{name: "mulNeon_4x7_mlir_u1l", inputs: 4, outputs: 7, bytes: 16, kernel: mulNeon_4x7_mlir_u1l},
	{name: "mulNeon_5x7_mlir_u1l", inputs: 5, outputs: 7, bytes: 16, kernel: mulNeon_5x7_mlir_u1l},
	{name: "mulNeon_6x7_mlir_u1l", inputs: 6, outputs: 7, bytes: 16, kernel: mulNeon_6x7_mlir_u1l},
	{name: "mulNeon_7x7_mlir_u1l", inputs: 7, outputs: 7, bytes: 16, kernel: mulNeon_7x7_mlir_u1l},
	{name: "mulNeon_8x7_mlir_u1l", inputs: 8, outputs: 7, bytes: 16, kernel: mulNeon_8x7_mlir_u1l},
	{name: "mulNeon_9x7_mlir_u1l", inputs: 9, outputs: 7, bytes: 16, kernel: mulNeon_9x7_mlir_u1l},
	{name: "mulNeon_10x7_mlir_u1l", inputs: 10, outputs: 7, bytes: 16, kernel: mulNeon_10x7_mlir_u1l},
	{name: "mulNeon_1x8_mlir_u4h", inputs: 1, outputs: 8, bytes: 64, kernel: mulNeon_1x8_mlir_u4h},
	{name: "mulNeon_2x8_mlir_u1l", inputs: 2, outputs: 8, bytes: 16, kernel: mulNeon_2x8_mlir_u1l},
	{name: "mulNeon_3x8_mlir_u1l", inputs: 3, outputs: 8, bytes: 16, kernel: mulNeon_3x8_mlir_u1l},
	{name: "mulNeon_4x8_mlir_u1l", inputs: 4, outputs: 8, bytes: 16, kernel: mulNeon_4x8_mlir_u1l},
	{name: "mulNeon_5x8_mlir_u1l", inputs: 5, outputs: 8, bytes: 16, kernel: mulNeon_5x8_mlir_u1l},
	{name: "mulNeon_6x8_mlir_u1l", inputs: 6, outputs: 8, bytes: 16, kernel: mulNeon_6x8_mlir_u1l},
	{name: "mulNeon_7x8_mlir_u1l", inputs: 7, outputs: 8, bytes: 16, kernel: mulNeon_7x8_mlir_u1l},
	{name: "mulNeon_9x8_mlir_u1l", inputs: 9, outputs: 8, bytes: 16, kernel: mulNeon_9x8_mlir_u1l},
	{name: "mulNeon_10x8_mlir_u1l", inputs: 10, outputs: 8, bytes: 16, kernel: mulNeon_10x8_mlir_u1l},
	{name: "mulNeon_1x9_mlir_u2h", inputs: 1, outputs: 9, bytes: 32, kernel: mulNeon_1x9_mlir_u2h},
	{name: "mulNeon_2x9_mlir_u2l", inputs: 2, outputs: 9, bytes: 32, kernel: mulNeon_2x9_mlir_u2l},
	{name: "mulNeon_3x9_mlir_u1l", inputs: 3, outputs: 9, bytes: 16, kernel: mulNeon_3x9_mlir_u1l},
	{name: "mulNeon_4x9_mlir_u1l", inputs: 4, outputs: 9, bytes: 16, kernel: mulNeon_4x9_mlir_u1l},
	{name: "mulNeon_5x9_mlir_u1l", inputs: 5, outputs: 9, bytes: 16, kernel: mulNeon_5x9_mlir_u1l},
	{name: "mulNeon_6x9_mlir_u1l", inputs: 6, outputs: 9, bytes: 16, kernel: mulNeon_6x9_mlir_u1l},
	{name: "mulNeon_7x9_mlir_u1l", inputs: 7, outputs: 9, bytes: 16, kernel: mulNeon_7x9_mlir_u1l},
	{name: "mulNeon_8x9_mlir_u1l", inputs: 8, outputs: 9, bytes: 16, kernel: mulNeon_8x9_mlir_u1l},
	{name: "mulNeon_9x9_mlir_u1l", inputs: 9, outputs: 9, bytes: 16, kernel: mulNeon_9x9_mlir_u1l},
	{name: "mulNeon_10x9_mlir_u1l", inputs: 10, outputs: 9, bytes: 16, kernel: mulNeon_10x9_mlir_u1l},
	{name: "mulNeon_1x10_mlir_u2l", inputs: 1, outputs: 10, bytes: 32, kernel: mulNeon_1x10_mlir_u2l},
	{name: "mulNeon_2x10_mlir_u2l", inputs: 2, outputs: 10, bytes: 32, kernel: mulNeon_2x10_mlir_u2l},
	{name: "mulNeon_3x10_mlir_u1l", inputs: 3, outputs: 10, bytes: 16, kernel: mulNeon_3x10_mlir_u1l},
	{name: "mulNeon_4x10_mlir_u1l", inputs: 4, outputs: 10, bytes: 16, kernel: mulNeon_4x10_mlir_u1l},
	{name: "mulNeon_5x10_mlir_u1l", inputs: 5, outputs: 10, bytes: 16, kernel: mulNeon_5x10_mlir_u1l},
	{name: "mulNeon_6x10_mlir_u1l", inputs: 6, outputs: 10, bytes: 16, kernel: mulNeon_6x10_mlir_u1l},
	{name: "mulNeon_7x10_mlir_u1l", inputs: 7, outputs: 10, bytes: 16, kernel: mulNeon_7x10_mlir_u1l},
	{name: "mulNeon_8x10_mlir_u1l", inputs: 8, outputs: 10, bytes: 16, kernel: mulNeon_8x10_mlir_u1l},
	{name: "mulNeon_9x10_mlir_u1l", inputs: 9, outputs: 10, bytes: 16, kernel: mulNeon_9x10_mlir_u1l},
	{name: "mulNeon_10x10_mlir_u1l", inputs: 10, outputs: 10, bytes: 16, kernel: mulNeon_10x10_mlir_u1l},
}

// gf256NeonNoSHA3Rows are the rows of the table of a CPU with Advanced SIMD and no SHA3. Row i names
// the kernel of the same shape, the same bytes and the same knobs as row i of gf256NeonRows, built for a
// core that has no eor3.
var gf256NeonNoSHA3Rows = []gf256Row{
	// The coefficient-bit rows of the shapes where such a kernel encodes at least 2% faster than the
	// table kernel on both the Cortex-X925 and the Cortex-A725. An encoder whose matrix is not the
	// default one skips them.
	{name: "mulNeonNoSHA3_2x1_cbit2_u4", inputs: 2, outputs: 1, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_2x1_cbit2_u4},
	{name: "mulNeonNoSHA3_2x2_cbit2_u4", inputs: 2, outputs: 2, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_2x2_cbit2_u4},
	{name: "mulNeonNoSHA3_3x1_cbit2_u4", inputs: 3, outputs: 1, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_3x1_cbit2_u4},
	{name: "mulNeonNoSHA3_3x2_cbit2_u4", inputs: 3, outputs: 2, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_3x2_cbit2_u4},
	{name: "mulNeonNoSHA3_3x3_cbit2_u2", inputs: 3, outputs: 3, bytes: 32, cbit: true, kernel: mulNeonNoSHA3_3x3_cbit2_u2},
	{name: "mulNeonNoSHA3_5x1_cbit2_u4", inputs: 5, outputs: 1, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_5x1_cbit2_u4},
	{name: "mulNeonNoSHA3_5x2_cbit2_u4", inputs: 5, outputs: 2, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_5x2_cbit2_u4},
	{name: "mulNeonNoSHA3_5x3_cbit2_u4", inputs: 5, outputs: 3, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_5x3_cbit2_u4},
	{name: "mulNeonNoSHA3_6x1_cbit2_u2", inputs: 6, outputs: 1, bytes: 32, cbit: true, kernel: mulNeonNoSHA3_6x1_cbit2_u2},
	{name: "mulNeonNoSHA3_6x2_cbit2_u4", inputs: 6, outputs: 2, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_6x2_cbit2_u4},
	{name: "mulNeonNoSHA3_7x1_cbit2_u4", inputs: 7, outputs: 1, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_7x1_cbit2_u4},
	{name: "mulNeonNoSHA3_11x1_cbit2_u4", inputs: 11, outputs: 1, bytes: 64, cbit: true, kernel: mulNeonNoSHA3_11x1_cbit2_u4},
	{name: "mulNeonNoSHA3_11x3_cbit2_u1", inputs: 11, outputs: 3, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_11x3_cbit2_u1},
	{name: "mulNeonNoSHA3_11x5_cbit2_u1", inputs: 11, outputs: 5, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_11x5_cbit2_u1},
	{name: "mulNeonNoSHA3_12x3_cbit2_u1", inputs: 12, outputs: 3, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_12x3_cbit2_u1},
	{name: "mulNeonNoSHA3_13x1_cbit2_u1", inputs: 13, outputs: 1, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_13x1_cbit2_u1},
	{name: "mulNeonNoSHA3_13x2_cbit2_u1", inputs: 13, outputs: 2, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_13x2_cbit2_u1},
	{name: "mulNeonNoSHA3_14x1_cbit2_u1", inputs: 14, outputs: 1, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_14x1_cbit2_u1},
	{name: "mulNeonNoSHA3_15x1_cbit2_u1", inputs: 15, outputs: 1, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_15x1_cbit2_u1},
	{name: "mulNeonNoSHA3_12x4_cbit_u1", inputs: 12, outputs: 4, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_12x4_cbit_u1},
	{name: "mulNeonNoSHA3_12x4_mlir_u1l", inputs: 12, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_12x4_mlir_u1l},
	{name: "mulNeonNoSHA3_12x3_mlir_u1l", inputs: 12, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_12x3_mlir_u1l,
		addKernel: mulNeonNoSHA3_12x3_mlir_u1l_xor},
	{name: "mulNeonNoSHA3_12x2_mlir_u1h", inputs: 12, outputs: 2, bytes: 16, kernel: mulNeonNoSHA3_12x2_mlir_u1h,
		addKernel: mulNeonNoSHA3_12x2_mlir_u1h_xor},
	{name: "mulNeonNoSHA3_12x1_mlir_u1h", inputs: 12, outputs: 1, bytes: 16, kernel: mulNeonNoSHA3_12x1_mlir_u1h,
		addKernel: mulNeonNoSHA3_12x1_mlir_u1h_xor},
	{name: "mulNeonNoSHA3_4x4_mlir_u2h", inputs: 4, outputs: 4, bytes: 32, kernel: mulNeonNoSHA3_4x4_mlir_u2h},
	{name: "mulNeonNoSHA3_5x4_mlir_u1h", inputs: 5, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_5x4_mlir_u1h},
	{name: "mulNeonNoSHA3_6x4_mlir_u1h", inputs: 6, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_6x4_mlir_u1h},
	{name: "mulNeonNoSHA3_7x4_mlir_u1h", inputs: 7, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_7x4_mlir_u1h},
	{name: "mulNeonNoSHA3_8x4_mlir_u1h", inputs: 8, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_8x4_mlir_u1h},
	{name: "mulNeonNoSHA3_9x4_mlir_u1l", inputs: 9, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_9x4_mlir_u1l},
	{name: "mulNeonNoSHA3_11x4_mlir_u2l", inputs: 11, outputs: 4, bytes: 32, kernel: mulNeonNoSHA3_11x4_mlir_u2l},
	{name: "mulNeonNoSHA3_2x2_mlir_u2l", inputs: 2, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_2x2_mlir_u2l},
	{name: "mulNeonNoSHA3_3x2_mlir_u2l", inputs: 3, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_3x2_mlir_u2l},
	{name: "mulNeonNoSHA3_11x2_mlir_u1h", inputs: 11, outputs: 2, bytes: 16, kernel: mulNeonNoSHA3_11x2_mlir_u1h},
	{name: "mulNeonNoSHA3_13x2_mlir_u2l", inputs: 13, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_13x2_mlir_u2l},
	{name: "mulNeonNoSHA3_14x2_cbit_u1", inputs: 14, outputs: 2, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_14x2_cbit_u1},
	{name: "mulNeonNoSHA3_14x2_mlir_u2l", inputs: 14, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_14x2_mlir_u2l},
	{name: "mulNeonNoSHA3_2x3_mlir_u1h", inputs: 2, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_2x3_mlir_u1h},
	{name: "mulNeonNoSHA3_3x3_mlir_u1h", inputs: 3, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_3x3_mlir_u1h},
	{name: "mulNeonNoSHA3_11x3_mlir_u1l", inputs: 11, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_11x3_mlir_u1l},
	{name: "mulNeonNoSHA3_13x3_cbit_u1", inputs: 13, outputs: 3, bytes: 16, cbit: true, kernel: mulNeonNoSHA3_13x3_cbit_u1},
	{name: "mulNeonNoSHA3_13x3_mlir_u1l", inputs: 13, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_13x3_mlir_u1l},
	{name: "mulNeonNoSHA3_14x3_mlir_u2l", inputs: 14, outputs: 3, bytes: 32, kernel: mulNeonNoSHA3_14x3_mlir_u2l},
	{name: "mulNeonNoSHA3_8x8_mlir_u1l", inputs: 8, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_8x8_mlir_u1l},
	{name: "mulNeonNoSHA3_4x1_mlir_u2l", inputs: 4, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_4x1_mlir_u2l},
	{name: "mulNeonNoSHA3_4x2_mlir_u2h", inputs: 4, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_4x2_mlir_u2h},
	{name: "mulNeonNoSHA3_4x3_mlir_u2h", inputs: 4, outputs: 3, bytes: 32, kernel: mulNeonNoSHA3_4x3_mlir_u2h},
	{name: "mulNeonNoSHA3_5x1_mlir_u2h", inputs: 5, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_5x1_mlir_u2h},
	{name: "mulNeonNoSHA3_5x2_mlir_u2h", inputs: 5, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_5x2_mlir_u2h},
	{name: "mulNeonNoSHA3_5x3_mlir_u2h", inputs: 5, outputs: 3, bytes: 32, kernel: mulNeonNoSHA3_5x3_mlir_u2h},
	{name: "mulNeonNoSHA3_6x1_mlir_u2h", inputs: 6, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_6x1_mlir_u2h},
	{name: "mulNeonNoSHA3_6x2_mlir_u2h", inputs: 6, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_6x2_mlir_u2h},
	{name: "mulNeonNoSHA3_6x3_mlir_u1h", inputs: 6, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_6x3_mlir_u1h},
	{name: "mulNeonNoSHA3_7x1_mlir_u2h", inputs: 7, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_7x1_mlir_u2h},
	{name: "mulNeonNoSHA3_7x2_mlir_u2h", inputs: 7, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_7x2_mlir_u2h},
	{name: "mulNeonNoSHA3_7x3_mlir_u1h", inputs: 7, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_7x3_mlir_u1h},
	{name: "mulNeonNoSHA3_8x1_mlir_u1h", inputs: 8, outputs: 1, bytes: 16, kernel: mulNeonNoSHA3_8x1_mlir_u1h},
	{name: "mulNeonNoSHA3_8x2_mlir_u1h", inputs: 8, outputs: 2, bytes: 16, kernel: mulNeonNoSHA3_8x2_mlir_u1h},
	{name: "mulNeonNoSHA3_8x3_mlir_u1h", inputs: 8, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_8x3_mlir_u1h},
	{name: "mulNeonNoSHA3_9x1_mlir_u2h", inputs: 9, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_9x1_mlir_u2h},
	{name: "mulNeonNoSHA3_9x2_mlir_u2h", inputs: 9, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_9x2_mlir_u2h},
	{name: "mulNeonNoSHA3_9x3_mlir_u1h", inputs: 9, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_9x3_mlir_u1h},
	{name: "mulNeonNoSHA3_10x1_mlir_u2h", inputs: 10, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_10x1_mlir_u2h},
	{name: "mulNeonNoSHA3_10x2_mlir_u2h", inputs: 10, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_10x2_mlir_u2h},
	{name: "mulNeonNoSHA3_10x3_mlir_u1h", inputs: 10, outputs: 3, bytes: 16, kernel: mulNeonNoSHA3_10x3_mlir_u1h},
	{name: "mulNeonNoSHA3_11x1_mlir_u1h", inputs: 11, outputs: 1, bytes: 16, kernel: mulNeonNoSHA3_11x1_mlir_u1h},
	{name: "mulNeonNoSHA3_2x1_mlir_u2l", inputs: 2, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_2x1_mlir_u2l},
	{name: "mulNeonNoSHA3_3x1_mlir_u2l", inputs: 3, outputs: 1, bytes: 32, kernel: mulNeonNoSHA3_3x1_mlir_u2l},
	{name: "mulNeonNoSHA3_1x2_mlir_u2l", inputs: 1, outputs: 2, bytes: 32, kernel: mulNeonNoSHA3_1x2_mlir_u2l},
	{name: "mulNeonNoSHA3_1x3_mlir_u2l", inputs: 1, outputs: 3, bytes: 32, kernel: mulNeonNoSHA3_1x3_mlir_u2l},
	{name: "mulNeonNoSHA3_1x4_mlir_u2h", inputs: 1, outputs: 4, bytes: 32, kernel: mulNeonNoSHA3_1x4_mlir_u2h},
	{name: "mulNeonNoSHA3_2x4_mlir_u2l", inputs: 2, outputs: 4, bytes: 32, kernel: mulNeonNoSHA3_2x4_mlir_u2l},
	{name: "mulNeonNoSHA3_3x4_mlir_u2l", inputs: 3, outputs: 4, bytes: 32, kernel: mulNeonNoSHA3_3x4_mlir_u2l},
	{name: "mulNeonNoSHA3_10x4_mlir_u1l", inputs: 10, outputs: 4, bytes: 16, kernel: mulNeonNoSHA3_10x4_mlir_u1l},
	{name: "mulNeonNoSHA3_1x5_mlir_u2h", inputs: 1, outputs: 5, bytes: 32, kernel: mulNeonNoSHA3_1x5_mlir_u2h},
	{name: "mulNeonNoSHA3_2x5_mlir_u2l", inputs: 2, outputs: 5, bytes: 32, kernel: mulNeonNoSHA3_2x5_mlir_u2l},
	{name: "mulNeonNoSHA3_3x5_mlir_u2l", inputs: 3, outputs: 5, bytes: 32, kernel: mulNeonNoSHA3_3x5_mlir_u2l},
	{name: "mulNeonNoSHA3_4x5_mlir_u1h", inputs: 4, outputs: 5, bytes: 16, kernel: mulNeonNoSHA3_4x5_mlir_u1h},
	{name: "mulNeonNoSHA3_5x5_mlir_u1h", inputs: 5, outputs: 5, bytes: 16, kernel: mulNeonNoSHA3_5x5_mlir_u1h},
	{name: "mulNeonNoSHA3_6x5_mlir_u1h", inputs: 6, outputs: 5, bytes: 16, kernel: mulNeonNoSHA3_6x5_mlir_u1h},
	{name: "mulNeonNoSHA3_7x5_mlir_u1l", inputs: 7, outputs: 5, bytes: 16, kernel: mulNeonNoSHA3_7x5_mlir_u1l},
	{name: "mulNeonNoSHA3_8x5_mlir_u1l", inputs: 8, outputs: 5, bytes: 16, kernel: mulNeonNoSHA3_8x5_mlir_u1l},
	{name: "mulNeonNoSHA3_9x5_mlir_u1l", inputs: 9, outputs: 5, bytes: 16, kernel: mulNeonNoSHA3_9x5_mlir_u1l},
	{name: "mulNeonNoSHA3_10x5_mlir_u1l", inputs: 10, outputs: 5, bytes: 16, kernel: mulNeonNoSHA3_10x5_mlir_u1l},
	{name: "mulNeonNoSHA3_1x6_mlir_u2h", inputs: 1, outputs: 6, bytes: 32, kernel: mulNeonNoSHA3_1x6_mlir_u2h},
	{name: "mulNeonNoSHA3_2x6_mlir_u2h", inputs: 2, outputs: 6, bytes: 32, kernel: mulNeonNoSHA3_2x6_mlir_u2h},
	{name: "mulNeonNoSHA3_3x6_mlir_u2l", inputs: 3, outputs: 6, bytes: 32, kernel: mulNeonNoSHA3_3x6_mlir_u2l},
	{name: "mulNeonNoSHA3_4x6_mlir_u1h", inputs: 4, outputs: 6, bytes: 16, kernel: mulNeonNoSHA3_4x6_mlir_u1h},
	{name: "mulNeonNoSHA3_5x6_mlir_u1h", inputs: 5, outputs: 6, bytes: 16, kernel: mulNeonNoSHA3_5x6_mlir_u1h},
	{name: "mulNeonNoSHA3_6x6_mlir_u1l", inputs: 6, outputs: 6, bytes: 16, kernel: mulNeonNoSHA3_6x6_mlir_u1l},
	{name: "mulNeonNoSHA3_7x6_mlir_u1l", inputs: 7, outputs: 6, bytes: 16, kernel: mulNeonNoSHA3_7x6_mlir_u1l},
	{name: "mulNeonNoSHA3_8x6_mlir_u1l", inputs: 8, outputs: 6, bytes: 16, kernel: mulNeonNoSHA3_8x6_mlir_u1l},
	{name: "mulNeonNoSHA3_9x6_mlir_u1l", inputs: 9, outputs: 6, bytes: 16, kernel: mulNeonNoSHA3_9x6_mlir_u1l},
	{name: "mulNeonNoSHA3_10x6_mlir_u1l", inputs: 10, outputs: 6, bytes: 16, kernel: mulNeonNoSHA3_10x6_mlir_u1l},
	{name: "mulNeonNoSHA3_1x7_mlir_u2h", inputs: 1, outputs: 7, bytes: 32, kernel: mulNeonNoSHA3_1x7_mlir_u2h},
	{name: "mulNeonNoSHA3_2x7_mlir_u2l", inputs: 2, outputs: 7, bytes: 32, kernel: mulNeonNoSHA3_2x7_mlir_u2l},
	{name: "mulNeonNoSHA3_3x7_mlir_u1h", inputs: 3, outputs: 7, bytes: 16, kernel: mulNeonNoSHA3_3x7_mlir_u1h},
	{name: "mulNeonNoSHA3_4x7_mlir_u1l", inputs: 4, outputs: 7, bytes: 16, kernel: mulNeonNoSHA3_4x7_mlir_u1l},
	{name: "mulNeonNoSHA3_5x7_mlir_u1l", inputs: 5, outputs: 7, bytes: 16, kernel: mulNeonNoSHA3_5x7_mlir_u1l},
	{name: "mulNeonNoSHA3_6x7_mlir_u1l", inputs: 6, outputs: 7, bytes: 16, kernel: mulNeonNoSHA3_6x7_mlir_u1l},
	{name: "mulNeonNoSHA3_7x7_mlir_u1l", inputs: 7, outputs: 7, bytes: 16, kernel: mulNeonNoSHA3_7x7_mlir_u1l},
	{name: "mulNeonNoSHA3_8x7_mlir_u1l", inputs: 8, outputs: 7, bytes: 16, kernel: mulNeonNoSHA3_8x7_mlir_u1l},
	{name: "mulNeonNoSHA3_9x7_mlir_u1l", inputs: 9, outputs: 7, bytes: 16, kernel: mulNeonNoSHA3_9x7_mlir_u1l},
	{name: "mulNeonNoSHA3_10x7_mlir_u1l", inputs: 10, outputs: 7, bytes: 16, kernel: mulNeonNoSHA3_10x7_mlir_u1l},
	{name: "mulNeonNoSHA3_1x8_mlir_u4h", inputs: 1, outputs: 8, bytes: 64, kernel: mulNeonNoSHA3_1x8_mlir_u4h},
	{name: "mulNeonNoSHA3_2x8_mlir_u1l", inputs: 2, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_2x8_mlir_u1l},
	{name: "mulNeonNoSHA3_3x8_mlir_u1l", inputs: 3, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_3x8_mlir_u1l},
	{name: "mulNeonNoSHA3_4x8_mlir_u1l", inputs: 4, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_4x8_mlir_u1l},
	{name: "mulNeonNoSHA3_5x8_mlir_u1l", inputs: 5, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_5x8_mlir_u1l},
	{name: "mulNeonNoSHA3_6x8_mlir_u1l", inputs: 6, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_6x8_mlir_u1l},
	{name: "mulNeonNoSHA3_7x8_mlir_u1l", inputs: 7, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_7x8_mlir_u1l},
	{name: "mulNeonNoSHA3_9x8_mlir_u1l", inputs: 9, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_9x8_mlir_u1l},
	{name: "mulNeonNoSHA3_10x8_mlir_u1l", inputs: 10, outputs: 8, bytes: 16, kernel: mulNeonNoSHA3_10x8_mlir_u1l},
	{name: "mulNeonNoSHA3_1x9_mlir_u2h", inputs: 1, outputs: 9, bytes: 32, kernel: mulNeonNoSHA3_1x9_mlir_u2h},
	{name: "mulNeonNoSHA3_2x9_mlir_u2l", inputs: 2, outputs: 9, bytes: 32, kernel: mulNeonNoSHA3_2x9_mlir_u2l},
	{name: "mulNeonNoSHA3_3x9_mlir_u1l", inputs: 3, outputs: 9, bytes: 16, kernel: mulNeonNoSHA3_3x9_mlir_u1l},
	{name: "mulNeonNoSHA3_4x9_mlir_u1l", inputs: 4, outputs: 9, bytes: 16, kernel: mulNeonNoSHA3_4x9_mlir_u1l},
	{name: "mulNeonNoSHA3_5x9_mlir_u1l", inputs: 5, outputs: 9, bytes: 16, kernel: mulNeonNoSHA3_5x9_mlir_u1l},
	{name: "mulNeonNoSHA3_6x9_mlir_u1l", inputs: 6, outputs: 9, bytes: 16, kernel: mulNeonNoSHA3_6x9_mlir_u1l},
	{name: "mulNeonNoSHA3_7x9_mlir_u1l", inputs: 7, outputs: 9, bytes: 16, kernel: mulNeonNoSHA3_7x9_mlir_u1l},
	{name: "mulNeonNoSHA3_8x9_mlir_u1l", inputs: 8, outputs: 9, bytes: 16, kernel: mulNeonNoSHA3_8x9_mlir_u1l},
	{name: "mulNeonNoSHA3_9x9_mlir_u1l", inputs: 9, outputs: 9, bytes: 16, kernel: mulNeonNoSHA3_9x9_mlir_u1l},
	{name: "mulNeonNoSHA3_10x9_mlir_u1l", inputs: 10, outputs: 9, bytes: 16, kernel: mulNeonNoSHA3_10x9_mlir_u1l},
	{name: "mulNeonNoSHA3_1x10_mlir_u2l", inputs: 1, outputs: 10, bytes: 32, kernel: mulNeonNoSHA3_1x10_mlir_u2l},
	{name: "mulNeonNoSHA3_2x10_mlir_u2l", inputs: 2, outputs: 10, bytes: 32, kernel: mulNeonNoSHA3_2x10_mlir_u2l},
	{name: "mulNeonNoSHA3_3x10_mlir_u1l", inputs: 3, outputs: 10, bytes: 16, kernel: mulNeonNoSHA3_3x10_mlir_u1l},
	{name: "mulNeonNoSHA3_4x10_mlir_u1l", inputs: 4, outputs: 10, bytes: 16, kernel: mulNeonNoSHA3_4x10_mlir_u1l},
	{name: "mulNeonNoSHA3_5x10_mlir_u1l", inputs: 5, outputs: 10, bytes: 16, kernel: mulNeonNoSHA3_5x10_mlir_u1l},
	{name: "mulNeonNoSHA3_6x10_mlir_u1l", inputs: 6, outputs: 10, bytes: 16, kernel: mulNeonNoSHA3_6x10_mlir_u1l},
	{name: "mulNeonNoSHA3_7x10_mlir_u1l", inputs: 7, outputs: 10, bytes: 16, kernel: mulNeonNoSHA3_7x10_mlir_u1l},
	{name: "mulNeonNoSHA3_8x10_mlir_u1l", inputs: 8, outputs: 10, bytes: 16, kernel: mulNeonNoSHA3_8x10_mlir_u1l},
	{name: "mulNeonNoSHA3_9x10_mlir_u1l", inputs: 9, outputs: 10, bytes: 16, kernel: mulNeonNoSHA3_9x10_mlir_u1l},
	{name: "mulNeonNoSHA3_10x10_mlir_u1l", inputs: 10, outputs: 10, bytes: 16, kernel: mulNeonNoSHA3_10x10_mlir_u1l},
}

// gf256Dispatches lists the two dispatch tables of arm64 in the order of preference: an encoder runs the
// first of them whose features the CPU has, so the tables never compete. The table whose kernels hold the
// ternary XOR of the SHA3 extension comes first, because one eor3 folds what two plain XORs fold and the
// block loop of a kernel of that shape is short of the instructions the second XOR would cost.
//
// The isa field of a table names the instruction sets its kernels are built with, as the instruction set
// options of the package name them. The readiness of a table asks the CPU for those same sets, so an
// option only ever takes a table away from an encoder and never hands one out. The two tables differ in
// the ternary XOR of the SHA3 extension, which no option names and which the CPU therefore decides.
var gf256Dispatches = [2]gf256Dispatch{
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
// starts, which [New] caps the goroutine count of a codec with; see kernelSpread.
const gf256TableGoroutines = 16

// The dispatch table a test pins the choice of New to, so that one machine reaches both tables. The
// test is responsible for pinning a table the CPU of the machine can run, which the ready function of the
// table reports. gf256PinAuto leaves the choice to the order of preference above.
const (
	gf256PinNeon = iota + 1
	gf256PinNoSHA3
)

// gf256Pinned is the pinned dispatch table of this run of the package. It is written by a test before
// it builds an encoder and read by every New, so it holds no state a coding call depends on.
var gf256Pinned = gf256PinAuto

// gf256PinFirst is the pin of the first table of the architecture, the one that gf256Dispatches holds
// at index zero. A pin counts the tables from this constant, so a pin converts to an index of that
// array by subtracting this constant.
const gf256PinFirst = gf256PinNeon

// gf256DispatchOfPin answers the dispatch table that pin names. The pins follow the order of
// gf256Dispatches. A caller names a table by its pin and needs no index into that array.
func gf256DispatchOfPin(pin int) *gf256Dispatch {
	return &gf256Dispatches[pin-gf256PinFirst]
}

// gf256Argument builds the coefficient argument that the kernel of a table row reads: the nibble blocks
// of the vector length the table names. A coefficient-bit row holds its coefficients inside itself and
// has no argument.
func gf256Argument(d *gf256Dispatch, r *gf256Row, rows matrix) []gf256Matrix {
	if r.cbit {
		return nil
	}
	return genNeonMatrix(rows, r.inputs, 0, r.outputs, d.nibble,
		make([]gf256Matrix, r.inputs*r.outputs*gf256Block))
}

// genNeonMatrix fills matrix with the coefficient argument of the table kernels of the NEON targets: the
// pair of nibble tables of the coefficient of inputs[j] in outputs[i] sits in the block of 64 bytes that
// begins at byte 64*(j*outputs+i), in the layout gf256NibbleBlock describes.
//
// rows holds one coefficient row per output, add is the input where the coefficients of the call start,
// and vectorLen is the vector length of the target, which is 32 for NEON. The caller gives room for
// inputs times outputs blocks.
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

// gf256GroupArgument builds the coefficient argument one group of a grouped coding reads: the blocks of
// the coefficients of the inputs from inFrom on and of the outputs from outFrom on. rows holds one
// coefficient row per output of the shape, as the coding matrix holds them, so the argument of a group
// of outputs starts at the row of its first output.
func gf256GroupArgument(d *gf256Dispatch, rows matrix, inputs, inFrom, outputs, outFrom int) []gf256Matrix {
	return genNeonMatrix(rows[outFrom:], inputs, inFrom, outputs, d.nibble,
		make([]gf256Matrix, inputs*outputs*gf256Block))
}
