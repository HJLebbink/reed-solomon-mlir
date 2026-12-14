//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

import "encoding/binary"

// The dispatch tables of the GF(2^8) matrix kernels that the MLIR lowering writes for amd64: one for
// AVX-512 with GFNI, one for GFNI on the 256-bit registers, one for AVX-512 without any GFNI and one
// for AVX2. A developer writes the rows by hand; the lowering does not read them. The types they fill,
// the kernel that runs a row and the choice of the row are in galois_gf256_dispatch.go.
//
// Each row names the setting of its shape that measured fastest on an i9-11900K at the shard sizes a
// storage server uses, which is 4096 bytes and 87360 bytes. A shape whose generated kernels stayed
// below that bar has no row, and a call of that shape runs the portable kernel.
//
// The rows of a table stand in the order of preference, so the coefficient-bit row of a shape comes
// before the table row of the same shape. The kernels of a row write the outputs and never read them,
// because every coding call of this package clears them.

// gf256Matrix is one element of the coefficient argument a kernel of these tables reads: the GFNI word
// of a coefficient, or, for a kernel of the AVX2 target, one word of the 64-byte block of nibble tables
// that genCodeGenMatrix writes.
type gf256Matrix = uint64

// gf256MatrixBytes is the size of one element of the coefficient argument, in bytes.
const gf256MatrixBytes = 8

// gf256Gfni512Rows are the rows of the AVX-512 GFNI table, whose kernels are built for Sapphire
// Rapids, so they may use any of AVX-512 F, BW, DQ and VL with GFNI. The widest iteration of a row
// covers the bytes of a call in one pass over the shape, where the code of the package needs two
// kernels of ten inputs each for a shape wider than ten inputs.
var gf256Gfni512Rows = []gf256Row{
	{name: "mulGFNI_4x4_64_mlir_u1h", inputs: 4, outputs: 4, bytes: 64, kernel: mulGFNI_4x4_64_mlir_u1h,
		tail: mulGFNI_4x4_64_tail_h},
	{name: "mulGFNI_7x4_64_cbit_u2", inputs: 7, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_7x4_64_cbit_u2},
	{name: "mulGFNI_7x4_64_mlir_u2h", inputs: 7, outputs: 4, bytes: 128, kernel: mulGFNI_7x4_64_mlir_u2h},
	{name: "mulGFNI_9x4_64_cbit_u2", inputs: 9, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_9x4_64_cbit_u2},
	{name: "mulGFNI_9x4_64_mlir_u2h", inputs: 9, outputs: 4, bytes: 128, kernel: mulGFNI_9x4_64_mlir_u2h},
	{name: "mulGFNI_10x4_64_cbit_u2", inputs: 10, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_10x4_64_cbit_u2},
	{name: "mulGFNI_10x4_64_mlir_u2l", inputs: 10, outputs: 4, bytes: 128, kernel: mulGFNI_10x4_64_mlir_u2l},
	{name: "mulGFNI_11x4_64_cbit_u2", inputs: 11, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_11x4_64_cbit_u2,
		tail: mulGFNI_11x4_64_cbit_tail},
	{name: "mulGFNI_11x4_64_mlir_u2l", inputs: 11, outputs: 4, bytes: 128, kernel: mulGFNI_11x4_64_mlir_u2l,
		tail: mulGFNI_11x4_64_tail_l},
	{name: "mulGFNI_12x4_64_cbit145_u2", inputs: 12, outputs: 4, bytes: 128, cbit: true, kernel: mulGFNI_12x4_64_cbit145_u2,
		tail: mulGFNI_12x4_64_cbit145_tail},
	{name: "mulGFNI_12x4_64_mlir_u2l", inputs: 12, outputs: 4, bytes: 128, kernel: mulGFNI_12x4_64_mlir_u2l,
		tail: mulGFNI_12x4_64_tail_l},
	{name: "mulGFNI_12x3_64_mlir_u2l", inputs: 12, outputs: 3, bytes: 128, kernel: mulGFNI_12x3_64_mlir_u2l,
		addKernel: mulGFNI_12x3_64_mlir_u2l_xor},
	{name: "mulGFNI_12x2_64_mlir_u2h", inputs: 12, outputs: 2, bytes: 128, kernel: mulGFNI_12x2_64_mlir_u2h,
		addKernel: mulGFNI_12x2_64_mlir_u2h_xor},
	{name: "mulGFNI_12x1_64_mlir_u2h", inputs: 12, outputs: 1, bytes: 128, kernel: mulGFNI_12x1_64_mlir_u2h,
		addKernel: mulGFNI_12x1_64_mlir_u2h_xor},
	// The wide sets of one, two and three parity shards, which a rebuild of a server of more than ten
	// data shards codes in one call, where the code of the package spends two kernels of ten inputs on
	// them.
	{name: "mulGFNI_14x2_64_cbit_u2", inputs: 14, outputs: 2, bytes: 128, cbit: true, kernel: mulGFNI_14x2_64_cbit_u2},
	// The rebuild of two shards of a set of fourteen, which the shape covers in one call. The row runs
	// beside the coefficient-bit row above it: that one holds the parity of the default matrix inside
	// itself and answers the encoder, this one answers the matrices a rebuild carries. A coding that
	// keeps what its outputs hold has no build of the row to run and goes to the grouped pairs.
	{name: "mulGFNI_14x2_64_mlir_u2h", inputs: 14, outputs: 2, bytes: 128, kernel: mulGFNI_14x2_64_mlir_u2h},
	{name: "mulGFNI_11x2_64_mlir_u2h", inputs: 11, outputs: 2, bytes: 128, kernel: mulGFNI_11x2_64_mlir_u2h},
	{name: "mulGFNI_11x3_64_mlir_u2l", inputs: 11, outputs: 3, bytes: 128, kernel: mulGFNI_11x3_64_mlir_u2l},
	{name: "mulGFNI_13x3_64_mlir_u2h", inputs: 13, outputs: 3, bytes: 128, kernel: mulGFNI_13x3_64_mlir_u2h},
	// The rebuild of five shards of a set of eleven, in one call where the grid of ten inputs needs two
	// grouped calls. The row is the build of the Zen 4 schedule, the build the search of the block
	// measured fastest of the two at the shard that a block of 1 MiB gives eleven inputs; see
	// MODELS_GFNI512 in the lowering.
	{name: "mulGFNI_11x5_64_mlir_u2l_znver4", inputs: 11, outputs: 5, bytes: 128,
		kernel: mulGFNI_11x5_64_mlir_u2l_znver4},
	{name: "mulGFNI_11x1_64_mlir_u2h", inputs: 11, outputs: 1, bytes: 128, kernel: mulGFNI_11x1_64_mlir_u2h},
	// The square and the wide sets of up to ten inputs.
	{name: "mulGFNI_2x2_64_mlir_u1h", inputs: 2, outputs: 2, bytes: 64, kernel: mulGFNI_2x2_64_mlir_u1h},
	{name: "mulGFNI_3x3_64_mlir_u1h", inputs: 3, outputs: 3, bytes: 64, kernel: mulGFNI_3x3_64_mlir_u1h},
	{name: "mulGFNI_4x2_64_mlir_u2l", inputs: 4, outputs: 2, bytes: 128, kernel: mulGFNI_4x2_64_mlir_u2l},
	{name: "mulGFNI_5x5_64_mlir_u2h", inputs: 5, outputs: 5, bytes: 128, kernel: mulGFNI_5x5_64_mlir_u2h},
	{name: "mulGFNI_7x3_64_mlir_u2l", inputs: 7, outputs: 3, bytes: 128, kernel: mulGFNI_7x3_64_mlir_u2l},
	{name: "mulGFNI_8x8_64_mlir_u2l", inputs: 8, outputs: 8, bytes: 128, kernel: mulGFNI_8x8_64_mlir_u2l},
	{name: "mulGFNI_9x1_64_mlir_u1h", inputs: 9, outputs: 1, bytes: 64, kernel: mulGFNI_9x1_64_mlir_u1h},
	{name: "mulGFNI_10x6_64_mlir_u2l", inputs: 10, outputs: 6, bytes: 128, kernel: mulGFNI_10x6_64_mlir_u2l},
	{name: "mulGFNI_10x10_64_mlir_u2l", inputs: 10, outputs: 10, bytes: 128, kernel: mulGFNI_10x10_64_mlir_u2l},
	// The narrow sets: the encode of one to ten data shards with one to ten parity shards, and the
	// rebuild of three or four shards.
	{name: "mulGFNI_2x1_64_mlir_u2l", inputs: 2, outputs: 1, bytes: 128, kernel: mulGFNI_2x1_64_mlir_u2l},
	{name: "mulGFNI_3x1_64_mlir_u2l", inputs: 3, outputs: 1, bytes: 128, kernel: mulGFNI_3x1_64_mlir_u2l},
	{name: "mulGFNI_4x1_64_mlir_u1h", inputs: 4, outputs: 1, bytes: 64, kernel: mulGFNI_4x1_64_mlir_u1h},
	{name: "mulGFNI_6x1_64_mlir_u1h", inputs: 6, outputs: 1, bytes: 64, kernel: mulGFNI_6x1_64_mlir_u1h},
	{name: "mulGFNI_7x1_64_mlir_u1h", inputs: 7, outputs: 1, bytes: 64, kernel: mulGFNI_7x1_64_mlir_u1h},
	{name: "mulGFNI_8x1_64_mlir_u1h", inputs: 8, outputs: 1, bytes: 64, kernel: mulGFNI_8x1_64_mlir_u1h},
	{name: "mulGFNI_10x1_64_mlir_u1h", inputs: 10, outputs: 1, bytes: 64, kernel: mulGFNI_10x1_64_mlir_u1h},
	{name: "mulGFNI_1x2_64_mlir_u2l", inputs: 1, outputs: 2, bytes: 128, kernel: mulGFNI_1x2_64_mlir_u2l},
	{name: "mulGFNI_3x2_64_mlir_u2l", inputs: 3, outputs: 2, bytes: 128, kernel: mulGFNI_3x2_64_mlir_u2l},
	{name: "mulGFNI_5x2_64_mlir_u2l", inputs: 5, outputs: 2, bytes: 128, kernel: mulGFNI_5x2_64_mlir_u2l},
	{name: "mulGFNI_6x2_64_mlir_u2l", inputs: 6, outputs: 2, bytes: 128, kernel: mulGFNI_6x2_64_mlir_u2l},
	{name: "mulGFNI_7x2_64_mlir_u1h", inputs: 7, outputs: 2, bytes: 64, kernel: mulGFNI_7x2_64_mlir_u1h},
	{name: "mulGFNI_8x2_64_mlir_u1h", inputs: 8, outputs: 2, bytes: 64, kernel: mulGFNI_8x2_64_mlir_u1h},
	{name: "mulGFNI_9x2_64_mlir_u2l", inputs: 9, outputs: 2, bytes: 128, kernel: mulGFNI_9x2_64_mlir_u2l},
	{name: "mulGFNI_10x2_64_mlir_u2l", inputs: 10, outputs: 2, bytes: 128, kernel: mulGFNI_10x2_64_mlir_u2l},
	{name: "mulGFNI_1x3_64_mlir_u1h", inputs: 1, outputs: 3, bytes: 64, kernel: mulGFNI_1x3_64_mlir_u1h},
	{name: "mulGFNI_4x3_64_mlir_u2l", inputs: 4, outputs: 3, bytes: 128, kernel: mulGFNI_4x3_64_mlir_u2l},
	{name: "mulGFNI_6x3_64_mlir_u2l", inputs: 6, outputs: 3, bytes: 128, kernel: mulGFNI_6x3_64_mlir_u2l},
	{name: "mulGFNI_8x3_64_mlir_u2l", inputs: 8, outputs: 3, bytes: 128, kernel: mulGFNI_8x3_64_mlir_u2l},
	{name: "mulGFNI_9x3_64_mlir_u1h", inputs: 9, outputs: 3, bytes: 64, kernel: mulGFNI_9x3_64_mlir_u1h},
	{name: "mulGFNI_10x3_64_mlir_u2l", inputs: 10, outputs: 3, bytes: 128, kernel: mulGFNI_10x3_64_mlir_u2l},
	{name: "mulGFNI_1x4_64_mlir_u1h", inputs: 1, outputs: 4, bytes: 64, kernel: mulGFNI_1x4_64_mlir_u1h},
	{name: "mulGFNI_2x4_64_mlir_u1l", inputs: 2, outputs: 4, bytes: 64, kernel: mulGFNI_2x4_64_mlir_u1l},
	{name: "mulGFNI_3x4_64_mlir_u2l", inputs: 3, outputs: 4, bytes: 128, kernel: mulGFNI_3x4_64_mlir_u2l},
	{name: "mulGFNI_5x4_64_mlir_u2l", inputs: 5, outputs: 4, bytes: 128, kernel: mulGFNI_5x4_64_mlir_u2l},
	{name: "mulGFNI_6x4_64_mlir_u2l", inputs: 6, outputs: 4, bytes: 128, kernel: mulGFNI_6x4_64_mlir_u2l},
	{name: "mulGFNI_8x4_64_mlir_u2h", inputs: 8, outputs: 4, bytes: 128, kernel: mulGFNI_8x4_64_mlir_u2h},
	{name: "mulGFNI_3x5_64_mlir_u1h", inputs: 3, outputs: 5, bytes: 64, kernel: mulGFNI_3x5_64_mlir_u1h},
	{name: "mulGFNI_4x5_64_mlir_u2l", inputs: 4, outputs: 5, bytes: 128, kernel: mulGFNI_4x5_64_mlir_u2l},
	{name: "mulGFNI_6x5_64_mlir_u2l", inputs: 6, outputs: 5, bytes: 128, kernel: mulGFNI_6x5_64_mlir_u2l},
	{name: "mulGFNI_7x5_64_mlir_u2l", inputs: 7, outputs: 5, bytes: 128, kernel: mulGFNI_7x5_64_mlir_u2l},
	{name: "mulGFNI_8x5_64_mlir_u2l", inputs: 8, outputs: 5, bytes: 128, kernel: mulGFNI_8x5_64_mlir_u2l},
	{name: "mulGFNI_9x5_64_mlir_u2l", inputs: 9, outputs: 5, bytes: 128, kernel: mulGFNI_9x5_64_mlir_u2l},
	// The rebuild of five shards of a set of ten. The row reads its coefficients before the block loop,
	// which is the setting the search of the block measured fastest at the shard that a block of 1 MiB
	// gives ten inputs; see KNOBS_GFNI512 in the lowering.
	{name: "mulGFNI_10x5_64_mlir_u2h", inputs: 10, outputs: 5, bytes: 128, kernel: mulGFNI_10x5_64_mlir_u2h},
	{name: "mulGFNI_1x9_64_mlir_u1h", inputs: 1, outputs: 9, bytes: 64, kernel: mulGFNI_1x9_64_mlir_u1h},
	{name: "mulGFNI_1x10_64_mlir_u1h", inputs: 1, outputs: 10, bytes: 64, kernel: mulGFNI_1x10_64_mlir_u1h},
	{name: "mulGFNI_2x6_64_mlir_u1h", inputs: 2, outputs: 6, bytes: 64, kernel: mulGFNI_2x6_64_mlir_u1h},
	{name: "mulGFNI_2x8_64_mlir_u2l", inputs: 2, outputs: 8, bytes: 128, kernel: mulGFNI_2x8_64_mlir_u2l},
	{name: "mulGFNI_2x9_64_mlir_u2l", inputs: 2, outputs: 9, bytes: 128, kernel: mulGFNI_2x9_64_mlir_u2l},
	{name: "mulGFNI_2x10_64_mlir_u1h", inputs: 2, outputs: 10, bytes: 64, kernel: mulGFNI_2x10_64_mlir_u1h},
	{name: "mulGFNI_3x6_64_mlir_u1h", inputs: 3, outputs: 6, bytes: 64, kernel: mulGFNI_3x6_64_mlir_u1h},
	{name: "mulGFNI_4x6_64_mlir_u2l", inputs: 4, outputs: 6, bytes: 128, kernel: mulGFNI_4x6_64_mlir_u2l},
	{name: "mulGFNI_4x7_64_mlir_u2l", inputs: 4, outputs: 7, bytes: 128, kernel: mulGFNI_4x7_64_mlir_u2l},
	{name: "mulGFNI_4x8_64_mlir_u2l", inputs: 4, outputs: 8, bytes: 128, kernel: mulGFNI_4x8_64_mlir_u2l},
	{name: "mulGFNI_5x6_64_mlir_u2l", inputs: 5, outputs: 6, bytes: 128, kernel: mulGFNI_5x6_64_mlir_u2l},
	{name: "mulGFNI_5x7_64_mlir_u2l", inputs: 5, outputs: 7, bytes: 128, kernel: mulGFNI_5x7_64_mlir_u2l},
	{name: "mulGFNI_5x8_64_mlir_u2l", inputs: 5, outputs: 8, bytes: 128, kernel: mulGFNI_5x8_64_mlir_u2l},
	{name: "mulGFNI_6x6_64_mlir_u2l", inputs: 6, outputs: 6, bytes: 128, kernel: mulGFNI_6x6_64_mlir_u2l},
	{name: "mulGFNI_6x7_64_mlir_u2l", inputs: 6, outputs: 7, bytes: 128, kernel: mulGFNI_6x7_64_mlir_u2l},
	{name: "mulGFNI_6x8_64_mlir_u2l", inputs: 6, outputs: 8, bytes: 128, kernel: mulGFNI_6x8_64_mlir_u2l},
	{name: "mulGFNI_7x6_64_mlir_u2l", inputs: 7, outputs: 6, bytes: 128, kernel: mulGFNI_7x6_64_mlir_u2l},
	{name: "mulGFNI_7x7_64_mlir_u2l", inputs: 7, outputs: 7, bytes: 128, kernel: mulGFNI_7x7_64_mlir_u2l},
	{name: "mulGFNI_8x6_64_mlir_u2l", inputs: 8, outputs: 6, bytes: 128, kernel: mulGFNI_8x6_64_mlir_u2l},
	{name: "mulGFNI_8x7_64_mlir_u2l", inputs: 8, outputs: 7, bytes: 128, kernel: mulGFNI_8x7_64_mlir_u2l},
	{name: "mulGFNI_8x9_64_mlir_u2l", inputs: 8, outputs: 9, bytes: 128, kernel: mulGFNI_8x9_64_mlir_u2l},
	{name: "mulGFNI_8x10_64_mlir_u2l", inputs: 8, outputs: 10, bytes: 128, kernel: mulGFNI_8x10_64_mlir_u2l},
	{name: "mulGFNI_9x6_64_mlir_u2l", inputs: 9, outputs: 6, bytes: 128, kernel: mulGFNI_9x6_64_mlir_u2l},
	// The rebuild of seven shards of a set of nine. The row is the build of the Zen 4 schedule, the build
	// the search of the block measured fastest of the two at the shard that a block of 1 MiB gives nine
	// inputs; see MODELS_GFNI512 in the lowering.
	{name: "mulGFNI_9x7_64_mlir_u2l_znver4", inputs: 9, outputs: 7, bytes: 128,
		kernel: mulGFNI_9x7_64_mlir_u2l_znver4},
	{name: "mulGFNI_10x7_64_mlir_u2l", inputs: 10, outputs: 7, bytes: 128, kernel: mulGFNI_10x7_64_mlir_u2l},
	{name: "mulGFNI_10x8_64_mlir_u2l", inputs: 10, outputs: 8, bytes: 128, kernel: mulGFNI_10x8_64_mlir_u2l},
	{name: "mulGFNI_10x9_64_mlir_u2l", inputs: 10, outputs: 9, bytes: 128, kernel: mulGFNI_10x9_64_mlir_u2l},
}

// gf256Gfni256Rows are the rows of the table of the encoders whose widest instruction set is GFNI on
// the 256-bit registers, which is what the CPUs of that family with no AVX-512 have. The affine
// transform of a GFNI kernel is one instruction where the target without GFNI spends an add, a mask
// and a masked XOR on the same multiply.
//
// The rows of 10 and 12 inputs hold two data vectors per input, where the widest kernel the lowering
// has holds four: with four, the kernel of 10 inputs wants 40 coefficient operands and 40 data vectors
// in the 16 vector registers of the target, and measures below the one of two.
//
// A shape wider than the grid has no pair of the grid to fall back on, so the row of one carries the
// build that binary XORs into its outputs itself where the lowering generated that build for the shape:
// 12x1 and 12x3 of this table. A row without it leaves a coding that keeps what its outputs hold to the
// groups of pairs, which is how 11x4 runs such a coding; its row answers the codings that may overwrite.
var gf256Gfni256Rows = []gf256Row{
	{name: "mulGFNI256_4x4_32_mlir_u1l", inputs: 4, outputs: 4, bytes: 32, kernel: mulGFNI256_4x4_32_mlir_u1l},
	{name: "mulGFNI256_12x4_32_cbit_u2", inputs: 12, outputs: 4, bytes: 64, cbit: true, kernel: mulGFNI256_12x4_32_cbit_u2},
	{name: "mulGFNI256_12x4_32_mlir_u2l", inputs: 12, outputs: 4, bytes: 64, kernel: mulGFNI256_12x4_32_mlir_u2l},
	{name: "mulGFNI256_2x1_32_mlir_u2h", inputs: 2, outputs: 1, bytes: 64, kernel: mulGFNI256_2x1_32_mlir_u2h},
	{name: "mulGFNI256_3x1_32_mlir_u2h", inputs: 3, outputs: 1, bytes: 64, kernel: mulGFNI256_3x1_32_mlir_u2h},
	{name: "mulGFNI256_4x1_32_mlir_u2h", inputs: 4, outputs: 1, bytes: 64, kernel: mulGFNI256_4x1_32_mlir_u2h},
	{name: "mulGFNI256_6x1_32_mlir_u2h", inputs: 6, outputs: 1, bytes: 64, kernel: mulGFNI256_6x1_32_mlir_u2h},
	{name: "mulGFNI256_8x1_32_mlir_u2h", inputs: 8, outputs: 1, bytes: 64, kernel: mulGFNI256_8x1_32_mlir_u2h},
	{name: "mulGFNI256_9x1_32_mlir_u4h", inputs: 9, outputs: 1, bytes: 128, kernel: mulGFNI256_9x1_32_mlir_u4h},
	{name: "mulGFNI256_10x1_32_mlir_u2h", inputs: 10, outputs: 1, bytes: 64, kernel: mulGFNI256_10x1_32_mlir_u2h},
	{name: "mulGFNI256_12x1_32_mlir_u2h", inputs: 12, outputs: 1, bytes: 64, kernel: mulGFNI256_12x1_32_mlir_u2h,
		addKernel: mulGFNI256_12x1_32_mlir_u2h_xor},
	{name: "mulGFNI256_1x2_32_mlir_u2h", inputs: 1, outputs: 2, bytes: 64, kernel: mulGFNI256_1x2_32_mlir_u2h},
	{name: "mulGFNI256_2x2_32_mlir_u2h", inputs: 2, outputs: 2, bytes: 64, kernel: mulGFNI256_2x2_32_mlir_u2h},
	{name: "mulGFNI256_3x2_32_mlir_u2h", inputs: 3, outputs: 2, bytes: 64, kernel: mulGFNI256_3x2_32_mlir_u2h},
	{name: "mulGFNI256_4x2_32_mlir_u2h", inputs: 4, outputs: 2, bytes: 64, kernel: mulGFNI256_4x2_32_mlir_u2h},
	{name: "mulGFNI256_5x2_32_mlir_u2h", inputs: 5, outputs: 2, bytes: 64, kernel: mulGFNI256_5x2_32_mlir_u2h},
	// The rebuild of two shards of a set of eight, on four data vectors per input. The row is the build of
	// the Zen 4 schedule; see MODELS_GFNI256 in the lowering.
	{name: "mulGFNI256_8x2_32_mlir_u4h_znver4", inputs: 8, outputs: 2, bytes: 128,
		kernel: mulGFNI256_8x2_32_mlir_u4h_znver4},
	{name: "mulGFNI256_9x2_32_mlir_u2h", inputs: 9, outputs: 2, bytes: 64, kernel: mulGFNI256_9x2_32_mlir_u2h},
	{name: "mulGFNI256_1x3_32_mlir_u2h", inputs: 1, outputs: 3, bytes: 64, kernel: mulGFNI256_1x3_32_mlir_u2h},
	{name: "mulGFNI256_2x3_32_mlir_u2h", inputs: 2, outputs: 3, bytes: 64, kernel: mulGFNI256_2x3_32_mlir_u2h},
	{name: "mulGFNI256_3x3_32_mlir_u2h", inputs: 3, outputs: 3, bytes: 64, kernel: mulGFNI256_3x3_32_mlir_u2h},
	{name: "mulGFNI256_4x3_32_mlir_u2h", inputs: 4, outputs: 3, bytes: 64, kernel: mulGFNI256_4x3_32_mlir_u2h},
	{name: "mulGFNI256_5x3_32_mlir_u2h", inputs: 5, outputs: 3, bytes: 64, kernel: mulGFNI256_5x3_32_mlir_u2h},
	{name: "mulGFNI256_7x3_32_mlir_u2h", inputs: 7, outputs: 3, bytes: 64, kernel: mulGFNI256_7x3_32_mlir_u2h},
	{name: "mulGFNI256_12x3_32_mlir_u2l", inputs: 12, outputs: 3, bytes: 64, kernel: mulGFNI256_12x3_32_mlir_u2l,
		addKernel: mulGFNI256_12x3_32_mlir_u2l_xor},
	{name: "mulGFNI256_1x4_32_mlir_u2h", inputs: 1, outputs: 4, bytes: 64, kernel: mulGFNI256_1x4_32_mlir_u2h},
	{name: "mulGFNI256_2x4_32_mlir_u2h", inputs: 2, outputs: 4, bytes: 64, kernel: mulGFNI256_2x4_32_mlir_u2h},
	{name: "mulGFNI256_3x4_32_mlir_u2h", inputs: 3, outputs: 4, bytes: 64, kernel: mulGFNI256_3x4_32_mlir_u2h},
	{name: "mulGFNI256_6x4_32_mlir_u2h", inputs: 6, outputs: 4, bytes: 64, kernel: mulGFNI256_6x4_32_mlir_u2h},
	// The encode of eight data shards with four parity shards, and the rebuild of four shards of a set of
	// nine, of ten, and of eleven. The four rows read their coefficients inside the block loop, and each
	// is the build of the Sapphire Rapids schedule, which the search of the block measured fastest of the
	// two at the shard that a block of 1 MiB gives its shape; see MODELS_GFNI256 in the lowering. The last
	// of the four is wider than the grid, so it covers in one call what the grid covers in two grouped
	// calls.
	{name: "mulGFNI256_8x4_32_mlir_u2l_spr", inputs: 8, outputs: 4, bytes: 64,
		kernel: mulGFNI256_8x4_32_mlir_u2l_spr},
	{name: "mulGFNI256_9x4_32_mlir_u2l_spr", inputs: 9, outputs: 4, bytes: 64,
		kernel: mulGFNI256_9x4_32_mlir_u2l_spr},
	{name: "mulGFNI256_10x4_32_mlir_u2l_spr", inputs: 10, outputs: 4, bytes: 64,
		kernel: mulGFNI256_10x4_32_mlir_u2l_spr},
	{name: "mulGFNI256_11x4_32_mlir_u2l_spr", inputs: 11, outputs: 4, bytes: 64,
		kernel: mulGFNI256_11x4_32_mlir_u2l_spr},
	{name: "mulGFNI256_1x5_32_mlir_u2h", inputs: 1, outputs: 5, bytes: 64, kernel: mulGFNI256_1x5_32_mlir_u2h},
	{name: "mulGFNI256_2x5_32_mlir_u2h", inputs: 2, outputs: 5, bytes: 64, kernel: mulGFNI256_2x5_32_mlir_u2h},
	{name: "mulGFNI256_3x5_32_mlir_u2h", inputs: 3, outputs: 5, bytes: 64, kernel: mulGFNI256_3x5_32_mlir_u2h},
	{name: "mulGFNI256_5x5_32_mlir_u2h", inputs: 5, outputs: 5, bytes: 64, kernel: mulGFNI256_5x5_32_mlir_u2h},
	{name: "mulGFNI256_1x6_32_mlir_u2h", inputs: 1, outputs: 6, bytes: 64, kernel: mulGFNI256_1x6_32_mlir_u2h},
	{name: "mulGFNI256_2x6_32_mlir_u2h", inputs: 2, outputs: 6, bytes: 64, kernel: mulGFNI256_2x6_32_mlir_u2h},
	// The rebuild of six shards of a set of eight and of six shards of a set of ten, on two data vectors
	// per input. Each is the build of the Zen 4 schedule; see MODELS_GFNI256 in the lowering.
	{name: "mulGFNI256_8x6_32_mlir_u2l_znver4", inputs: 8, outputs: 6, bytes: 64,
		kernel: mulGFNI256_8x6_32_mlir_u2l_znver4},
	{name: "mulGFNI256_10x6_32_mlir_u2l_znver4", inputs: 10, outputs: 6, bytes: 64,
		kernel: mulGFNI256_10x6_32_mlir_u2l_znver4},
	{name: "mulGFNI256_1x7_32_mlir_u2h", inputs: 1, outputs: 7, bytes: 64, kernel: mulGFNI256_1x7_32_mlir_u2h},
	{name: "mulGFNI256_1x8_32_mlir_u2h", inputs: 1, outputs: 8, bytes: 64, kernel: mulGFNI256_1x8_32_mlir_u2h},
	// The square the encoder of 8+4 rebuilds, on one data vector per input and the build of the Zen 4
	// schedule; see MODELS_GFNI256 in the lowering.
	{name: "mulGFNI256_8x8_32_mlir_u1l_znver4", inputs: 8, outputs: 8, bytes: 32,
		kernel: mulGFNI256_8x8_32_mlir_u1l_znver4},
	{name: "mulGFNI256_1x9_32_mlir_u2h", inputs: 1, outputs: 9, bytes: 64, kernel: mulGFNI256_1x9_32_mlir_u2h},
	{name: "mulGFNI256_1x10_32_mlir_u2h", inputs: 1, outputs: 10, bytes: 64, kernel: mulGFNI256_1x10_32_mlir_u2h},
}

// gf256Avx512BWRows are the rows of the table of the encoders whose widest instruction set is AVX-512
// without any GFNI, which are the servers of Skylake-SP and Cascade Lake. Their kernels of the
// coefficient-bit family hold the coefficients of the default matrix of 12x4 inside themselves and read
// no coefficient argument; their kernels of the table family read the pair of nibble tables of every
// coefficient of the shape from the block of 128 bytes that gf256Avx512BWVector describes, which is
// twice the block of the AVX2 target because a data vector of this target is twice as wide.
//
// A row of this table was pinned for a shape when the kernel of the shape measured at least 2 percent
// over the code the table ran for it before at the shard that a block of 1 MiB gives the shape, 131072
// bytes for 8 inputs, 104858 for 10 and 87382 for 12, and was not more than 1 percent under that code at
// 4096 bytes. The code the table ran before is the pairs of the avx2 table, which an encoder of this CPU
// reaches through the tail of gf256Tables, and the coefficient-bit row for the parity of the default
// matrix of 12x4. The timings ran on core 2 of an i9-11900K, whose clock-down on a 512-bit instruction
// is smaller than that of a Skylake-SP, and the setting of a shape is the one the search of the lowering
// measured fastest there; see knobs_avx512bw and models_avx512bw in the lowering.
//
// Thirty-four table rows answer the shapes that docs/dispatch.md lists, and one coefficient-bit row
// answers the parity of the default matrix of 12x4. The shapes of the two storage layouts, 8x1 to 8x4
// and 12x1 to 12x4, came first; the rest are the rebuild shapes whose kernel beat the pairs of the avx2
// table at the shard of a 1 MiB block. A shape that no row answers runs those pairs. Each table row names
// the build that binary XORs into the outputs beside the one that writes them, so a coding call that
// keeps what its outputs hold runs a kernel of the target too. The coefficient-bit row of 12x4 stands
// before the row of the same shape, because a row is taken in the order of the table and the parity of
// the default matrix therefore keeps running the kernel that holds its coefficients inside itself.
//
// Each of the 35 rows names a masked kernel as its tail. That kernel codes the bytes after the last
// whole loop iteration, one data vector at a time. The masked kernel of a table row has the setting and
// the scheduling model of its row. The masked kernel of the coefficient-bit row is the plain build of
// the shape, like every coefficient-bit kernel of this target. The shard of a 1 MiB block of 12 inputs
// is 87382 bytes: 682 iterations of 128 bytes and 86 bytes more. A row of 8 inputs covers the shard of a
// 1 MiB block in whole iterations, so its masked kernel runs only on a shorter block, such as the last
// block of an object.
var gf256Avx512BWRows = []gf256Row{
	{name: "mulAvx512BW_12x4_cbit_u2", inputs: 12, outputs: 4, bytes: 128, cbit: true,
		kernel: mulAvx512BW_12x4_cbit_u2, tail: mulAvx512BW_12x4_cbit_tail},
	{name: "mulAvx512BW_8x1_mlir_u2l_spr", inputs: 8, outputs: 1, bytes: 128,
		kernel: mulAvx512BW_8x1_mlir_u2l_spr, addKernel: mulAvx512BW_8x1_mlir_u2l_spr_xor,
		tail: mulAvx512BW_8x1_tail_l_spr},
	{name: "mulAvx512BW_8x2_mlir_u4h_znver4", inputs: 8, outputs: 2, bytes: 256,
		kernel: mulAvx512BW_8x2_mlir_u4h_znver4, addKernel: mulAvx512BW_8x2_mlir_u4h_znver4_xor,
		tail: mulAvx512BW_8x2_tail_h_znver4},
	{name: "mulAvx512BW_8x3_mlir_u4l_znver4", inputs: 8, outputs: 3, bytes: 256,
		kernel: mulAvx512BW_8x3_mlir_u4l_znver4, addKernel: mulAvx512BW_8x3_mlir_u4l_znver4_xor,
		tail: mulAvx512BW_8x3_tail_l_znver4},
	{name: "mulAvx512BW_8x4_mlir_u4l_spr", inputs: 8, outputs: 4, bytes: 256,
		kernel: mulAvx512BW_8x4_mlir_u4l_spr, addKernel: mulAvx512BW_8x4_mlir_u4l_spr_xor,
		tail: mulAvx512BW_8x4_tail_l_spr},
	{name: "mulAvx512BW_12x1_mlir_u2l_spr", inputs: 12, outputs: 1, bytes: 128,
		kernel: mulAvx512BW_12x1_mlir_u2l_spr, addKernel: mulAvx512BW_12x1_mlir_u2l_spr_xor,
		tail: mulAvx512BW_12x1_tail_l_spr},
	{name: "mulAvx512BW_12x2_mlir_u2h_znver4", inputs: 12, outputs: 2, bytes: 128,
		kernel: mulAvx512BW_12x2_mlir_u2h_znver4, addKernel: mulAvx512BW_12x2_mlir_u2h_znver4_xor,
		tail: mulAvx512BW_12x2_tail_h_znver4},
	{name: "mulAvx512BW_12x3_mlir_u2l_znver4", inputs: 12, outputs: 3, bytes: 128,
		kernel: mulAvx512BW_12x3_mlir_u2l_znver4, addKernel: mulAvx512BW_12x3_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_12x3_tail_l_znver4},
	// The shape of the server of 12 data shards and 4 parity shards, which the coefficient-bit row above
	// answers for the parity of the default matrix. This row answers the matrices a rebuild carries, on
	// the coding call that no coefficient-bit kernel holds.
	{name: "mulAvx512BW_12x4_mlir_u2l_znver4", inputs: 12, outputs: 4, bytes: 128,
		kernel: mulAvx512BW_12x4_mlir_u2l_znver4, addKernel: mulAvx512BW_12x4_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_12x4_tail_l_znver4},
	// The rows below belong to the shapes beside the two sets a storage server encodes, which ran the
	// pairs of the avx2 table before they had a row here. A ratio of a row is that of its kernel over
	// those pairs at the shard that a block of 1 MiB gives the shape and at 4096 bytes, on core 2 of an
	// i9-11900K; knobs_avx512bw and models_avx512bw in the lowering hold the setting and the build. Each
	// row names the masked kernel that codes the bytes below its last whole loop iteration, one data
	// vector at a time, in the setting and the build of the row.
	//
	// The rebuild of two shards of a set of four, on four data vectors per input with the coefficients
	// read before the block loop: 1.285 times the pairs at the 262144-byte shard, 1.595 at 4096 bytes.
	{name: "mulAvx512BW_4x2_mlir_u4h_znver4", inputs: 4, outputs: 2, bytes: 256,
		kernel: mulAvx512BW_4x2_mlir_u4h_znver4, addKernel: mulAvx512BW_4x2_mlir_u4h_znver4_xor,
		tail: mulAvx512BW_4x2_tail_h_znver4},
	// Two vectors per input with the coefficients hoisted, where a third vector costs more in registers
	// than the bytes it carries: 1.343 times the pairs at the 174763-byte shard, 1.617 at 4096 bytes.
	{name: "mulAvx512BW_6x2_mlir_u2h_znver4", inputs: 6, outputs: 2, bytes: 128,
		kernel: mulAvx512BW_6x2_mlir_u2h_znver4, addKernel: mulAvx512BW_6x2_mlir_u2h_znver4_xor,
		tail: mulAvx512BW_6x2_tail_h_znver4},
	// The same setting over seven inputs: 1.375 times the pairs at the 149797-byte shard, 1.617 at 4096
	// bytes.
	{name: "mulAvx512BW_7x2_mlir_u2h_znver4", inputs: 7, outputs: 2, bytes: 128,
		kernel: mulAvx512BW_7x2_mlir_u2h_znver4, addKernel: mulAvx512BW_7x2_mlir_u2h_znver4_xor,
		tail: mulAvx512BW_7x2_tail_h_znver4},
	// The rebuild of two shards of a set of ten: 1.508 times the pairs at the 104858-byte shard, 1.680 at
	// 4096 bytes.
	{name: "mulAvx512BW_10x2_mlir_u2h_znver4", inputs: 10, outputs: 2, bytes: 128,
		kernel: mulAvx512BW_10x2_mlir_u2h_znver4, addKernel: mulAvx512BW_10x2_mlir_u2h_znver4_xor,
		tail: mulAvx512BW_10x2_tail_h_znver4},
	// The widest row of the table, above the grid of the pairs: 1.549 times the two grouped calls of ten
	// inputs at the 74899-byte shard of a 1 MiB block of fourteen inputs, 1.664 at 4096 bytes.
	{name: "mulAvx512BW_14x2_mlir_u4h_znver4", inputs: 14, outputs: 2, bytes: 256,
		kernel: mulAvx512BW_14x2_mlir_u4h_znver4, addKernel: mulAvx512BW_14x2_mlir_u4h_znver4_xor,
		tail: mulAvx512BW_14x2_tail_h_znver4},
	// The square of the encoder of 3+3, on one wide vector per input with the coefficients hoisted: 1.236
	// times the pairs at the 349526-byte shard, 1.598 at 4096 bytes. This is the build of the Sapphire
	// Rapids schedule.
	{name: "mulAvx512BW_3x3_mlir_u1h_spr", inputs: 3, outputs: 3, bytes: 64,
		kernel: mulAvx512BW_3x3_mlir_u1h_spr, addKernel: mulAvx512BW_3x3_mlir_u1h_spr_xor,
		tail: mulAvx512BW_3x3_tail_h_spr},
	// Four vectors per input with the coefficients read inside the block loop: 1.377 times the pairs at
	// the 262144-byte shard, 1.666 at 4096 bytes.
	{name: "mulAvx512BW_4x3_mlir_u4l_znver4", inputs: 4, outputs: 3, bytes: 256,
		kernel: mulAvx512BW_4x3_mlir_u4l_znver4, addKernel: mulAvx512BW_4x3_mlir_u4l_znver4_xor,
		tail: mulAvx512BW_4x3_tail_l_znver4},
	// The same four vectors with the coefficients hoisted, which the 15 coefficients of the shape still
	// leave room for: 1.582 times the pairs at the 209716-byte shard, 1.910 at 4096 bytes.
	{name: "mulAvx512BW_5x3_mlir_u4h_znver4", inputs: 5, outputs: 3, bytes: 256,
		kernel: mulAvx512BW_5x3_mlir_u4h_znver4, addKernel: mulAvx512BW_5x3_mlir_u4h_znver4_xor,
		tail: mulAvx512BW_5x3_tail_h_znver4},
	// Four hoisted vectors over six inputs: 1.527 times the pairs at the 174763-byte shard, 1.698 at 4096
	// bytes.
	{name: "mulAvx512BW_6x3_mlir_u4h_znver4", inputs: 6, outputs: 3, bytes: 256,
		kernel: mulAvx512BW_6x3_mlir_u4h_znver4, addKernel: mulAvx512BW_6x3_mlir_u4h_znver4_xor,
		tail: mulAvx512BW_6x3_tail_h_znver4},
	// Four hoisted vectors over ten inputs: 1.709 times the pairs at the 104858-byte shard, 1.734 at 4096
	// bytes.
	{name: "mulAvx512BW_10x3_mlir_u4h_znver4", inputs: 10, outputs: 3, bytes: 256,
		kernel: mulAvx512BW_10x3_mlir_u4h_znver4, addKernel: mulAvx512BW_10x3_mlir_u4h_znver4_xor,
		tail: mulAvx512BW_10x3_tail_h_znver4},
	// The rebuild of three shards of an eleven-shard set, above the grid of the pairs: 1.764 times those
	// calls at the 95326-byte shard, 1.763 at 4096 bytes.
	{name: "mulAvx512BW_11x3_mlir_u4l_znver4", inputs: 11, outputs: 3, bytes: 256,
		kernel: mulAvx512BW_11x3_mlir_u4l_znver4, addKernel: mulAvx512BW_11x3_mlir_u4l_znver4_xor,
		tail: mulAvx512BW_11x3_tail_l_znver4},
	// The rebuild of three shards of a thirteen-shard set: 1.714 times the two grouped calls at the
	// 80660-byte shard, 1.808 at 4096 bytes.
	{name: "mulAvx512BW_13x3_mlir_u2l_znver4", inputs: 13, outputs: 3, bytes: 128,
		kernel: mulAvx512BW_13x3_mlir_u2l_znver4, addKernel: mulAvx512BW_13x3_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_13x3_tail_l_znver4},
	// Four vectors per input with the coefficients read inside the block loop, in the build of the
	// Sapphire Rapids schedule: 1.576 times the pairs at the 174763-byte shard, 1.673 at 4096 bytes.
	{name: "mulAvx512BW_6x4_mlir_u4l_spr", inputs: 6, outputs: 4, bytes: 256,
		kernel: mulAvx512BW_6x4_mlir_u4l_spr, addKernel: mulAvx512BW_6x4_mlir_u4l_spr_xor,
		tail: mulAvx512BW_6x4_tail_l_spr},
	// Four hoisted vectors over seven inputs: 1.599 times the pairs at the 149797-byte shard, 1.647 at
	// 4096 bytes.
	{name: "mulAvx512BW_7x4_mlir_u4h_znver4", inputs: 7, outputs: 4, bytes: 256,
		kernel: mulAvx512BW_7x4_mlir_u4h_znver4, addKernel: mulAvx512BW_7x4_mlir_u4h_znver4_xor,
		tail: mulAvx512BW_7x4_tail_h_znver4},
	// Four vectors inside the block loop, as 6x4 beside it, in the build of the Sapphire Rapids schedule:
	// 1.694 times the pairs at the 116509-byte shard, 1.698 at 4096 bytes.
	{name: "mulAvx512BW_9x4_mlir_u4l_spr", inputs: 9, outputs: 4, bytes: 256,
		kernel: mulAvx512BW_9x4_mlir_u4l_spr, addKernel: mulAvx512BW_9x4_mlir_u4l_spr_xor,
		tail: mulAvx512BW_9x4_tail_l_spr},
	// The rebuild of four shards of an eleven-shard set: 1.866 times the two grouped calls at the
	// 95326-byte shard, 1.808 at 4096 bytes.
	{name: "mulAvx512BW_11x4_mlir_u2l_znver4", inputs: 11, outputs: 4, bytes: 128,
		kernel: mulAvx512BW_11x4_mlir_u2l_znver4, addKernel: mulAvx512BW_11x4_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_11x4_tail_l_znver4},
	// The encode of eight data shards with five parity shards, on four vectors per input with the 40
	// coefficients read inside the block loop: 1.690 times the pairs at the 131072-byte shard, 1.671 at
	// 4096 bytes.
	{name: "mulAvx512BW_8x5_mlir_u4l_znver4", inputs: 8, outputs: 5, bytes: 256,
		kernel: mulAvx512BW_8x5_mlir_u4l_znver4, addKernel: mulAvx512BW_8x5_mlir_u4l_znver4_xor,
		tail: mulAvx512BW_8x5_tail_l_znver4},
	// Five outputs over ten inputs, on two vectors per input: 1.791 times the pairs at the 104858-byte
	// shard, 1.810 at 4096 bytes.
	{name: "mulAvx512BW_10x5_mlir_u2l_znver4", inputs: 10, outputs: 5, bytes: 128,
		kernel: mulAvx512BW_10x5_mlir_u2l_znver4, addKernel: mulAvx512BW_10x5_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_10x5_tail_l_znver4},
	// The square of the encoder of 6+6, on two vectors per input: 1.733 times the pairs at the
	// 174763-byte shard, 1.765 at 4096 bytes.
	{name: "mulAvx512BW_6x6_mlir_u2l_znver4", inputs: 6, outputs: 6, bytes: 128,
		kernel: mulAvx512BW_6x6_mlir_u2l_znver4, addKernel: mulAvx512BW_6x6_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_6x6_tail_l_znver4},
	// The rebuild of six shards of a set of eight: 1.764 times the pairs at the 131072-byte shard, 1.756
	// at 4096 bytes.
	{name: "mulAvx512BW_8x6_mlir_u2l_znver4", inputs: 8, outputs: 6, bytes: 128,
		kernel: mulAvx512BW_8x6_mlir_u2l_znver4, addKernel: mulAvx512BW_8x6_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_8x6_tail_l_znver4},
	// The rebuild of six shards of a set of nine: 1.881 times the pairs at the 116509-byte shard, 1.872 at
	// 4096 bytes.
	{name: "mulAvx512BW_9x6_mlir_u2l_znver4", inputs: 9, outputs: 6, bytes: 128,
		kernel: mulAvx512BW_9x6_mlir_u2l_znver4, addKernel: mulAvx512BW_9x6_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_9x6_tail_l_znver4},
	// The rebuild of six shards of a set of ten: 1.964 times the pairs at the 104858-byte shard, 1.943 at
	// 4096 bytes.
	{name: "mulAvx512BW_10x6_mlir_u2l_znver4", inputs: 10, outputs: 6, bytes: 128,
		kernel: mulAvx512BW_10x6_mlir_u2l_znver4, addKernel: mulAvx512BW_10x6_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_10x6_tail_l_znver4},
	// The square of the encoder of 7+7: 1.851 times the pairs at the 149797-byte shard, 1.869 at 4096
	// bytes.
	{name: "mulAvx512BW_7x7_mlir_u2l_znver4", inputs: 7, outputs: 7, bytes: 128,
		kernel: mulAvx512BW_7x7_mlir_u2l_znver4, addKernel: mulAvx512BW_7x7_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_7x7_tail_l_znver4},
	// The rebuild of seven shards of a set of eight: 2.024 times the pairs at the 131072-byte shard, 2.031
	// at 4096 bytes.
	{name: "mulAvx512BW_8x7_mlir_u2l_znver4", inputs: 8, outputs: 7, bytes: 128,
		kernel: mulAvx512BW_8x7_mlir_u2l_znver4, addKernel: mulAvx512BW_8x7_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_8x7_tail_l_znver4},
	// The rebuild of seven shards of a set of nine: 2.044 times the pairs at the 116509-byte shard, 2.036
	// at 4096 bytes.
	{name: "mulAvx512BW_9x7_mlir_u2l_znver4", inputs: 9, outputs: 7, bytes: 128,
		kernel: mulAvx512BW_9x7_mlir_u2l_znver4, addKernel: mulAvx512BW_9x7_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_9x7_tail_l_znver4},
	// The square that the rebuild of a server of eight data shards and four parity shards runs when the
	// eight data shards are the lost ones: 2.253 times the pairs at the 131072-byte shard, 2.246 at 4096
	// bytes. This is the widest gain of the table.
	{name: "mulAvx512BW_8x8_mlir_u2l_znver4", inputs: 8, outputs: 8, bytes: 128,
		kernel: mulAvx512BW_8x8_mlir_u2l_znver4, addKernel: mulAvx512BW_8x8_mlir_u2l_znver4_xor,
		tail: mulAvx512BW_8x8_tail_l_znver4},
}

// gf256Avx2Rows are the rows of the table of the encoders whose widest instruction set is AVX2. A
// table row of this target runs the same two vpshufb lookups per input and output that the portable
// kernel runs, over a wider block and with one store of each output per block. Six coefficient-bit
// rows hold the coefficients of the default matrix of their shape inside themselves: 3x3, 5x3, 6x2,
// 6x3, 7x2 and 12x4, the encoders whose parity rows the fixed parity matrix of [4] or [2, 3, 4, 5]
// gives. Each of the six stands beside the table row of the same shape, which answers the matrices a
// rebuild carries.
var gf256Avx2Rows = []gf256Row{
	{name: "mulAvx2_12x4_cbit_u4", inputs: 12, outputs: 4, bytes: 128, cbit: true, kernel: mulAvx2_12x4_cbit_u4},
	{name: "mulAvx2_2x1_mlir_u4h", inputs: 2, outputs: 1, bytes: 128, kernel: mulAvx2_2x1_mlir_u4h},
	{name: "mulAvx2_3x1_mlir_u4h", inputs: 3, outputs: 1, bytes: 128, kernel: mulAvx2_3x1_mlir_u4h},
	{name: "mulAvx2_4x1_mlir_u4h", inputs: 4, outputs: 1, bytes: 128, kernel: mulAvx2_4x1_mlir_u4h},
	{name: "mulAvx2_5x1_mlir_u4h", inputs: 5, outputs: 1, bytes: 128, kernel: mulAvx2_5x1_mlir_u4h},
	{name: "mulAvx2_6x1_mlir_u4h", inputs: 6, outputs: 1, bytes: 128, kernel: mulAvx2_6x1_mlir_u4h},
	{name: "mulAvx2_7x1_mlir_u4h", inputs: 7, outputs: 1, bytes: 128, kernel: mulAvx2_7x1_mlir_u4h},
	{name: "mulAvx2_8x1_mlir_u4h", inputs: 8, outputs: 1, bytes: 128, kernel: mulAvx2_8x1_mlir_u4h},
	{name: "mulAvx2_9x1_mlir_u4h", inputs: 9, outputs: 1, bytes: 128, kernel: mulAvx2_9x1_mlir_u4h},
	{name: "mulAvx2_10x1_mlir_u4l", inputs: 10, outputs: 1, bytes: 128, kernel: mulAvx2_10x1_mlir_u4l},
	// The shape is wider than the grid, so its coding runs in two grouped calls of the pairs unless a row
	// answers it. The row kernel is the setting that the search of the lowering ranked first for 12x1: at
	// the 87382-byte shard of 12 inputs it gave 5.1 percent more MB/s than those two grouped calls on
	// core 2 of an i9-11900K, beside 4.3 percent at 4096 bytes and 7.3 percent at 1048576. It is the build
	// of the Zen 4 schedule, the build that gave the most MB/s of the two settings that the search kept
	// for the shape; see MODELS_AVX2 in the lowering.
	{name: "mulAvx2_12x1_mlir_u4l_znver4", inputs: 12, outputs: 1, bytes: 128,
		kernel: mulAvx2_12x1_mlir_u4l_znver4, addKernel: mulAvx2_12x1_mlir_u4l_znver4_xor},
	{name: "mulAvx2_1x2_mlir_u2h", inputs: 1, outputs: 2, bytes: 64, kernel: mulAvx2_1x2_mlir_u2h},
	{name: "mulAvx2_2x2_mlir_u2h", inputs: 2, outputs: 2, bytes: 64, kernel: mulAvx2_2x2_mlir_u2h},
	{name: "mulAvx2_4x2_mlir_u1h", inputs: 4, outputs: 2, bytes: 32, kernel: mulAvx2_4x2_mlir_u1h},
	{name: "mulAvx2_5x2_mlir_u1l", inputs: 5, outputs: 2, bytes: 32, kernel: mulAvx2_5x2_mlir_u1l},
	// The encoder of 6+2 of the default matrix, answered by the coefficient-bit kernel that holds those
	// coefficients inside itself: 1.386 times the grouped pairs at the 174763-byte shard of six inputs and
	// 2.958 times them at 4096 bytes, on core 2 of an i9-11900K. The row stands beside the table row
	// below, which answers the matrices a rebuild carries.
	{name: "mulAvx2_6x2_cbit2_u2", inputs: 6, outputs: 2, bytes: 64, cbit: true,
		kernel: mulAvx2_6x2_cbit2_u2},
	{name: "mulAvx2_6x2_mlir_u2l", inputs: 6, outputs: 2, bytes: 64, kernel: mulAvx2_6x2_mlir_u2l},
	// The encoder of 7+2 of the default matrix: 1.244 times the grouped pairs at the 149797-byte shard of
	// seven inputs and 1.417 times them at 4096 bytes, on core 2 of an i9-11900K.
	{name: "mulAvx2_7x2_cbit2_u4", inputs: 7, outputs: 2, bytes: 128, cbit: true,
		kernel: mulAvx2_7x2_cbit2_u4},
	{name: "mulAvx2_7x2_mlir_u2l", inputs: 7, outputs: 2, bytes: 64, kernel: mulAvx2_7x2_mlir_u2l},
	{name: "mulAvx2_8x2_mlir_u2l", inputs: 8, outputs: 2, bytes: 64, kernel: mulAvx2_8x2_mlir_u2l},
	// The rebuild of two shards of a set of ten, on two data vectors per input and the build of the Zen 4
	// schedule; see MODELS_AVX2 in the lowering. 1.058 times the grouped pairs at the 104858-byte shard of
	// ten inputs, and the same 1.058 times them at 4096 bytes.
	{name: "mulAvx2_10x2_mlir_u2l_znver4", inputs: 10, outputs: 2, bytes: 64,
		kernel: mulAvx2_10x2_mlir_u2l_znver4},
	// The shape is wider than the grid, so its coding runs in two grouped calls of the pairs unless a row
	// answers it. The row kernel is the setting that the search of the lowering ranked first for 12x2: at
	// the 87382-byte shard of 12 inputs it gave 10.3 percent more MB/s than those two grouped calls on
	// core 2 of an i9-11900K, beside 6.2 percent at 4096 bytes and 9.4 percent at 1048576. It is the build
	// of the Zen 4 schedule, which beat the build of the target's own schedule by 6.2, 3.8 and 6.8
	// percent at those three sizes; see MODELS_AVX2 in the lowering.
	{name: "mulAvx2_12x2_mlir_u2l_znver4", inputs: 12, outputs: 2, bytes: 64,
		kernel: mulAvx2_12x2_mlir_u2l_znver4, addKernel: mulAvx2_12x2_mlir_u2l_znver4_xor},
	// The square of the encoder of 3+3 of the default matrix, answered by the coefficient-bit kernel that
	// holds those coefficients inside itself: 1.080 times the grouped pairs at the 349526-byte shard of
	// three inputs and 2.142 times them at 4096 bytes, on core 2 of an i9-11900K.
	{name: "mulAvx2_3x3_cbit2_u4", inputs: 3, outputs: 3, bytes: 128, cbit: true,
		kernel: mulAvx2_3x3_cbit2_u4},
	// The encoder of 5+3 of the default matrix: 1.584 times the grouped pairs at the 209716-byte shard of
	// five inputs and 2.313 times them at 4096 bytes, on core 2 of an i9-11900K.
	{name: "mulAvx2_5x3_cbit2_u1", inputs: 5, outputs: 3, bytes: 32, cbit: true, kernel: mulAvx2_5x3_cbit2_u1},
	// The encoder of 6+3 of the default matrix: 1.211 times the grouped pairs at the 174763-byte shard of
	// six inputs and 1.367 times them at 4096 bytes, on core 2 of an i9-11900K.
	{name: "mulAvx2_6x3_cbit2_u4", inputs: 6, outputs: 3, bytes: 128, cbit: true,
		kernel: mulAvx2_6x3_cbit2_u4},
	// The rebuild of three shards of a set of ten, on two data vectors per input and the build of the
	// Sapphire Rapids schedule: 1.054 times the grouped pairs at the 104858-byte shard of ten inputs,
	// 1.055 times them at 4096 bytes; see MODELS_AVX2 in the lowering.
	{name: "mulAvx2_10x3_mlir_u2l_spr", inputs: 10, outputs: 3, bytes: 64, kernel: mulAvx2_10x3_mlir_u2l_spr},
	// The shape is wider than the grid, so its coding runs in two grouped calls of the pairs unless a row
	// answers it. The row kernel is the setting that the search of the lowering ranked first for 11x3, in
	// the build of the Sapphire Rapids schedule: 1.102 times those two grouped calls at the 95326-byte
	// shard of eleven inputs, 1.032 times them at 4096 bytes; see MODELS_AVX2 in the lowering.
	{name: "mulAvx2_11x3_mlir_u2l_spr", inputs: 11, outputs: 3, bytes: 64, kernel: mulAvx2_11x3_mlir_u2l_spr},
	{name: "mulAvx2_1x4_mlir_u2h", inputs: 1, outputs: 4, bytes: 64, kernel: mulAvx2_1x4_mlir_u2h},
	{name: "mulAvx2_2x4_mlir_u1h", inputs: 2, outputs: 4, bytes: 32, kernel: mulAvx2_2x4_mlir_u1h},
	{name: "mulAvx2_3x4_mlir_u1l", inputs: 3, outputs: 4, bytes: 32, kernel: mulAvx2_3x4_mlir_u1l},
	{name: "mulAvx2_4x4_mlir_u1l", inputs: 4, outputs: 4, bytes: 32, kernel: mulAvx2_4x4_mlir_u1l},
	{name: "mulAvx2_5x4_mlir_u1l", inputs: 5, outputs: 4, bytes: 32, kernel: mulAvx2_5x4_mlir_u1l},
	// The build of the Sapphire Rapids schedule, in the setting that the search of the lowering ranked
	// first for 6x4: 1.065 times the grouped pairs at the 174763-byte shard of six inputs and 1.020 times
	// them at 4096 bytes, on core 2 of an i9-11900K; see MODELS_AVX2 in the lowering.
	{name: "mulAvx2_6x4_mlir_u1l_spr", inputs: 6, outputs: 4, bytes: 32, kernel: mulAvx2_6x4_mlir_u1l_spr},
	{name: "mulAvx2_1x5_mlir_u1h", inputs: 1, outputs: 5, bytes: 32, kernel: mulAvx2_1x5_mlir_u1h},
	{name: "mulAvx2_2x5_mlir_u1l", inputs: 2, outputs: 5, bytes: 32, kernel: mulAvx2_2x5_mlir_u1l},
	{name: "mulAvx2_5x5_mlir_u1l", inputs: 5, outputs: 5, bytes: 32, kernel: mulAvx2_5x5_mlir_u1l},
	{name: "mulAvx2_1x6_mlir_u1h", inputs: 1, outputs: 6, bytes: 32, kernel: mulAvx2_1x6_mlir_u1h},
	{name: "mulAvx2_3x6_mlir_u1l", inputs: 3, outputs: 6, bytes: 32, kernel: mulAvx2_3x6_mlir_u1l},
	// The square of the encoder of 6+6, on one data vector per input; the Sapphire Rapids build of that
	// setting gave 1.030 times the grouped pairs at the 174763-byte shard of six inputs and the same 1.030
	// at 4096 bytes; see MODELS_AVX2 in the lowering.
	{name: "mulAvx2_6x6_mlir_u1l_spr", inputs: 6, outputs: 6, bytes: 32, kernel: mulAvx2_6x6_mlir_u1l_spr},
	// The rebuild of six shards of a set of ten, on one data vector per input: 1.045 times the grouped
	// pairs at the 104858-byte shard and 1.043 times them at 4096 bytes, on core 2 of an i9-11900K.
	{name: "mulAvx2_10x6_mlir_u1l_spr", inputs: 10, outputs: 6, bytes: 32, kernel: mulAvx2_10x6_mlir_u1l_spr},
	// The rebuild of seven shards of a set of eight, on one data vector per input: 1.043 times the grouped
	// pairs at the 131072-byte shard of eight inputs and 1.048 times them at 4096 bytes, on core 2 of an
	// i9-11900K; see MODELS_AVX2 in the lowering.
	{name: "mulAvx2_8x7_mlir_u1l_spr", inputs: 8, outputs: 7, bytes: 32, kernel: mulAvx2_8x7_mlir_u1l_spr},
	// The square that the rebuild of a server of eight data shards and four parity shards runs when the
	// eight data shards are the lost ones: 1.077 times the grouped pairs at the 131072-byte shard of eight
	// inputs and 1.085 times them at 4096 bytes, on core 2 of an i9-11900K.
	{name: "mulAvx2_8x8_mlir_u1l_spr", inputs: 8, outputs: 8, bytes: 32, kernel: mulAvx2_8x8_mlir_u1l_spr},
	// The rebuild of seven shards of a set of nine, on one data vector per input: 1.050 times the grouped
	// pairs at the 116509-byte shard of nine inputs and 1.041 times them at 4096 bytes, on core 2 of an
	// i9-11900K.
	{name: "mulAvx2_9x7_mlir_u1l_spr", inputs: 9, outputs: 7, bytes: 32, kernel: mulAvx2_9x7_mlir_u1l_spr},
	{name: "mulAvx2_1x10_mlir_u1l", inputs: 1, outputs: 10, bytes: 32, kernel: mulAvx2_1x10_mlir_u1l},
}

// gf256Avx2Vector is the vector length the nibble tables of a table kernel of the AVX2 target are
// built at, in bytes. The block of one input and one output holds the 16-byte table of the low nibble
// twice and that of the high nibble twice after it, so that the 32-byte operand of one vpshufb holds
// its table in each of the two halves the instruction shuffles on its own.
const gf256Avx2Vector = 32

// gf256Avx512BWVector is the vector length the nibble tables of a table kernel of the AVX-512BW target
// are built at, in bytes. A data vector of that target is twice an AVX2 one, so the block of one input
// and one output is twice as wide too: 128 bytes, the 16-byte table of the low nibble repeated four
// times across the first 64 bytes and the table of the high nibble repeated four times across the last
// 64. The two vpshufb of a kernel shuffle on the 64 bytes they are given, so each half of the block
// holds the table of the nibble it is read for in every one of its four 16-byte copies, and a
// coefficient takes 16 words of the coefficient argument where a coefficient of the AVX2 target
// takes 8.
const gf256Avx512BWVector = 64

// gf256Dispatches lists the four dispatch tables of amd64 in the order of preference: an encoder runs
// the first of them whose features the CPU has, so the tables never compete. The two tables with GFNI
// come before the two without it, because the affine transform of a GFNI kernel is one instruction
// where the others need an add, a mask and a masked XOR for the same multiply, and the wider of the
// two GFNI forms comes first for the same reason.
//
// The three tables of the targets that hold the kernel pairs of the grid name them with their small
// field. The avx512bw table names no pairs, because the lowering writes no grid of pairs for its target:
// the rows of that table are the only codings that run a kernel of it, and a grouped coding on such a
// CPU reaches the pairs of the avx2 table through the tail of gf256Tables.
//
// The isa field of a table names the instruction sets its kernels are built with, as the instruction
// set options of the package name them. The readiness of a table asks the CPU for those same sets, so
// an option only ever takes a table away from an encoder and never hands one out.
var gf256Dispatches = [4]gf256Dispatch{
	{name: "gfni512", ready: func() bool { return cpuGfni512 },
		isa:  isaTargetGfni512,
		rows: gf256Gfni512Rows, small: gf256Gfni512Small, goroutineLimit: gf256GfniGoroutines},
	{name: "gfni256", ready: func() bool { return cpuGfni256 },
		isa:  isaTargetGfni256,
		rows: gf256Gfni256Rows, small: gf256Gfni256Small, goroutineLimit: gf256GfniGoroutines},
	{name: "avx512bw", ready: func() bool { return cpuAvx512BW },
		isa:  isaTargetAvx512,
		rows: gf256Avx512BWRows, nibble: gf256Avx512BWVector,
		goroutineLimit: gf256TableGoroutines},
	{name: "avx2", ready: func() bool { return cpuAvx2 },
		isa:  isaTargetAvx2,
		rows: gf256Avx2Rows, nibble: gf256Avx2Vector, small: gf256Avx2Small,
		goroutineLimit: gf256TableGoroutines},
}

// The largest count of goroutines one coding call of the kernels of a table starts, which [New] caps
// the goroutine count of a codec with; see kernelSpread. The two families of kernels of the target are
// capped at different counts, the GFNI family at the lower of the two.
const (
	// gf256TableGoroutines is the count the kernels of the table family of the target are capped at.
	gf256TableGoroutines = 8

	// gf256GfniGoroutines is the count the kernels of the GFNI family are capped at.
	gf256GfniGoroutines = 4
)

// The dispatch table a test pins the choice of New to, so that one machine reaches every table. The
// test is responsible for pinning a table the CPU of the machine can run, which the ready function of
// the table reports. gf256PinAuto leaves the choice to the order of preference above.
const (
	gf256PinGfni512 = iota + 1
	gf256PinGfni256
	gf256PinAvx512BW
	gf256PinAvx2
)

// gf256Pinned is the pinned dispatch table of this run of the package. It is written by a test before
// it builds an encoder and read by every New, so it holds no state a coding call depends on.
var gf256Pinned = gf256PinAuto

// gf256PinFirst is the pin of the first table of the architecture, the one that gf256Dispatches holds
// at index zero. A pin counts the tables from this constant, so a pin converts to an index of that
// array by subtracting this constant.
const gf256PinFirst = gf256PinGfni512

// gf256DispatchOfPin answers the dispatch table that pin names. The pins follow the order of
// gf256Dispatches. A caller names a table by its pin and needs no index into that array.
func gf256DispatchOfPin(pin int) *gf256Dispatch {
	return &gf256Dispatches[pin-gf256PinFirst]
}

// gf256Argument builds the coefficient argument that the kernel of a table row reads, in the form the
// table names: the GFNI word of every coefficient, or the nibble blocks of the vector length the table
// names. A coefficient-bit row holds its coefficients inside itself and has no argument.
func gf256Argument(d *gf256Dispatch, r *gf256Row, rows matrix) []gf256Matrix {
	if r.cbit {
		return nil
	}
	if d.nibble == 0 {
		return genGFNIMatrix(rows, r.inputs, 0, r.outputs, make([]gf256Matrix, r.inputs*r.outputs))
	}
	return genCodeGenMatrix(rows, r.inputs, 0, r.outputs, d.nibble,
		make([]gf256Matrix, r.inputs*r.outputs*gf256MatrixWords(d.nibble)))
}

// genGFNIMatrix fills matrix with the coefficient argument of the table kernels of the GFNI targets:
// the 8x8 bit matrix of the multiply by the coefficient of inputs[j] in outputs[i] sits at
// matrix[j*outputs+i], which is the word the affine transform of a kernel reads.
//
// rows holds one coefficient row per output, as the coding matrix holds them, and add is the input
// where the coefficients of the call start, which lets one call code a group of inputs that is not
// the first group of the shape. The caller gives room for inputs times outputs words.
func genGFNIMatrix(rows [][]byte, inputs, add, outputs int, matrix []gf256Matrix) []gf256Matrix {
	matrix = matrix[:inputs*outputs]
	for i := 0; i < outputs; i++ {
		row := rows[i]
		for j := 0; j < inputs; j++ {
			matrix[j*outputs+i] = gf256Affine(row[j+add])
		}
	}
	return matrix
}

// genCodeGenMatrix fills blocks with the coefficient argument of the table kernels of a target of the
// nibble family: the pair of nibble tables of the coefficient of inputs[j] in outputs[i] sits in the
// block of twice vectorLen bytes that begins at word gf256MatrixWords(vectorLen)*(j*outputs+i), the
// table of the low nibble across the vectorLen bytes at the head of the block and that of the high
// nibble across the vectorLen bytes after it.
//
// rows holds one coefficient row per output, add is the input where the coefficients of the call
// start, and vectorLen is the vector length of the target: gf256Avx2Vector for the AVX2 target, where
// the block is the one [gf256NibbleBlock] describes, and gf256Avx512BWVector for the AVX-512BW target,
// where it is twice as wide because a data vector of that target is twice as wide. The caller gives
// room for inputs times outputs times gf256MatrixWords(vectorLen) words.
func genCodeGenMatrix(rows [][]byte, inputs, add, outputs, vectorLen int, blocks []gf256Matrix) []gf256Matrix {
	words := gf256MatrixWords(vectorLen)
	blocks = blocks[:inputs*outputs*words]
	for i := 0; i < outputs; i++ {
		row := rows[i]
		for j := 0; j < inputs; j++ {
			var block [2 * gf256Block]byte
			gf256TableBlock(row[j+add], vectorLen, &block)
			base := (j*outputs + i) * words
			for w := 0; w < words; w++ {
				blocks[base+w] = binary.LittleEndian.Uint64(block[w*gf256MatrixBytes:])
			}
		}
	}
	return blocks
}

// gf256MatrixWords is the count of words of the coefficient argument one coefficient of a table kernel
// of the given vector length takes. The block of a coefficient holds the two nibble tables one after
// the other, each as wide as a data vector of the target, so the block is twice the vector length.
func gf256MatrixWords(vectorLen int) int {
	return 2 * vectorLen / gf256MatrixBytes
}

// gf256TableBlock fills the first twice vectorLen bytes of block with the two nibble tables of the
// multiply by coef: the 16-byte table of the low nibble repeated across the vectorLen bytes at the head
// of the block and the table of the high nibble repeated across the vectorLen bytes after it, the way
// the @coef of the target's MLIR source reads them. For the vector length of the AVX2 target it is
// [gf256NibbleBlock]; for the wider vector length of the AVX-512BW target a data vector spans more than
// the half of the block that [gf256Block] names, so the table of a nibble has to sit in every 16-byte
// copy of the half it is looked up in rather than in the first copy only. The bytes the replications do
// not reach are left as they were.
func gf256TableBlock(coef byte, vectorLen int, block *[2 * gf256Block]byte) {
	for k := 0; k < 16; k++ {
		low := mulTable[coef][byte(k)]
		high := mulTable[coef][byte(k<<4)]
		for p := k; p < vectorLen; p += 16 {
			block[p] = low
			block[vectorLen+p] = high
		}
	}
}

// gf256GroupArgument builds the coefficient argument one group of a grouped coding reads: the
// coefficients of the inputs from inFrom on and of the outputs from outFrom on, in the form the table
// names. rows holds one coefficient row per output of the shape, as the coding matrix holds them, so
// the argument of a group of outputs starts at the row of its first output.
func gf256GroupArgument(d *gf256Dispatch, rows matrix, inputs, inFrom, outputs, outFrom int) []gf256Matrix {
	tail := rows[outFrom:]
	if d.nibble == 0 {
		return genGFNIMatrix(tail, inputs, inFrom, outputs, make([]gf256Matrix, inputs*outputs))
	}
	return genCodeGenMatrix(tail, inputs, inFrom, outputs, d.nibble,
		make([]gf256Matrix, inputs*outputs*gf256MatrixWords(d.nibble)))
}

// gf256Affine is the 8x8 bit matrix of the multiply by c in the form the affine transform reads it as
// its matrix operand. Counted from the high byte, byte k holds the input bits whose product reaches
// output bit k, so the word of 1 is the identity 0x0102040810204080 and that of 2 is
// 0x8001828488102040.
func gf256Affine(c byte) gf256Matrix {
	return gf256AffineOfRow(&mulTable[c])
}

// gf256AffineOfRow is the matrix of [gf256Affine] for the constant whose multiply row is row. The entry
// of a power of two holds the product of the element that holds only that bit, and the exclusive-or of
// those products over the bits of an element is the product of the element. That is what lets the
// matrix come out of any field whose multiply is linear over the bits, GF(2^8) of Leopard included.
func gf256AffineOfRow(row *[256]byte) gf256Matrix {
	var basis [8]byte
	for b := range basis {
		basis[b] = row[byte(1<<b)]
	}
	return gf256AffineOfBits(&basis)
}

// gf256AffineOfBits answers the matrix of a multiply that is linear over the bits of a byte. basis[b]
// holds the product of the byte that holds only bit b. Byte k of the word, counted from the high byte,
// holds the input bits whose product reaches output bit k. The affine transform reads its matrix in
// this form.
func gf256AffineOfBits(basis *[8]byte) gf256Matrix {
	var w gf256Matrix
	for k := 0; k < 8; k++ {
		var bits byte
		for b, product := range basis {
			if product&(1<<(7-k)) != 0 {
				bits |= 1 << b
			}
		}
		w |= gf256Matrix(bits) << (8 * k)
	}
	return w
}
