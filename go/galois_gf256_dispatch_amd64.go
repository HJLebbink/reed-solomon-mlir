//go:build !appengine && !noasm && !nogen && !nopshufb && gc

package reedsolomon

// The dispatch tables of the GF(2^8) matrix kernels of amd64. There is one table for AVX-512 with GFNI, one
// for GFNI on the 256-bit registers, one for AVX-512 without any GFNI and one for AVX2. The generated file
// galois_gf256_dispatch_rows_amd64.go holds the rows, which the files of kernels/rows/ list. The types of a row,
// the kernel that runs a row and the choice of the row are in galois_gf256_dispatch.go.
//
// Each row names the setting of its shape that measured fastest on an Intel Core i9-11900K, at the shard
// sizes a storage server uses. A shape without a row runs the kernel pairs of the grid.

// gf256Avx2Vector is the vector length the nibble tables of a table kernel of the AVX2 target are
// built at, in bytes. The block of one input and one output holds the 16-byte table of the low nibble
// twice. The block holds the table of the high nibble twice after the first two copies. The 32-byte
// operand of one vpshufb therefore holds the table of a nibble in each of the two halves that the
// instruction shuffles on its own.
const gf256Avx2Vector = 32

// gf256Avx512BWVector is the vector length the nibble tables of a table kernel of the AVX-512BW target
// are built at, in bytes. A data vector of the AVX-512BW target is twice the width of an AVX2 data
// vector. The block of one input and one output is therefore 128 bytes wide. The block holds the
// 16-byte table of the low nibble repeated four times across the first 64 bytes. The block holds the
// table of the high nibble repeated four times across the last 64 bytes. The two vpshufb of a kernel
// shuffle on the 64 bytes they are given. Each half of the block therefore holds the table of one
// nibble in every one of its four 16-byte copies. A coefficient takes 16 words of the coefficient
// argument, where a coefficient of the AVX2 target takes 8.
const gf256Avx512BWVector = 64

// gf256Dispatches lists the four dispatch tables of amd64 in the order of preference. An encoder runs
// the first table of the list whose features the CPU has, so the tables never compete. The two tables
// with GFNI come before the two tables without GFNI. The affine transform of a GFNI kernel is one
// instruction, where a table without GFNI needs an add, a mask and a masked XOR for the same multiply.
// The wider of the two GFNI forms comes first, for the same reason.
//
// The three tables of the targets that hold the kernel pairs of the grid name them with their small
// field. The avx512bw table names no pairs, because the lowering writes no grid of pairs for the
// AVX-512BW target. The rows of the avx512bw table are the only codings that run a kernel of that
// target. A grouped coding on such a CPU reaches the pairs of the avx2 table through the tail of
// gf256Tables.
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
	gf256PinGfni512 = iota + gf256PinFirst
	gf256PinGfni256
	gf256PinAvx512BW
	gf256PinAvx2
)
