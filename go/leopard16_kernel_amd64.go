//go:build !appengine && !noasm && !nogen && !nopshufb && gc && amd64

package reedsolomon

import "sync"

// The amd64 build multiplies the transforms of GF(2^16) with the kernel of the widest instruction set
// this CPU has and no option took away. A shard holds its elements split, the low bytes of the
// elements of a block below their high bytes, so the low byte of a product depends on both bytes of an
// element. The affine transform of GFNI answers that multiply with four 8x8 bit matrices: A multiplies
// the low byte of an element into the low byte of a product, B the high byte into the low byte, C the
// low byte into the high byte, and D the high byte into the high byte. The binary XOR of the four
// products is the product of the element with the constant. AVX2 has no affine transform, so its
// kernel reads the eight 16-byte nibble tables of the same constant and looks both nibbles of every
// byte of an element up in them.
//
// The three sets differ in the width of the register that holds a data vector, which decides how many
// blocks of a shard one pass of a kernel covers, and in the read of the constant named above, which
// decides how many words of its block a kernel reads. The option of each set names the instruction set
// its kernels are built with, beside the width they need for it. leoKernelOf16 answers the widest set
// the CPU has and no option of this package took away.

// leoTab16 is the multiplier table of one field constant for a kernel of this build: the block of
// 64-bit words that holds what the kernels of the set it names read. The affine transform of GFNI reads
// its four matrices as the four words at the head of such a block, and the byte shuffle of AVX2 reads
// the eight 16-byte nibble tables of the same constant as its sixteen words, so one type names the
// argument of the kernels of every set this build installs. The words of a block stand in an array of
// uint64, which is what leaves the read of a matrix aligned. It is an alias of the type the generated
// kernels of this build take, so that a kernel needs no conversion to be named here.
type leoTab16 = []uint64

// leoTab416 is the block of the three field constants of one group of the four-buffer butterfly, for
// the kernels of this build: three blocks of 64-bit words laid end to end, wide enough for the widest
// read of this architecture. The two GFNI sets fill the twelve words at the front of such a block,
// the four matrices of each constant, and the set of the byte shuffle fills all forty-eight, the
// sixteen words of the eight nibble tables of each constant. The caller fills one on its stack before
// the call, which is why the kernels of that butterfly take a pointer to an array of this type and
// not a slice: the count of arguments has to stay inside the registers the calling convention hands
// over, and the four buffers of a group are read out of their slice headers instead.
type leoTab416 = [3 * 16]uint64

// leoGroupConstsMats16 fills the block of the three constants of a group for the set whose kernels read
// the four matrices of each constant, which is the set of the widest GFNI target: the only set of this
// architecture that installs the kernels of the butterfly of four buffers.
func leoGroupConstsMats16(dst *leoTab416, s1, s2, s3 ffe16) {
	mats := leoMulMats16()
	copy(dst[0:4], mats[s1][:])
	copy(dst[4:8], mats[s2][:])
	copy(dst[8:12], mats[s3][:])
}

// leoMulMats16 answers the four matrices of every exponent of the field, one word per matrix. The
// kernels of both GFNI sets read these words. The first call builds them. A program whose codecs run
// no GFNI set never builds them.
var leoMulMats16 = sync.OnceValue(func() *[order16][4]uint64 {
	initFF16()
	mats := new([order16][4]uint64)
	for s := range mats {
		mats[s] = gf2p811dMulMatrices16(ffe16(s))
	}
	return mats
})

// leoNibbleTabs16 answers the eight nibble tables of every exponent of the field, as sixteen words per
// exponent. The kernels of the AVX2 set read these words. The first call builds them. A program whose
// codecs run no AVX2 set never spends the 8 MiB they take.
var leoNibbleTabs16 = sync.OnceValue(func() *[order16][16]uint64 {
	initFF16()
	tabs := new([order16][16]uint64)
	var tab [8 * 16]byte
	for s := range tabs {
		leo16NibbleTables(s, &tab)
		leo8PutWords(tabs[s][:], tab[:])
	}
	return tabs
})

// leoTabFor16 is the multiplier table of the constant of exponent s for a kernel of either GFNI set: the
// four words of the matrices of that constant.
func leoTabFor16(s ffe16) leoTab16 {
	return leoMulMats16()[s][:]
}

// leoNibbleTabFor16 is the multiplier table of the constant of exponent s for a kernel of the AVX2 set:
// the sixteen words that hold the eight 16-byte nibble tables of that constant.
func leoNibbleTabFor16(s ffe16) leoTab16 {
	return leoNibbleTabs16()[s][:]
}

// leoKernelSets16 is the three sets this file can install, each naming the generated kernel of its
// width, with the multiply that adds its product into the buffer it writes, and the answer that hands
// out the block of words its kernels read. The AVX2 set comes first and the 256-bit GFNI set above it,
// so that the set this CPU prefers is the last of the ones this file installs, as leoKernelOf16 reads
// it. One pass of a kernel of either set covers the blocks its data vector spans: one block of 64 bytes
// of the AVX2 set and of the 256-bit set, and one block of 128 bytes of the widest set, which is the
// count of bytes the Go loop of an operation is then left to finish for the shard that ends inside a
// block.
//
// Only the widest set names the four kernels of the butterfly of four buffers, which are the kernels the
// generator writes for every target of the field. The set of the byte shuffle and the 256-bit set leave
// those fields nil, so the transforms of a codec that runs one of them take the pair of layers of a
// group through the four butterflies of two buffers, as they did before the kernel of four buffers
// existed: on ice those two sets were faster on every row of 65536-byte shards and between 9 and 12
// percent slower on the row of 4096-byte shards, which is the row where the block of the three
// constants of a group is filled as often as the four buffers are read. A set is installed only where
// every row of it is faster, so these two keep the butterflies of two buffers.
var leoKernelSets16 = [3]leoKernelSet16{
	{
		name:   "leoAvx2",
		block:  shardUnit16,
		needs:  isaTargetAvx2,
		tab:    leoNibbleTabFor16,
		ifft:   leoAvx2_ifftDIT2_32_u1,
		fft:    leoAvx2_fftDIT2_32_u1,
		mul:    leoAvx2_mulgf16_32_u1,
		mulxor: leoAvx2_mulgf16Xor_32_u1,
	},
	{
		name:   "leoGFNI256",
		block:  shardUnit16,
		needs:  isaTargetGfni256,
		tab:    leoTabFor16,
		ifft:   leoGFNI256_ifftDIT2_32_u1,
		fft:    leoGFNI256_fftDIT2_32_u1,
		mul:    leoGFNI256_mulgf16_32_u1,
		mulxor: leoGFNI256_mulgf16Xor_32_u1,
	},
	{
		name:   "leoGFNI",
		block:  2 * shardUnit16,
		needs:  isaTargetGfni512,
		tab:    leoTabFor16,
		ifft:   leoGFNI_ifftDIT2_64_u1,
		fft:    leoGFNI_fftDIT2_64_u1,
		mul:    leoGFNI_mulgf16_64_u1,
		mulxor: leoGFNI_mulgf16Xor_64_u1,
		leoGroup4: leoGroup4[leoTab416]{
			ifft4:     leoGFNI_ifftDIT4_64_u1,
			ifft4No12: leoGFNI_ifftDIT4No12_64_u1,
			fft4:      leoGFNI_fftDIT4_64_u1,
			fft4No12:  leoGFNI_fftDIT4No12_64_u1,
		},
		consts4: leoGroupConstsMats16,
	},
}

// init installs the sets this CPU runs: the AVX2 set where the CPU has that instruction set, both GFNI
// sets where the CPU has the affine transform on the 512-bit registers, the 256-bit set where it has it
// on the 256-bit registers only, and none where it has neither. A CPU with the widest set has the
// narrower ones too, because the detection of galois_cpu_amd64.go reports GFNI for both widths together
// and both on top of AVX2.
func init() {
	if cpuAvx2 {
		leoKernelSetsOf16 = leoKernelSets16[:1]
	}
	if cpuGfni256 {
		leoKernelSetsOf16 = leoKernelSets16[:2]
	}
	if cpuGfni512 {
		leoKernelSetsOf16 = leoKernelSets16[:3]
	}
}

// gf2p811dMulMatrices16 answers the four 8x8 bit matrices of the multiply by the constant of exponent
// s, in the order the four affine transforms of a kernel read them: A of the low byte of an element
// into the low byte of a product, B of the high byte into the low byte, C of the low byte into the high
// byte, and D of the high byte into the high byte. The binary XOR of the four products is the product
// of the element with the constant, because a multiply by one constant is linear over the bits of an
// element and the split layout of a shard hands each of the two bytes of an element to two of them.
//
// [gf256AffineOfBits] turns the products of the eight single-bit bytes into one matrix. This function
// reads those products out of the multiply table of the constant. The row of a byte in that table
// holds the product of the element that holds only that byte.
func gf2p811dMulMatrices16(s ffe16) [4]uint64 {
	row := &mul16LUTs[s]
	var mats [4]uint64
	for k := range mats {
		src := &row.Lo
		if k&1 != 0 {
			src = &row.Hi
		}
		shift := 0
		if k >= 2 {
			shift = 8
		}
		var basis [8]byte
		for b := range basis {
			basis[b] = byte(src[byte(1<<b)] >> shift)
		}
		mats[k] = gf256AffineOfBits(&basis)
	}
	return mats
}
