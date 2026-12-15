//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc

package reedsolomon

import "sync"

// The arm64 build reads the transforms of GF(2^16) through the generated kernels of Advanced SIMD. A
// kernel of that build takes the eight nibble tables of one field constant and multiplies a whole
// vector of bytes with those tables. The two sets differ in the XOR they hold. The set of the SHA3
// extension folds three vector registers into one instruction. The other set holds the plain binary
// XOR that every arm64 CPU runs. cpuSHA3 names which set this CPU runs. The instruction set options of
// go/options_isa.go leave this choice alone, as they leave every other arm64 choice of the Leopard
// codecs alone.

// leoTab16 is the multiplier table of one field constant for a kernel that reads an element by its
// nibbles. The array holds eight tables laid end to end. The four that give the low byte of a product
// come first, one per nibble of the element. The four that give the high byte of a product stand above
// them. leoTab16 is an alias of the pointer to the array that the generated kernels of this build take,
// so that a kernel needs no conversion to be named here.
type leoTab16 = *[8 * 16]byte

// leoTab416 is the block of the three field constants of one group of the four-buffer butterfly. The
// block is for the kernels of this build. It holds the eight nibble tables of each of the three
// constants, laid end to end. The caller fills one on its stack before the call. The kernels of that
// butterfly therefore take a pointer to an array of this type. The count of arguments has to stay
// inside the registers the calling convention hands over. The kernel reads the four buffers of a group
// from the slice headers of those buffers instead. No set of this build installs the kernels of that
// butterfly, so nothing fills a block here. The type stands only to give the kernel fields of
// leoKernelSet16 the signature that the generated declarations name.
type leoTab416 = [3 * 8 * 16]byte

// leoNibbleTabs16 answers the multiplier table of every exponent of the field, in the layout of
// leo16NibbleTables. The first call builds the tables. Both NEON sets read them.
var leoNibbleTabs16 = sync.OnceValue(func() *[order16][8 * 16]byte {
	initFF16()
	tabs := new([order16][8 * 16]byte)
	for s := range tabs {
		leo16NibbleTables(s, &tabs[s])
	}
	return tabs
})

// leoTabFor16 is the multiplier table of the constant of exponent s, for a kernel of either NEON set to
// multiply with. Both sets read the same eight tables, so both name this answer.
func leoTabFor16(s ffe16) leoTab16 {
	return &leoNibbleTabs16()[s]
}

// leoKernelSets16 is the two sets, each naming the generated kernel of its shape, with the multiply
// that adds its product into the buffer it writes. The plain binary XOR comes first, so that the index
// below asks "does this CPU fold three registers with the SHA3 extension". Both kernels of a set cover
// one unit of a shard per block. That unit is the whole count of bytes the Go loop of an operation is
// then left to finish.
//
// Neither set names the four kernels of the butterfly of four buffers. The transforms of both take
// the pair of layers of a group through the four butterflies of two buffers. On the big core of the
// GB10 the pass of four buffers cost 13 percent on the rows of 4096-byte shards. On the little core
// the same pass cost 6 percent on the encode of the small block. The same rows of the wider shapes
// gained. A set is installed only where every row of the set is faster. Both sets therefore keep the
// butterflies of two buffers, and the kernels of the four buffers stay uninstalled on this
// architecture.
var leoKernelSets16 = [2]leoKernelSet16{
	{
		name:   "leoNeonNoSHA3",
		block:  shardUnit16,
		tab:    leoTabFor16,
		ifft:   leoNeonNoSHA3_ifftDIT2_16_u2,
		fft:    leoNeonNoSHA3_fftDIT2_16_u2,
		mul:    leoNeonNoSHA3_mulgf16_16_u2,
		mulxor: leoNeonNoSHA3_mulgf16Xor_16_u2,
	},
	{
		name:   "leoNeon",
		block:  shardUnit16,
		tab:    leoTabFor16,
		ifft:   leoNeon_ifftDIT2_16_u2,
		fft:    leoNeon_fftDIT2_16_u2,
		mul:    leoNeon_mulgf16_16_u2,
		mulxor: leoNeon_mulgf16Xor_16_u2,
	},
}

func init() {
	var fold int
	if cpuSHA3 {
		fold = 1
	}
	leoKernelSetsOf16 = leoKernelSets16[:fold+1]
}
