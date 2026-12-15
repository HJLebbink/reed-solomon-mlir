//go:build !appengine && !noasm && !nogen && !nopshufb && gc && amd64

package reedsolomon

import "encoding/binary"

// The amd64 build reads the GF(2^8) transform through the generated kernels of the three targets
// that multiply a byte of a shard. Two targets hold the affine transform of GFNI, on the 512-bit and
// on the 256-bit registers. The third target holds the byte shuffle of AVX2. A shard of this codec
// holds one byte per element, so a multiply by one constant is one 8x8 bit matrix applied to every
// byte. The two butterflies of a set differ from one another by nothing but the width of the register
// that holds a data vector.
// cpuGfni512, cpuGfni256 and cpuAvx2 of go/galois_cpu_amd64.go name which of the three this CPU runs.
//
// The affine targets need no nibble table at all. The matrix of a constant is read out of the multiply
// row of that constant, which is what makes the Cantor basis of the Leopard field irrelevant to it.
// The same one word serves the butterfly and the multiply of a buffer. The shuffle target reads the
// pair of nibble tables of the constant for its butterflies and the multiplier block of the constant
// for the multiply. The reason is that vpshufb looks a nibble up in a table that stands in every half
// of its operand.
//
// No Leopard kernel of this build multiplies a buffer by one constant on its own. The multiply of each
// set therefore takes the 1x1 table kernel of the matrix dispatch table of its own target, as the
// arm64 file does. That kernel reads one constant as the coefficient argument the table names. On the
// affine targets the argument is the one matrix word of the constant. On the shuffle target it is the
// block of two table vectors of the constant.

// leoTab8 is the constant one butterfly of this build reads: the slice of 64-bit words that holds what
// the butterflies of the set name it were built to look at. The affine transform reads the one matrix
// word at the head of such a block, and the byte shuffle reads the four words that hold its two nibble
// tables. The words stand in an array of uint64, which is what leaves the read of a matrix or of a table
// aligned. It is an alias of the type the generated butterflies of this build take, so that a kernel
// needs no conversion to be named here.
type leoTab8 = []uint64

// leo8MulArg is the coefficient argument one multiply kernel of this build reads. A dispatch table of
// the affine targets hands its kernels the matrix word of a coefficient. The table of the shuffle
// target hands them the block of nibble tables of it. That is what the read of a slice of the
// coefficients of this architecture is on both of them.
type leo8MulArg = []gf256Matrix

var (
	// leoMatrixWords8 holds the 8x8 bit matrix of every exponent. The two butterflies of an affine set
	// and the 1x1 table kernel of its target read that one word.
	leoMatrixWords8 *[leo8Elements]uint64

	// leoShuffleTabs8 holds the pair of nibble tables of every exponent as the four words that hold it,
	// for the two butterflies of the set that shuffles bytes.
	leoShuffleTabs8 *[leo8Elements][4]uint64

	// leoShuffleBlocks8 holds the multiplier block of every exponent as the eight words that hold it, for
	// the 1x1 table kernel of the shuffle target.
	leoShuffleBlocks8 *[leo8Elements][leo8MulBlock / 8]uint64
)

// buildLeo8Tabs fills the tables of the shapes the kinds name, each of them from the multiply row of
// the same constant. The words of a nibble table stand in an array of uint64, because the kernel reads
// a table with an alignment of eight. The words are the bytes of that table counted from its low end.
func buildLeo8Tabs(kinds leo8Tabs) {
	if kinds&leo8TabsMatrix != 0 {
		words := new([leo8Elements]uint64)
		for exponent := range words {
			words[exponent] = gf256AffineOfRow(&leopard8Products[exponent])
		}
		leoMatrixWords8 = words
	}
	if kinds&leo8TabsNibble != 0 {
		tabs := new([leo8Elements][4]uint64)
		for exponent := range tabs {
			pair := leo8NibblePair(byte(exponent))
			leo8PutWords(tabs[exponent][:], pair[:])
		}
		leoShuffleTabs8 = tabs
	}
	if kinds&leo8TabsBlock != 0 {
		blocks := new([leo8Elements][leo8MulBlock / 8]uint64)
		for exponent := range blocks {
			var block [gf256Block]byte
			gf256NibbleBlockOfRow(&leopard8Products[exponent], gf256Avx2Vector, &block)
			leo8PutWords(blocks[exponent][:], block[:])
		}
		leoShuffleBlocks8 = blocks
	}
}

// leo8PutWords fills the words of dst with the bytes of src, eight bytes to a word. The words are
// counted from the low end of each word, which is the order the kernel reads its tables in.
func leo8PutWords(dst []uint64, src []byte) {
	for word := range dst {
		dst[word] = binary.LittleEndian.Uint64(src[8*word:])
	}
}

// leo8MatrixTab is the constant of one exponent for the two butterflies of an affine set: the one word
// of the matrix of that constant. The read starts at the word of the exponent and takes one word from
// there. The count of an exponent is a byte, and one past the last exponent is not a byte. The 1x1
// table kernel of an affine target reads the same word, because it multiplies with the same transform.
func leo8MatrixTab(exponent byte) leoTab8 { return leoMatrixWords8[exponent:][:1] }

// leo8ShuffleTab is the constant of one exponent for the two butterflies of the set that shuffles bytes:
// the four words of the pair of its nibble tables.
func leo8ShuffleTab(exponent byte) leoTab8 { return leoShuffleTabs8[exponent][:] }

// leo8ShuffleArg is the constant of one exponent for the 1x1 table kernel of the shuffle target. The
// argument is the eight words of the block that holds each of its two tables in both halves of a data
// vector.
func leo8ShuffleArg(exponent byte) leo8MulArg { return leoShuffleBlocks8[exponent][:] }

// leoTab48 is the block of the three skew entries of one group of the butterfly of four buffers, for
// the kernels of this build. The block holds three blocks of 64-bit words laid end to end, wide
// enough for the widest read of this architecture of a constant of this field. Each set fills the
// block the way its own kernels read it. The two affine sets write the one matrix word of each of the
// three constants one word behind the other, because one constant of an affine family is one word. The
// set of the byte shuffle writes the four words of each of its constants, because one constant of that
// family holds the two nibble tables. The rest of the block stands unread. The caller fills one on its
// stack before the call. The kernels take a pointer to an array of this type and not a slice. The
// count of arguments has to stay inside the registers the calling convention hands over. The four
// buffers of a group are read out of their slice headers instead. leoTab48 is an alias of the type the
// generated kernels of this build name.
type leoTab48 = [3 * 4]uint64

// leoGroupConstsMats8 fills the block of the three constants of a group for a set whose kernels read
// the one matrix word of each of them. Both affine sets that install the butterfly of four buffers are
// such a set. The three words stand one behind the other. A family spaces the constants of its block
// by the width of one of its own constants. One constant of an affine family of this field is one
// word.
func leoGroupConstsMats8(dst *leoTab48, e1, e2, e3 byte) {
	dst[0] = leoMatrixWords8[e1]
	dst[1] = leoMatrixWords8[e2]
	dst[2] = leoMatrixWords8[e3]
}

// leoGroupTabs8 fills the block of the three constants of a group for the set whose kernels read the
// four words that hold the two nibble tables of each of them. That set is the set that shuffles bytes.
func leoGroupTabs8(dst *leoTab48, e1, e2, e3 byte) {
	copy(dst[0:4], leoShuffleTabs8[e1][:])
	copy(dst[4:8], leoShuffleTabs8[e2][:])
	copy(dst[8:12], leoShuffleTabs8[e3][:])
}

// leoKernelSets8 is the three sets, each naming the generated butterflies of its target. The narrowest
// stands first, so that the set this CPU prefers is the last of the ones this file installs, as
// leoKernelOf8 reads it. One pass of a butterfly of an affine set covers the bytes its two data vectors
// span. On the 256-bit registers that is one block of 64 bytes, and on the 512-bit ones it is one of
// 128 bytes. One pass of the two butterflies of the shuffle set covers the two 32-byte vectors of a
// block of 64 bytes. The butterfly of four buffers of a set covers the same block of each of its four
// buffers as the two butterflies of that set do. The multiply of each set is filled in by init.
var leoKernelSets8 = [3]leoKernelSet8{
	{
		name:  "leoAvx2",
		block: 2 * 32,
		needs: isaTargetAvx2,
		tabs:  leo8TabsNibble | leo8TabsBlock,
		ifft:  leoAvx2_ifftDIT28_32_u1,
		fft:   leoAvx2_fftDIT28_32_u1,
		leoGroup4: leoGroup4[leoTab48]{
			ifft4:     leoAvx2_ifftDIT48_32_u1,
			ifft4No12: leoAvx2_ifftDIT48No12_32_u1,
			fft4:      leoAvx2_fftDIT48_32_u1,
			fft4No12:  leoAvx2_fftDIT48No12_32_u1,
		},
		consts4: leoGroupTabs8,
		tab:     leo8ShuffleTab,
		mulTab:  leo8ShuffleArg,
	},
	{
		name:  "leoGFNI256",
		block: 2 * 32,
		needs: isaTargetGfni256,
		tabs:  leo8TabsMatrix,
		ifft:  leoGFNI256_ifftDIT28_32_u1,
		fft:   leoGFNI256_fftDIT28_32_u1,
		leoGroup4: leoGroup4[leoTab48]{
			ifft4:     leoGFNI256_ifftDIT48_32_u1,
			ifft4No12: leoGFNI256_ifftDIT48No12_32_u1,
			fft4:      leoGFNI256_fftDIT48_32_u1,
			fft4No12:  leoGFNI256_fftDIT48No12_32_u1,
		},
		consts4: leoGroupConstsMats8,
		tab:     leo8MatrixTab,
		mulTab:  leo8MatrixTab,
	},
	{
		name:  "leoGFNI",
		block: 2 * 64,
		needs: isaTargetGfni512,
		tabs:  leo8TabsMatrix,
		ifft:  leoGFNI_ifftDIT28_64_u1,
		fft:   leoGFNI_fftDIT28_64_u1,
		leoGroup4: leoGroup4[leoTab48]{
			ifft4:     leoGFNI_ifftDIT48_64_u1,
			ifft4No12: leoGFNI_ifftDIT48No12_64_u1,
			fft4:      leoGFNI_fftDIT48_64_u1,
			fft4No12:  leoGFNI_fftDIT48No12_64_u1,
		},
		consts4: leoGroupConstsMats8,
		tab:     leo8MatrixTab,
		mulTab:  leo8MatrixTab,
	},
}

// leoKernelSetTables8 is the dispatch table every set of the list above takes its multiply kernel
// from, in the order of the sets. The tables are the table of the shuffle target, the one of GFNI on
// the 256-bit registers and the one of GFNI on the 512-bit registers.
var leoKernelSetTables8 = [3]*gf256Dispatch{
	gf256DispatchOfPin(gf256PinAvx2),
	gf256DispatchOfPin(gf256PinGfni256),
	gf256DispatchOfPin(gf256PinGfni512),
}

// init gives each set the slice entry of the 1x1 table kernel of the matrix dispatch table of its
// target. A set therefore always multiplies with the setting that table pins for the shape, and with
// the byte count of one pass of that setting. init then installs the sets this CPU runs. It installs
// all three where the CPU has the affine transform on the 512-bit registers. It installs the two of
// the narrower registers where the CPU has the affine transform there only. It installs the shuffle
// set where the CPU has the affine transform on neither width and has AVX2. The detection of
// go/galois_cpu_amd64.go reports the affine transform for both widths together, and it reports it on
// top of AVX2 only.
func init() {
	for i := range leoKernelSets8 {
		pair := gf256SmallOf(leoKernelSetTables8[i], 1, 1)
		leoKernelSets8[i].mul = gf256SliceEntry(pair.kernel)
		leoKernelSets8[i].mulStep = pair.bytes
	}
	if cpuAvx2 {
		leoKernelSetsOf8 = leoKernelSets8[:1]
	}
	if cpuGfni256 {
		leoKernelSetsOf8 = leoKernelSets8[:2]
	}
	if cpuGfni512 {
		leoKernelSetsOf8 = leoKernelSets8[:3]
	}
}
