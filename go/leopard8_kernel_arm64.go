//go:build !appengine && !noasm && !gccgo && !nopshufb && !nogen && gc

package reedsolomon

// The arm64 build reads the GF(2^8) transform through the generated kernels of Advanced SIMD. These
// kernels take the two nibble tables of a field constant and turn a whole vector of bytes into its
// products with them. The two sets differ in the XOR they hold. The set of the SHA3 extension folds
// three vector registers into one instruction. The other set holds the plain binary XOR that every
// arm64 CPU runs. cpuSHA3 names which set this CPU runs.
//
// No Leopard kernel multiplies a buffer by one constant of GF(2^8) on its own. The multiply of the
// rebuild therefore takes the 1x1 table kernel of the matrix codec of the same target. That kernel
// reads one constant as a block of 64 bytes. It looks up the product of a byte in the two nibble
// tables of the constant it names. That is the multiply of the Leopard field. A multiply by one
// constant is linear over the bits of an element, whatever basis the field writes its elements in.

// leoTab8 is the pair of nibble tables one field constant has for a butterfly kernel of this build.
// The pair has the table of the low nibble at the head and the table of the high nibble 16 bytes into
// the pair. leoTab8 is an alias of the array the generated butterfly kernels take, so that a kernel
// needs no conversion to be named here.
type leoTab8 = *[2 * 16]byte

// leo8MulArg is the coefficient argument one multiply kernel of this build reads. The argument is the
// bytes of the multiplier block of one constant. That is what the dispatch tables of this architecture
// hand the kernels of their table family.
type leo8MulArg = []gf256Matrix

var (
	// leoNibbleTabs8 holds the pair of nibble tables of every exponent, for the two butterflies.
	leoNibbleTabs8 *[leo8Elements][2 * 16]byte

	// leoMulBlocks8 holds the multiplier block of every exponent, for the multiply kernel.
	leoMulBlocks8 *[leo8Elements][leo8MulBlock]byte
)

// buildLeo8Tabs fills the tables of the shapes the kinds name, each of them from the multiply row of
// the same constant. A butterfly reads the two nibble tables as a pair of two vectors of 16 bytes. The
// block of the table kernel is the pair spread over the two operands of a shuffle. The table of the
// low nibble stands in both halves of the first 32 bytes, and that of the high nibble in both halves
// of the second 32. That is how gf256NibbleBlock of the dispatch file fills the coefficient argument
// of the target.
func buildLeo8Tabs(kinds leo8Tabs) {
	if kinds&leo8TabsNibble != 0 {
		pairs := new([leo8Elements][2 * 16]byte)
		for exponent := range pairs {
			pairs[exponent] = leo8NibblePair(byte(exponent))
		}
		leoNibbleTabs8 = pairs
	}
	if kinds&leo8TabsBlock != 0 {
		blocks := new([leo8Elements][leo8MulBlock]byte)
		for exponent := range blocks {
			gf256NibbleBlockOfRow(&leopard8Products[exponent], gf256NeonVector, &blocks[exponent])
		}
		leoMulBlocks8 = blocks
	}
}

// leo8NibbleTab is the constant of one exponent for the two butterflies of a set that shuffles bytes:
// the pair of its nibble tables.
func leo8NibbleTab(exponent byte) leoTab8 { return &leoNibbleTabs8[exponent] }

// leoTab48 is the block of the three skew entries of one group of the butterfly of four buffers, for
// the kernels of this build. The block holds the pairs of nibble tables of the three constants laid
// end to end. The caller fills one block on its stack before the call. That is why the kernels of that
// butterfly take a pointer to an array of this type and not a slice. The count of arguments has to
// stay inside the registers the calling convention hands over. The four buffers of a group are read
// out of their slice headers instead. leoTab48 is an alias of the type the generated kernels of this
// build name.
type leoTab48 = [3 * 2 * 16]byte

// leoGroupTabs8 fills the block of the three constants of a group for a set whose kernels read the
// pair of nibble tables of each of them. Both NEON sets are such sets.
func leoGroupTabs8(dst *leoTab48, e1, e2, e3 byte) {
	copy(dst[0:2*16], leoNibbleTabs8[e1][:])
	copy(dst[2*16:4*16], leoNibbleTabs8[e2][:])
	copy(dst[4*16:6*16], leoNibbleTabs8[e3][:])
}

// leo8BlockArg is the constant of one exponent for the 1x1 table kernel of a dispatch table of the
// target: the multiplier block of that constant.
func leo8BlockArg(exponent byte) leo8MulArg { return leoMulBlocks8[exponent][:] }

// leoKernelSets8 is the two sets, each naming the generated butterflies of its target. The plain
// binary XOR comes first, so that the index below asks "does this CPU fold three registers with the
// SHA3 extension". One pass of a butterfly covers the two 16-byte data vectors of a block of 64 bytes
// twice over. The butterfly of four buffers of a set covers that same block of each of its four
// buffers. The multiply of each set is filled in by init.
var leoKernelSets8 = [2]leoKernelSet8{
	{
		name:  "leoNeonNoSHA3",
		block: leo8Unit,
		tabs:  leo8TabsNibble | leo8TabsBlock,
		ifft:  leoNeonNoSHA3_ifftDIT28_16_u2,
		fft:   leoNeonNoSHA3_fftDIT28_16_u2,
		leoGroup4: leoGroup4[leoTab48]{
			ifft4:     leoNeonNoSHA3_ifftDIT48_16_u2,
			ifft4No12: leoNeonNoSHA3_ifftDIT48No12_16_u2,
			fft4:      leoNeonNoSHA3_fftDIT48_16_u2,
			fft4No12:  leoNeonNoSHA3_fftDIT48No12_16_u2,
		},
		consts4: leoGroupTabs8,
		tab:     leo8NibbleTab,
		mulTab:  leo8BlockArg,
	},
	{
		name:  "leoNeon",
		block: leo8Unit,
		tabs:  leo8TabsNibble | leo8TabsBlock,
		ifft:  leoNeon_ifftDIT28_16_u2,
		fft:   leoNeon_fftDIT28_16_u2,
		leoGroup4: leoGroup4[leoTab48]{
			ifft4:     leoNeon_ifftDIT48_16_u2,
			ifft4No12: leoNeon_ifftDIT48No12_16_u2,
			fft4:      leoNeon_fftDIT48_16_u2,
			fft4No12:  leoNeon_fftDIT48No12_16_u2,
		},
		consts4: leoGroupTabs8,
		tab:     leo8NibbleTab,
		mulTab:  leo8BlockArg,
	},
}

// leoKernelSetTables8 is the dispatch table every set of the list above takes its multiply kernel
// from, in the order of the sets. The first is the table without the ternary XOR of the SHA3
// extension, and the second is the one with it.
var leoKernelSetTables8 = [2]*gf256Dispatch{
	gf256DispatchOfPin(gf256PinNoSHA3),
	gf256DispatchOfPin(gf256PinNeon),
}

// init gives each set the slice entry of the 1x1 table kernel of the matrix dispatch table of its
// target. A set therefore always multiplies with the setting that table pins for the shape, and with
// the byte count of one pass of that setting. init then installs the set this CPU runs.
func init() {
	for i := range leoKernelSets8 {
		pair := gf256SmallOf(leoKernelSetTables8[i], 1, 1)
		leoKernelSets8[i].mul = gf256SliceEntry(pair.kernel)
		leoKernelSets8[i].mulStep = pair.bytes
	}
	var fold int
	if cpuSHA3 {
		fold = 1
	}
	leoKernelSetsOf8 = leoKernelSets8[:fold+1]
}
