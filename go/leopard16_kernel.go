package reedsolomon

// The multiply of a transform by one field constant, with the kernel of the build where the build has
// one.
//
// The portable path reads the product of an element from the two byte rows of mul16LUTs. A kernel
// reads the same product from the multiplier table of the constant. Where the kernel multiplies with
// a nibble shuffle, the multiplier table is the eight nibble tables of the constant. Where the kernel
// multiplies with the affine transform of GFNI, the multiplier table is the four 8x8 bit matrices of
// the constant. Both paths multiply by the same products. A build therefore takes the kernel of its
// own instruction set, and the caller names nothing about the bytes that come back.
//
// The kernels are declared by the generated files of their processor. The file beside those names the
// table type of that processor and installs the sets this CPU runs. That file also hands the
// multiplier table of a constant to the calls of leopard16_fft.go. Where a build carries no kernel,
// the list of sets stays empty. Every multiply then goes the portable way. A build without the tags
// the generated files ask for runs the same way.

// leoKernelSet16 is the set of kernels a codec of GF(2^16) multiplies with. The set holds the two
// butterflies of a transform, the multiply of one buffer by one constant, and the same multiply added
// into the buffer the kernel writes. Each of the four kernels takes its multiplier table from an
// argument. One set therefore serves every constant of the field. A build that carries no kernel of a
// call leaves the field of that call nil.
type leoKernelSet16 struct {
	// name is the prefix the kernels of the set share, which is what a check that forces the set
	// reports.
	name string

	// block is the count of bytes one block of the kernels covers. A kernel writes whole blocks and
	// leaves the bytes below its last block unchanged. The caller finishes such a tail with the Go
	// loop of the same operation.
	block int

	// needs names the instruction sets that leave this set no candidate for a codec once an option of
	// this package has taken one of them away. The Leopard codecs of an architecture whose options
	// leave them alone name nothing, which is the case of arm64.
	needs isaMask

	// tab answers the multiplier table of one field constant for the kernels of this set. The sets of
	// one build do not all read the same width of block. Every set therefore names the answer of its
	// own kernels, and no set reads a block that none of its kernels looks at.
	tab func(s ffe16) leoTab16

	// The four kernels take the multiplier table of the constant of the call from their argument. That
	// argument is the block tab answers for the constant. The type of the argument is the alias of the
	// file that installs the kernels of the build. That type is what the generated declaration of the
	// kernel names, whatever the shape the kernels of this architecture read the tables in.
	ifft   func(x, y []byte, table leoTab16)
	fft    func(x, y []byte, table leoTab16)
	mul    func(x, y []byte, table leoTab16)
	mulxor func(x, y []byte, table leoTab16)

	// leoGroup4 holds the butterflies of four buffers. They read the three field constants of a group
	// as one block, which consts4 fills. Two skew entries of the zero element select the kernel named
	// No12. A build without these kernels leaves the fields nil. The caller then runs the butterflies
	// of two buffers over the group.
	leoGroup4[leoTab416]

	// consts4 fills the block of the three constants of a group that the kernels above read. The
	// blocks of s1, s2 and s3 stand in the array in that order. Each block stands in the shape that
	// tab hands out for this set.
	consts4 func(dst *leoTab416, s1, s2, s3 ffe16)
}

// leoGroupKernel16 answers the kernel of set for the group of four buffers whose three skew entries
// are s1, s2 and s3. leoGroupKernel16 answers nil when no kernel of the set covers that combination.
// A skew entry of q16 names the zero element, whose multiply the butterfly leaves out. The skew
// table holds the zero element at the sixteen indices of a power of two minus one. The two layers of
// a group reach those indices together or not at all. So [leoGroup4.pick] has a kernel for every
// group the transforms reach.
func leoGroupKernel16(set *leoKernelSet16, s1, s2, s3 ffe16, inverse bool) func(shards [][]byte, n int, consts *leoTab416) {
	if set == nil {
		return nil
	}
	return set.pick(s1 == q16, s2 == q16, s3 == q16, inverse)
}

// wholeBlocks is the count of bytes of width that the kernels of set cover as whole blocks. The bytes
// of the width behind that count are the tail one call leaves below its last block. The Go loop of the
// operation finishes that tail.
func (k *leoKernelSet16) wholeBlocks(width int) int {
	return width &^ (k.block - 1)
}

// leoKernelSetsOf16 holds every set this CPU can run. The set the CPU prefers stands last. This order
// lets a check force one of the sets at a time and name the one it reached. The file that installs the
// kernels of an instruction set fills it. A build that installs no set leaves it empty, and every
// multiply goes the portable way.
var leoKernelSetsOf16 []leoKernelSet16

// leoKernelOf16 is the set of kernels a codec of GF(2^16) multiplies with once the instruction set
// options took the sets named by off away. The walk starts at the end of leoKernelSetsOf16, where the
// set this CPU prefers stands, and answers the first set that no option took away. A build that
// installed no set, and a codec that has every set of its CPU taken away, is answered with nil. That
// nil is the sign to run the Go loops of leopard16_fft.go.
func leoKernelOf16(off isaMask) *leoKernelSet16 {
	for i := len(leoKernelSetsOf16) - 1; i >= 0; i-- {
		if set := &leoKernelSetsOf16[i]; set.needs&off == 0 {
			return set
		}
	}
	return nil
}

// leo16NibbleTables fills tab with the eight nibble tables of the constant of exponent s. Each table
// holds 16 bytes. Entry x of table q is the low byte of the product with the element x << (4*q).
// Table 4+q holds the high bytes of the same products. The products come from the multiply table of
// the constant. The byte shuffle kernels of amd64 and of arm64 both read this layout.
func leo16NibbleTables(s int, tab *[8 * 16]byte) {
	row := &mul16LUTs[s]
	for q := 0; q < 4; q++ {
		for x := 0; x < 16; x++ {
			v := uint32(x << (4 * q))
			p := row.Lo[byte(v)] ^ row.Hi[byte(v>>8)]
			tab[q*16+x] = byte(p)
			tab[64+q*16+x] = byte(p >> 8)
		}
	}
}
