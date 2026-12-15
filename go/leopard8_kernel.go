package reedsolomon

import "sync"

// The two butterflies and the buffer multiply of the GF(2^8) Leopard codec, with the kernels of the
// build where the build has them.
//
// The portable path reads the product of one element out of the multiply row of the field constant, a
// byte at a time. A kernel reads the same product out of the tables of that constant. The kernel that
// turns a vector register of bytes into its products by table lookups uses the pair of nibble tables.
// That pair has one table of 16 bytes per nibble of an element. The kernel that holds the affine
// transform uses the one 8x8 bit matrix of that row. Both paths answer with the same products. That
// is what lets a build take the kernels of its instruction set without asking the caller anything
// about the bytes it gets back. Multiplying by one constant is linear over the bits of an element. A
// kernel that only looks two table products up and combines them with a binary XOR works for either
// field. A kernel that applies one matrix to every byte works for either field as well. The tables
// carry the field, and the kernel itself reads no polynomial and no basis. That is what lets the
// tables of a Leopard constant, whose elements sit in the Cantor basis, run a kernel of the matrix
// codec.
//
// A set holds the read of the constant its own kernels were built for. This is because the sets of one
// build read the products of the same constant out of different shapes. The shapes are the pair of
// nibble tables of 32 bytes and the four 64-bit words that hold that pair for a shuffle of the wider
// register file. The third shape is the one word of a matrix. The file that installs the kernels of an
// architecture names the type of such a read and fills the tables beside it.
//
// The kernels are declared by the generated files of their processor and installed by the file beside
// them. Where a build carries no kernel, the list of sets stays empty and no table of any shape is
// built. In such a build every butterfly and every multiply goes the portable way. That is also the
// way a build without the tags the generated files ask for runs.

// leo8MulBlock is the count of bytes of the multiplier block one field constant has for a table
// kernel of the matrix codec. At the head of the block stands the table of the low nibble, and 32
// bytes into the block the table of the high nibble. Each table is repeated as far as the data vector
// of the target reaches.
const leo8MulBlock = 64

// leo8Tabs names the shape a set reads one field constant in. The tables of a shape are built for the
// installed sets that ask for it and for no others. A table costs memory that no call reads where no
// kernel of its shape was installed.
type leo8Tabs uint8

const (
	// leo8TabsNibble is the pair of nibble tables of every constant, which is what the two butterflies
	// of a set that shuffles bytes look their products up in.
	leo8TabsNibble leo8Tabs = 1 << iota

	// leo8TabsBlock is the multiplier block of every constant, which is what the 1x1 table kernel of a
	// dispatch table multiplies a buffer with.
	leo8TabsBlock

	// leo8TabsMatrix is the 8x8 bit matrix of every constant, which is what the two butterflies of a set
	// of the affine transform multiply with. The 1x1 table kernel of the same target reads that one word
	// too, so a set of that target asks for nothing beside it.
	leo8TabsMatrix
)

// leoGroup4 holds the butterflies of four buffers of one set of kernels of a Leopard codec. Such a
// butterfly runs the two layers of one group of a transform in one pass over its four buffers. It
// reads the four buffers out of the slice headers of a block of four. It reads the three constants of
// the group out of one block of type T. The kernel without a suffix multiplies with all three
// constants. The kernel named No12 leaves out the multiply of the first and the second.
type leoGroup4[T any] struct {
	ifft4, ifft4No12, fft4, fft4No12 func(shards [][]byte, n int, consts *T)
}

// pick answers the butterfly of four buffers for one group. zero1, zero2 and zero3 report which of the
// three skew entries of the group name the multiplier zero. The answer is:
//
//   - the kernel without a suffix, where no entry is zero;
//   - the kernel named No12, where the first two entries are zero and the third is not;
//   - nil for any other mix, because no kernel covers it.
//
// Where inverse is true, pick answers the kernel of the inverse transform. Otherwise it answers the
// kernel of the forward transform. The caller runs the butterflies of two buffers over the bytes the
// kernel leaves below its last block.
func (g *leoGroup4[T]) pick(zero1, zero2, zero3, inverse bool) func(shards [][]byte, n int, consts *T) {
	switch {
	case !zero1 && !zero2 && !zero3:
		if inverse {
			return g.ifft4
		}
		return g.fft4
	case zero1 && zero2 && !zero3:
		if inverse {
			return g.ifft4No12
		}
		return g.fft4No12
	}
	return nil
}

// leoKernelSet8 is the set of kernels a build codes with. The set holds the two butterflies of a
// transform and the two butterflies of four buffers that take a pair of layers of one group in one
// pass. The set also holds the multiply of one buffer by one constant. Each kernel takes its
// multipliers from its arguments, so one set serves every constant of the field. name is the prefix
// the butterflies of the set share, which is what a check that forces the set reports.
type leoKernelSet8 struct {
	// name is the prefix the butterflies of the set share, which is what a check that forces the set
	// reports.
	name string

	// block is the count of bytes one pass of the two butterflies covers. They write whole passes and
	// leave the bytes below the last one as they were, so the caller keeps the portable path for those
	// bytes.
	block int

	// needs names the instruction sets that leave this set no candidate for a codec once an option of
	// this package has taken one of them away. The sets of an architecture whose options leave them
	// alone name nothing, which is the case of arm64.
	needs isaMask

	// tabs names the shapes of a multiplier table this set reads, which decides what of the tables of
	// the field is built for it.
	tabs leo8Tabs

	// ifft is the butterfly of the inverse transform and fft that of the forward one, both over the
	// bytes one call hands them. Each writes whole passes of [block] bytes and leaves the bytes below
	// the last pass as they were, so the caller keeps the portable path for those bytes.
	ifft func(x, y []byte, tab leoTab8)
	fft  func(x, y []byte, tab leoTab8)

	// tab is the constant of one exponent in the shape the two butterflies of this set read it.
	tab func(exponent byte) leoTab8

	// mul writes the product of one buffer with one constant over the bytes [0, n) of the two buffers
	// it is given, overwriting what stood in the second. Its argument is the coefficient argument of
	// the 1x1 table kernel this set took from a dispatch table, and mulStep is the byte count one pass
	// of that kernel covers. mul is the slice entry of that kernel, which hands the kernel its two
	// buffers as the lists of one entry the kernel reads them in. A set without such a kernel leaves
	// mul, mulTab and mulStep at their zero value, which leaves every multiply to the portable loop.
	mul     func(arg leo8MulArg, in, out []byte, n int)
	mulTab  func(exponent byte) leo8MulArg
	mulStep int

	// leoGroup4 holds the butterflies of four buffers. They read the three skew entries of a group as
	// one block, which consts4 fills. Two skew entries of the multiplier zero select the kernel named
	// No12. A build without these kernels leaves the fields nil. The caller then runs the four
	// butterflies of two buffers over the group.
	leoGroup4[leoTab48]

	// consts4 fills the block of the three skew entries of a group that the kernels above read. At
	// the front of the array stands the entry of the first pair at the stride of d. Above the first
	// entry stands the entry of both pairs at twice that stride. Above that entry stands the entry
	// of the second pair at the stride of d. Each entry stands in the shape that tab hands it out
	// for this set.
	consts4 func(dst *leoTab48, e1, e2, e3 byte)
}

// leoGroupKernel8 answers the kernel of set for the group of four buffers whose three skew entries
// are e1, e2 and e3. leoGroupKernel8 answers nil when no kernel of the set covers that combination.
// A skew entry of [leo8Cycle] names the multiplier zero, whose multiply the butterfly leaves out. The
// skew table holds the multiplier zero at the positions of a power of two minus one. The two layers
// of a group reach those positions in the front pair of the group or not at all. So [leoGroup4.pick]
// has a kernel for every group the transforms reach.
func leoGroupKernel8(set *leoKernelSet8, e1, e2, e3 byte, inverse bool) func(shards [][]byte, n int, consts *leoTab48) {
	if set == nil {
		return nil
	}
	return set.pick(e1 == leo8Cycle, e2 == leo8Cycle, e3 == leo8Cycle, inverse)
}

// leoKernelSetsOf8 holds every set this CPU can run. The set the CPU prefers stands last. This order
// lets a check force one of the sets at a time and name the one it reached. The file that installs the
// kernels of an instruction set fills it. A build that installs no set leaves it empty.
var leoKernelSetsOf8 []leoKernelSet8

// leoKernelOf8 is the set of kernels a codec of GF(2^8) multiplies with once the instruction set
// options took the sets named by off away. The walk starts at the end of leoKernelSetsOf8, where the
// set this CPU prefers stands, and answers the first set that no option took away. A build that
// installed no set, and a codec that has every set of its CPU taken away, is answered with nil. That
// nil is the sign to run the Go loops of leopard8_fft.go.
func leoKernelOf8(off isaMask) *leoKernelSet8 {
	for i := len(leoKernelSetsOf8) - 1; i >= 0; i-- {
		if set := &leoKernelSetsOf8[i]; set.needs&off == 0 {
			return set
		}
	}
	return nil
}

var (
	// leo8TabsLock covers the record of which shapes of the multiplier tables are filled, which a call
	// fills up to the shapes the installed sets read.
	leo8TabsLock sync.Mutex

	// leo8TabsDone names the shapes that are filled.
	leo8TabsDone leo8Tabs
)

// leo8EnsureTabs fills the tables of the shapes the installed sets read, unless an earlier call
// already filled them. The shapes are counted from the installed sets as they stand at the call. A
// call that comes before the sets of this CPU were installed therefore fills nothing. A call after
// that fills what the sets read after all. A kernel of a build that installed no set reads no table,
// and a set whose shape is already filled leaves the tables as they stand.
func leo8EnsureTabs() {
	var want leo8Tabs
	for i := range leoKernelSetsOf8 {
		want |= leoKernelSetsOf8[i].tabs
	}
	leo8TabsLock.Lock()
	defer leo8TabsLock.Unlock()
	if want&^leo8TabsDone == 0 {
		return
	}
	buildLeo8Tabs(want)
	leo8TabsDone |= want
}

// leo8NibblePair answers the two nibble tables of the constant of one exponent as one pair. The
// table of the low nibble stands at the head. The table of the high nibble starts 16 bytes into the
// pair. Both come out of the multiply row of the constant. The entry of a nibble is the product of
// the element that holds only that nibble. This works because a multiply by one constant splits over
// the two nibbles of an element.
func leo8NibblePair(exponent byte) (pair [2 * 16]byte) {
	row := &leopard8Products[exponent]
	for nibble := 0; nibble < 16; nibble++ {
		pair[nibble] = row[nibble]
		pair[16+nibble] = row[nibble<<4]
	}
	return pair
}

// leo8Coef is one field constant as a butterfly or a multiply takes it. It holds the multiply row the
// portable path reads and the two reads of the constant the kernels of one set were built to look at.
// A row of nil marks the multiplier zero, which is the sign a butterfly reads as a plain binary XOR of
// its pair. Where the codec runs no set of kernels, the two reads of the constant are their zero value
// and only the row is read.
type leo8Coef struct {
	row *[leo8Elements]byte
	tab leoTab8
	arg leo8MulArg
}

// leo8CoefOf is the multiplier of the constant of one exponent, in the form the butterflies and the
// multiply of kernels take them. The tables of the constant are read only where the codec runs a set
// that reads them. Without such a set, the row is all a call needs. Exponent [leo8Cycle] names the
// multiplier 1 here, as it does in the multiply table.
func leo8CoefOf(kernels *leoKernelSet8, exponent byte) leo8Coef {
	coef := leo8Coef{row: &leopard8Products[exponent]}
	if kernels != nil {
		coef.tab = kernels.tab(exponent)
		if kernels.mul != nil {
			coef.arg = kernels.mulTab(exponent)
		}
	}
	return coef
}
