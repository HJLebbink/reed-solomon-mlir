//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"encoding/binary"
	"sync"
)

// The dispatch of the GF(2^8) matrix kernels that the MLIR lowering writes into this package. A
// dispatch table names one kernel per shape. An encoder runs the first table of its architecture
// whose features the CPU has, and within that table the first row of its shape. A call that finds no
// row runs the portable kernel of kernel.go. galois_gf256_none.go stands in for this file where the
// generated kernels are not built.
//
// The table of an encoder is chosen once, at New, together with the coefficient argument its kernel
// reads, so that a coding call builds nothing.
//
// This file holds what the architectures share: the row and table types, the coefficient argument, and
// the kernel of an encoder. galois_gf256_call.go holds the plan of a coding. The tables themselves live in
// galois_gf256_dispatch_amd64.go and galois_gf256_dispatch_arm64.go, with the order in which they are
// preferred and the features that gate them.

// gf256Row is one row of a dispatch table: one shape and the kernel that codes it.
type gf256Row struct {
	// name is the name of the generated function the row selects, which KernelName reports.
	name string
	// inputs and outputs is the shape of the multiply the row covers.
	inputs, outputs int
	// bytes is the bytes one iteration of the block loop of the kernel covers. The count is the
	// vector size of the target times the data vectors per input of the kernel, which the name of the
	// kernel spells u1, u2 or u4. A call writes the bytes of its range with the low bits of this count
	// dropped. The tail kernel of the row, where the row has one, writes what that leaves.
	bytes int
	// cbit marks the kernel that holds the parity coefficients of the default matrix of its shape
	// inside itself, which is what lets it read no coefficient argument. Such a kernel codes the
	// parity of that matrix and nothing else, so the row only serves an encoder whose parity
	// coefficients are those of the default matrix; see gf256FixedParity.
	cbit bool
	// kernel is the generated function. It writes the bytes start, start+n) of every shard, and
	// leaves the bytes above the last whole iteration of n as they were. The table kernels read
	// matrix, which holds the coefficients of the call in the form of the dispatch table, and a
	// coefficient-bit kernel reads no matrix at all.
	kernel gf256KernelFunc
	// tail is the masked kernel of the row: the same shape over the bytes the kernel of the row
	// leaves below its last whole iteration. It reads and writes no byte at or above start+n. nil is
	// the common case, where those bytes go to the portable kernel.
	tail gf256KernelFunc
	// addKernel is the build of the kernel of the row that reads each of its outputs and binary XORs
	// what it computes into the bytes that stood there. A coding call that keeps what its outputs hold
	// runs addKernel in place of kernel. nil where the lowering holds no such build of this shape.
	addKernel gf256KernelFunc
}

// gf256Dispatch is the dispatch table of one set of CPU features.
type gf256Dispatch struct {
	// name names the table, for the report of a test.
	name string
	// ready reports whether the CPU has the features the kernels of the table are built with.
	ready func() bool
	// isa is the set of instruction sets that the kernels of the table are built with, as the options
	// of [WithAVX2] name them. A codec whose [isaMask] takes any one of them away does not run this
	// table. [New] then moves on to the next table of the architecture, down to the portable kernel.
	// The bit list of a table is the bit list of its ready function seen from the side of the options:
	// the readiness asks the CPU for the same sets.
	isa isaMask
	// rows are the rows of the table, in the order of preference. The rows of a shape stand in that
	// order, so a coefficient-bit row comes before the table row of its shape.
	rows []gf256Row
	// nibble is the vector length in bytes that the table kernels of the table build their nibble
	// blocks at. 0 is the value of a table whose kernels read the GFNI word of a coefficient
	// instead; see gf256Argument.
	nibble int

	// goroutineLimit is the largest count of goroutines one coding call of the kernels of this table
	// may start, which the tuning of [New] asks the kernel for; see kernelSpread.
	goroutineLimit int
	// small are the kernel pairs of the grid of 1 to gf256GroupMax inputs and 1 to gf256GroupMax
	// outputs. A grouped coding of a wider shape runs these pairs, one pair per shape of the grid.
	// nil is the table of a target that holds no kernel of the table family at all. No grouped coding
	// can be built from such a table.
	small []gf256Small
}

// gf256Small is the kernel pair of one shape of the grid of 1 to gf256GroupMax inputs and 1 to
// gf256GroupMax outputs. The first of the pair writes the outputs of the shape. The second has the
// same knobs and the same block, reads each of its outputs, and binary XORs what it computes into the
// bytes that stood there. A grouped coding writes the outputs of a group with the first and adds into
// them with the second.
//
// The pair of a shape whose setting codes more than 64 bytes per pass holds a second,
// wider build of both kernels. A coding of such a pair runs the wide kernel over the largest multiple
// of its pass that the count holds. The narrow kernel covers the rest, which is 0 or 64
// bytes.
type gf256Small struct {
	// inputs and outputs is the shape of the multiply the pair does.
	inputs, outputs int
	// bytes is the bytes one iteration of the block loop of the narrow kernels covers, as in gf256Row.
	bytes int
	// kernel writes the outputs of its shape and never reads them. addKernel reads them and binary
	// XORs into them. Both take the coefficient argument of their own shape, in the form the table
	// names.
	kernel    gf256KernelFunc
	addKernel gf256KernelFunc
	// wideBytes is the bytes one iteration of the block loop of the wide kernels covers, or 0 where the
	// pair holds no wide kernel. wideBytes is a whole count of bytes. wideKernel and wideAddKernel are
	// the wide builds of kernel and addKernel, or nil where the pair holds no wide kernel.
	wideBytes     int
	wideKernel    gf256KernelFunc
	wideAddKernel gf256KernelFunc
}

// gf256Kernel is the kernel of one encoder. An encoder holds one value of this type as its kernel.
type gf256Kernel struct {
	// plan codes the parity of the encoder. New builds it once.
	plan *gf256Plan
	// tables are the dispatch tables the encoder may run, in the order of preference. A coding call of
	// another matrix finds its kernels in them; see galois_gf256_call.go.
	tables []*gf256Dispatch
	// off is the set of instruction sets that the options of the encoder took away, which decided the
	// tables. The cache of plans is keyed on it, so that two encoders with different options never share
	// a plan.
	off isaMask
}

// spread is the sharing out of a coding call of a generated kernel. The range of one piece reaches a
// whole count of iterations of the widest block loop of the coding. One multiply of the family codes
// [gf256GroupMax] inputs and the same count of outputs. The table of the plan caps the goroutines of a
// call.
func (k *gf256Kernel) spread() kernelSpread {
	return kernelSpread{
		roundBytes:     max(k.plan.bytes, cacheLine),
		groupMax:       gf256GroupMax,
		goroutineLimit: k.plan.goroutineLimit,
	}
}

// name is the name of the generated kernels the encoder runs.
func (k *gf256Kernel) name() string {
	return k.plan.name
}

// code multiplies coefs with inputs into outputs over the bytes [start, stop) of every shard. A call of
// another matrix or another form than the plan was built for codes through the portable kernel, and so
// does a call that the plan refuses.
func (k *gf256Kernel) code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool) {
	if clear == k.plan.clear && bytes.Equal(coefs, k.plan.coefs) &&
		k.plan.code(inputs, outputs, start, stop) {
		return
	}
	tableKernel{}.code(coefs, inputs, outputs, start, stop, clear)
}

// gf256ShardsReach reports whether every input and every output holds the bytes [start, stop) that a
// call is told to code. A generated kernel reads and writes that range of every shard it is given,
// where the portable kernel stops at the shorter of the two shards of a pair.
func gf256ShardsReach(inputs, outputs [][]byte, start, stop int) bool {
	if start < 0 || stop < start {
		return false
	}
	for _, shard := range inputs {
		if len(shard) < stop {
			return false
		}
	}
	for _, shard := range outputs {
		if len(shard) < stop {
			return false
		}
	}
	return true
}

// gf256KernelOf returns the kernel that codes the blocks of an encoder: the plan of its parity coding, or
// the portable kernel where no dispatch table serves the CPU.
//
// coefs are the parity rows of the encoder, flat and row-major, and inputs and outputs are the counts of
// the shape. off is the set of instruction sets that the options of the codec took away, which keeps
// every table built with one of them out of the running.
func gf256KernelOf(coefs []byte, inputs, outputs int, off isaMask) kernel {
	tables := gf256Tables(off)
	if plan := gf256CallPlanOf(tables, inputs, outputs, coefs, true); plan != nil {
		return &gf256Kernel{plan: plan, tables: tables, off: off}
	}
	return tableKernel{}
}

// gf256GroupMax is the count of inputs and the count of outputs of one group of a grouped coding. The
// count is the width of the grid of shapes the tables of the architecture hold a kernel pair for.
const gf256GroupMax = 10

// gf256SmallOf returns the kernel pair of the shape within a dispatch table, or nil where the table
// holds none.
func gf256SmallOf(d *gf256Dispatch, inputs, outputs int) *gf256Small {
	for i := range d.small {
		if s := &d.small[i]; s.inputs == inputs && s.outputs == outputs {
			return s
		}
	}
	return nil
}

// gf256Matrix is one element of the coefficient argument that the kernels of a dispatch table read. The
// words leave every read of a matrix or of a table of a kernel aligned.
type gf256Matrix = uint64

// gf256Argument builds the coefficient argument of one kernel call: the coefficients of the inputs from
// inFrom on and of the outputs from outFrom on. coefs holds the matrix of the whole coding, flat and
// row-major with stride coefficients per row.
//
// The coefficient of input j in output i stands at place j*outputs+i. Where the table names a nibble
// length, a place holds a nibble block of twice that length. Otherwise a place holds the word of the
// affine transform.
func gf256Argument(d *gf256Dispatch, coefs []byte, stride, inFrom, inputs, outFrom, outputs int) []gf256Matrix {
	words := 1
	if d.nibble != 0 {
		words = 2 * d.nibble / 8
	}
	matrix := make([]gf256Matrix, inputs*outputs*words)
	for i := range outputs {
		row := coefs[(outFrom+i)*stride+inFrom:]
		for j, coef := range row[:inputs] {
			at := matrix[(j*outputs+i)*words:]
			if d.nibble == 0 {
				at[0] = gf256Affine(coef)
				continue
			}
			gf256NibbleBlock(&mulTable[coef], at[:words])
		}
	}
	return matrix
}

// gf256NibbleBlock fills block with the two nibble tables of the constant whose multiply row is row. The
// first half of the block repeats the 16-byte table of the low nibble, and the second half that of the
// high nibble. A shuffle that looks nibbles up in every 16 bytes of its operand on its own finds the
// table in each of them.
//
// The entry of a nibble is the product of the element that holds only that nibble. So any field whose
// multiply is linear over the bits of a byte can fill a block this way. The GF(2^8) field of Leopard is
// one of them.
func gf256NibbleBlock(row *[256]byte, block []uint64) {
	low := [2]uint64{binary.LittleEndian.Uint64(row[0:]), binary.LittleEndian.Uint64(row[8:])}
	var high [2]uint64
	for k := range 16 {
		high[k/8] |= uint64(row[k<<4]) << (8 * (k % 8))
	}
	half := len(block) / 2
	for w := range half {
		block[w] = low[w%2]
		block[half+w] = high[w%2]
	}
}

// gf256Affine is the 8x8 bit matrix of the multiply by c in the form the affine transform reads it as
// its matrix operand. The word of 1 is the identity 0x0102040810204080, and the word of 2 is
// 0x8001828488102040.
func gf256Affine(c byte) uint64 {
	return gf256AffineWords()[c]
}

// gf256AffineWords holds the word of [gf256Affine] of every coefficient. The first call builds it.
var gf256AffineWords = sync.OnceValue(func() *[256]uint64 {
	words := new([256]uint64)
	for c := range words {
		words[c] = gf256AffineOfRow(&mulTable[c])
	}
	return words
})

// gf256AffineOfRow is the matrix of [gf256Affine] for the constant whose multiply row is row. The entry
// of a power of two holds the product of the element that holds only that bit. A field whose multiply is
// linear over the bits of a byte can build the matrix from a multiply row, as the GF(2^8) field of
// Leopard does.
func gf256AffineOfRow(row *[256]byte) uint64 {
	var basis [8]byte
	for b := range basis {
		basis[b] = row[1<<b]
	}
	return gf256AffineOfBits(&basis)
}

// gf256AffineOfBits answers the matrix of a multiply that is linear over the bits of a byte. basis[b]
// holds the product of the byte that holds only bit b. Byte k of the word, counted from the high byte,
// holds the input bits whose product reaches output bit k.
func gf256AffineOfBits(basis *[8]byte) uint64 {
	var w uint64
	for b, product := range basis {
		for k := range 8 {
			w |= uint64(product>>(7-k)&1) << (8*k + b)
		}
	}
	return w
}

// gf256FixedParity reports whether coefs, the flat parity coefficients of an encoder of inputs data
// shards and outputs parity shards, are the parity rows of the default matrix of that shape. The
// kernels of the coefficient-bit family hold exactly those rows inside themselves, so a row of that
// family only serves an encoder whose parity is them.
func gf256FixedParity(coefs []byte, inputs, outputs int) bool {
	table := gf256CbitTable(inputs, outputs)
	if table == nil || len(coefs) != inputs*outputs {
		return false
	}
	for o, row := range table {
		for j, coef := range row {
			if coefs[o*inputs+j] != coef {
				return false
			}
		}
	}
	return true
}

// gf256Standing reports whether the instruction sets a dispatch table is built with are all still
// allowed to the codec whose option mask is off. A table of a taken-away set does not stand, which is
// what moves [New] on to the next table of the architecture.
func gf256Standing(d *gf256Dispatch, off isaMask) bool {
	return off&d.isa == 0
}

// gf256TablesTo appends to out the dispatch tables an encoder may run with the instruction sets of off
// taken away, and returns the longer list. A caller that hands it a list on its own stack walks the
// tables without an allocation. The order is the order of preference. The first table whose features
// the CPU has stands at the head, followed by every later table whose features the CPU also has.
//
// The architectures differ in why a later table is still usable. The four tables of amd64 run from
// the widest instruction set to the narrowest. So a CPU that has the sets of one table has those of
// every table behind it. A CPU that runs the sve256 table of arm64 has the ternary XOR of the SHA3
// extension too. A core with that XOR also runs the kernels built without it.
//
// A pin names one entry of gf256Dispatches. Subtracting gf256PinFirst, which the dispatch file of the
// architecture defines, turns a pin into an index of that array. A test that pins one table puts that
// table at the head and keeps the same tail. The pinned table is then the one an encoder of the test
// runs wherever it can. gf256TablesTo leaves out a table built with an instruction set that off took
// away, a pinned one included.
//
// A shape the table at the head serves with a row of its own never reaches a later table. A shape it
// cannot serve runs the kernels of a later table rather than the portable kernel.
func gf256TablesTo(out []*gf256Dispatch, off isaMask) []*gf256Dispatch {
	from := 0
	if gf256Pinned != gf256PinAuto {
		if d := gf256DispatchOfPin(gf256Pinned); gf256Standing(d, off) {
			out = append(out, d)
		}
		from = gf256Pinned - gf256PinFirst + 1
	}
	for i := from; i < len(gf256Dispatches); i++ {
		if d := &gf256Dispatches[i]; d.ready() && gf256Standing(d, off) {
			out = append(out, d)
		}
	}
	return out
}

// gf256Tables returns the dispatch tables an encoder may run with the instruction sets of off taken
// away, in the order of preference that gf256TablesTo builds.
func gf256Tables(off isaMask) []*gf256Dispatch {
	return gf256TablesTo(make([]*gf256Dispatch, 0, len(gf256Dispatches)), off)
}

// gf256Pinned is the pinned dispatch table of this run of the package. A test writes it before it builds
// an encoder, so that one machine reaches every table its CPU can run. The dispatch file of the
// architecture names the pins, which count the entries of gf256Dispatches from gf256PinFirst.
// gf256PinAuto leaves the choice to the order of preference.
var gf256Pinned = gf256PinAuto

const (
	gf256PinAuto  = 0
	gf256PinFirst = 1
)

// gf256DispatchOfPin answers the dispatch table that pin names.
func gf256DispatchOfPin(pin int) *gf256Dispatch {
	return &gf256Dispatches[pin-gf256PinFirst]
}
