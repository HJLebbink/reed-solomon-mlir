//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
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
// This file holds what the architectures share: the row and table types, the kernel that runs a row,
// and the choice of the row. The tables themselves live in galois_gf256_dispatch_amd64.go and
// galois_gf256_dispatch_arm64.go, with the order in which they are preferred. The same two files hold
// the features that gate the tables, the element type of the coefficient argument, and the builder of
// that argument. The kernels of one architecture read their coefficients in the form their own target
// gives them.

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
	// coefficient-bit kernel reads no matrix at all. The element type of that argument, which
	// gf256Matrix names, belongs to the architecture of the table.
	kernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)
	// tail is the masked kernel of the row: the same shape over the bytes the kernel of the row
	// leaves below its last whole iteration. It reads and writes no byte at or above start+n. nil is
	// the common case, where those bytes go to the portable kernel.
	tail func(matrix []gf256Matrix, in, out [][]byte, start, n int)
	// addKernel is the build of the kernel of the row that reads each of its outputs and binary XORs
	// what it computes into the bytes that stood there. A coding call that keeps what its outputs hold
	// runs addKernel in place of kernel. nil where the lowering holds no such build of this shape.
	addKernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)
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
	// instead. The builder of the argument of a table reads this field; see gf256Argument of the
	// architecture.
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
// The pair of a shape whose setting codes more than gf256PairBlock bytes per pass holds a second,
// wider build of both kernels. A coding of such a pair runs the wide kernel over the largest multiple
// of its pass that the count holds. The narrow kernel covers the rest, which is 0 or gf256PairBlock
// bytes.
type gf256Small struct {
	// inputs and outputs is the shape of the multiply the pair does.
	inputs, outputs int
	// bytes is the bytes one iteration of the block loop of the narrow kernels covers, as in gf256Row.
	bytes int
	// kernel writes the outputs of its shape and never reads them. addKernel reads them and binary
	// XORs into them. Both take the coefficient argument of their own shape, in the form the table
	// names.
	kernel    func(matrix []gf256Matrix, in, out [][]byte, start, n int)
	addKernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)
	// wideBytes is the bytes one iteration of the block loop of the wide kernels covers, or 0 where the
	// pair holds no wide kernel. wideBytes is a whole count of bytes. wideKernel and wideAddKernel are
	// the wide builds of kernel and addKernel, or nil where the pair holds no wide kernel.
	wideBytes     int
	wideKernel    func(matrix []gf256Matrix, in, out [][]byte, start, n int)
	wideAddKernel func(matrix []gf256Matrix, in, out [][]byte, start, n int)
}

// gf256PairBlock is the bytes one piece of the work of upstream holds. A wide kernel of a pair of the
// grid codes the head of a count, and the narrow kernel codes the rest, which is 0 or this many bytes.
const gf256PairBlock = 64

// gf256Kernel is the kernel of one encoder: a row of a dispatch table with the coefficient argument
// of that encoder built for it. Where the table holds no row of the shape of the encoder, the kernel
// is the plan of the grouped coding that covers that shape. An encoder holds one value of this type
// as its kernel.
type gf256Kernel struct {
	// row is the row the encoder runs, which points into the dispatch table, or nil for the grouped
	// coding below.
	row *gf256Row
	// coefs are the parity coefficients the argument was built from. A call that passes other
	// coefficients codes a different matrix, so it goes to the portable kernel.
	coefs []byte
	// matrix is the coefficient argument of the row, built once here. A coefficient-bit kernel reads
	// nothing, and its argument is nil.
	matrix []gf256Matrix
	// inputs and outputs is the shape of the encoder, which the row covers or the plan of the grouped
	// coding covers together.
	inputs, outputs int
	// plan is the grouped coding of the shape, and nil for the coding of one row. The plan of a
	// grouped coding is built once, for the coding that writes its outputs, and its parts are the
	// kernel calls that cover the shape.
	plan *gf256Plan
	// bytes is the bytes one iteration of the block loop covers. A coding call rounds the range of its
	// own call down to this count: that of the row, or the widest of the parts of the plan.
	bytes int
	// tables are the dispatch tables the encoder of this kernel may run, in the order of preference. A
	// coding call of another matrix looks the row of its own shape up in them; see galois_gf256_call.go.
	tables []*gf256Dispatch
	// off is the set of instruction sets that the options of the encoder took away, which decided the
	// tables. The plans of galois_gf256_call.go are kept per set, so that two encoders with different
	// options never share a plan.
	off isaMask
	// limit is the largest count of goroutines one coding call of the table this kernel came from may
	// start, which [New] caps the goroutine count of the codec with.
	limit int
}

// spread is the sharing out of a coding call of a generated kernel. The range of one piece reaches a
// whole count of iterations of the widest block loop of the coding. One multiply of the family codes
// [gf256GroupMax] inputs and the same count of outputs. The kernels of the table the kernel came from
// cap a call at their own count of goroutines.
func (k *gf256Kernel) spread() kernelSpread {
	return kernelSpread{
		roundBytes:     max(k.bytes, cacheLine),
		groupMax:       gf256GroupMax,
		goroutineLimit: k.limit,
	}
}

// name is the name of the generated kernels the encoder runs. A coding of one row reports the name of
// its row. A grouped coding reports the name of its plan, which names the shape those groups code
// together. The tests of the dispatch name the kernel of every group of the grid on its own.
func (k *gf256Kernel) name() string {
	if k.row != nil {
		return k.row.name
	}
	return k.plan.name
}

// code multiplies coefs with inputs into outputs over the bytes [start, stop) of every shard. A
// coding of one row runs the kernel of the row the encoder chose. A grouped coding runs the parts of
// the plan that code the shape of the encoder.
//
// A call of another matrix, of another shape, or of shards too short for the range codes through the
// portable kernel instead. So does a grouped call of the other form of the outputs. A plan holds the
// kernels of the one form the plan was built for, and the portable kernel writes or adds into the
// outputs the way the call asks. The kernel of the row covers the bytes of the range rounded down to
// one of its iterations. The masked kernel of the row covers what is left where the row has one, and
// the portable kernel covers those bytes otherwise. A grouped coding rounds the range down to one
// iteration of the widest of its parts. The parts do not share a masked kernel, so what that leaves
// goes to the portable kernel.
func (k *gf256Kernel) code(coefs []byte, inputs [][]byte, outputs [][]byte, start, stop int, clear bool) {
	if k.plan != nil {
		if clear == k.plan.clear && bytes.Equal(coefs, k.coefs) &&
			k.plan.code(inputs, outputs, start, stop) {
			return
		}
		tableKernel{}.code(coefs, inputs, outputs, start, stop, clear)
		return
	}
	if !clear || len(inputs) != k.inputs || len(outputs) != k.outputs ||
		!bytes.Equal(coefs, k.coefs) || !gf256ShardsReach(inputs, outputs, start, stop) {
		tableKernel{}.code(coefs, inputs, outputs, start, stop, clear)
		return
	}
	n := stop - start
	whole := n &^ (k.bytes - 1)
	if whole == 0 {
		tableKernel{}.code(coefs, inputs, outputs, start, stop, true)
		return
	}
	k.row.kernel(k.matrix, inputs, outputs, start, whole)
	if whole == n {
		return
	}
	if k.row.tail != nil {
		k.row.tail(k.matrix, inputs, outputs, start+whole, n-whole)
		return
	}
	tableKernel{}.code(coefs, inputs, outputs, start+whole, stop, true)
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

// gf256KernelOf returns the kernel that codes the blocks of an encoder. Where a dispatch table the CPU
// runs holds a row of the shape, the answer is the generated kernel of that row. Where the table holds
// no row of the shape, the answer is the groups of the kernel pairs of that table. Where no table
// serves the CPU at all, the answer is the portable kernel.
//
// rows are the parity rows of the encoder, one per output shard. coefs are the same rows flat and
// row-major as a kernel takes them, and inputs and outputs are the counts of the shape. off is the
// set of instruction sets that the options of the codec took away, which keeps every table built with
// one of them out of the running.
//
// The tables are tried in the order of preference. A table behind the chosen one is tried too, because
// a CPU that has the instructions of one of these tables has those of every table behind it. A target
// that holds no kernel of the table family therefore reaches the kernels of the target behind it
// rather than the portable kernel.
//
// The row of a shape that has a coefficient-bit row is that row, where the parity coefficients are
// those the kernel holds. The coefficient-bit kernel folds the whole multiply of the shape with fewer
// multiplies than a table kernel spends on it. The table row of the shape serves every other matrix.
func gf256KernelOf(rows matrix, coefs []byte, inputs, outputs int, off isaMask) kernel {
	tables := gf256Tables(off)
	for _, d := range tables {
		if k := gf256KernelOfTable(d, rows, coefs, inputs, outputs); k != nil {
			k.(*gf256Kernel).tables = tables
			k.(*gf256Kernel).off = off
			return k
		}
	}
	return tableKernel{}
}

// gf256KernelOfTable returns the kernel of the shape within one dispatch table. The answer is nil
// where the table holds neither a row of the shape nor the kernel pairs a grouped coding of the shape
// needs.
//
// A row of the shape is the answer where the table has one that the matrix of the encoder allows. The
// row names the setting of the shape that measured fastest on a machine of the table. A row of the
// shape is also the answer where the row is wider than the groups of the grid. That is why a shape of
// 12 inputs and 4 outputs runs the row of 12x4 of the tables that hold one, rather than two groups of
// ten inputs. Where no row serves the shape, gf256PlanOfGroups cuts the shape into the groups of the
// grid.
func gf256KernelOfTable(d *gf256Dispatch, rows matrix, coefs []byte, inputs, outputs int) kernel {
	fixed := gf256FixedParity(coefs, inputs, outputs)
	for i := range d.rows {
		r := &d.rows[i]
		if r.inputs != inputs || r.outputs != outputs || (r.cbit && !fixed) {
			continue
		}
		return &gf256Kernel{
			row: r, coefs: coefs, matrix: gf256Argument(d, r, rows),
			inputs: inputs, outputs: outputs, bytes: r.bytes, limit: d.goroutineLimit,
		}
	}
	plan := gf256PlanOfGroups(d, rows, inputs, outputs, coefs, true)
	if plan == nil {
		return nil
	}
	return &gf256Kernel{coefs: coefs, inputs: inputs, outputs: outputs, plan: plan,
		bytes: plan.bytes, limit: d.goroutineLimit}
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

// gf256Block is the size of one coefficient block of the nibble form, in bytes. A block holds the two
// table vectors of one coefficient. The size is the widest data vector of the targets that read a
// nibble block.
const gf256Block = 64

// gf256NibbleBlock fills block with the two nibble tables of the multiply by coef, the way a table
// kernel of a nibble target reads them. The 16-byte table of the low nibble stands at the head of the
// block, and that of the high nibble 32 bytes into it. Each table is repeated as far as the vector
// length of the target reaches. A nibble target looks up with a shuffle that works on the two 16-byte
// halves of its operand on their own. gf256NibbleBlock leaves the bytes that vectorLen does not reach
// as they were, and the caller hands a block that is clear.
func gf256NibbleBlock(coef byte, vectorLen int, block *[gf256Block]byte) {
	gf256NibbleBlockOfRow(&mulTable[coef], vectorLen, block)
}

// gf256NibbleBlockOfRow fills block the way [gf256NibbleBlock] does, for the constant whose multiply
// row is row. The entry of a nibble is the product of the element that holds only that nibble. A
// multiply by one constant splits over the two nibbles of an element. So any field whose multiply is
// linear over the bits can fill a block this way. The GF(2^8) field of Leopard is one of them.
func gf256NibbleBlockOfRow(row *[256]byte, vectorLen int, block *[gf256Block]byte) {
	for k := 0; k < 16; k++ {
		low := row[byte(k)]
		high := row[byte(k<<4)]
		for p := k; p < vectorLen; p += 16 {
			block[p] = low
			block[gf256Block/2+p] = high
		}
	}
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

// gf256Chosen returns the dispatch table that the encoders of this program run with the instruction
// sets of off taken away. The answer is nil where no table serves the CPU, and every call then runs
// the portable kernel. The answer is the table at the head of the order of preference that
// gf256TablesTo builds.
func gf256Chosen(off isaMask) *gf256Dispatch {
	// The list lives on the stack of this call, so the walk of the tables allocates nothing.
	var list [len(gf256Dispatches)]*gf256Dispatch
	if tables := gf256TablesTo(list[:0], off); len(tables) > 0 {
		return tables[0]
	}
	return nil
}

// gf256PinAuto is the value gf256Pinned holds when no test has pinned the choice of table. Then New
// runs the tables of the architecture in order and takes the first one the CPU supports and the
// options of the codec left allowed. A test pins one table by the constant of that table's own file.
const gf256PinAuto = 0
