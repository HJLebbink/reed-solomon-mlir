//go:build !appengine && !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"strconv"
	"sync/atomic"
)

// The coding call of a matrix other than the parity rows of the encoder.
//
// New chooses the kernel of an encoder for one matrix of one shape: the parity rows of that encoder
// over the shape of the encoder. Every other coding call of the package multiplies another matrix, of
// another shape. Some of those calls keep what their outputs already hold, so none of them can run what
// New built. This file builds the kernel of such a call. The build finds the row of the shape of the
// call in the tables the encoder may run. Where no table holds a row of the shape, the build takes the
// kernel pair of that shape. Where the shape is wider than the grid of pairs, the build takes the groups
// of pairs that cover it. The build then makes the coefficient argument of those kernels from the
// coefficients of the call itself.
//
// The matrix of a rebuild follows from the pattern of shards a reader lost. A storage server that
// rebuilds the same pattern codes the same matrix for every block of the object. The plan of a coding is
// therefore kept in a table of plans, keyed on the coding the plan was built for. A call of a coding the
// table knows runs the kernels of the first such call, with the coefficient argument that call built.
//
// A coding that keeps what its outputs hold needs the build of a kernel that binary XORs into its
// outputs. Every kernel pair of the grid of pairs holds that build next to the kernel that writes its
// outputs, so a shape the grid covers is served either way. A row of the grid keeps the pair of its own
// shape at hand. A row of a shape outside the grid names the build itself where the lowering generated
// one.

// gf256KernelFunc is the one shape every generated kernel of a dispatch table has. A kernel codes the
// shape of the row or of the kernel pair that names it, over the bytes [start, start+n) of every shard it
// is given. The kernel reads matrix, the coefficient argument of that shape.
type gf256KernelFunc = func(matrix []gf256Matrix, in, out [][]byte, start, n int)

// gf256Part is one generated kernel call of a coding plan. The part names the kernel to run, the
// coefficient argument the kernel reads, and the corner of the inputs and the outputs of the coding. The
// kernel is the one that writes its outputs where the coding may overwrite them, and the build that
// binary XORs into them where the coding keeps what they hold. Where the kernel pair of the corner has a
// wide build, the part names it too, with the bytes its block loop covers.
type gf256Part struct {
	kernel gf256KernelFunc
	matrix []gf256Matrix
	// wideKernel is the wide build of kernel, and wideBytes the bytes one iteration of its block loop
	// covers. Both name no kernel where the pair of the corner holds no wide build.
	wideKernel gf256KernelFunc
	wideBytes  int
	// inFrom and outFrom are where the corner of the coding starts, and inputs and outputs is its
	// shape.
	inFrom, outFrom, inputs, outputs int
}

// gf256Plan is the coding of one matrix by the generated kernels of the shape of that matrix. A plan
// holds the parts the coding is made of, the bytes one iteration of their block loop covers, and the
// coefficients the parts were built for. A plan holds nothing a call changes, so one plan serves every
// call of the same coding from any goroutine.
type gf256Plan struct {
	// name is the name of the kernels the plan runs. A plan of one row carries the name of the row of
	// the shape. A plan of pairs carries "groups of" followed by the shape those pairs cover together.
	name string
	// parts are the generated kernel calls of the coding, in the order they run. A coding that keeps
	// what its outputs hold and whose every coefficient is zero has no part, because it runs no kernel.
	parts []gf256Part
	// coefs are the coefficients the plan was built for, flat and row-major, one row per output. The
	// portable kernel of the bytes a block loop leaves below its last whole iteration reads them.
	coefs []byte
	// inputs and outputs is the shape of the coding. clear tells whether the coding writes its outputs
	// or keeps what they hold. bytes is the bytes one iteration of the block loop covers. The plan
	// holds the kernels of the one form of the outputs it was built for, so a call of the other form
	// runs no part of it.
	inputs, outputs int
	clear           bool
	bytes           int
	// tail is the masked kernel of the row of the shape, which writes the bytes the kernel of the row
	// leaves below its last whole iteration. Only a plan of one part that writes its outputs has one.
	tail gf256KernelFunc
}

// code codes inputs into outputs over the bytes [start, stop) of every shard with the parts of the plan.
// It answers false where the call does not fit the plan, which is where the caller codes it through the
// portable kernel instead.
//
// The parts cover the bytes of the range rounded down to one of their iterations. Where one part codes
// the whole coding and its row has a masked kernel, that kernel covers what is left. Otherwise the
// portable kernel covers the rest, in the form that keeps what the outputs hold when the plan does too.
//
// A part with a wide kernel codes the head of the range with that kernel, over the largest multiple of
// its pass that the range holds. The narrow kernel of the part covers the rest. The range of a plan is a
// multiple of the widest narrow pass of its parts, so the count the narrow kernel covers is a multiple
// of its own pass.
func (p *gf256Plan) code(inputs, outputs [][]byte, start, stop int) bool {
	if len(p.parts) == 0 {
		// The coding adds nothing to its outputs, which is the whole of what it does.
		return true
	}
	if len(inputs) != p.inputs || len(outputs) != p.outputs ||
		!gf256ShardsReach(inputs, outputs, start, stop) {
		return false
	}
	n := stop - start
	whole := n &^ (p.bytes - 1)
	if whole == 0 {
		return false
	}
	for i := range p.parts {
		part := &p.parts[i]
		in := inputs[part.inFrom : part.inFrom+part.inputs]
		out := outputs[part.outFrom : part.outFrom+part.outputs]
		head := 0
		if part.wideKernel != nil {
			head = whole &^ (part.wideBytes - 1)
			if head != 0 {
				part.wideKernel(part.matrix, in, out, start, head)
			}
		}
		if head != whole {
			part.kernel(part.matrix, in, out, start+head, whole-head)
		}
	}
	if whole == n {
		return true
	}
	if p.tail != nil {
		p.tail(p.parts[0].matrix, inputs, outputs, start+whole, n-whole)
		return true
	}
	tableKernel{}.code(p.coefs, inputs, outputs, start+whole, stop, p.clear)
	return true
}

// codeOther multiplies a matrix other than the parity rows the kernel of the encoder was built for.
// codeOther finds the kernels of the shape of this call in the tables the encoder may run. The build
// makes the coefficient argument of those kernels from coefs. The call then runs the kernels over the
// range, where a table holds the kernels that shape needs. A call of a shape no table serves goes to the
// portable kernel. So does a call that keeps what its outputs hold where no kernel of the shape binary
// XORs into them.
func (k *gf256Kernel) codeOther(coefs []byte, inputs, outputs [][]byte, start, stop int, clear bool) {
	if plan := gf256PlanCached(k.tables, k.off, len(inputs), len(outputs), coefs, clear); plan != nil {
		if plan.code(inputs, outputs, start, stop) {
			gf256CountCall(true)
			return
		}
	}
	gf256CountCall(false)
	tableKernel{}.code(coefs, inputs, outputs, start, stop, clear)
}

// gf256Calls counts the two outcomes of a coding call of a matrix other than the parity of the encoder.
// The outcomes are the calls that ran generated kernels and the calls that went to the portable kernel.
type gf256Calls struct {
	kernels, portable atomic.Int64
}

// gf256CallCount points at the counters of the test that is collecting them, or at nothing. A coding
// call reads the pointer and, where a test set it, adds one to a counter, so the collection costs a
// call nothing where no test asked for it.
var gf256CallCount atomic.Pointer[gf256Calls]

// gf256CountCall adds one call of one outcome to the counters a test is collecting.
func gf256CountCall(ranKernels bool) {
	count := gf256CallCount.Load()
	if count == nil {
		return
	}
	if ranKernels {
		count.kernels.Add(1)
		return
	}
	count.portable.Add(1)
}

// gf256CallPlan is the plan a coding call of these coefficients, shard counts and clear form runs on
// the tables of the CPU. The answer is nil where such a call runs the portable kernel. The tests of the
// dispatch count the calls that have no plan.
func gf256CallPlan(inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	return gf256CallPlanOf(gf256Tables(0), inputs, outputs, coefs, clear)
}

// gf256CallPlanOf returns the plan of the coding of coefs over the shape of inputs shards and outputs
// shards on one of the tables. The answer is nil where no table holds the kernels that coding needs.
// coefs holds one row of coefficients per output, flat and row-major, as the kernel interface takes
// them.
func gf256CallPlanOf(tables []*gf256Dispatch, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	if inputs < 1 || outputs < 1 || len(coefs) != inputs*outputs {
		return nil
	}
	rows := make(matrix, outputs)
	for i := range rows {
		rows[i] = coefs[i*inputs : (i+1)*inputs]
	}
	for _, d := range tables {
		if p := gf256CallPlanOfTable(d, rows, inputs, outputs, coefs, clear); p != nil {
			return p
		}
	}
	return nil
}

// gf256CallPlanOfTable returns the plan of the coding within one dispatch table. The answer is nil
// where the table holds neither a row that serves the coding nor the kernel pairs a grouped coding of
// the shape needs.
func gf256CallPlanOfTable(d *gf256Dispatch, rows matrix, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	if r := gf256PlanRow(d, inputs, outputs); r != nil {
		if p := gf256PlanOfRow(d, r, rows, inputs, outputs, coefs, clear); p != nil {
			return p
		}
	}
	return gf256PlanOfGroups(d, rows, inputs, outputs, coefs, clear)
}

// gf256PlanRow returns the table row that codes the shape of a coding: the row of that shape that is not
// of the coefficient-bit family. A coefficient-bit row holds the parity coefficients of one matrix
// inside itself and reads no argument, so it codes that parity and no coding of another matrix.
func gf256PlanRow(d *gf256Dispatch, inputs, outputs int) *gf256Row {
	for i := range d.rows {
		r := &d.rows[i]
		if r.inputs == inputs && r.outputs == outputs && !r.cbit {
			return r
		}
	}
	return nil
}

// gf256PlanOfRow returns the plan that codes the whole shape of a coding with one call of a row. The
// row names the setting of its shape that measured fastest on a machine of the table. The row names the
// masked kernel that writes what its block loop leaves. That kernel writes its outputs, so it serves
// only a coding that may overwrite them.
//
// A coding that keeps what its outputs hold needs the build of the row that binary XORs into them. The
// row names that build where the lowering generated one of its shape. Otherwise the kernel pair of the
// same shape holds the build. The plan then rounds the range of the call down to an iteration of that
// pair and leaves what is left to the portable kernel. The masked kernel of the row belongs to the
// kernel of the row. A row with neither answers nil, and the coding is planned as groups instead. Where
// the pair of the shape holds a wide build of its add kernel, the plan holds it too, and gf256Plan.code
// runs it over the head of the range.
func gf256PlanOfRow(d *gf256Dispatch, r *gf256Row, rows matrix, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	kernel, block, tail := r.kernel, r.bytes, r.tail
	var wide gf256KernelFunc
	var wideBytes int
	if !clear {
		kernel, block, tail = nil, 0, nil
		if r.addKernel != nil {
			kernel, block = r.addKernel, r.bytes
		} else if s := gf256SmallOf(d, inputs, outputs); s != nil {
			kernel, block = s.addKernel, s.bytes
			wide, wideBytes = s.wideAddKernel, s.wideBytes
		}
		if kernel == nil {
			return nil
		}
	}
	return &gf256Plan{
		name: r.name,
		parts: []gf256Part{{
			kernel: kernel, matrix: gf256Argument(d, r, rows),
			wideKernel: wide, wideBytes: wideBytes, inputs: inputs, outputs: outputs,
		}},
		coefs:  coefs,
		inputs: inputs, outputs: outputs, clear: clear, bytes: block, tail: tail,
	}
}

// gf256PlanOfGroups returns the plan that codes the shape of a coding with the kernel pairs of the
// grid. The plan cuts the inputs into groups of at most gf256GroupMax and the outputs into groups of at
// most gf256GroupMax. Every pair of a group of inputs and a group of outputs is one call of the pair of
// that shape. gf256KernelOfTable asks for this plan for the encoder of a shape no row of a table covers.
// gf256CallPlanOfTable asks for the plan for a coding call of such a shape. The two asks keep the rule
// that cuts a shape into groups in one place. Where the coding writes its outputs, the group of inputs at
// the head of an output group writes them. Every later group of inputs of that output group binary XORs
// into them. Where the coding keeps what the outputs hold, every group binary XORs into them.
//
// A group whose coefficients are all zero adds nothing and is left out of the plan. A coding whose every
// coefficient is zero therefore runs no kernel at all. The portable kernel of the bytes a block loop
// leaves codes zero into the outputs, which changes nothing either.
//
// A part of a pair that holds a wide build names that build. gf256Plan.code then runs the wide kernel of
// the part over the head of the range, and the narrow kernel of the part over the rest.
func gf256PlanOfGroups(d *gf256Dispatch, rows matrix, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	var parts []gf256Part
	block := 0
	for outFrom := 0; outFrom < outputs; outFrom += gf256GroupMax {
		o := min(outputs-outFrom, gf256GroupMax)
		for inFrom := 0; inFrom < inputs; inFrom += gf256GroupMax {
			i := min(inputs-inFrom, gf256GroupMax)
			s := gf256SmallOf(d, i, o)
			if s == nil {
				return nil
			}
			block = max(block, s.bytes)
			kernel, wide, writes := s.addKernel, s.wideAddKernel, false
			if clear && inFrom == 0 {
				kernel, wide, writes = s.kernel, s.wideKernel, true
			}
			if kernel == nil {
				return nil
			}
			if !writes && gf256CoefsZero(coefs, inputs, i, inFrom, o, outFrom) {
				continue
			}
			parts = append(parts, gf256Part{
				kernel:     kernel,
				matrix:     gf256GroupArgument(d, rows, i, inFrom, o, outFrom),
				wideKernel: wide, wideBytes: s.wideBytes,
				inFrom: inFrom, outFrom: outFrom, inputs: i, outputs: o,
			})
		}
	}
	return &gf256Plan{
		name:   "groups of " + strconv.Itoa(inputs) + "x" + strconv.Itoa(outputs),
		parts:  parts,
		coefs:  coefs,
		inputs: inputs, outputs: outputs, clear: clear, bytes: block,
	}
}

// gf256CoefsZero reports whether the coefficients of one corner of a coding are all zero. coefs holds
// the matrix flat and row-major with stride coefficients per row; the corner covers inputs coefficients
// of the rows from outFrom on, starting at inFrom.
func gf256CoefsZero(coefs []byte, stride, inputs, inFrom, outputs, outFrom int) bool {
	for i := 0; i < outputs; i++ {
		head := (outFrom+i)*stride + inFrom
		for _, coef := range coefs[head : head+inputs] {
			if coef != 0 {
				return false
			}
		}
	}
	return true
}

// The table of plans. A coding call looks its plan up by the coding it is: the coefficients, the shape,
// the clear form, and the table the encoders of the run were chosen from. The table is open addressed
// and of fixed size, so a call reads one word per slot it probes and writes nothing at all on a hit.
const (
	// gf256PlanSlots is the count of slots of the table, a power of two.
	gf256PlanSlots = 256
	// gf256PlanProbe is the count of consecutive slots a lookup reads before it builds the plan again.
	gf256PlanProbe = 4
	// gf256PlanMaxCoefs is the widest matrix the table holds a plan for. A coding wider than that is not
	// one a storage server repeats, so its argument is cheaper to build per call than to hold.
	gf256PlanMaxCoefs = 256

	gf256PlanMask = gf256PlanSlots - 1
)

// gf256PlanTable holds the plans the package built, one per coding.
var gf256PlanTable [gf256PlanSlots]atomic.Pointer[gf256PlanEntry]

// gf256PlanEntry is one slot of that table: a plan and the coding it was built for, which a lookup
// compares with the arguments of its own call. coefs is the private copy the plan reads.
type gf256PlanEntry struct {
	plan    *gf256Plan
	coefs   []byte
	hash    uint64
	pin     int
	off     isaMask
	inputs  int
	outputs int
	clear   bool
}

// gf256PlanCached returns the plan of a coding, from the table of plans where that table holds one for
// it. tables are the dispatch tables of the encoder and off the instruction sets its options took away,
// which decided those tables. The plan of a coding wider than gf256PlanMaxCoefs coefficients is built
// per call and not kept.
func gf256PlanCached(tables []*gf256Dispatch, off isaMask, inputs, outputs int, coefs []byte,
	clear bool) *gf256Plan {
	if inputs < 1 || outputs < 1 || len(coefs) != inputs*outputs ||
		inputs*outputs > gf256PlanMaxCoefs {
		return gf256CallPlanOf(tables, inputs, outputs, coefs, clear)
	}
	hash := gf256PlanHash(inputs, outputs, clear, off, coefs)
	for i := range gf256PlanProbe {
		entry := gf256PlanTable[(hash+uint64(i))&gf256PlanMask].Load()
		if entry == nil {
			break
		}
		if entry.hash == hash && entry.inputs == inputs && entry.outputs == outputs &&
			entry.clear == clear && entry.pin == gf256Pinned && entry.off == off &&
			bytes.Equal(entry.coefs, coefs) {
			return entry.plan
		}
	}
	plan := gf256CallPlanOf(tables, inputs, outputs, coefs, clear)
	if plan == nil {
		return nil
	}
	held := make([]byte, len(coefs))
	copy(held, coefs)
	plan.coefs = held
	gf256PlanTable[hash&gf256PlanMask].Store(&gf256PlanEntry{
		plan: plan, coefs: held, hash: hash, pin: gf256Pinned, off: off,
		inputs: inputs, outputs: outputs, clear: clear,
	})
	return plan
}

// gf256PlanHash is the hash of a coding. The hash covers the coefficients, the shape, the form the
// outputs are in, the table a test pinned the encoders to, and the instruction sets the options took
// away. The last two decide the tables a plan was built from.
func gf256PlanHash(inputs, outputs int, clear bool, off isaMask, coefs []byte) uint64 {
	const (
		offset uint64 = 0xcbf29ce484222325
		prime  uint64 = 0x100000001b3
	)
	h := offset
	for _, coef := range coefs {
		h = (h ^ uint64(coef)) * prime
	}
	h = (h ^ uint64(inputs)) * prime
	h = (h ^ uint64(outputs)<<8) * prime
	h = (h ^ uint64(gf256Pinned)<<16) * prime
	h = (h ^ uint64(off)<<24) * prime
	if clear {
		h ^= 0x9e3779b97f4a7c15
	}
	return h
}
