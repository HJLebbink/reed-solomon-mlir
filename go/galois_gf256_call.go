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
	// goroutineLimit is that of the dispatch table the parts come from.
	goroutineLimit int
	// tail is the masked kernel of the row of the shape, which writes the bytes the kernel of the row
	// leaves below its last whole iteration. Only a plan of one part that writes its outputs has one.
	tail gf256KernelFunc
}

// code codes inputs into outputs over the bytes [start, stop) of every shard. It answers false where the
// call does not fit the plan. The caller then codes it through the portable kernel.
//
// The parts code the whole iterations of the range. The bytes behind them go to the masked kernel of the
// row where the plan has one. A plan that writes its outputs codes the last whole iteration of the range
// once more otherwise, because writing a byte twice leaves the same byte. The portable kernel codes what
// is left where neither serves.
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
	if whole != 0 {
		p.run(inputs, outputs, start, whole)
	}
	switch {
	case whole == n:
	case p.tail != nil:
		p.tail(p.parts[0].matrix, inputs, outputs, start+whole, n-whole)
	case p.clear && whole != 0:
		p.run(inputs, outputs, stop-p.bytes, p.bytes)
	default:
		tableKernel{}.code(p.coefs, inputs, outputs, start+whole, stop, p.clear)
	}
	return true
}

// run runs the parts over the n bytes from start on, which are whole iterations of every part.
//
// A part with a wide kernel codes the head of the range with that kernel, over the largest multiple of
// its pass that the range holds. The narrow kernel of the part codes the rest.
func (p *gf256Plan) run(inputs, outputs [][]byte, start, n int) {
	for i := range p.parts {
		part := &p.parts[i]
		in := inputs[part.inFrom : part.inFrom+part.inputs]
		out := outputs[part.outFrom : part.outFrom+part.outputs]
		head := 0
		if part.wideKernel != nil {
			head = n &^ (part.wideBytes - 1)
			if head != 0 {
				part.wideKernel(part.matrix, in, out, start, head)
			}
		}
		if head != n {
			part.kernel(part.matrix, in, out, start+head, n-head)
		}
	}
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

// gf256CallPlanOf returns the plan of the coding of coefs over inputs and outputs shards, from the first
// of the tables that holds the kernels of the coding. The answer is nil where none does. coefs holds one
// row of coefficients per output, flat and row-major, as the kernel interface takes them.
//
// The tables come in the order of preference. A CPU that has the instructions of one of them has those of
// every table behind it. A shape that the first table cannot serve therefore runs the kernels of a later
// table rather than the portable kernel.
func gf256CallPlanOf(tables []*gf256Dispatch, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	if inputs < 1 || outputs < 1 || len(coefs) != inputs*outputs {
		return nil
	}
	for _, d := range tables {
		p := gf256PlanOfRow(d, inputs, outputs, coefs, clear)
		if p == nil {
			p = gf256PlanOfGroups(d, inputs, outputs, coefs, clear)
		}
		if p != nil {
			p.coefs, p.inputs, p.outputs, p.clear = coefs, inputs, outputs, clear
			p.goroutineLimit = d.goroutineLimit
			return p
		}
	}
	return nil
}

// gf256PlanOfRow returns the plan that codes the whole shape with one call of a row of the table, or nil
// where no row serves the coding. The caller fills in what every plan holds.
//
// The rows of a shape stand in the order of preference. A coefficient-bit row holds the parity of the
// default matrix inside itself. It therefore serves only the coding that writes exactly that parity.
//
// A coding that keeps what its outputs hold needs the build of the row that binary XORs into them. Where
// the lowering generated none, the kernel pair of the same shape holds one. The masked kernel of a row
// writes its outputs, so such a coding has none.
func gf256PlanOfRow(d *gf256Dispatch, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	for i := range d.rows {
		r := &d.rows[i]
		if r.inputs != inputs || r.outputs != outputs {
			continue
		}
		part := gf256Part{kernel: r.kernel, inputs: inputs, outputs: outputs}
		block, tail := r.bytes, r.tail
		if r.cbit {
			if !clear || !gf256FixedParity(coefs, inputs, outputs) {
				continue
			}
		} else {
			part.matrix = gf256Argument(d, coefs, inputs, 0, inputs, 0, outputs)
		}
		if !clear {
			part.kernel, tail = r.addKernel, nil
			if s := gf256SmallOf(d, inputs, outputs); r.addKernel == nil && s != nil {
				part.kernel, block = s.addKernel, s.bytes
				part.wideKernel, part.wideBytes = s.wideAddKernel, s.wideBytes
			}
			if part.kernel == nil {
				return nil
			}
		}
		return &gf256Plan{name: r.name, parts: []gf256Part{part}, bytes: block, tail: tail}
	}
	return nil
}

// gf256PlanRow returns the row of the shape that serves every matrix, or nil where the table holds none.
func gf256PlanRow(d *gf256Dispatch, inputs, outputs int) *gf256Row {
	for i := range d.rows {
		r := &d.rows[i]
		if r.inputs == inputs && r.outputs == outputs && !r.cbit {
			return r
		}
	}
	return nil
}

// gf256PlanOfGroups returns the plan that codes a shape with the kernel pairs of the grid, or nil where
// the table holds none. The caller fills in what every plan holds.
//
// The plan cuts the inputs and the outputs into groups of at most gf256GroupMax. Every group of inputs
// and group of outputs is one call of the pair of that shape. Where the coding writes its outputs, the
// first group of inputs writes them, and every later group binary XORs into them. Where the coding keeps
// what the outputs hold, every group binary XORs.
//
// A group that adds products of zero alone adds nothing and is left out of the plan.
func gf256PlanOfGroups(d *gf256Dispatch, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	p := &gf256Plan{name: "groups of " + strconv.Itoa(inputs) + "x" + strconv.Itoa(outputs)}
	for outFrom := 0; outFrom < outputs; outFrom += gf256GroupMax {
		o := min(outputs-outFrom, gf256GroupMax)
		for inFrom := 0; inFrom < inputs; inFrom += gf256GroupMax {
			i := min(inputs-inFrom, gf256GroupMax)
			s := gf256SmallOf(d, i, o)
			if s == nil {
				return nil
			}
			p.bytes = max(p.bytes, s.bytes)
			kernel, wide := s.kernel, s.wideKernel
			if !clear || inFrom != 0 {
				if gf256CoefsZero(coefs, inputs, i, inFrom, o, outFrom) {
					continue
				}
				kernel, wide = s.addKernel, s.wideAddKernel
			}
			p.parts = append(p.parts, gf256Part{
				kernel: kernel, matrix: gf256Argument(d, coefs, inputs, inFrom, i, outFrom, o),
				wideKernel: wide, wideBytes: s.wideBytes,
				inFrom: inFrom, outFrom: outFrom, inputs: i, outputs: o,
			})
		}
	}
	return p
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
// compares with the arguments of its own call. The plan holds a private copy of the coefficients.
type gf256PlanEntry struct {
	plan    *gf256Plan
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
	free := &gf256PlanTable[hash&gf256PlanMask]
	for i := range gf256PlanProbe {
		slot := &gf256PlanTable[(hash+uint64(i))&gf256PlanMask]
		entry := slot.Load()
		if entry == nil {
			free = slot
			break
		}
		if entry.hash == hash && entry.inputs == inputs && entry.outputs == outputs &&
			entry.clear == clear && entry.pin == gf256Pinned && entry.off == off &&
			bytes.Equal(entry.plan.coefs, coefs) {
			return entry.plan
		}
	}
	plan := gf256CallPlanOf(tables, inputs, outputs, coefs, clear)
	if plan == nil {
		return nil
	}
	plan.coefs = bytes.Clone(coefs)
	free.Store(&gf256PlanEntry{
		plan: plan, hash: hash, pin: gf256Pinned, off: off,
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
