package reedsolomon

import (
	"bytes"
	"sync/atomic"
)

// The plan of a coding: the generated kernel calls that code one matrix.
//
// [New] builds the plan of the parity of an encoder. Every other call multiplies another matrix, of another shape, or
// keeps what its outputs hold, and takes the plan of its own coding. A storage server that lost some shards codes the
// same matrix for every block of an object, so the package keeps those plans in a table.

// gf256Part is one generated kernel call of a plan: the kernel, the coefficient argument it reads, and the corner of
// the inputs and the outputs of the coding that it covers.
type gf256Part struct {
	kernel gf256KernelFunc
	matrix []gf256Matrix
	// wideKernel is the wide build of kernel, or nil, and wideBytes the bytes one iteration of it covers.
	wideKernel gf256KernelFunc
	wideBytes  int
	// inFrom and outFrom are where the corner of the coding starts, and inputs and outputs is its
	// shape.
	inFrom, outFrom, inputs, outputs int
}

// gf256Plan is the coding of one matrix by generated kernels. A plan holds nothing a call changes, so one plan serves
// every call of the same coding from any goroutine.
type gf256Plan struct {
	// parts are the generated kernel calls of the coding, in the order they run.
	parts []gf256Part
	// coefs, inputs, outputs and clear are the coding: its coefficients, flat and row-major, its shape, and whether it
	// writes its outputs or adds into them.
	coefs           []byte
	inputs, outputs int
	clear           bool
	// bytes is the bytes one iteration of the widest block loop of the parts covers.
	bytes int
	// goroutineLimit is that of the dispatch table the parts come from.
	goroutineLimit int
	// tail is the masked kernel of a plan of one row that writes its outputs, or nil.
	tail gf256KernelFunc
	// hash and isa are the rest of the key of the plan in the table of plans.
	hash uint64
	isa  isaMask
}

// code codes inputs into outputs over the bytes [start, stop) of every shard.
//
// The parts code the whole iterations of the range. The bytes behind them go to the masked kernel of the
// row where the plan has one. A plan that writes its outputs codes the last whole iteration of the range
// once more otherwise, because writing a byte twice leaves the same byte. The portable kernel codes what
// is left where neither serves.
func (p *gf256Plan) code(inputs, outputs [][]byte, start, stop int) {
	// A generated kernel checks no length, so a shard that is shorter than the range has to stop the call here.
	for _, shard := range inputs {
		_ = shard[start:stop:len(shard)]
	}
	for _, shard := range outputs {
		_ = shard[start:stop:len(shard)]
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

// gf256CallPlanOf returns the plan of the coding of coefs over inputs and outputs shards, from the first of the tables
// that holds a row of the shape or the kernel pairs that cover it. The answer is nil where none does.
func gf256CallPlanOf(tables []*gf256Dispatch, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	for _, d := range tables {
		p := gf256PlanOfRow(d, inputs, outputs, coefs, clear)
		if p == nil {
			p = gf256PlanOfGroups(d, inputs, outputs, coefs, clear)
		}
		if p != nil {
			p.coefs, p.inputs, p.outputs, p.clear = coefs, inputs, outputs, clear
			p.goroutineLimit = d.goroutineLimit()
			return p
		}
	}
	return nil
}

// gf256PlanOfRow returns the plan that codes the whole shape with one call of a row of the table, or nil where no row
// serves the coding. The caller fills in what every plan holds.
//
// The rows of a shape stand in the order of preference. A coefficient-bit row serves only the coding that writes
// exactly the parity it holds inside itself, and no such row has a kernel that adds.
func gf256PlanOfRow(d *gf256Dispatch, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	for i := range d.rows {
		r := &d.rows[i]
		if r.inputs != inputs || r.outputs != outputs {
			continue
		}
		part := gf256Part{kernel: r.kernel, inputs: inputs, outputs: outputs}
		tail := r.tail
		if r.fixed != nil {
			if !bytes.Equal(coefs, r.fixed) {
				continue
			}
		} else {
			part.matrix = gf256Argument(d, coefs, inputs, 0, inputs, 0, outputs)
		}
		if !clear {
			if part.kernel, tail = r.addKernel, nil; part.kernel == nil {
				continue
			}
		}
		return &gf256Plan{parts: []gf256Part{part}, bytes: r.bytes, tail: tail}
	}
	return nil
}

// gf256PlanOfGroups returns the plan that codes a shape with the kernel pairs of the grid, or nil where
// the table holds none. The caller fills in what every plan holds.
//
// The plan cuts the inputs and the outputs into groups of at most gf256GroupMax, and every group of inputs
// and group of outputs is one call of the pair of that shape. Where the coding writes its outputs, the
// first group of inputs writes them. Every other group XORs into them.
func gf256PlanOfGroups(d *gf256Dispatch, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	p := new(gf256Plan)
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
var gf256PlanTable [gf256PlanSlots]atomic.Pointer[gf256Plan]

// gf256PlanCached returns the plan of a coding on the tables of isa, from the table of plans where it stands there. It
// builds the plan of a coding wider than gf256PlanMaxCoefs coefficients per call.
func gf256PlanCached(isa isaMask, inputs, outputs int, coefs []byte, clear bool) *gf256Plan {
	if len(coefs) > gf256PlanMaxCoefs {
		return gf256CallPlanOf(gf256Tables(isa), inputs, outputs, coefs, clear)
	}
	hash := gf256PlanHash(inputs, outputs, clear, isa, coefs)
	free := &gf256PlanTable[hash&gf256PlanMask]
	for i := range gf256PlanProbe {
		slot := &gf256PlanTable[(hash+uint64(i))&gf256PlanMask]
		entry := slot.Load()
		if entry == nil {
			free = slot
			break
		}
		if entry.hash == hash && entry.inputs == inputs && entry.outputs == outputs &&
			entry.clear == clear && entry.isa == isa && bytes.Equal(entry.coefs, coefs) {
			return entry
		}
	}
	plan := gf256CallPlanOf(gf256Tables(isa), inputs, outputs, coefs, clear)
	if plan != nil {
		plan.coefs, plan.hash, plan.isa = bytes.Clone(coefs), hash, isa
		free.Store(plan)
	}
	return plan
}

// gf256PlanHash is the hash of a coding. The hash covers the coefficients, the shape, the form the
// outputs are in, and the instruction sets, which decide the tables a plan was built from.
func gf256PlanHash(inputs, outputs int, clear bool, isa isaMask, coefs []byte) uint64 {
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
	h = (h ^ uint64(isa)<<24) * prime
	if clear {
		h ^= 0x9e3779b97f4a7c15
	}
	return h
}
