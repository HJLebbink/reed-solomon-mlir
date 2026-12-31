package reedsolomon

import (
	"bytes"
	"sync/atomic"
)

// A plan is a coding turned into calls of generated kernels. [New] builds the plan of the encode. The plans of the
// other codings are kept in a table, because a server that lost a drive codes with the same matrix for every block.

// gf256Part is one kernel call. It covers a part of the matrix: some of the inputs and some of the outputs.
type gf256Part struct {
	kernel gf256KernelFunc
	matrix []gf256Matrix
	// wideKernel does the same with a longer pass of wideBytes. It is nil where there is no such kernel.
	wideKernel                       gf256KernelFunc
	wideBytes                        int
	inFrom, outFrom, inputs, outputs int
}

// gf256Plan does not change after it is built.
type gf256Plan struct {
	parts []gf256Part
	// The coding itself. Together with hash and isa, it is the key in gf256PlanTable.
	coefs           []byte
	inputs, outputs int
	clear           bool
	// bytes is the longest pass of the parts.
	bytes          int
	goroutineLimit int
	// tail codes a rest that is shorter than a pass. It is nil where there is no such kernel.
	tail gf256KernelFunc
	hash uint64
	isa  isaMask
}

// code splits the range into whole passes and a rest. The rest goes to the masked kernel. Without one, a coding that
// overwrites its outputs runs the last whole pass of the range again, which overlaps the pass before it and writes the
// same bytes. The Go code does what is left.
func (p *gf256Plan) code(inputs, outputs [][]byte, start, stop int) {
	// The kernels check no length. These expressions panic when a shard is too short.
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

// run codes n bytes, a multiple of every pass. A wide kernel takes as much as it can.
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

// gf256CallPlanOf builds the plan from the first table that has kernels for the shape. It returns nil when none has.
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

// gf256PlanOfRow builds a plan of one call, or returns nil. The rows of a shape are in order of preference.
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

// gf256PlanOfGroups builds a plan from kernel pairs, or returns nil. It cuts the matrix into parts of at most
// gf256GroupMax inputs and outputs. The first part of an output overwrites it, and the others add to it.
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

// gf256PlanTable is a hash table with open addressing. A lookup takes no lock and writes nothing.
const (
	gf256PlanSlots = 256
	// gf256PlanProbe is the count of slots that a lookup tries.
	gf256PlanProbe = 4
	// gf256PlanMaxCoefs is the size of the largest matrix that is kept. MinIO needs at most 64 coefficients.
	gf256PlanMaxCoefs = 256

	gf256PlanMask = gf256PlanSlots - 1
)

var gf256PlanTable [gf256PlanSlots]atomic.Pointer[gf256Plan]

// gf256PlanCached finds or builds a plan. When all probed slots are taken, the new plan replaces the one in the first
// slot. Two goroutines may build the same plan, which is harmless.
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

// gf256PlanHash is FNV-1a over the key.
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
