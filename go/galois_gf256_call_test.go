//go:build !noasm && !nogen && !nopshufb && gc && (amd64 || arm64)

package reedsolomon

import (
	"bytes"
	"fmt"
	"math/bits"
	"slices"
	"testing"
)

// The test that every coding call of a matrix other than the parity of the encoder runs the generated
// kernels of the shape of that call, on every dispatch table.
//
// A rebuild takes its coefficients from the inverse of the rows of the shards a reader still has. The
// rebuild therefore multiplies another matrix, of another shape than the parity the encoder was built
// for. The incremental decoding, the encoding of one data shard and the incremental update keep what
// their outputs already hold. None of those calls can run what New built. Each of those calls has to
// find the row of its own shape in the tables the encoder may run. Where no table holds a row of that
// shape, the call takes the kernel pair of the shape, or the groups of pairs that cover a wider shape.
// The call builds the coefficient argument of those kernels from its own coefficients.
//
// The shapes are the ones a MinIO erasure set can use, at most 16 shards in all and no more parity than
// data. For every one of them the sweep rebuilds from every pattern that loses up to the parity count.
// The sweep checks the bytes each call wrote against the block the encoder made, because the block is
// the answer a rebuild owes its caller. The calls that went to the portable kernel are counted and have
// to be none. The replay of minio_shapes_test.go covers the portable kernel itself.
//
// Two shard lengths run. The first is a whole count of iterations of every kernel. The second leaves
// eight bytes behind the last whole iteration of every kernel, and the portable kernel of a tail fills
// those bytes.

// gf256CallSizes are the shard lengths of the sweep in bytes. The first is a whole count of the widest
// iteration of any kernel, the second leaves eight bytes for the tail of a call.
var gf256CallSizes = []int{512, 520}

// gf256CallWideShapes are the shapes past the set a storage server uses. Their inputs reach past the
// grid of kernel pairs, so their coding is made of groups of them.
var gf256CallWideShapes = [][2]int{{20, 4}, {40, 8}, {100, 20}}

// gf256CallSampled is the stride of the patterns of more than two lost shards that also run DecodeIdx and
// the shard length without a tail. gf256CallDraws is the count of loss draws per loss count of a wider shape.
const (
	gf256CallSampled = 8
	gf256CallDraws   = 12
)

// The kinds of coding call the sweep makes, which differ in the shards a call writes and in how many
// inputs it carries at a time.
const (
	gf256KindReconstruct = iota
	gf256KindReconstructData
	gf256KindReconstructSomeAll
	gf256KindReconstructSomeOne
	gf256KindDecodeIdx
	gf256KindDecodeIdxOneCall
)

// gf256KindNames names every kind of call for a failure message.
var gf256KindNames = []string{
	gf256KindReconstruct:        "Reconstruct",
	gf256KindReconstructData:    "ReconstructData",
	gf256KindReconstructSomeAll: "ReconstructSome of every lost shard",
	gf256KindReconstructSomeOne: "ReconstructSome of one shard",
	gf256KindDecodeIdx:          "DecodeIdx with one shard per call",
	gf256KindDecodeIdxOneCall:   "DecodeIdx with every shard in one call",
}

// TestGf256ForcedTablesCodeEveryShapeWithGeneratedKernels pins the choice of New to each dispatch table
// of the architecture in turn. On each table the test rebuilds, decodes, encodes one data shard at a
// time and updates the parity of every shape a MinIO erasure set can use. The test covers every loss
// pattern of up to the parity count, and a sample of the patterns of the wider shapes. A short run covers
// one in eight of the patterns that lose more than two shards.
//
// The test guards one invariant: none of those coding calls of another matrix falls back to the portable
// kernel. The bytes a generated call wrote are the bytes of the block and the bytes the portable kernel
// writes for the same matrix.
func TestGf256ForcedTablesCodeEveryShapeWithGeneratedKernels(t *testing.T) {
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		d := tt.d
		s := &gf256Sweep{table: d.name, seed: uint64(tt.place) * 0x9E3779B97F4A7C15}
		for _, sp := range minioShapeShapes() {
			s.shape(t, sp[0], sp[1], false)
		}
		for _, sp := range gf256CallWideShapes {
			s.shape(t, sp[0], sp[1], true)
		}
		t.Logf("%s: %d shapes and %d loss patterns at %v bytes per shard; %d of them compared with the portable kernel",
			d.name, s.shapes, s.patterns, gf256CallSizes, s.portableCalls)
	})
}

// gf256Sweep is the state of the sweep of one table: what to report and the seed of its bytes.
type gf256Sweep struct {
	// table names the dispatch table the sweep runs on, for a failure message.
	table string
	// seed starts the generator of the block bytes, so that two tables sweep the shapes from bytes that
	// differ.
	seed uint64
	// shapes and patterns count what the sweep ran, and portableCalls the patterns whose bytes were also
	// rebuilt by the codec forced to the portable kernel. seen counts the patterns before a short run
	// leaves some out.
	shapes, seen, patterns, portableCalls int
}

// gf256Loss is the set of shards a reader lost: one entry per shard of the shape, the lowest of them,
// and their count. A set is a list of booleans rather than a word of bits because the wider shapes have
// more shards than a word holds.
type gf256Loss struct {
	lost         []bool
	first, count int
}

// setMask takes the pattern of a shape of at most 64 shards from the bits of a word.
func (p *gf256Loss) setMask(mask uint64, total int) {
	p.first, p.count = -1, 0
	for i := range total {
		on := mask>>uint(i)&1 != 0
		p.lost[i] = on
		if on {
			p.count++
			if p.first < 0 {
				p.first = i
			}
		}
	}
}

// setDraw takes the pattern of a draw of k distinct shards of a shape, drawn with r.
func (p *gf256Loss) setDraw(r *xorshift, k, total int) {
	for i := range p.lost {
		p.lost[i] = false
	}
	p.first, p.count = -1, 0
	for taken := 0; taken < k; {
		i := int(r.nextU64() % uint64(total))
		if p.lost[i] {
			continue
		}
		p.lost[i] = true
		taken++
		p.count++
		if p.first < 0 || i < p.first {
			p.first = i
		}
	}
}

// shape rebuilds, decodes, encodes one shard at a time, updates and verifies one shape on the pinned
// table. The method covers every loss pattern of up to the parity count for a shape a storage server
// uses, and a sample of draws for a wider shape.
func (s *gf256Sweep) shape(t *testing.T, data, parity int, wide bool) {
	t.Helper()
	total := data + parity
	rnd := &xorshift{state: s.seed ^ uint64(data*1000+parity)*0x2545F4914F6CDD1D}
	// The codec of the shape on the pinned table and the codec of the same shape forced to the portable
	// kernel, which codes the same matrices by the reference loops. Both are built once per shape.
	rs := mustNew(t, data, parity)
	if name := codecOf(t, rs).KernelName(); name == (tableKernel{}).name() {
		t.Errorf("%dx%d: New chose the portable kernel on the %s table, want a generated kernel",
			data, parity, s.table)
		return
	}
	por := minioShapeCodec(t, data, parity, true)
	pat := &gf256Loss{lost: make([]bool, total)}

	for _, size := range gf256CallSizes {
		// The block of the shape: the data shards the generator filled and the parity the pinned
		// codec made. The portable codec agrees with that block, because both codecs fold the same
		// data shards with the same matrix.
		full := block(data, parity, size, rnd)
		if err := rs.Encode(full); err != nil {
			t.Fatalf("%dx%d at %d bytes: Encode: %v", data, parity, size, err)
		}
		if ok, err := por.Verify(cloneShards(full)); err != nil || !ok {
			t.Fatalf("%dx%d at %d bytes: the codec forced to the portable kernel calls the block of the "+
				"pinned codec broken: %v, %v", data, parity, size, ok, err)
		}
		s.shapes++
		s.checkEncodeIdx(t, rs, por, full, data, parity, size)
		s.checkVerify(t, rs, full, data, parity, size)
		s.checkUpdate(t, rs, por, full, data, parity, size)

		// The lists of the pattern loop, reused for every pattern: the list a call reads and writes,
		// and the memory a call rebuilds a lost shard into. A lost shard is handed as the empty slice
		// of that memory, and the bytes of the memory are those of the last pattern. A kernel that
		// reads the output it writes where the kernel should not shows up as a wrong byte.
		list := make([][]byte, total)
		rebuilt := make([][]byte, total)
		for i := range rebuilt {
			rebuilt[i] = make([]byte, size)
		}
		required := make([]bool, total)

		drawn := 0
		for mask := uint64(0); ; {
			if wide {
				// The shapes past a word of shards draw their patterns: a fixed count of draws per loss
				// count, which reaches every group of the grouped coding of the shape.
				if drawn >= gf256CallDraws*parity {
					break
				}
				pat.setDraw(rnd, drawn%parity+1, total)
				drawn++
			} else {
				if mask++; mask >= uint64(1)<<uint(total) {
					break
				}
				if bits.OnesCount64(mask) > parity {
					continue
				}
				pat.setMask(mask, total)
			}
			s.seen++
			sampled := pat.count <= 2 || s.seen%gf256CallSampled == 0
			// The shape and the count of lost shards pick the kernels of a call. A short run therefore
			// takes the sampled patterns alone, and the full run takes every pattern.
			if (testing.Short() || size == gf256CallSizes[0]) && !wide && !sampled {
				continue
			}
			s.patterns++
			kinds := []int{gf256KindReconstruct, gf256KindReconstructData,
				gf256KindReconstructSomeAll, gf256KindReconstructSomeOne}
			if sampled {
				kinds = append(kinds, gf256KindDecodeIdx)
				if pat.count <= 3 {
					kinds = append(kinds, gf256KindDecodeIdxOneCall)
				}
			}
			for _, kind := range kinds {
				s.fillList(list, rebuilt, full, pat, kind)
				if err := s.call(rs, list, full, pat, kind, data, parity, required); err != nil {
					t.Fatalf("%s on %dx%d at %d bytes, lost %s: %v",
						gf256KindNames[kind], data, parity, size, pat.names(), err)
				}
				if why := s.whyDiffers(list, full, pat, data, kind, size); why != "" {
					t.Fatalf("%s on %dx%d at %d bytes, lost %s: %s",
						gf256KindNames[kind], data, parity, size, pat.names(), why)
				}
			}
		}
	}
}

// fillList makes the shard list of a pattern out of the block and the memory of the rebuilt shards.
//
// A reconstruction takes the shards the reader has as they stand. The call rebuilds a lost shard in the
// memory of that shard, and fillList hands that memory as an empty slice the call fills. The
// incremental decoding is the other way round. The shards the decoding already has are its inputs, and
// expectInput names them; expectInput forbids an input from standing in dst. A shard the reader has is
// therefore nil in dst. A lost shard is a buffer of the block length. fillList zeroes that buffer,
// because the call adds into what the outputs of the call already hold.
func (s *gf256Sweep) fillList(list, rebuilt, full [][]byte, pat *gf256Loss, kind int) {
	decode := kind == gf256KindDecodeIdx || kind == gf256KindDecodeIdxOneCall
	for i := range list {
		switch {
		case decode && !pat.lost[i]:
			list[i] = nil
		case decode:
			list[i] = rebuilt[i]
			clear(rebuilt[i])
		case pat.lost[i]:
			list[i] = rebuilt[i][:0]
		default:
			list[i] = full[i]
		}
	}
}

// call makes one coding call of the kind. list is the shard list the call writes, as fillList made it,
// and full the block the inputs of the incremental decoding come from. required is the scratch of the
// caller, of the shard count of the shape.
func (s *gf256Sweep) call(rs Encoder, list, full [][]byte, pat *gf256Loss, kind, data, parity int,
	required []bool) error {
	total := data + parity
	switch kind {
	case gf256KindReconstruct:
		return rs.Reconstruct(list)
	case gf256KindReconstructData:
		return rs.ReconstructData(list)
	case gf256KindReconstructSomeAll:
		copy(required, pat.lost)
		return rs.ReconstructSome(list, required)
	case gf256KindReconstructSomeOne:
		for i := range required {
			required[i] = pat.lost[i] && i == pat.first
		}
		return rs.ReconstructSome(list, required)
	case gf256KindDecodeIdx, gf256KindDecodeIdxOneCall:
		ext, ok := rs.(Extensions)
		if !ok {
			return fmt.Errorf("the codec of the shape does not answer to Extensions")
		}
		expect := make([]bool, total)
		input := make([][]byte, total)
		for i := range expect {
			expect[i] = !pat.lost[i]
		}
		if kind == gf256KindDecodeIdxOneCall {
			for i := range input {
				if expect[i] {
					input[i] = full[i]
				}
			}
			return ext.DecodeIdx(list, expect, input)
		}
		for i := range expect {
			if !expect[i] {
				continue
			}
			for j := range input {
				input[j] = nil
			}
			input[i] = full[i]
			if err := ext.DecodeIdx(list, expect, input); err != nil {
				return fmt.Errorf("DecodeIdx with shard %d of the block: %w", i, err)
			}
		}
		return nil
	}
	return fmt.Errorf("kind %d is not a coding call of a rebuild", kind)
}

// whyDiffers is the reason the shard list a call returned is not the block, or the empty string where
// every shard holds the bytes the call owed it. A shard the reader had has to stand where the shard
// stood. A shard the call was told to rebuild has to hold the bytes of the block. A shard the call was
// told to leave has to stay as empty as the shard came.
func (s *gf256Sweep) whyDiffers(list, full [][]byte, pat *gf256Loss, data, kind, size int) string {
	for i := range list {
		if !pat.lost[i] {
			switch kind {
			case gf256KindDecodeIdx, gf256KindDecodeIdxOneCall:
				if list[i] != nil {
					return fmt.Sprintf("shard %d is an input of the decoding and stands in dst as well", i)
				}
			default:
				if len(list[i]) != size || !bytes.Equal(list[i], full[i]) {
					return fmt.Sprintf("shard %d, which the reader had, changed at byte %d",
						i, firstDiff(list[i], full[i]))
				}
			}
			continue
		}
		// The shards this kind of call owes the block. A reconstruction of the whole block and the
		// incremental decoding take every lost shard. A reconstruction of the data of the block
		// leaves a lost parity shard alone. The form that names one shard takes that one shard only.
		want := kind == gf256KindReconstruct || kind == gf256KindReconstructSomeAll ||
			kind == gf256KindDecodeIdx || kind == gf256KindDecodeIdxOneCall ||
			(kind == gf256KindReconstructData && i < data) ||
			(kind == gf256KindReconstructSomeOne && i == pat.first)
		if !want {
			if len(list[i]) != 0 {
				return fmt.Sprintf("shard %d holds %d bytes, and the call was told to leave it empty",
					i, len(list[i]))
			}
			continue
		}
		if len(list[i]) != size {
			return fmt.Sprintf("shard %d holds %d bytes, want the %d of the block", i, len(list[i]), size)
		}
		if !bytes.Equal(list[i], full[i]) {
			return fmt.Sprintf("shard %d differs from the block at byte %d: %s, want %s",
				i, firstDiff(list[i], full[i]), recordPreview(list[i][:min(8, size)]),
				recordPreview(full[i][:min(8, size)]))
		}
	}
	return ""
}

// names lists the shards a pattern lost, for a failure message.
func (p *gf256Loss) names() string {
	out := ""
	for i, lost := range p.lost {
		if !lost {
			continue
		}
		if out != "" {
			out += ","
		}
		out += fmt.Sprintf("%d", i)
	}
	if out == "" {
		return "nothing"
	}
	return "shards " + out
}

// checkEncodeIdx adds the parity of one data shard at a time into zeroed parity shards. The check
// compares those bytes with what the portable kernel writes and with the parity the block holds.
func (s *gf256Sweep) checkEncodeIdx(t *testing.T, rs, por Encoder, full [][]byte, data, parity, size int) {
	t.Helper()
	ours := make([][]byte, parity)
	theirs := make([][]byte, parity)
	for p := range ours {
		ours[p] = make([]byte, size)
		theirs[p] = make([]byte, size)
	}
	for idx := range data {
		// The parity of one data shard added on top of the parity of the shards before it. The calls
		// run one after the other over one set of parity shards, which is what the build that binary
		// XORs into its outputs is for. The zeroed start of the parity shards is what the caller of
		// EncodeIdx owes the call.
		if err := rs.EncodeIdx(full[idx], idx, ours); err != nil {
			t.Fatalf("%dx%d at %d bytes: EncodeIdx of shard %d: %v", data, parity, size, idx, err)
		}
		if err := por.EncodeIdx(full[idx], idx, theirs); err != nil {
			t.Fatalf("%dx%d at %d bytes: EncodeIdx of shard %d on the portable kernel: %v",
				data, parity, size, idx, err)
		}
		for p := range ours {
			if !bytes.Equal(ours[p], theirs[p]) {
				t.Fatalf("%dx%d at %d bytes: EncodeIdx of shard %d wrote parity %d differently from the "+
					"portable kernel at byte %d", data, parity, size, idx, p,
					firstDiff(ours[p], theirs[p]))
			}
		}
	}
	// The sum of the contributions is the parity of the block. Each call added the parity of one data
	// shard into the same shards, which is what the build of a kernel that binary XORs into its outputs
	// answers. No call wrote anything else into those shards.
	s.portableCalls++
	for p := range ours {
		if !bytes.Equal(ours[p], full[data+p]) {
			t.Fatalf("%dx%d at %d bytes: EncodeIdx of every data shard did not write the parity of the "+
				"block into parity %d, and differs at byte %d", data, parity, size, p,
				firstDiff(ours[p], full[data+p]))
		}
	}
}

// checkVerify asks the codec whether the block is intact and whether it notices a parity byte that
// changed.
func (s *gf256Sweep) checkVerify(t *testing.T, rs Encoder, full [][]byte, data, parity, size int) {
	t.Helper()
	ok, err := rs.Verify(cloneShards(full))
	if err != nil || !ok {
		t.Fatalf("%dx%d at %d bytes: Verify of an intact block said %v, %v", data, parity, size, ok, err)
	}
	broken := cloneShards(full)
	broken[data][0] ^= 0x81
	ok, err = rs.Verify(broken)
	if err != nil {
		t.Fatalf("%dx%d at %d bytes: Verify of a broken block: %v", data, parity, size, err)
	}
	if ok {
		t.Fatalf("%dx%d at %d bytes: Verify called a block with a changed parity byte intact",
			data, parity, size)
	}
}

// checkUpdate moves the parity of the block along for the data shards that changed. The check compares
// the result with that of the portable kernel and with the parity of a fresh Encode of the new block.
func (s *gf256Sweep) checkUpdate(t *testing.T, rs, por Encoder, full [][]byte, data, parity, size int) {
	t.Helper()
	rnd := &xorshift{state: s.seed ^ uint64(data*7+parity)*0x165667B19E3779F9}
	which := []int{0, data - 1}
	if data > 3 {
		which = append(which, data/2)
	}
	changed := make([][]byte, data)
	for _, i := range which {
		changed[i] = rnd.bytes(size)
	}
	// Update reads the old bytes of a shard that changed out of the shard list and turns those bytes
	// into the difference. Each codec therefore gets a copy of the block and of the new shards of its
	// own.
	ours, theirs := cloneShards(full), cloneShards(full)
	oursNew, theirsNew := make([][]byte, data), make([][]byte, data)
	for i := range changed {
		oursNew[i] = changed[i]
		if changed[i] != nil {
			theirsNew[i] = append([]byte(nil), changed[i]...)
		}
	}
	if err := rs.Update(ours, oursNew); err != nil {
		t.Fatalf("%dx%d at %d bytes: Update: %v", data, parity, size, err)
	}
	if err := por.Update(theirs, theirsNew); err != nil {
		t.Fatalf("%dx%d at %d bytes: Update on the portable kernel: %v", data, parity, size, err)
	}
	s.portableCalls++
	// The block the update describes: the data shards that changed in their new bytes and the rest as
	// they were. The parity below them is what a fresh Encode of that block makes on the portable
	// kernel.
	fresh := cloneShards(full)
	for i := range changed {
		if changed[i] != nil {
			copy(fresh[i], changed[i])
		}
	}
	if err := por.Encode(fresh); err != nil {
		t.Fatalf("%dx%d at %d bytes: Encode of the updated block: %v", data, parity, size, err)
	}
	for p := range parity {
		if !bytes.Equal(ours[data+p], theirs[data+p]) {
			t.Fatalf("%dx%d at %d bytes: Update wrote parity %d differently from the portable kernel at "+
				"byte %d", data, parity, size, p, firstDiff(ours[data+p], theirs[data+p]))
		}
		if !bytes.Equal(ours[data+p], fresh[data+p]) {
			t.Fatalf("%dx%d at %d bytes: Update left parity %d behind the parity of the updated block at "+
				"byte %d", data, parity, size, p, firstDiff(ours[data+p], fresh[data+p]))
		}
	}
}

// TestMinIOShapeRecordsOnEveryForcedTable replays the record file of the MinIO shapes once per dispatch
// table of the architecture, with the choice of New pinned to that table.
//
// The test guards one invariant on every table, not only on the one this CPU runs. For the same shape,
// shard size and loss pattern, the bytes the calls write are the bytes upstream wrote. The calls are
// the Encode of the parity, the Reconstruct, ReconstructData and ReconstructSome of lost shards, and
// the Update that leaves shards alone. The replay of the two tests in minio_shapes_test.go covers the
// table this CPU picked and the portable kernel; this one reaches the tables the CPU lacks a feature
// for.
func TestMinIOShapeRecordsOnEveryForcedTable(t *testing.T) {
	tables := gf256Tables(cpuISA)
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		if tt.d == tables[0] {
			t.Skip("TestMinIOShapeRecords replays the records on the table this CPU picks")
		}
		minioShapeRecords(t, func(_, data, parity int) Encoder { return mustNew(t, data, parity) })
	})
}

// TestGf256EveryShapeHasAPlanOfBothForms builds the plan of a coding call of every shape the package
// can be asked to code. The test builds both forms of the outputs and counts the shapes that have no
// plan.
//
// The test guards one invariant. A shape that a rebuild, an incremental decode, the encoding of one
// data shard or an update can reach has a plan of generated kernels. The plan exists in the form that
// writes the outputs and in the form that keeps what the outputs hold. Where a plan is missing, the
// coding call of that shape runs the portable kernel.
func TestGf256EveryShapeHasAPlanOfBothForms(t *testing.T) {
	rnd := &xorshift{state: 0x20261206FAF0E69C}
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		d := tt.d
		shapes := minioShapeShapes()
		shapes = append(shapes, gf256CallWideShapes...)
		var missing []string
		planned := 0
		for _, sp := range shapes {
			inputs, outputs := sp[0], sp[1]
			if inputs*outputs > gf256PlanMaxCoefs {
				continue
			}
			coefs := rnd.bytes(inputs * outputs)
			for _, clear := range []bool{true, false} {
				p := gf256CallPlanOf(gf256Tables(cpuISA), inputs, outputs, coefs, clear)
				if p == nil || len(p.parts) == 0 {
					missing = append(missing, fmt.Sprintf("%dx%d that %s its outputs",
						inputs, outputs, map[bool]string{true: "writes", false: "keeps"}[clear]))
					continue
				}
				planned++
			}
		}
		if len(missing) != 0 {
			t.Errorf("%s: %d of the %d codings of %d shapes have no plan of generated kernels, so their "+
				"coding call runs the portable kernel: %v", d.name, len(missing), 2*len(shapes),
				len(shapes), missing)
		}
		t.Logf("%s: %d codings of %d shapes, of those reached by a coding call, run the kernels of the "+
			"table", d.name, planned, len(shapes))
	})
}

// TestIsaOptionsKeepTheirOwnPlans builds the plan of one coding for two encoders: one without options,
// and one whose options took one instruction set away. The test builds the plans in both orders, for
// every instruction set an option names. The test compares each plan with the plan the tables of that
// encoder give alone.
//
// The test guards one invariant: the table of plans keeps a plan per set of options. A coding call of
// an encoder whose options took an instruction set away never runs a kernel built with that set. An
// encoder without options never runs the kernels that another encoder was left with.
func TestIsaOptionsKeepTheirOwnPlans(t *testing.T) {
	if len(gf256Tables(cpuISA)) == 0 {
		t.Skip("no dispatch table serves this CPU, so every coding call runs the portable kernel")
	}
	defer gf256PlanTableClear()
	rnd := &xorshift{state: 0x5EED0F15A0FF2026}
	const inputs, outputs = 5, 3
	for bit := isaSSE2; bit <= isaSVE; bit <<= 1 {
		coefs := rnd.bytes(inputs * outputs)
		for _, order := range [][2]isaMask{{0, bit}, {bit, 0}} {
			gf256PlanTableClear()
			for _, off := range order {
				isa := cpuISA &^ off
				tables := gf256Tables(isa)
				got := gf256PlanKernels(gf256PlanCached(tables, isa, inputs, outputs, coefs, true))
				want := gf256PlanKernels(gf256CallPlanOf(tables, inputs, outputs, coefs, true))
				if got != want {
					t.Errorf("options %#04x, called in the order %#04x: the table of plans served %s, "+
						"but the tables of the encoder plan %s", off, order, got, want)
				}
			}
		}
		t.Logf("options %#04x: %s", bit, gf256PlanKernels(gf256CallPlanOf(gf256Tables(cpuISA&^bit), inputs, outputs,
			coefs, true)))
	}
}

// gf256PlanKernels names the generated kernels a plan runs, or says that a coding without a plan runs
// the portable kernel.
func gf256PlanKernels(p *gf256Plan) string {
	if p == nil {
		return "no plan, so the portable kernel"
	}
	s := p.name + ":"
	for _, part := range p.parts {
		s += " " + gf256KernelFuncName(part.kernel)
	}
	return s
}

// gf256PlanTableClear empties the table of plans, so the next coding call of every coding builds its
// plan again.
func gf256PlanTableClear() {
	for i := range gf256PlanTable {
		gf256PlanTable[i].Store(nil)
	}
}

// TestGf256CallsRunTheKernelsOfTheirPlan codes with a table whose kernels only count their calls. The portable kernel
// writes the same bytes as every generated one, so a comparison of bytes does not notice a call that went there.
func TestGf256CallsRunTheKernelsOfTheirPlan(t *testing.T) {
	var writes, adds int
	tables := []*gf256Dispatch{{small: []gf256Small{{
		inputs: 1, outputs: 1, bytes: 64,
		kernel:    func([]gf256Matrix, [][]byte, [][]byte, int, int) { writes++ },
		addKernel: func([]gf256Matrix, [][]byte, [][]byte, int, int) { adds++ },
	}}}}
	own, other := []byte{2}, []byte{3}
	k := &gf256Kernel{plan: gf256CallPlanOf(tables, 1, 1, own, true), tables: tables, isa: 1 << 31}
	defer gf256PlanTableClear()
	in, out := [][]byte{make([]byte, 128)}, [][]byte{make([]byte, 128)}
	k.code(own, in, out, 0, 128, true)
	k.code(other, in, out, 0, 128, true)
	k.code(own, in, out, 0, 128, false)
	if writes != 2 || adds != 1 {
		t.Errorf("three calls ran the writing kernel %d times and the adding one %d times, want 2 and 1", writes, adds)
	}
}

// TestGf256CodingWithACornerOfZeros codes 12 outputs, whose first ten rows hold only zeros. A grouped coding that keeps
// its outputs leaves out the kernel of a corner of zeros, and only of such a corner.
func TestGf256CodingWithACornerOfZeros(t *testing.T) {
	const inputs, outputs, size = 2, 12, 512
	forEachGf256Table(t, func(t *testing.T, tt gf256TestTable) {
		coefs := make([]byte, inputs*outputs)
		copy(coefs[10*inputs:], []byte{2, 3, 4, 5})
		in, got := AllocAligned(inputs, size), AllocAligned(outputs, size)
		rnd := &xorshift{state: 0x12C0A7E2}
		for i := range in {
			copy(in[i], rnd.bytes(size))
		}
		want := cloneShards(got)
		gf256KernelOf(coefs, inputs, outputs, 0).code(coefs, in, got, 0, size, false)
		tableKernel{}.code(coefs, in, want, 0, size, false)
		if !slices.EqualFunc(got, want, bytes.Equal) {
			t.Errorf("the %s table differs from the portable kernel", tt.d.name)
		}
	})
}
