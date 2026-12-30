// The records of the calls under the matrix, goroutine and split options of New. record_shared_test.go says how this file runs.

package reedsolomon

import (
	"encoding/binary"
	"flag"
	"fmt"
	"slices"
	"testing"
)

// rsOptOut names the record file that a run writes. Without it, the run compares the committed file.
var rsOptOut = flag.String("rs-options", "",
	"the path of the option record file to write")

// rsOptMagic starts the record file, so that a reader can tell it from any other file.
const rsOptMagic = "RSOPT001"

// The methods a record names.
const (
	rsOptNew byte = iota + 1
	rsOptEncode
	rsOptVerify
	rsOptEncodeIdx
	rsOptUpdate
	rsOptReconstruct
	rsOptReconstructData
	rsOptReconstructSome
)

// rsOptMethodNames names every method for a failure message, indexed by the constant above.
var rsOptMethodNames = []string{
	"New", "Encode", "Verify", "EncodeIdx", "Update", "Reconstruct", "ReconstructData",
	"ReconstructSome",
}

// rsOptNoSize is the size of a record that only names the error of New, which builds no shard.
const rsOptNoSize = -1

// The defects a case applies to the inputs of a method, which the run of each method interprets.
const (
	rsOptClean      = 0  // the inputs a correct caller hands
	rsOptShortList  = 1  // the shard list is one shard short
	rsOptWideShard  = 2  // one shard holds one byte more than the block
	rsOptAllEmpty   = 3  // every shard holds nothing
	rsOptLostOne    = 4  // the first data shard is missing
	rsOptLostParity = 5  // as many shards as the shape has parity shards, drawn from the block
	rsOptLostOver   = 6  // one shard more than the shape can lose, drawn from the block
	rsOptLostTwo    = 7  // the first two data shards are missing
	rsOptLostSome   = 8  // one data shard and the first parity shard are missing
	rsOptLostAll    = 9  // every shard of the block is missing
	rsOptBadIdx     = 10 // the index of EncodeIdx names no data shard
	rsOptFlipped    = 11 // one byte of a parity shard is not the parity byte of the block
	rsOptNoParity   = 12 // the parity list of EncodeIdx holds nothing
)

// rsOptSizesByte is a shard size list that the byte of a record pins, indexed by the case table below.
var rsOptSizesByte = []int{1, 4096}
var rsOptSizesSmall = []int{64}
var rsOptSizesWide = []int{1, 4096, 64}

// rsOptCaseDef is one case of the table: the method it calls, the defects it applies to the inputs of
// that method, and the shard sizes it is recorded with. A defect that needs a parity shard is skipped
// for a shape that has none, which rsOptDefects decides the same way in both halves.
type rsOptCaseDef struct {
	method byte
	// defects are the cases the method is recorded with, in the order the file holds them.
	defects []int
	// sizes are the shard sizes of the clean defect; the other defects are recorded small, because
	// what they pin is an error and not a byte.
	sizes []int
}

// rsOptCases is the case table, which both halves walk in this order.
var rsOptCases = []rsOptCaseDef{
	{method: rsOptNew},
	{method: rsOptEncode, defects: []int{rsOptClean, rsOptShortList, rsOptWideShard, rsOptAllEmpty},
		sizes: rsOptSizesWide},
	{method: rsOptVerify, defects: []int{rsOptClean, rsOptFlipped}, sizes: rsOptSizesByte},
	{method: rsOptEncodeIdx, defects: []int{rsOptClean, rsOptBadIdx, rsOptNoParity}, sizes: rsOptSizesByte},
	{method: rsOptUpdate, defects: []int{rsOptClean, rsOptWideShard}, sizes: rsOptSizesByte},
	{method: rsOptReconstruct,
		defects: []int{rsOptLostOne, rsOptLostParity, rsOptLostTwo, rsOptLostOver, rsOptLostAll},
		sizes:   rsOptSizesByte},
	{method: rsOptReconstructData, defects: []int{rsOptLostOne, rsOptLostSome}, sizes: rsOptSizesByte},
	{method: rsOptReconstructSome, defects: []int{rsOptLostOne, rsOptLostSome}, sizes: rsOptSizesByte},
}

// rsOptShapes are the shapes the records run over. They reach a shape with no parity shard, the two
// shapes a storage server encodes, and a shape of one shard each side.
var rsOptShapes = [][2]int{{1, 1}, {2, 1}, {4, 0}, {8, 1}, {4, 2}, {5, 3}, {8, 4}, {12, 4}}

// rsOptSet is one option set of the records: a name for a failure message and the options of a shape.
type rsOptSet struct {
	// name is the option set in a failure message and in the report of the writer.
	name string
	// options builds the options of the set for a shape. The bytes of a hand-written matrix follow
	// from the shape alone, so that both halves hand the very same rows.
	options func(data, parity int) []Option
	// newOnly marks a set whose options New always refuses for a shape with parity shards, which needs
	// no record of a method that never got an encoder.
	newOnly bool
}

// rsOptSets are the option sets of the records. The last three options of a set are what a caller
// handing two matrix options gets, because the last of them decides.
var rsOptSets = []rsOptSet{
	{name: "default", options: nil},
	{name: "cauchy", options: func(int, int) []Option { return []Option{WithCauchyMatrix()} }},
	{name: "jerasure", options: func(int, int) []Option { return []Option{WithJerasureMatrix()} }},
	{name: "par1", options: func(int, int) []Option { return []Option{WithPAR1Matrix()} }},
	{name: "fastoneparity", options: func(int, int) []Option { return []Option{WithFastOneParityMatrix()} }},
	{name: "par1+fastoneparity", options: func(int, int) []Option {
		return []Option{WithPAR1Matrix(), WithFastOneParityMatrix()}
	}},
	{name: "cauchy+fastoneparity", options: func(int, int) []Option {
		return []Option{WithCauchyMatrix(), WithFastOneParityMatrix()}
	}},
	{name: "jerasure+fastoneparity", options: func(int, int) []Option {
		return []Option{WithJerasureMatrix(), WithFastOneParityMatrix()}
	}},
	{name: "cauchy+jerasure", options: func(int, int) []Option {
		return []Option{WithCauchyMatrix(), WithJerasureMatrix()}
	}},
	{name: "par1+cauchy", options: func(int, int) []Option {
		return []Option{WithPAR1Matrix(), WithCauchyMatrix()}
	}},
	{name: "jerasure+par1", options: func(int, int) []Option {
		return []Option{WithJerasureMatrix(), WithPAR1Matrix()}
	}},
	{name: "custom-xor", options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 0, 1))}
	}},
	{name: "custom-cauchy", options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptCauchyRows(data, parity))}
	}},
	{name: "custom-random", options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 1, 1))}
	}},
	{name: "custom-wide", options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 2, 2))}
	}},
	{name: "custom-fewrows", newOnly: true, options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 3, 1))}
	}},
	{name: "custom-shortcols", newOnly: true, options: func(data, parity int) []Option {
		return []Option{WithCustomMatrix(rsOptRows(data, parity, 4, 1))}
	}},
	{name: "invcache-on", options: func(int, int) []Option { return []Option{WithInversionCache(true)} }},
	{name: "invcache-off", options: func(int, int) []Option { return []Option{WithInversionCache(false)} }},
	{name: "maxg8-minsplit512", options: func(int, int) []Option {
		return []Option{WithMaxGoroutines(8), WithMinSplitSize(512)}
	}},
	{name: "maxg64-minsplit1m", options: func(int, int) []Option {
		return []Option{WithMaxGoroutines(64), WithMinSplitSize(1 << 20)}
	}},
	{name: "maxg1-minsplit64", options: func(int, int) []Option {
		return []Option{WithMaxGoroutines(1), WithMinSplitSize(64)}
	}},
	{name: "minsplit64", options: func(int, int) []Option { return []Option{WithMinSplitSize(64)} }},
	{name: "autogoroutines50k", options: func(int, int) []Option {
		return []Option{WithAutoGoroutines(50000), WithMinSplitSize(1024)}
	}},
}

// rsOptRows draws the parity rows of a hand-written matrix. The kind picks the rows. Kind 0 repeats
// one row of ones per parity shard. Kind 1 draws random coefficients. Kind 2 builds a random matrix
// with spare rows and spare columns that the shape ignores. Kind 3 holds one row too few for the
// shape. Kind 4 holds rows that are one coefficient too short.
func rsOptRows(data, parity, kind, width int) [][]byte {
	rows := parity
	if kind == 2 {
		rows = 2 * parity
	}
	if kind == 3 {
		rows = parity - 1
	}
	cols := data * width
	if kind == 4 {
		cols = data - 1
	}
	if cols < 0 {
		cols = 0
	}
	if rows < 0 {
		rows = 0
	}
	out := make([][]byte, rows)
	for r := range out {
		out[r] = make([]byte, cols)
		switch kind {
		case 0:
			for c := range out[r] {
				out[r][c] = 1
			}
		default:
			out[r] = drawBytes(rsOptSeed(data, parity, kind, r, cols), cols)
		}
	}
	return out
}

// rsOptCauchyRows returns the parity rows of the Cauchy matrix of the shape. This file builds a
// table of the field on its own and computes the rows from that table. A record thereby pins that a
// hand-written matrix and the matrix option of the same shape give the same bytes.
func rsOptCauchyRows(data, parity int) [][]byte {
	var inv [256]byte
	var exp [256]byte
	var x uint16 = 1
	for i := 0; i < 255; i++ {
		exp[i] = byte(x)
		x <<= 1
		if x&0x100 != 0 {
			x ^= 0x11d
		}
	}
	exp[255] = exp[0]
	var log [256]byte
	for i := 0; i < 255; i++ {
		log[exp[i]] = byte(i)
	}
	for e := 1; e < 256; e++ {
		inv[e] = exp[log[e]^255]
	}
	rows := make([][]byte, parity)
	for p := 0; p < parity; p++ {
		row := make([]byte, data)
		for c := range row {
			// The row of parity p is the row data+p of the coding matrix, whose entry at column c is
			// the inverse of the exclusive-or of the two indices.
			row[c] = inv[byte(data+p)^byte(c)]
		}
		rows[p] = row
	}
	return rows
}

// rsOptSeed folds the coordinates of one thing the generator fills into a seed.
func rsOptSeed(parts ...int) uint64 {
	var label []byte
	for _, part := range parts {
		label = binary.LittleEndian.AppendUint64(label, uint64(part))
	}
	return recordSeed(label)
}

// rsOptCase names one call: an option set, a method of a shape at a shard size with a defect.
type rsOptCase struct {
	set    int
	method byte
	data   int
	parity int
	size   int
	defect int
}

// name says the case in a failure message.
func (c rsOptCase) name() string {
	name := "method"
	if c.method >= 1 && int(c.method) <= len(rsOptMethodNames) {
		name = rsOptMethodNames[c.method-1]
	}
	set := "set"
	if c.set < len(rsOptSets) {
		set = rsOptSets[c.set].name
	}
	return fmt.Sprintf("%s %s %dx%d size %d defect %d", set, name, c.data, c.parity, c.size, c.defect)
}

// rsOptSweep walks every case of the table, in the order the file holds them, and calls visit for each.
// It stops when visit reports false.
func rsOptSweep(visit func(rsOptCase) bool) {
	for si := range rsOptSets {
		for _, sp := range rsOptShapes {
			for ci := range rsOptCases {
				def := rsOptCases[ci]
				if rsOptSets[si].newOnly && def.method != rsOptNew {
					// The options of the set are refused by New for a shape with parity shards, so a
					// method that needs an encoder has nothing to record here.
					continue
				}
				for _, defect := range rsOptDefects(def, sp[0], sp[1]) {
					sizes := def.sizes
					if defect != rsOptClean {
						sizes = rsOptSizesSmall
					}
					if def.method == rsOptNew {
						sizes = []int{rsOptNoSize}
					}
					for _, size := range sizes {
						c := rsOptCase{
							set: si, method: def.method, data: sp[0], parity: sp[1],
							size: size, defect: defect,
						}
						if !visit(c) {
							return
						}
					}
				}
			}
		}
	}
}

// rsOptDefects is the defects a case of a shape is recorded with. A defect that names a shard the shape
// does not have is dropped.
func rsOptDefects(def rsOptCaseDef, data, parity int) []int {
	if def.method == rsOptNew {
		return []int{rsOptClean}
	}
	var out []int
	for _, defect := range def.defects {
		switch defect {
		case rsOptLostParity, rsOptLostOver, rsOptLostSome, rsOptNoParity:
			if parity < 1 {
				continue
			}
		case rsOptLostTwo:
			if data < 2 {
				continue
			}
		}
		out = append(out, defect)
	}
	return out
}

// rsOptResult is what a call left behind: the error it answered with, whether Verify found the block
// intact, and the shard list as the caller sees it afterwards.
type rsOptResult struct {
	err    error
	ok     bool
	shards [][]byte
}

// rsOptEncoder builds the encoder of a case, which is the first thing both halves of the comparison do.
func rsOptEncoder(c rsOptCase) (Encoder, error) {
	var opts []Option
	if fn := rsOptSets[c.set].options; fn != nil {
		opts = fn(c.data, c.parity)
	}
	return New(c.data, c.parity, opts...)
}

// rsOptBlock returns the complete block of a case: the data shards that the generator fills and the
// parity shards that the package computes for them.
func rsOptBlock(c rsOptCase) [][]byte {
	shards := make([][]byte, c.data+c.parity)
	for i := range c.data {
		shards[i] = rsOptBytes(c, 0, i, c.size)
	}
	for i := c.data; i < len(shards); i++ {
		shards[i] = make([]byte, c.size)
	}
	enc, err := rsOptEncoder(c)
	if err != nil {
		panic(fmt.Sprintf("%s: the shape does not build: %v", c.name(), err))
	}
	if err := enc.Encode(shards); err != nil {
		panic(fmt.Sprintf("%s: the block does not encode: %v", c.name(), err))
	}
	return shards
}

// rsOptBytes draws n bytes of the stream of one shard of a case.
func rsOptBytes(c rsOptCase, role, shardIdx, n int) []byte {
	return drawBytes(rsOptSeed(c.set, int(c.method), c.data, c.parity, c.size, c.defect, role, shardIdx), n)
}

// rsOptLostSet is the shard indices a rebuild case drops.
func rsOptLostSet(c rsOptCase) []int {
	total := c.data + c.parity
	var want int
	switch c.defect {
	case rsOptLostOne:
		return []int{0}
	case rsOptLostTwo:
		return []int{0, 1}
	case rsOptLostSome:
		return []int{0, c.data}
	case rsOptLostParity:
		want = c.parity
	case rsOptLostOver:
		want = c.parity + 1
	case rsOptLostAll:
		want = total
	}
	seed := rsOptSeed(c.set, int(c.method), c.data, c.parity, c.defect, c.size, 3)
	return (&splitmix{state: seed}).distinct(want, total)
}

// rsOptRun makes the call of a case and returns what it left behind. Both halves call this, so the
// inputs of a record are rebuilt rather than read.
func rsOptRun(c rsOptCase) rsOptResult {
	enc, err := rsOptEncoder(c)
	if err != nil {
		return rsOptResult{err: err}
	}
	total := c.data + c.parity
	switch c.method {
	case rsOptNew:
		return rsOptResult{}

	case rsOptEncode:
		block := rsOptBlock(c)
		list := append(make([][]byte, 0, total+1), block...)
		switch c.defect {
		case rsOptShortList:
			list = list[:total-1]
		case rsOptWideShard:
			list[1%total] = rsOptBytes(c, 1, 1%total, c.size+1)
		case rsOptAllEmpty:
			for i := range list {
				list[i] = []byte{}
			}
		}
		return rsOptResult{err: enc.Encode(list), shards: list}

	case rsOptVerify:
		block := rsOptBlock(c)
		list := append(make([][]byte, 0, total), block...)
		if c.defect == rsOptFlipped && c.parity > 0 {
			list[c.data][0] ^= 0x20
		}
		ok, err := enc.Verify(list)
		return rsOptResult{err: err, ok: ok, shards: list}

	case rsOptEncodeIdx:
		parity := make([][]byte, c.parity)
		for i := range parity {
			parity[i] = make([]byte, c.size)
		}
		idx := c.data - 1
		switch c.defect {
		case rsOptBadIdx:
			idx = c.data
		case rsOptNoParity:
			for i := range parity {
				parity[i] = nil
			}
		}
		dataShard := rsOptBytes(c, 2, min(max(idx, 0), c.data-1), c.size)
		return rsOptResult{err: enc.EncodeIdx(dataShard, idx, parity), shards: parity}

	case rsOptUpdate:
		block := rsOptBlock(c)
		changed := 1 % c.data
		newer := make([][]byte, c.data)
		newer[changed] = rsOptBytes(c, 4, changed, c.size)
		if c.defect == rsOptWideShard {
			newer[changed] = rsOptBytes(c, 4, changed, c.size+1)
		}
		return rsOptResult{err: enc.Update(block, newer), shards: block}

	case rsOptReconstruct, rsOptReconstructData, rsOptReconstructSome:
		block := rsOptBlock(c)
		for _, index := range rsOptLostSet(c) {
			block[index] = nil
		}
		switch c.method {
		case rsOptReconstruct:
			return rsOptResult{err: enc.Reconstruct(block), shards: block}
		case rsOptReconstructData:
			return rsOptResult{err: enc.ReconstructData(block), shards: block}
		}
		return rsOptResult{err: enc.ReconstructSome(block, rsOptRequired(c)), shards: block}
	}
	panic(fmt.Sprintf("no method %d", c.method))
}

// rsOptRequired is the required list of a ReconstructSome case. One list is as long as the shape
// and asks for every missing shard. The other is as long as the data shards and asks only for the
// data shard the case dropped.
func rsOptRequired(c rsOptCase) []bool {
	if c.defect == rsOptLostOne {
		return allTrue(c.data + c.parity)
	}
	list := make([]bool, c.data)
	list[0] = true
	return list
}

// The tags of a stored shard.
const (
	rsOptTagNil   byte = 0
	rsOptTagShard byte = 1
)

// The flags of a stored shard.
const (
	rsOptFlagBytes  byte = 1 << 0 // the shard holds the bytes of the block rather than a digest
	rsOptFlagAbsent byte = 1 << 1 // the shard holds nothing
)

// rsOptErrs is the error table of the records: the shared table, and the error of a matrix without an
// inverse, which both packages keep to themselves under the same name.
var rsOptErrs = append(slices.Clone(recordErrs), errSingular)

// rsOptErrTexts names, by their message, the errors of a New call that both packages keep to themselves,
// so that a record can tell them apart without reaching inside a package. Their codes follow those of
// the table.
var rsOptErrTexts = []string{
	"coding matrix must contain at least parityShards rows",
	"coding matrix must contain at least dataShards columns",
}

// rsOptErrOther is the code of an error that neither the table nor the texts name, whose message the
// record then carries.
const rsOptErrOther = 254

// rsOptErrCode is the code of an error: its index in the tables, rsOptErrOther where none of them names
// it.
func rsOptErrCode(err error) int {
	if code := recordErrCode(rsOptErrs, err); code != recordErrOther {
		return code
	}
	if i := slices.Index(rsOptErrTexts, err.Error()); i >= 0 {
		return len(rsOptErrs) + i
	}
	return rsOptErrOther
}

// rsOptErrName names an error code of a record for a report.
func rsOptErrName(code int) string {
	if i := code - len(rsOptErrs); i >= 0 && i < len(rsOptErrTexts) {
		return rsOptErrTexts[i]
	}
	return recordErrName(rsOptErrs, code)
}

// TestRSOptionsRecords makes every call of the option table and compares the answers with those of upstream: the error
// of New and of every method, the parity a call wrote, the shards a rebuild wrote back, and the answer of Verify.
func TestRSOptionsRecords(t *testing.T) {
	w := &recordWriter{}
	w.bytes([]byte(rsOptMagic))
	rsOptSweep(func(c rsOptCase) bool {
		rsOptWriteRecord(w, c, rsOptRun(c))
		return true
	})
	w.finish(t, *rsOptOut, "testdata/rs_options.bin")
}

// rsOptWriteRecord writes one case: what it was, and what the package answered. A call that returned an
// error stores the length of every shard of its list and nothing else, because what the record of a
// refused call pins is the error.
func rsOptWriteRecord(w *recordWriter, c rsOptCase, res rsOptResult) {
	w.begin(c.name())
	w.u8(c.method)
	w.u8(byte(c.set))
	w.u16(c.data)
	w.u16(c.parity)
	w.u32(c.size)
	w.u8(byte(c.defect))
	code := rsOptErrCode(res.err)
	w.u8(byte(code))
	if code == rsOptErrOther {
		w.blob([]byte(res.err.Error()))
	}
	w.flag(res.err == nil && res.ok)
	w.u16(len(res.shards))
	for _, shard := range res.shards {
		rsOptWriteShard(w, shard, res.err == nil)
	}
	w.count("set: " + rsOptSets[c.set].name)
	w.count(rsOptMethodNames[c.method-1])
	w.count("error: " + rsOptErrName(code))
}

// rsOptWriteShard writes the value of one shard of the list a call left behind.
func rsOptWriteShard(w *recordWriter, shard []byte, withBytes bool) {
	if shard == nil {
		w.u8(rsOptTagNil)
		return
	}
	w.u8(rsOptTagShard)
	flags := byte(0)
	if len(shard) == 0 {
		flags |= rsOptFlagAbsent
	}
	if withBytes && len(shard) <= recordInlineLimit {
		flags |= rsOptFlagBytes
	}
	w.u8(flags)
	w.u32(len(shard))
	if flags&rsOptFlagBytes != 0 {
		w.bytes(shard)
		return
	}
	if flags&rsOptFlagAbsent == 0 && withBytes {
		w.bytes(recordDigest(shard))
	}
}
