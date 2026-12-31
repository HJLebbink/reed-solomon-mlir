// The answers of upstream under the options of New: the matrices, the goroutines and the split sizes. The Rust tests
// read the same record. record_shared_test.go explains the record tests.

package reedsolomon

import (
	"encoding/binary"
	"flag"
	"fmt"
	"slices"
	"testing"
)

var rsOptOut = flag.String("rs-options", "",
	"the path of the option record file to write")

const rsOptMagic = "RSOPT001"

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

var rsOptMethodNames = []string{
	"New", "Encode", "Verify", "EncodeIdx", "Update", "Reconstruct", "ReconstructData",
	"ReconstructSome",
}

// rsOptNoSize marks a case of New, which has no shards.
const rsOptNoSize = -1

// What is wrong with the arguments of a call.
const (
	rsOptClean      = 0  // nothing
	rsOptShortList  = 1  // the list is too short
	rsOptWideShard  = 2  // a shard is one byte too long
	rsOptAllEmpty   = 3  // all shards are empty
	rsOptLostOne    = 4  // the first data shard is missing
	rsOptLostParity = 5  // as many shards as the shape can lose are missing
	rsOptLostOver   = 6  // one more than that is missing
	rsOptLostTwo    = 7  // the first two data shards are missing
	rsOptLostSome   = 8  // a data shard and a parity shard are missing
	rsOptLostAll    = 9  // all shards are missing
	rsOptBadIdx     = 10 // an index without a data shard
	rsOptFlipped    = 11 // a parity shard has a wrong byte
	rsOptNoParity   = 12 // all parity shards are empty
)

var rsOptSizesByte = []int{1, 4096}
var rsOptSizesSmall = []int{64}
var rsOptSizesWide = []int{1, 4096, 64}

// rsOptCaseDef describes the calls of one method.
type rsOptCaseDef struct {
	method  byte
	defects []int
	// sizes is for correct calls. The others record only an error, so one size is enough.
	sizes []int
}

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

// A shape without parity, the two shapes that MinIO uses most, and small ones.
var rsOptShapes = [][2]int{{1, 1}, {2, 1}, {4, 0}, {8, 1}, {4, 2}, {5, 3}, {8, 4}, {12, 4}}

type rsOptSet struct {
	name    string
	options func(data, parity int) []Option
	// newOnly marks options that New refuses, so that there is no codec for the other methods.
	newOnly bool
}

// Sets with two matrix options check that the last one wins.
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

// rsOptRows makes the rows of a custom matrix:
//
//   - 0: all ones, so that a rebuild of two shards fails
//   - 1: random
//   - 2: random, with rows and columns that are too much
//   - 3: one row too few
//   - 4: rows that are one coefficient too short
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

// rsOptCauchyRows computes the Cauchy matrix without the package, so that the matrix option and the custom matrix can
// be compared.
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
			// Row p of the parity is row data+p of the matrix.
			row[c] = inv[byte(data+p)^byte(c)]
		}
		rows[p] = row
	}
	return rows
}

func rsOptSeed(parts ...int) uint64 {
	var label []byte
	for _, part := range parts {
		label = binary.LittleEndian.AppendUint64(label, uint64(part))
	}
	return recordSeed(label)
}

type rsOptCase struct {
	set    int
	method byte
	data   int
	parity int
	size   int
	defect int
}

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

func rsOptAllCases() []rsOptCase {
	var cases []rsOptCase
	for si, set := range rsOptSets {
		for _, sp := range rsOptShapes {
			for _, def := range rsOptCases {
				if set.newOnly && def.method != rsOptNew {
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
						cases = append(cases, rsOptCase{
							set: si, method: def.method, data: sp[0], parity: sp[1], size: size, defect: defect,
						})
					}
				}
			}
		}
	}
	return cases
}

// rsOptDefects leaves out what a shape cannot have, such as a wrong parity shard without parity.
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

type rsOptResult struct {
	err    error
	ok     bool
	shards [][]byte
}

func rsOptEncoder(c rsOptCase) (Encoder, error) {
	var opts []Option
	if fn := rsOptSets[c.set].options; fn != nil {
		opts = fn(c.data, c.parity)
	}
	return New(c.data, c.parity, opts...)
}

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

func rsOptBytes(c rsOptCase, role, shardIdx, n int) []byte {
	return drawBytes(rsOptSeed(c.set, int(c.method), c.data, c.parity, c.size, c.defect, role, shardIdx), n)
}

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

// rsOptRequired marks every missing shard with an entry per shard, or the missing data shard with an entry per data
// shard.
func rsOptRequired(c rsOptCase) []bool {
	if c.defect == rsOptLostOne {
		return allTrue(c.data + c.parity)
	}
	list := make([]bool, c.data)
	list[0] = true
	return list
}

const (
	rsOptTagNil   byte = 0
	rsOptTagShard byte = 1
)

const (
	rsOptFlagBytes  byte = 1 << 0 // the bytes follow, not a digest
	rsOptFlagAbsent byte = 1 << 1 // the shard is empty
)

// errSingular has the same name in both packages.
var rsOptErrs = append(slices.Clone(recordErrs), errSingular)

// Errors without an exported name, by their text.
var rsOptErrTexts = []string{
	"coding matrix must contain at least parityShards rows",
	"coding matrix must contain at least dataShards columns",
}

const rsOptErrOther = 254

func rsOptErrCode(err error) int {
	if code := recordErrCode(rsOptErrs, err); code != recordErrOther {
		return code
	}
	if i := slices.Index(rsOptErrTexts, err.Error()); i >= 0 {
		return len(rsOptErrs) + i
	}
	return rsOptErrOther
}

func rsOptErrName(code int) string {
	if i := code - len(rsOptErrs); i >= 0 && i < len(rsOptErrTexts) {
		return rsOptErrTexts[i]
	}
	return recordErrName(rsOptErrs, code)
}

func TestRSOptionsRecords(t *testing.T) {
	w := &recordWriter{}
	w.bytes([]byte(rsOptMagic))
	for _, c := range rsOptAllCases() {
		rsOptWriteRecord(w, c, rsOptRun(c))
	}
	w.finish(t, *rsOptOut, "testdata/rs_options.bin")
}

// A call that failed records only the lengths of the shards, because their bytes do not matter.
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
