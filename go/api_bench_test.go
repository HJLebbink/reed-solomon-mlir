package reedsolomon

import (
	"bytes"
	"fmt"
	"io"
	"slices"
	"testing"
)

// The file times the public calls that go/block_test.go leaves untimed. The calls are Verify,
// ReconstructSome, Reconstruct of a rebuild that runs without the cache of inverted matrices,
// Update, EncodeIdx, DecodeIdx, and Join. The list also holds the three calls of the streaming
// encoder and the two Leopard codecs. Every row counts the bytes of all the shards of the block,
// as the rows of go/block_test.go do. The shapes of the coding calls are 4+2, 8+4 and 12+4 at the
// shard size that a 1 MiB block gives. The streaming rows and the Leopard rows of 8+4 hold a whole
// 1 MiB in every shard of their shard list. That length is the length a streaming call reads its
// shards at.
//
// Most coding rows run their call on one goroutine, which is what [WithMaxGoroutines] with a count of
// one asks for. The rows that carry the _auto suffix run the same call on the goroutines that
// [WithAutoGoroutines] gives a shard of the block. A storage server gets that count when it hands
// the codec the shard size it expects. The two rows of a call count the same bytes, so they
// compare with each other and with the row of the same name in the other package. The rows that carry
// the _conc suffix read and write the shards of a streaming call with one goroutine each.
//
// The file calls nothing but the exported API that the package of this repository and the upstream
// package share. Every helper of the file carries a name that upstream does not use.
// `cargo xtask bench --base upstream` therefore adds this same file to a copy of upstream and times the
// two packages on the same rows under [BenchmarkAPI].

// apiShapes are the shapes that every call of a coding row is timed on: a set of six drives and the
// two sets that a storage server uses.
var apiShapes = [][2]int{{4, 2}, {8, 4}, {12, 4}}

// apiWideShapes is the shape of the rows that one wide set of drives answers: the two Leopard codecs.
var apiWideShapes = [][2]int{{8, 4}}

// apiStreamShapes are the shapes of the streaming rows: the two sets that a storage server uses. A
// streaming call reads and writes whole shards through a reader and a writer, so the two wider sets
// of the coding rows are left out here.
var apiStreamShapes = [][2]int{{8, 4}, {12, 4}}

// apiStreamShard is the bytes one shard of a streaming row holds, which is a whole 1 MiB block in
// each shard of the shard list.
const apiStreamShard = 1 << 20

// apiLost is the one shard that a rebuild row takes away from its block: the first data shard.
var apiLost = []int{0}

// apiRow is one row of [BenchmarkAPI]: the name it runs under, the shapes it runs on, and the call of
// the package it times.
type apiRow struct {
	// name is the first part of the benchmark name, ahead of the shape.
	name string
	// shapes are the shapes the row is timed on.
	shapes [][2]int
	// run times the call of the row for one shape.
	run func(b *testing.B, data, parity int)
}

// apiRows are the rows of [BenchmarkAPI], in the order the benchmark runs them.
var apiRows = []apiRow{
	{name: "verify", shapes: apiShapes, run: benchmarkAPIVerify},
	{name: "verify_auto", shapes: apiShapes, run: benchmarkAPIVerifyAuto},
	{name: "reconstruct_some", shapes: apiShapes, run: benchmarkAPIReconstructSome},
	{name: "reconstruct_nocache", shapes: apiShapes, run: benchmarkAPIReconstructNoCache},
	{name: "update", shapes: apiShapes, run: benchmarkAPIUpdate},
	{name: "update_auto", shapes: apiShapes, run: benchmarkAPIUpdateAuto},
	{name: "encodeidx", shapes: apiShapes, run: benchmarkAPIEncodeIdx},
	{name: "decodeidx", shapes: apiShapes, run: benchmarkAPIDecodeIdx},
	{name: "join", shapes: apiShapes, run: benchmarkAPIJoin},
	{name: "stream_encode", shapes: apiStreamShapes, run: apiStream(benchmarkAPIStreamEncode)},
	{name: "stream_encode_conc", shapes: apiStreamShapes, run: apiStream(benchmarkAPIStreamEncode, WithConcurrentStreams(true))},
	{name: "stream_verify", shapes: apiStreamShapes, run: apiStream(benchmarkAPIStreamVerify)},
	{name: "stream_verify_conc", shapes: apiStreamShapes, run: apiStream(benchmarkAPIStreamVerify, WithConcurrentStreams(true))},
	{name: "stream_reconstruct", shapes: apiStreamShapes, run: apiStream(benchmarkAPIStreamReconstruct)},
	{name: "stream_reconstruct_conc", shapes: apiStreamShapes, run: apiStream(benchmarkAPIStreamReconstruct, WithConcurrentStreams(true))},
	{name: "leopard8_encode", shapes: apiWideShapes, run: benchmarkAPILeopard8Encode},
	{name: "leopard8_reconstruct", shapes: apiWideShapes, run: benchmarkAPILeopard8Reconstruct},
	{name: "leopard16_encode", shapes: apiWideShapes, run: benchmarkAPILeopard16Encode},
	{name: "leopard16_reconstruct", shapes: apiWideShapes, run: benchmarkAPILeopard16Reconstruct},
}

// BenchmarkAPI times the public calls that go/block_test.go does not reach, one sub-benchmark per
// call and shape, under the name BenchmarkAPI/<call>/<shape>.
func BenchmarkAPI(b *testing.B) {
	for _, row := range apiRows {
		for _, sp := range row.shapes {
			data, parity := sp[0], sp[1]
			b.Run(row.name+"/"+fmt.Sprintf("%dx%d", data, parity), func(b *testing.B) {
				row.run(b, data, parity)
			})
		}
	}
}

// apiStream answers the run function of a streaming row, which times call on an encoder with opts added.
func apiStream(call func(b *testing.B, data, parity int, opts ...Option), opts ...Option) func(b *testing.B, data, parity int) {
	return func(b *testing.B, data, parity int) { call(b, data, parity, opts...) }
}

// apiCodec builds the codec of a row: the shape of the row on one goroutine, with the options that the
// row adds to that.
func apiCodec(b *testing.B, data, parity int, opts ...Option) Encoder {
	rs, err := New(data, parity, append([]Option{WithMaxGoroutines(1)}, opts...)...)
	if err != nil {
		b.Fatalf("the shape %dx%d does not build: %v", data, parity, err)
	}
	return rs
}

// apiBlockBytes is the bytes of the block that the rows of this file code: the block of the reused
// buffer that [filledBuffer] hands over, split and coded.
func apiBlockBytes(rs Encoder, b *testing.B) [][]byte {
	block, err := newReconstructCaller(rs)
	if err != nil {
		b.Fatalf("split and encode: %v", err)
	}
	return block.full
}

// apiCountBytes is the count a row of this file reports for one call: the bytes of every shard of the
// block, as [BenchmarkBlock] reports them.
func apiCountBytes(b *testing.B, shardSize, data, parity int) {
	b.SetBytes(int64(shardSize * (data + parity)))
	b.ReportAllocs()
	b.ResetTimer()
}

// benchmarkAPIVerify times Verify of a whole block on one goroutine, which reads the data shards and
// the parity of the block and codes nothing.
func benchmarkAPIVerify(b *testing.B, data, parity int) {
	apiVerifyOn(b, data, parity, apiCodec(b, data, parity))
}

// benchmarkAPIVerifyAuto times Verify of a whole block on the goroutines that [WithAutoGoroutines]
// gives a shard of the block.
func benchmarkAPIVerifyAuto(b *testing.B, data, parity int) {
	apiVerifyOn(b, data, parity, benchAutoCodec(b, data, parity))
}

// apiVerifyOn times the Verify of rs over the whole block of the row.
func apiVerifyOn(b *testing.B, data, parity int, rs Encoder) {
	full := apiBlockBytes(rs, b)
	apiCountBytes(b, benchShardSize(data), data, parity)
	for i := 0; i < b.N; i++ {
		ok, err := rs.Verify(full)
		if err != nil {
			b.Fatalf("verify: %v", err)
		}
		if !ok {
			b.Fatal("verify: the parity of the block does not check out")
		}
	}
}

// benchmarkAPIReconstructSome times ReconstructSome of a block that lost its first data shard, with a
// list that asks for that shard alone.
func benchmarkAPIReconstructSome(b *testing.B, data, parity int) {
	rs := apiCodec(b, data, parity)
	full := apiBlockBytes(rs, b)
	shards := make([][]byte, data+parity)
	required := make([]bool, data+parity)
	required[apiLost[0]] = true
	dropShards(shards, full, apiLost)
	if err := rs.ReconstructSome(shards, required); err != nil {
		b.Fatalf("reconstruct some: %v", err)
	}
	apiCheckShard(b, shards, full)
	apiCountBytes(b, benchShardSize(data), data, parity)
	for i := 0; i < b.N; i++ {
		dropShards(shards, full, apiLost)
		if err := rs.ReconstructSome(shards, required); err != nil {
			b.Fatalf("reconstruct some: %v", err)
		}
	}
}

// benchmarkAPIReconstructNoCache times Reconstruct of a block that lost its first data shard. The
// codec keeps no cache of inverted matrices. The row models the rebuild of a reader that meets one
// pattern of lost shards once.
func benchmarkAPIReconstructNoCache(b *testing.B, data, parity int) {
	benchmarkAPIRebuild(b, data, parity, WithInversionCache(false), "reconstruct")
}

// benchmarkAPIUpdate times Update of a block whose first data shard holds other bytes than the ones
// the parity was coded from, on one goroutine.
func benchmarkAPIUpdate(b *testing.B, data, parity int) {
	apiUpdateOn(b, data, parity, apiCodec(b, data, parity))
}

// benchmarkAPIUpdateAuto times the same Update on the goroutines that [WithAutoGoroutines] gives a
// shard of the block.
func benchmarkAPIUpdateAuto(b *testing.B, data, parity int) {
	apiUpdateOn(b, data, parity, benchAutoCodec(b, data, parity))
}

// apiUpdateOn times the Update of rs over a block whose first data shard holds other bytes than the
// ones the parity was coded from. The shards of the block keep the old bytes of that shard, as the
// call expects, and the parity of the block is what the call rewrites.
func apiUpdateOn(b *testing.B, data, parity int, rs Encoder) {
	full := apiBlockBytes(rs, b)
	size := benchShardSize(data)
	shards := make([][]byte, data+parity)
	copy(shards, full)
	changed := apiChangedBytes(size)
	if bytes.Equal(changed, full[apiLost[0]]) {
		b.Fatal("update: the new shard holds the bytes the block already held")
	}
	newData := make([][]byte, data)
	newData[apiLost[0]] = changed
	if err := rs.Update(shards, newData); err != nil {
		b.Fatalf("update: %v", err)
	}
	updated := make([][]byte, data+parity)
	copy(updated, full)
	updated[apiLost[0]] = changed
	apiCheckParity(b, rs, data, shards, updated)
	apiCountBytes(b, size, data, parity)
	for i := 0; i < b.N; i++ {
		if err := rs.Update(shards, newData); err != nil {
			b.Fatalf("update: %v", err)
		}
	}
}

// benchmarkAPIEncodeIdx times EncodeIdx of one data shard into the parity shards of a block. That is
// the parity a writer adds when the writer has one shard of the block in hand. The parity of the
// call is the parity of that shard alone, and every further call adds the same bytes again.
func benchmarkAPIEncodeIdx(b *testing.B, data, parity int) {
	rs := apiCodec(b, data, parity)
	full := apiBlockBytes(rs, b)
	size := benchShardSize(data)
	added := make([][]byte, parity)
	for i := range added {
		added[i] = make([]byte, size)
	}
	if err := rs.EncodeIdx(full[apiLost[0]], apiLost[0], added); err != nil {
		b.Fatalf("encode idx: %v", err)
	}
	only := make([]byte, benchBlock)
	copy(only, full[apiLost[0]])
	single, err := rs.Split(only)
	if err != nil {
		b.Fatalf("encode idx split: %v", err)
	}
	if err := rs.Encode(single); err != nil {
		b.Fatalf("encode idx encode: %v", err)
	}
	for i := range added {
		if !bytes.Equal(added[i], single[data+i]) {
			b.Fatalf("encode idx: parity shard %d is not the parity of shard %d alone", i, apiLost[0])
		}
	}
	apiCountBytes(b, size, data, parity)
	for i := 0; i < b.N; i++ {
		if err := rs.EncodeIdx(full[apiLost[0]], apiLost[0], added); err != nil {
			b.Fatalf("encode idx: %v", err)
		}
	}
}

// benchmarkAPIDecodeIdx times DecodeIdx of a block that lost its first data shard, which adds the
// shards that remain of the block to the decoding of that shard. Every further call hands the same
// shards in again, which adds the same bytes to them again.
func benchmarkAPIDecodeIdx(b *testing.B, data, parity int) {
	rs := apiCodec(b, data, parity)
	ext, ok := rs.(Extensions)
	if !ok {
		b.Fatal("the codec of the shape answers no Extensions")
	}
	full := apiBlockBytes(rs, b)
	size := benchShardSize(data)
	dst := make([][]byte, data+parity)
	dst[apiLost[0]] = make([]byte, size)
	input := make([][]byte, data+parity)
	expectInput := make([]bool, data+parity)
	for i := range input {
		if i == apiLost[0] {
			continue
		}
		input[i] = full[i]
		expectInput[i] = true
	}
	if err := ext.DecodeIdx(dst, expectInput, input); err != nil {
		b.Fatalf("decode idx: %v", err)
	}
	if !bytes.Equal(dst[apiLost[0]], full[apiLost[0]]) {
		b.Fatalf("decode idx: shard %d is not what the block held", apiLost[0])
	}
	apiCountBytes(b, size, data, parity)
	for i := 0; i < b.N; i++ {
		if err := ext.DecodeIdx(dst, expectInput, input); err != nil {
			b.Fatalf("decode idx: %v", err)
		}
	}
}

// benchmarkAPIJoin times Join of a whole block into one buffer that the row reuses, which is the read
// of a block back out of the shards a reader holds.
func benchmarkAPIJoin(b *testing.B, data, parity int) {
	rs := apiCodec(b, data, parity)
	full := apiBlockBytes(rs, b)
	out := bytes.NewBuffer(make([]byte, 0, benchBlock))
	if err := rs.Join(out, full, benchBlock); err != nil {
		b.Fatalf("join: %v", err)
	}
	if !bytes.Equal(out.Bytes(), blockOf(filledBuffer())) {
		b.Fatal("join: the bytes are not the block")
	}
	apiCountBytes(b, benchShardSize(data), data, parity)
	for i := 0; i < b.N; i++ {
		out.Reset()
		if err := rs.Join(out, full, benchBlock); err != nil {
			b.Fatalf("join: %v", err)
		}
	}
}

// benchmarkAPIStreamEncode times the Encode of the streaming encoder over one reader per data shard,
// which writes the parity of the block into one buffer per parity shard.
func benchmarkAPIStreamEncode(b *testing.B, data, parity int, opts ...Option) {
	all := apiStreamShards(b, data, parity)
	enc := apiStreamCodec(b, data, parity, opts...)
	in, readers := apiReaders(all[:data])
	out, buffers := apiWriters(apiIndices(parity), parity)
	if err := enc.Encode(in, out); err != nil {
		b.Fatalf("stream encode: %v", err)
	}
	for i := range buffers {
		if !bytes.Equal(buffers[i].Bytes(), all[data+i]) {
			b.Fatalf("stream encode: parity shard %d is not the parity of the block", i)
		}
	}
	apiCountBytes(b, apiStreamShard, data, parity)
	for i := 0; i < b.N; i++ {
		apiRewind(readers, all)
		apiRewrite(buffers)
		if err := enc.Encode(in, out); err != nil {
			b.Fatalf("stream encode: %v", err)
		}
	}
}

// benchmarkAPIStreamVerify times the Verify of the streaming encoder over one reader per shard of a
// whole block.
func benchmarkAPIStreamVerify(b *testing.B, data, parity int, opts ...Option) {
	all := apiStreamShards(b, data, parity)
	enc := apiStreamCodec(b, data, parity, opts...)
	in, readers := apiReaders(all)
	ok, err := enc.Verify(in)
	if err != nil {
		b.Fatalf("stream verify: %v", err)
	}
	if !ok {
		b.Fatal("stream verify: the parity of the block does not check out")
	}
	apiCountBytes(b, apiStreamShard, data, parity)
	for i := 0; i < b.N; i++ {
		apiRewind(readers, all)
		ok, err := enc.Verify(in)
		if err != nil {
			b.Fatalf("stream verify: %v", err)
		}
		if !ok {
			b.Fatal("stream verify: the parity of the block does not check out")
		}
	}
}

// benchmarkAPIStreamReconstruct times the Reconstruct of the streaming encoder over a block that lost
// its first data shard, which reads the shards that remain and writes that one shard.
func benchmarkAPIStreamReconstruct(b *testing.B, data, parity int, opts ...Option) {
	all := apiStreamShards(b, data, parity)
	enc := apiStreamCodec(b, data, parity, opts...)
	in, readers := apiReaders(all)
	in[apiLost[0]] = nil
	readers[apiLost[0]] = nil
	out, buffers := apiWriters(apiLost, data+parity)
	if err := enc.Reconstruct(in, out); err != nil {
		b.Fatalf("stream reconstruct: %v", err)
	}
	if !bytes.Equal(buffers[apiLost[0]].Bytes(), all[apiLost[0]]) {
		b.Fatal("stream reconstruct: the shard is not what the block held")
	}
	apiCountBytes(b, apiStreamShard, data, parity)
	for i := 0; i < b.N; i++ {
		apiRewind(readers, all)
		apiRewrite(buffers)
		if err := enc.Reconstruct(in, out); err != nil {
			b.Fatalf("stream reconstruct: %v", err)
		}
	}
}

// benchmarkAPILeopard8Encode times the Encode of the Leopard codec of GF(2^8) over a whole block.
func benchmarkAPILeopard8Encode(b *testing.B, data, parity int) {
	rs := apiCodec(b, data, parity, WithLeopardGF(true))
	full := apiBlockBytes(rs, b)
	apiCountBytes(b, benchShardSize(data), data, parity)
	for i := 0; i < b.N; i++ {
		if err := rs.Encode(full); err != nil {
			b.Fatalf("leopard encode: %v", err)
		}
	}
}

// benchmarkAPILeopard8Reconstruct times the Reconstruct of the Leopard codec of GF(2^8) over a block
// that lost its first data shard.
func benchmarkAPILeopard8Reconstruct(b *testing.B, data, parity int) {
	benchmarkAPIRebuild(b, data, parity, WithLeopardGF(true), "leopard8 reconstruct")
}

// benchmarkAPILeopard16Encode times the Encode of the Leopard codec of GF(2^16) over a whole block.
func benchmarkAPILeopard16Encode(b *testing.B, data, parity int) {
	rs := apiCodec(b, data, parity, WithLeopardGF16(true))
	full := apiBlockBytes(rs, b)
	apiCountBytes(b, benchShardSize(data), data, parity)
	for i := 0; i < b.N; i++ {
		if err := rs.Encode(full); err != nil {
			b.Fatalf("leopard encode: %v", err)
		}
	}
}

// benchmarkAPILeopard16Reconstruct times the Reconstruct of the Leopard codec of GF(2^16) over a block
// that lost its first data shard.
func benchmarkAPILeopard16Reconstruct(b *testing.B, data, parity int) {
	benchmarkAPIRebuild(b, data, parity, WithLeopardGF16(true), "leopard16 reconstruct")
}

// benchmarkAPIRebuild times the Reconstruct of the codec of the row with opt added, over a block that
// lost its first data shard. call names the call in a failure message.
func benchmarkAPIRebuild(b *testing.B, data, parity int, opt Option, call string) {
	rs := apiCodec(b, data, parity, opt)
	full := apiBlockBytes(rs, b)
	shards := make([][]byte, data+parity)
	dropShards(shards, full, apiLost)
	if err := rs.Reconstruct(shards); err != nil {
		b.Fatalf("%s: %v", call, err)
	}
	apiCheckShard(b, shards, full)
	apiCountBytes(b, benchShardSize(data), data, parity)
	for i := 0; i < b.N; i++ {
		dropShards(shards, full, apiLost)
		if err := rs.Reconstruct(shards); err != nil {
			b.Fatalf("%s: %v", call, err)
		}
	}
}

// apiStreamCodec builds the streaming codec of a row: the shape of the row, coded on one goroutine, with
// the options that the row adds to that.
func apiStreamCodec(b *testing.B, data, parity int, opts ...Option) StreamEncoder {
	enc, err := NewStream(data, parity, append([]Option{WithMaxGoroutines(1)}, opts...)...)
	if err != nil {
		b.Fatalf("the stream of the shape %dx%d does not build: %v", data, parity, err)
	}
	return enc
}

// apiStreamShards is the shard list of a streaming row. Every data shard of the shape holds the
// bytes of one draw, and the parity shards hold the parity that the codec of the shape codes over
// them.
func apiStreamShards(b *testing.B, data, parity int) [][]byte {
	all := make([][]byte, data+parity)
	state := fnv1a("api-stream-shards")
	for i := range all[:data] {
		all[i] = make([]byte, apiStreamShard)
		for j := range all[i] {
			state = fnv1aStep(state, byte(j))
			all[i][j] = byte(state >> 56)
		}
	}
	for i := range all[data:] {
		all[data+i] = make([]byte, apiStreamShard)
	}
	if err := apiCodec(b, data, parity).Encode(all); err != nil {
		b.Fatalf("encode: %v", err)
	}
	return all
}

// apiReaders is one reader per shard of the shard list, with the readers themselves beside them, which
// is what [apiRewind] hands back to the shard it reads again.
func apiReaders(shards [][]byte) ([]io.Reader, []*bytes.Reader) {
	readers := make([]*bytes.Reader, len(shards))
	in := make([]io.Reader, len(shards))
	for i := range shards {
		readers[i] = bytes.NewReader(shards[i])
		in[i] = readers[i]
	}
	return in, readers
}

// apiWriters is one reused buffer per shard index of the list write, and no writer for any other
// index of the shard list. Such an index names a shard a call neither reads nor writes. apiWriters
// returns the buffers beside the writers so that [apiRewrite] can empty them again.
func apiWriters(write []int, shards int) ([]io.Writer, []*bytes.Buffer) {
	out := make([]io.Writer, shards)
	buffers := make([]*bytes.Buffer, shards)
	for i := range buffers {
		if !slices.Contains(write, i) {
			continue
		}
		buffers[i] = bytes.NewBuffer(make([]byte, 0, apiStreamShard))
		out[i] = buffers[i]
	}
	return out, buffers
}

// apiIndices is the list of the shard indices 0 up to but excluding n.
func apiIndices(n int) []int {
	list := make([]int, n)
	for i := range list {
		list[i] = i
	}
	return list
}

// apiRewind puts the reader of every shard back at the start of the bytes it reads. A reader of a shard
// that a call does not read is left alone.
func apiRewind(readers []*bytes.Reader, shards [][]byte) {
	for i := range readers {
		if readers[i] != nil {
			readers[i].Reset(shards[i])
		}
	}
}

// apiRewrite empties every buffer that a row writes into, which keeps the memory of the block and drops
// the bytes of the call before it.
func apiRewrite(buffers []*bytes.Buffer) {
	for i := range buffers {
		if buffers[i] != nil {
			buffers[i].Reset()
		}
	}
}

// apiChangedBytes is the new content of the data shard that Update is called with: bytes of the length
// of a shard, drawn from a seed of its own.
func apiChangedBytes(size int) []byte {
	p := make([]byte, size)
	state := fnv1a("api-changed-shard")
	for i := range p {
		state = fnv1aStep(state, byte(i)+7)
		p[i] = byte(state >> 56)
	}
	return p
}

// apiCheckShard fails the row when a rebuild left a shard of the block other than the bytes the block
// held.
func apiCheckShard(b *testing.B, shards, full [][]byte) {
	for _, index := range apiLost {
		if !bytes.Equal(shards[index], full[index]) {
			b.Fatalf("shard %d is not what the block held", index)
		}
	}
}

// apiCheckParity fails the row when the parity that a call wrote into the shard list of got is not
// the parity that rs codes over the data shards of want. The data shards of want are the ones the
// call was given.
func apiCheckParity(b *testing.B, rs Encoder, data int, got, want [][]byte) {
	size := len(want[0])
	coded := make([][]byte, len(want))
	for i := range coded {
		coded[i] = make([]byte, size)
		copy(coded[i], want[i])
	}
	if err := rs.Encode(coded); err != nil {
		b.Fatalf("encode: %v", err)
	}
	for i := data; i < len(coded); i++ {
		if !bytes.Equal(got[i], coded[i]) {
			b.Fatalf("parity shard %d is not the parity of the block", i)
		}
	}
}
