// The records of the Leopard route, of the work allocator, and of the three low level calls of
// GF(2^16). This writer runs inside a copy of the upstream package, beside a copy of
// go/leopard_api_shared_test.go, and records what that package answers. The replay in
// go/leopard_api_replay_test.go rebuilds the very same calls and compares. Every case names its
// inputs by the shared tables and the generator, so the file carries only what the package
// answered.
//
// The person who regenerates the records copies this file and go/leopard_api_shared_test.go into a
// writable copy of the upstream package at the commit the family names, runs it there with
//
//	go test -run TestWriteLeopardAPIRecords -args -leopard-api=<path of the record file>
//
// and commits the file it wrote next to the test that replays it. A plain go test names no file and
// skips, so a normal run never rewrites one. The replay reads the committed file and prints the count
// of records it checked, per kind and per error.
//
// What the records pin down:
//
//   - leoKindRoute: the codec that New answers with for a pair of shard counts and one option script,
//     or the error that refuses it, and the shard counts and the shard size multiple of the codec it
//     built.
//   - leoKindEncode and leoKindReconstruct: the bytes one Encode leaves in the shards of a block, and
//     the bytes a Reconstruct of the same block leaves with shards missing, for a codec reached through
//     New.
//   - leoKindWork: what a codec answers when the WorkAllocator of its options breaks the contract of
//     that interface, and the bytes a block leaves behind when an allocator of its own is the only
//     memory the call transforms in.
//   - leoKindGF16Mul, leoKindGF16Slice, and leoKindGF16Slice8: the product of two elements, the bytes
//     one accumulation of one constant leaves in a slice, and the bytes the eight fused accumulations
//     leave in their eight slices, with the message of a call that refuses the lengths it was handed.

package reedsolomon

import (
	"encoding/binary"
	"os"
	"testing"
)

// TestWriteLeopardAPIRecords records what the package answers for every case of the tables.
func TestWriteLeopardAPIRecords(t *testing.T) {
	path := *leoAPIOut
	if path == "" {
		t.Skip("pass -args -leopard-api=<path> to write the Leopard API record file")
	}
	if i := leoAPISlashIndex(path); i >= 0 {
		if err := os.MkdirAll(path[:i], 0o755); err != nil {
			t.Fatal(err)
		}
	}
	w := &leoAPIWriter{}
	w.raw([]byte(leoAPIMagic))
	perKind := make([]int, len(leoKindNames))
	perErr := make(map[int]int)
	leoAPISweep(func(c leoAPICase) bool {
		fields, err := leoAPIRun(c)
		w.record(c, fields)
		perKind[c.kind]++
		perErr[leoAPIErrCode(err)]++
		return true
	})
	if err := os.WriteFile(path, w.buf, 0o644); err != nil {
		t.Fatal(err)
	}
	for kind, count := range perKind {
		if count > 0 {
			t.Logf("%-16s %5d records", leoKindNames[kind], count)
		}
	}
	for _, code := range leoAPIErrCodes(perErr) {
		t.Logf("error %-3d %-60s %5d records", code, leoAPIErrName(code), perErr[code])
	}
	t.Logf("wrote %s: %d bytes, %d records", path, len(w.buf), w.records)
}

// leoAPISlashIndex is the index of the last slash of a path, or -1 where it holds none.
func leoAPISlashIndex(path string) int {
	for i := len(path) - 1; i >= 0; i-- {
		if path[i] == '/' || path[i] == '\\' {
			return i
		}
	}
	return -1
}

// leoAPIWriter builds the record file in memory and counts the records it holds.
type leoAPIWriter struct {
	buf     []byte
	records int
}

func (w *leoAPIWriter) u8(v byte) { w.buf = append(w.buf, v) }

func (w *leoAPIWriter) u32(v int) {
	w.buf = binary.LittleEndian.AppendUint32(w.buf, uint32(v))
}

func (w *leoAPIWriter) u64(v uint64) {
	w.buf = binary.LittleEndian.AppendUint64(w.buf, v)
}

func (w *leoAPIWriter) raw(p []byte) { w.buf = append(w.buf, p...) }

// record writes one case: what it was, and the fields the package answered with.
func (w *leoAPIWriter) record(c leoAPICase, fields []leoAPIField) {
	w.u8(c.kind)
	w.u32(c.i)
	w.u32(c.j)
	w.u32(len(fields))
	for _, f := range fields {
		if !f.isBytes {
			w.u8(leoFieldNum)
			w.u64(f.num)
			continue
		}
		if len(f.bytes) <= leoAPIInlineLimit {
			w.u8(leoFieldBytes)
			w.u32(len(f.bytes))
			w.raw(f.bytes)
			continue
		}
		w.u8(leoFieldDigest)
		w.raw(leoAPIDigest(f.bytes))
	}
	w.records++
}
