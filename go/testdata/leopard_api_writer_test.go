// The records of the Leopard route, of the work allocator, and of the three low level calls of
// GF(2^16). This writer runs inside a copy of the upstream package, beside copies of
// go/leopard_api_shared_test.go and go/record_shared_test.go, and records what that package answers.
// The replay in go/leopard_api_replay_test.go rebuilds the very same calls and compares. Every case
// names its inputs by the shared tables and the generator, so the file carries only what the package
// answered. docs/testing.md gives the commands.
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

import "testing"

// TestWriteLeopardAPIRecords records what the package answers for every case of the tables. A plain go
// test names no file and skips, so a normal run never rewrites one.
func TestWriteLeopardAPIRecords(t *testing.T) {
	if *leoAPIOut == "" {
		t.Skip("pass -args -leopard-api=<path> to write the Leopard API record file")
	}
	w := &recordWriter{}
	w.bytes([]byte(leoAPIMagic))
	leoAPISweep(func(c leoAPICase) bool {
		fields, err := leoAPIRun(c)
		w.u8(c.kind)
		w.u32(c.i)
		w.u32(c.j)
		w.u32(len(fields))
		for _, f := range fields {
			leoAPIWriteField(w, f)
		}
		w.count(leoKindNames[c.kind])
		w.count("error: " + recordErrName(recordErrs, recordErrCode(recordErrs, err)))
		return true
	})
	w.save(t, *leoAPIOut)
}

// leoAPIWriteField writes one answer behind the tag that says what it is.
func leoAPIWriteField(w *recordWriter, f leoAPIField) {
	switch {
	case !f.isBytes:
		w.u8(leoFieldNum)
		w.u64(f.num)
	case len(f.bytes) <= recordInlineLimit:
		w.u8(leoFieldBytes)
		w.u32(len(f.bytes))
		w.bytes(f.bytes)
	default:
		w.u8(leoFieldDigest)
		w.bytes(recordDigest(f.bytes))
	}
}
