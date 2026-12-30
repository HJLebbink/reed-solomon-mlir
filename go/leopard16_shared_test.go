// The shared half of the GF(2^16) Leopard comparison: the layout of the record file and the seed of the
// input shards. Two tests compile this file: the replay test in leopard16_vectors_test.go and the
// writer in testdata/leopard16/writer_test.go. The writer copies this file and record_shared_test.go
// into the upstream package, so the file uses only names that both packages define and names that
// upstream does not use.

package reedsolomon

import (
	"crypto/sha256"
	"encoding/binary"
)

// leoVectorMagic starts the file, so that a reader can tell the file from any other file.
const leoVectorMagic = "LEO16V01"

// The record tags of the file. A record starts with its tag.
const (
	leoRecordTable  byte = 1
	leoRecordDigest byte = 2
	leoRecordSample byte = 3
	leoRecordCall   byte = 4
)

// The table kinds of a table record: the tables a codec has to share to encode the same bytes.
const (
	leoTableLog byte = iota
	leoTableExp
	leoTableSkew
	leoTableWalsh
	leoTableMul16
)

// The methods of a call record, which name the call the record replayed.
const (
	leoMethodEncode byte = iota + 1
	leoMethodVerify
	leoMethodReconstruct
	leoMethodReconstructData
	leoMethodReconstructSome
	leoMethodSplit
	leoMethodJoin
	leoMethodEncodeIdx
	leoMethodDecodeIdx
	leoMethodUpdate
	leoMethodShardSizeMultiple
	leoMethodNew
)

// The required-list lengths of a ReconstructSome record.
const (
	leoRequiredTotal byte = iota
	leoRequiredData
)

// leoMethodName is what a record of a method is called in a failure and in a tally.
var leoMethodName = map[byte]string{
	leoMethodEncode:            "encode",
	leoMethodVerify:            "verify",
	leoMethodReconstruct:       "reconstruct",
	leoMethodReconstructData:   "reconstructdata",
	leoMethodReconstructSome:   "reconstructsome",
	leoMethodSplit:             "split",
	leoMethodJoin:              "join",
	leoMethodEncodeIdx:         "encodeidx",
	leoMethodDecodeIdx:         "decodeidx",
	leoMethodUpdate:            "update",
	leoMethodShardSizeMultiple: "shardsizemultiple",
	leoMethodNew:               "new",
}

// leoMulTableDigest is the digest of the whole multiply table of the field, taken over the low row
// and the high row of every constant in that order.
func leoMulTableDigest() []byte {
	h := sha256.New()
	var scratch [1024]byte
	for _, lut := range mul16LUTs[:] {
		for i, e := range lut.Lo {
			binary.LittleEndian.PutUint16(scratch[i*2:], uint16(e))
		}
		for i, e := range lut.Hi {
			binary.LittleEndian.PutUint16(scratch[512+i*2:], uint16(e))
		}
		h.Write(scratch[:])
	}
	return h.Sum(nil)
}

// leoLayoutDigest is the digest of a whole shard list. The digest puts the length of every shard in
// front of the bytes of that shard, so two layouts of the same bytes cannot share a digest.
func leoLayoutDigest(shards [][]byte) []byte {
	h := sha256.New()
	var lenBuf [4]byte
	for _, shard := range shards {
		binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(shard)))
		h.Write(lenBuf[:])
		h.Write(shard)
	}
	return h.Sum(nil)
}

// leoSeed is the seed of one shard of one record. The 16 label bytes hold the method, the shape, the
// shard size, the case number and the shard index.
func leoSeed(method byte, data, parity, size, caseIdx, shardIdx int) uint64 {
	var label [16]byte
	label[0] = method
	binary.LittleEndian.PutUint16(label[1:3], uint16(data))
	binary.LittleEndian.PutUint16(label[3:5], uint16(parity))
	binary.LittleEndian.PutUint32(label[5:9], uint32(size))
	binary.LittleEndian.PutUint32(label[9:13], uint32(caseIdx))
	binary.LittleEndian.PutUint16(label[13:15], uint16(shardIdx))
	return recordSeed(label[:])
}
