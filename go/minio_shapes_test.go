package reedsolomon

import (
	"bytes"
	"cmp"
	"flag"
	"slices"
	"testing"
)

// The records of the shapes that a MinIO erasure set can use, which the writer in
// testdata/minio_shapes_writer_test.go made upstream compute.
// The cases, the generator and the calls are in minio_shapes_shared_test.go, which the writer
// compiles too.
//
// A MinIO erasure set has at most 16 drives and allows at most half of them as parity. The shapes
// are those of 1 to 15 data shards and 1 to 8 parity shards with no more parity than data: 64
// shapes. For every one of the 64 shapes the file holds the parity that Encode answers with at six
// shard sizes. One of the six sizes is the size one shard of a 1 MiB block has. The file holds the
// bytes that ReconstructData and Reconstruct write for every loss pattern of one shard and of two
// shards. The file holds those bytes for a sample of the loss patterns of three shards. The file
// holds those bytes for one loss pattern that loses more shards than the shape has parity.
//
// The bytes a call read are not in the file: minioShapeFill builds them here and in the writer the
// same way, so a record holds only the answer. A rebuild record holds the digest of the whole shard
// list as the caller sees it after the call. Two things fail such a record. The first is a shard the
// call wrote when the call should have left the shard alone. The second is a shard the call left
// empty when the call should have filled the shard.
//
// The file lies under testdata of this directory, so no build of the package compiles anything
// there. A copy of the package that travels without the file skips these tests.

// minioShapesFile is the record file, relative to this directory. The minioShapesPath flag names another
// file, which is how a run replays a file it just wrote.
const minioShapesFile = "testdata/minio_shapes.bin"

var minioShapesPath = flag.String("minio-shapes", "",
	"the path of the MinIO shape record file, which the writer writes and the replay reads")

// minioShapeCodec is the codec of a shape as the package builds it: New of the shape with no option.
// The run of the portable kernel hands the codec the plain Go multiply instead of the kernel that
// New picked. The same records then answer on the table the CPU picked and on the kernel that needs
// no instruction set beyond the base of the target.
func minioShapeCodec(t testing.TB, data, parity int, portable bool) *reedSolomon {
	t.Helper()
	rs := codecOf(t, mustNew(t, data, parity))
	if portable {
		rs.kern = tableKernel{}
	}
	return rs
}

// minioShapeShardValue is the value of one stored shard: nothing, its bytes where the file holds
// them, or its digest where the shard is too big for the bytes.
type minioShapeShardValue struct {
	isNil bool
	recordBytes
}

// matches says whether a shard is the value of the record. A record that holds nothing matches only a
// nil shard, and a record that holds bytes or a digest never matches a nil shard.
func (v minioShapeShardValue) matches(shard []byte) bool {
	if v.isNil {
		return shard == nil
	}
	return shard != nil && v.recordBytes.matches(shard)
}

// minioShapeRecord is one record of the file: the call it states and what upstream answered for it.
type minioShapeRecord struct {
	c       minioShapeCase
	errCode int
	errText []byte

	// shards are the parity shards of an Encode record.
	shards []minioShapeShardValue
	// parity are the digests of the parity shards of the block of a rebuild group.
	parity [][]byte
	// image is the digest of the shard list a rebuild call left behind.
	image []byte
}

// minioShapeReadShard reads one stored shard of a record.
func minioShapeReadShard(c *recordCursor) minioShapeShardValue {
	switch tag := c.u8(); tag {
	case minioTagNil:
		return minioShapeShardValue{isNil: true}
	case minioTagInline:
		return minioShapeShardValue{recordBytes: recordBytes{bytes: c.take(c.u32())}}
	case minioTagDigest:
		return minioShapeShardValue{recordBytes: recordBytes{digest: true, bytes: c.digest()}}
	default:
		c.failf("shard tag %d", tag)
		return minioShapeShardValue{}
	}
}

// minioShapeReadRecord reads one record: the coordinates of its call, the code of the error the call
// answered with, and the answer. The answer is the parity of the shape for an encode record and a
// digest for every other kind.
func minioShapeReadRecord(c *recordCursor, parity int) minioShapeRecord {
	rec := minioShapeRecord{
		c:       minioShapeCase{kind: c.u8(), shape: c.u16(), size: c.u32(), pattern: c.u16()},
		errCode: int(c.u8()),
	}
	if rec.errCode == recordErrOther {
		rec.errText = c.take(c.u32())
	}
	switch rec.c.kind {
	case minioKindEncode:
		rec.shards = make([]minioShapeShardValue, parity)
		for i := range rec.shards {
			rec.shards[i] = minioShapeReadShard(c)
		}
	case minioKindBlock:
		rec.parity = make([][]byte, parity)
		for i := range rec.parity {
			rec.parity[i] = c.digest()
		}
	default:
		rec.image = c.digest()
	}
	return rec
}

// minioShapeReplay reads the record file and replays every record against the codec of this package,
// on the kernel that the run asks for.
func minioShapeReplay(t *testing.T, portable bool) {
	path := cmp.Or(*minioShapesPath, minioShapesFile)
	c := openRecordFile(t, path, string(minioShapeHeader()), true)
	shapes := minioShapeShapes()
	r := &minioShapeRunner{codecOf: func(_, data, parity int) Encoder {
		return minioShapeCodec(t, data, parity, portable)
	}}
	var fails cappedFails
	replayed := 0
	minioShapeSweep(func(want minioShapeCase) bool {
		data := shapes[want.shape][0]
		rec := minioShapeReadRecord(c, shapes[want.shape][1])
		if c.err != nil {
			t.Fatalf("record %d, %s: %v", replayed, want.name(), c.err)
		}
		if rec.c != want {
			t.Fatalf("record %d names %+v, the replay expects %s", replayed, rec.c, want.name())
		}
		replayed++

		err, list := r.run(want)
		if code := recordErrCode(recordErrs, err); code != rec.errCode {
			fails.errorf(t, "%s: the call answered %v, the record holds error code %d (%s)",
				want.name(), err, rec.errCode, recordErrName(recordErrs, rec.errCode))
		} else if code == recordErrOther && err.Error() != string(rec.errText) {
			fails.errorf(t, "%s: the call answered %q, the record holds %q", want.name(), err, rec.errText)
		}
		switch want.kind {
		case minioKindEncode:
			for i, shard := range rec.shards {
				if got := list[data+i]; !shard.matches(got) {
					fails.errorf(t, "%s: parity shard %d holds %s, the record holds %s",
						want.name(), i, recordPreview(got), shard.preview())
				}
			}
		case minioKindBlock:
			for i, digest := range rec.parity {
				if !bytes.Equal(recordDigest(list[data+i]), digest) {
					fails.errorf(t, "%s: the parity shard %d of the rebuild block is not the one upstream "+
						"computed, so the records of its group cannot be trusted", want.name(), i)
				}
			}
		default:
			if !bytes.Equal(minioShapeImageDigest(list), rec.image) {
				fails.errorf(t, "%s: the shard list the call left behind is not the one the record holds",
					want.name())
			}
		}
		return !t.Failed()
	})
	c.finish(t)
	t.Logf("%s: %d records replayed", path, replayed)
}

// TestMinIOShapeRecordsOnTheCPUKernel replays the records of the shapes that a MinIO erasure set can
// use. The replay runs on the codec that New builds for this CPU, with the kernel that its dispatch
// table picks.
//
// The invariant the test guards: for every shape of a MinIO erasure set and every block shard size,
// this package writes the parity upstream wrote, byte for byte. A shard
// the call was not told to write keeps its bytes.
func TestMinIOShapeRecordsOnTheCPUKernel(t *testing.T) {
	minioShapeReplay(t, false)
}

// TestMinIOShapeRecordsOnThePortableKernel replays the same records on the portable kernel of the
// package.
//
// The invariant the test guards: the portable kernel alone answers the parity and the rebuild of
// every shape with the bytes upstream answered with. A shape without a dispatch row therefore loses
// speed and never correctness.
func TestMinIOShapeRecordsOnThePortableKernel(t *testing.T) {
	minioShapeReplay(t, true)
}

// TestGridShapesAreTheRecordedShapes compares the shapes the benchmarks walk with the shapes of the
// records. The two lists stand in two files, because the benchmark file also runs inside a copy of
// upstream, which has no records.
func TestGridShapesAreTheRecordedShapes(t *testing.T) {
	if want := minioShapeShapes(); !slices.Equal(benchGridShapes, want) {
		t.Errorf("the benchmarks walk %v, and the records hold %v", benchGridShapes, want)
	}
}
