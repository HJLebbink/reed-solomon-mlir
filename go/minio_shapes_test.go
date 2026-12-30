package reedsolomon

import (
	"slices"
	"testing"
)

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

// TestMinIOShapeRecordsOnThePortableKernel replays the records of the MinIO shapes on the portable kernel, so that a
// shape without a dispatch row loses speed and never correctness.
func TestMinIOShapeRecordsOnThePortableKernel(t *testing.T) {
	minioShapeRecords(t, func(_, data, parity int) Encoder { return minioShapeCodec(t, data, parity, true) })
}

// TestGridShapesAreTheRecordedShapes compares the shapes the benchmarks walk with the shapes of the
// records. The two lists stand in two files, because the benchmark file also runs inside a copy of
// upstream, which has no records.
func TestGridShapesAreTheRecordedShapes(t *testing.T) {
	if want := minioShapeShapes(); !slices.Equal(benchGridShapes, want) {
		t.Errorf("the benchmarks walk %v, and the records hold %v", benchGridShapes, want)
	}
}
