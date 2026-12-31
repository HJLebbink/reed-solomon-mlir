package reedsolomon

import (
	"slices"
	"testing"
)

// TestMinIOShapeRecordsOnThePortableKernel replays the records of the MinIO shapes on the portable kernel, so that a
// shape without a dispatch row loses speed and never correctness.
func TestMinIOShapeRecordsOnThePortableKernel(t *testing.T) {
	minioShapeRecords(t, func(_, data, parity int) Encoder {
		rs := codecOf(t, mustNew(t, data, parity))
		rs.kern = tableKernel{}
		return rs
	})
}

// TestGridShapesAreTheRecordedShapes compares the shapes the benchmarks walk with the shapes of the
// records. The two lists stand in two files, because the benchmark file also runs inside a copy of
// upstream, which has no records.
func TestGridShapesAreTheRecordedShapes(t *testing.T) {
	if want := minioShapeShapes(); !slices.Equal(benchGridShapes, want) {
		t.Errorf("the benchmarks walk %v, and the records hold %v", benchGridShapes, want)
	}
}
