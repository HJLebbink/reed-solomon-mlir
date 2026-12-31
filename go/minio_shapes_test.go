package reedsolomon

import (
	"slices"
	"testing"
)

// TestMinIOShapeRecordsOnThePortableKernel checks the Go code, which runs where no kernel does.
func TestMinIOShapeRecordsOnThePortableKernel(t *testing.T) {
	minioShapeRecords(t, func(_, data, parity int) Encoder {
		rs := codecOf(t, mustNew(t, data, parity))
		rs.kern = tableKernel{}
		return rs
	})
}

// TestGridShapesAreTheRecordedShapes compares two lists of the MinIO shapes. The benchmarks need one of their own,
// because their file also runs in upstream.
func TestGridShapesAreTheRecordedShapes(t *testing.T) {
	if want := minioShapeShapes(); !slices.Equal(benchGridShapes, want) {
		t.Errorf("the benchmarks walk %v, and the records hold %v", benchGridShapes, want)
	}
}
