package reedsolomon

import "errors"

// buildMatrixCustom returns the coding matrix whose parity rows the caller handed: the identity on top
// of the first parityShards rows of custom, counted from its head. A row longer than the data shards
// contributes its leading entries, and the rows behind those the shape needs take no part in the
// matrix. The function copies the rows it takes, so the caller may reuse the slices it handed
// [WithCustomMatrix] as soon as New returned.
//
// The rows of a hand-written matrix need not make a matrix that can be inverted. A rebuild of a shard
// set that does not determine the block reports errSingular for it.
func buildMatrixCustom(custom [][]byte, dataShards, totalShards int) (matrix, error) {
	parityShards := totalShards - dataShards
	if len(custom) < parityShards {
		return nil, errCustomRows
	}
	m := make(matrix, totalShards)
	for r := 0; r < dataShards; r++ {
		row := make([]byte, dataShards)
		row[r] = 1
		m[r] = row
	}
	for p := 0; p < parityShards; p++ {
		row := custom[p]
		if len(row) < dataShards {
			return nil, errCustomCols
		}
		m[dataShards+p] = append(make([]byte, 0, dataShards), row[:dataShards]...)
	}
	return m, nil
}

// The two errors of a hand-written parity matrix that does not fit the shape, so that a caller is told
// which size to fix.
var (
	// errCustomRows says that [WithCustomMatrix] was handed fewer parity rows than the shape has
	// parity shards.
	errCustomRows = errors.New("coding matrix must contain at least parityShards rows")

	// errCustomCols says that a row handed to [WithCustomMatrix] holds fewer coefficients than the
	// shape has data shards.
	errCustomCols = errors.New("coding matrix must contain at least dataShards columns")
)
