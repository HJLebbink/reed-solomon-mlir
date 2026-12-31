package reedsolomon

import "errors"

// buildMatrixCustom puts the identity above the first parityShards rows of custom.
func buildMatrixCustom(custom [][]byte, dataShards, totalShards int) (matrix, error) {
	parityShards := totalShards - dataShards
	if len(custom) < parityShards {
		return nil, errCustomRows
	}
	m := systematic(dataShards, totalShards)
	for p, row := range custom[:parityShards] {
		if len(row) < dataShards {
			return nil, errCustomCols
		}
		copy(m[dataShards+p], row)
	}
	return m, nil
}

var (
	errCustomRows = errors.New("coding matrix must contain at least parityShards rows")
	errCustomCols = errors.New("coding matrix must contain at least dataShards columns")
)
