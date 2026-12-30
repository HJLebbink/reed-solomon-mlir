package reedsolomon

import "bytes"

// buildMatrixJerasure returns the coding matrix of the Jerasure library. The matrix starts as a
// Vandermonde matrix, and column operations bring its top square to the identity. The first parity row
// is all ones, and the first column of the parity part is all ones too. The first parity shard of the
// shape is therefore the binary exclusive-or of every data shard.
//
// [New] reaches here only for a shape with at least one parity shard. No divisor is zero, because every square part of
// a Vandermonde matrix can be inverted.
func buildMatrixJerasure(dataShards, totalShards int) (matrix, error) {
	vm := vandermonde(totalShards, dataShards)
	foot := vm[totalShards-1]
	clear(foot)
	foot[dataShards-1] = 1
	top, err := invert(vm[:dataShards])
	if err != nil {
		return nil, err
	}
	// Column operations that bring the top square to the identity multiply every row by the inverse of that square.
	// The division of a column by its entry in the first parity row makes that row all ones. The division of a row by
	// its first entry then makes the first column all ones.
	m := systematic(dataShards, totalShards)
	parity := m[dataShards:]
	for p, row := range parity {
		multiplyRowWithMatrix(row, vm[dataShards+p], top)
	}
	first := bytes.Clone(parity[0])
	for _, row := range parity {
		for c := range row {
			row[c] = fieldMultiply(row[c], fieldInv(first[c]))
		}
		scale := fieldInv(row[0])
		for c := range row {
			row[c] = fieldMultiply(row[c], scale)
		}
	}
	return m, nil
}
