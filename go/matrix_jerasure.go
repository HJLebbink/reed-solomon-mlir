package reedsolomon

import "bytes"

// buildMatrixJerasure builds the matrix of the Jerasure library from a Vandermonde matrix. No division by zero can
// happen, because every square part of a Vandermonde matrix can be inverted.
func buildMatrixJerasure(dataShards, totalShards int) (matrix, error) {
	vm := vandermonde(totalShards, dataShards)
	foot := vm[totalShards-1]
	clear(foot)
	foot[dataShards-1] = 1
	top, err := invert(vm[:dataShards])
	if err != nil {
		return nil, err
	}
	// Column operations turn the top square into the identity, which multiplies every row by its inverse. Dividing each
	// column by its entry in the first parity row makes that row all ones. Dividing each row by its first entry then
	// does the same for the first column.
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
