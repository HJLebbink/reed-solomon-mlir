package reedsolomon

import "bytes"

// buildMatrixPar1 builds the matrix of the PAR1 format. Parity row p holds c^p for data shard c, counted from 1. A
// square part of this matrix can be singular, which is a known weakness of the format.
func buildMatrixPar1(dataShards, totalShards int) matrix {
	m := systematic(dataShards, totalShards)
	row := bytes.Repeat([]byte{1}, dataShards)
	for _, parity := range m[dataShards:] {
		copy(parity, row)
		// The next parity row holds the next power.
		for c := range row {
			row[c] = fieldMultiply(row[c], byte(c+1))
		}
	}
	return m
}
