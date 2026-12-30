package reedsolomon

import "bytes"

// buildMatrixPar1 returns the coding matrix of the PAR1 format: the identity on top of a transposed
// Vandermonde matrix. The bases of that matrix are the counts one through dataShards, where the plain
// Vandermonde matrix takes zero through dataShards minus one. The row below the identity is all ones,
// so the first parity shard is the binary exclusive-or of every data shard.
//
// A square part of this matrix can be singular, which is what the format leaves in, so a rebuild of
// the wrong shard set of a PAR1 shape reports errSingular.
func buildMatrixPar1(dataShards, totalShards int) matrix {
	parity := make(matrix, totalShards-dataShards)
	row := bytes.Repeat([]byte{1}, dataShards)
	for p := range parity {
		parity[p] = bytes.Clone(row)
		// The row below holds the next power of every base.
		for c := range row {
			row[c] = fieldMultiply(row[c], byte(c+1))
		}
	}
	return systematic(dataShards, parity)
}
