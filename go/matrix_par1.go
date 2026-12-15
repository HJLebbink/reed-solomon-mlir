package reedsolomon

// buildMatrixPar1 returns the coding matrix of the PAR1 format: the identity on top of a transposed
// Vandermonde matrix. The bases of that matrix are the counts one through dataShards, where the plain
// Vandermonde matrix takes zero through dataShards minus one. The row below the identity is all ones,
// so the first parity shard is the binary exclusive-or of every data shard.
//
// A square part of this matrix can be singular, which is what the format leaves in, so a rebuild of
// the wrong shard set of a PAR1 shape reports errSingular.
func buildMatrixPar1(dataShards, totalShards int) matrix {
	m := make(matrix, totalShards)
	for r := 0; r < dataShards; r++ {
		row := make([]byte, dataShards)
		row[r] = 1
		m[r] = row
	}
	for r := dataShards; r < totalShards; r++ {
		m[r] = make([]byte, dataShards)
	}
	// One table of the field gives a whole column. Column c holds the count c plus one to the power of
	// the row, counted from the first parity row. The column starts at that count to the power of zero
	// and multiplies by the base for every row below it.
	for c := 0; c < dataShards; c++ {
		table := &mulTable[byte(c+1)]
		x := byte(1)
		for r := dataShards; r < totalShards; r++ {
			m[r][c] = x
			x = table[x]
		}
	}
	return m
}
