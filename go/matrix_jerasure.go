package reedsolomon

// buildMatrixJerasure returns the coding matrix of the Jerasure library. The matrix starts as a
// Vandermonde matrix, and column operations bring its top square to the identity. The first parity row
// is all ones, and the first column of the parity part is all ones too. The first parity shard of the
// shape is therefore the binary exclusive-or of every data shard.
//
// [New] reaches here only for a shape with at least one parity shard. The function reports
// errSingular where a column of the top square holds no entry to pivot on, which no Vandermonde
// matrix of this field does.
func buildMatrixJerasure(dataShards, totalShards int) (matrix, error) {
	vm := vandermonde(totalShards, dataShards)

	// The row at the head of the matrix becomes a 1 followed by zeros and the row at its foot becomes
	// zeros followed by a 1. The column operations below turn those two rows into the two rules of
	// the matrix: an all one parity row and a parity part whose first column is all ones.
	vm[0][0] = 1
	clear(vm[0][1:])
	clear(vm[totalShards-1])
	vm[totalShards-1][dataShards-1] = 1

	for i := 0; i < dataShards; i++ {
		// The rows of the matrix are Vandermonde rows, so a row from i onwards still has an entry in
		// column i that no row above it has left.
		pivot := i
		for pivot < totalShards && vm[pivot][i] == 0 {
			pivot++
		}
		if pivot == totalShards {
			return nil, errSingular
		}
		if pivot != i {
			vm[i], vm[pivot] = vm[pivot], vm[i]
		}
		// Scaling column i by the inverse of the pivot takes the diagonal entry to 1, which divides
		// the parity part of that column by the same value.
		if vm[i][i] != 1 {
			scale := fieldInv(vm[i][i])
			for r := range vm {
				vm[r][i] = fieldMultiply(vm[r][i], scale)
			}
		}
		// Emptying row i beside its pivot adds a multiple of column i to every other column, so the
		// top square moves one column closer to the identity with every pass.
		for j := 0; j < dataShards; j++ {
			scale := vm[i][j]
			if j == i || scale == 0 {
				continue
			}
			table := &mulTable[scale]
			for r := range vm {
				vm[r][j] ^= table[vm[r][i]]
			}
		}
	}

	// The first parity row becomes all ones: every column is divided by the entry that row holds in
	// it, which divides the rows below it by the same value.
	for c := 0; c < dataShards; c++ {
		scale := vm[dataShards][c]
		if scale == 1 {
			continue
		}
		if scale == 0 {
			return nil, errSingular
		}
		scale = fieldInv(scale)
		for r := dataShards; r < totalShards; r++ {
			vm[r][c] = fieldMultiply(vm[r][c], scale)
		}
	}
	// Every parity row below the first becomes a row that starts with a 1 in the same way. The scaling
	// works one row at a time, because a row is divided as a whole.
	for r := dataShards + 1; r < totalShards; r++ {
		scale := vm[r][0]
		if scale == 1 {
			continue
		}
		if scale == 0 {
			return nil, errSingular
		}
		scale = fieldInv(scale)
		for c := 0; c < dataShards; c++ {
			vm[r][c] = fieldMultiply(vm[r][c], scale)
		}
	}
	return vm, nil
}
