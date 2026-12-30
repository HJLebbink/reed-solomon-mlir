package reedsolomon

// The coding matrices of the codec and the arithmetic over them.
//
// The two matrices here are the ones upstream builds for the same shape, so the two codecs agree on
// every parity byte. The tests compare them against the vectors upstream wrote.

// matrix is a matrix of field elements, one slice per row.
type matrix [][]byte

// vandermonde is the matrix whose entry at r and c is r to the power of c. Every square part of it
// can be inverted, which is the property the coding matrix is built from.
func vandermonde(rows, cols int) matrix {
	m := make(matrix, rows)
	for r := 0; r < rows; r++ {
		// One table of the field gives the whole row. The entry of column c is the entry of
		// column c minus one times r. The first entry is r to the power of zero, which is 1.
		table := &mulTable[byte(r)]
		row := make([]byte, cols)
		x := byte(1)
		for c := range row {
			row[c] = x
			x = table[x]
		}
		m[r] = row
	}
	return m
}

// buildMatrix returns the coding matrix of a shape, the default matrix of upstream. The matrix is a
// Vandermonde matrix scaled until its top square is the identity. The data shards therefore pass the
// encoder unchanged. buildMatrix reports the error of [invert] when the top square cannot be inverted.
func buildMatrix(dataShards, totalShards int) (matrix, error) {
	vm := vandermonde(totalShards, dataShards)
	// invert reads the rows it is given and works on copies of them, so the top square needs no
	// copy of its own here.
	topInv, err := invert(vm[:dataShards])
	if err != nil {
		return nil, err
	}
	return multiplyMatrices(vm, topInv), nil
}

// systematic returns the coding matrix that has the identity above the parity rows, so that the data
// shards pass the encoder unchanged.
func systematic(dataShards int, parity matrix) matrix {
	m := make(matrix, dataShards, dataShards+len(parity))
	for r := range m {
		m[r] = make([]byte, dataShards)
		m[r][r] = 1
	}
	return append(m, parity...)
}

// buildMatrixCauchy returns the coding matrix of the Cauchy variant: the identity on top of a Cauchy
// matrix. The entry of that matrix at r and c is 1 over the exclusive-or of r and c. Every square part
// of that matrix can be inverted, so the shape it codes can lose any of its shards.
func buildMatrixCauchy(dataShards, totalShards int) matrix {
	parity := make(matrix, totalShards-dataShards)
	for p := range parity {
		parity[p] = make([]byte, dataShards)
		for c := range parity[p] {
			parity[p][c] = fieldInv(byte(dataShards+p) ^ byte(c))
		}
	}
	return systematic(dataShards, parity)
}

// multiplyMatrices is the product of two matrices over the field, where adding is the binary
// exclusive-or. The caller builds both operands from one shape. Every row of the left operand is then as
// long as the right operand has rows. Every row of the right operand is as long as the answer is wide.
func multiplyMatrices(left, right matrix) matrix {
	out := make(matrix, len(left))
	for r, leftRow := range left {
		outRow := make([]byte, len(right[0]))
		for i, coef := range leftRow {
			table := &mulTable[coef]
			rightRow := right[i]
			for c := range outRow {
				outRow[c] ^= table[rightRow[c]]
			}
		}
		out[r] = outRow
	}
	return out
}

// multiplyRowWithMatrix writes into dst the product of one row with a matrix. Entry j of the
// product is the sum over i of row[i] times m[i][j], and dst holds as many entries as the matrix
// has columns. The reconstruction of a parity shard uses multiplyRowWithMatrix to fold the inverted
// data matrix into a parity row. The caller takes both from one inverted data matrix, so the row is
// as long as the matrix has rows. The caller also hands the memory that the caller owns, which lets
// a rebuild write its coefficients where they will stay.
func multiplyRowWithMatrix(dst, row []byte, m matrix) []byte {
	clear(dst)
	for i, coef := range row {
		table := &mulTable[coef]
		rightRow := m[i]
		for j := range dst {
			dst[j] ^= table[rightRow[j]]
		}
	}
	return dst
}

// invert returns the inverse of a square matrix over the field, by Gaussian elimination with the
// identity augmented on the right. invert reports errSingular when the matrix holds no rows, is not
// square, or is singular. For a coding matrix, a singular matrix means that the shards the matrix was
// built from do not determine the block.
func invert(m matrix) (matrix, error) {
	size := len(m)
	if size == 0 {
		return nil, errSingular
	}
	for _, row := range m {
		if len(row) != size {
			return nil, errSingular
		}
	}
	// work[r] holds row r of the augmented matrix: the matrix itself, then the identity.
	work := make(matrix, size)
	for r := 0; r < size; r++ {
		row := make([]byte, 2*size)
		copy(row, m[r])
		row[size+r] = 1
		work[r] = row
	}
	for r := 0; r < size; r++ {
		// A zero on the diagonal needs a row from below with a non-zero entry in this column.
		if work[r][r] == 0 {
			below := -1
			for b := r + 1; b < size; b++ {
				if work[b][r] != 0 {
					below = b
					break
				}
			}
			if below < 0 {
				return nil, errSingular
			}
			work[r], work[below] = work[below], work[r]
		}
		// Scale the diagonal entry to 1.
		if work[r][r] != 1 {
			scale := fieldInv(work[r][r])
			for i := range work[r] {
				work[r][i] = fieldMultiply(work[r][i], scale)
			}
		}
		// Clear everything below the diagonal by adding this row, which is what subtracting does
		// too, because adding and subtracting are both the binary exclusive-or.
		for below := r + 1; below < size; below++ {
			scale := work[below][r]
			if scale == 0 {
				continue
			}
			table := &mulTable[scale]
			for i := range work[below] {
				work[below][i] ^= table[work[r][i]]
			}
		}
	}
	for d := 0; d < size; d++ {
		for above := 0; above < d; above++ {
			scale := work[above][d]
			if scale == 0 {
				continue
			}
			table := &mulTable[scale]
			for i := range work[above] {
				work[above][i] ^= table[work[d][i]]
			}
		}
	}
	// The elimination left the identity in the left half of every work row, so the right half is the
	// inverse. The work rows belong to this call alone, so their right halves are the answer without
	// another copy.
	out := make(matrix, size)
	for r := 0; r < size; r++ {
		out[r] = work[r][size:]
	}
	return out, nil
}
