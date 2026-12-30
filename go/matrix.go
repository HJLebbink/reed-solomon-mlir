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
	m := newMatrix(rows, cols)
	for r, row := range m {
		// One table of the field gives the whole row. The entry of column c is the entry of
		// column c minus one times r. The first entry is r to the power of zero, which is 1.
		table := &mulTable[byte(r)]
		x := byte(1)
		for c := range row {
			row[c] = x
			x = table[x]
		}
	}
	return m
}

// buildMatrix returns the coding matrix of a shape, the default matrix of upstream: a Vandermonde matrix
// scaled until its top square is the identity. The data shards therefore pass the encoder unchanged.
//
// A row r of the Vandermonde matrix takes the coefficients of a polynomial to its value at r. The scaled
// row takes the values at the data shards to the value at r, which is the interpolation of Lagrange. Its
// entry at c is the product of r^j over every data shard j other than c, divided by the same product at c.
func buildMatrix(dataShards, totalShards int) matrix {
	// logs[x] is the logarithm of the product of x^j over every data shard j other than x. The table holds
	// 0 for the element 0, which leaves x itself out.
	var logs [maxShards]int
	for x := range totalShards {
		for j := range dataShards {
			logs[x] += int(logTable[byte(x^j)])
		}
	}
	m := systematic(dataShards, totalShards)
	for r := dataShards; r < totalShards; r++ {
		for c := range m[r] {
			// logs[c] and the logarithm of r^c together stay below 256*255.
			m[r][c] = expTable[(logs[r]-logs[c]-int(logTable[byte(r^c)])+256*255)%255]
		}
	}
	return m
}

// newMatrix returns a matrix of zeros, whose rows are cut from one allocation.
func newMatrix(rows, cols int) matrix {
	m := make(matrix, rows)
	flat := make([]byte, rows*cols)
	for r := range m {
		m[r] = flat[r*cols:][:cols:cols]
	}
	return m
}

// systematic returns a coding matrix that has the identity above parity rows of zeros, which the caller
// fills in. The data shards then pass the encoder unchanged.
func systematic(dataShards, totalShards int) matrix {
	m := newMatrix(totalShards, dataShards)
	for r := range dataShards {
		m[r][r] = 1
	}
	return m
}

// buildMatrixCauchy returns the coding matrix of the Cauchy variant: the identity on top of a Cauchy
// matrix. The entry of that matrix at r and c is 1 over the exclusive-or of r and c. Every square part
// of that matrix can be inverted, so the shape it codes can lose any of its shards.
func buildMatrixCauchy(dataShards, totalShards int) matrix {
	m := systematic(dataShards, totalShards)
	for r := dataShards; r < totalShards; r++ {
		for c := range m[r] {
			m[r][c] = fieldInv(byte(r ^ c))
		}
	}
	return m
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

// invert returns the inverse of a square matrix over the field, by Gauss-Jordan elimination inside one
// copy of the matrix. invert reports errSingular when the matrix holds no rows, is not square, or is
// singular. For a coding matrix, a singular matrix means that the shards the matrix was built from do not
// determine the block.
func invert(m matrix) (matrix, error) {
	size := len(m)
	if size == 0 {
		return nil, errSingular
	}
	work := newMatrix(size, size)
	for r, row := range m {
		if len(row) != size {
			return nil, errSingular
		}
		copy(work[r], row)
	}
	var pivots [maxShards]int
	for r := range work {
		// A zero on the diagonal needs a row from below with a non-zero entry in this column.
		pivot := r
		for work[pivot][r] == 0 {
			if pivot++; pivot == size {
				return nil, errSingular
			}
		}
		pivots[r] = pivot
		work[r], work[pivot] = work[pivot], work[r]
		// The column of the pivot becomes a column of the inverse, which starts as the unit column.
		row := work[r]
		if row[r] != 1 {
			scale := &mulTable[fieldInv(row[r])]
			row[r] = 1
			for c, entry := range row {
				row[c] = scale[entry]
			}
		}
		for i, other := range work {
			if i == r || other[r] == 0 {
				continue
			}
			table := &mulTable[other[r]]
			other[r] = 0
			for c, entry := range row {
				other[c] ^= table[entry]
			}
		}
	}
	// Two rows of the matrix that traded places are two columns of the inverse that did, last trade first.
	for r := size - 1; r >= 0; r-- {
		if pivot := pivots[r]; pivot != r {
			for _, row := range work {
				row[r], row[pivot] = row[pivot], row[r]
			}
		}
	}
	return work, nil
}
