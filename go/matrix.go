package reedsolomon

// matrix holds elements of GF(2^8), one slice per row.
type matrix [][]byte

// vandermonde has r^c at row r and column c. Every square part of it can be inverted.
func vandermonde(rows, cols int) matrix {
	m := newMatrix(rows, cols)
	for r, row := range m {
		// Each entry of a row is the one before it times r.
		table := &mulTable[byte(r)]
		x := byte(1)
		for c := range row {
			row[c] = x
			x = table[x]
		}
	}
	return m
}

// buildMatrix builds the default matrix: a Vandermonde matrix, multiplied by the inverse of its top square. The top
// square becomes the identity, so the data shards are stored as they are.
//
// It computes the parity rows directly, without the inversion. Row r of a Vandermonde matrix evaluates a polynomial at
// r. The scaled row therefore evaluates at r the polynomial that takes given values at the data shards. By the formula
// of Lagrange, its entry at c is the product of r^j over all data shards j other than c, divided by the product of c^j
// over the same j. Here ^ is the XOR, which is the subtraction of the field.
func buildMatrix(dataShards, totalShards int) matrix {
	// logs[x] is the logarithm of the product of x^j over the data shards j other than x. logTable holds 0 for the
	// element 0, so j == x adds nothing.
	var logs [maxShards]int
	for x := range totalShards {
		for j := range dataShards {
			logs[x] += int(logTable[byte(x^j)])
		}
	}
	m := systematic(dataShards, totalShards)
	for r := dataShards; r < totalShards; r++ {
		for c := range m[r] {
			// The multiple of 255 keeps the sum positive.
			m[r][c] = expTable[(logs[r]-logs[c]-int(logTable[byte(r^c)])+256*255)%255]
		}
	}
	return m
}

// newMatrix returns zeros, with all rows in one allocation.
func newMatrix(rows, cols int) matrix {
	m := make(matrix, rows)
	flat := make([]byte, rows*cols)
	for r := range m {
		m[r] = flat[r*cols:][:cols:cols]
	}
	return m
}

// systematic returns the identity above parity rows of zeros.
func systematic(dataShards, totalShards int) matrix {
	m := newMatrix(totalShards, dataShards)
	for r := range dataShards {
		m[r][r] = 1
	}
	return m
}

// buildMatrixCauchy has 1/(r^c) in the parity rows, where ^ is the XOR. Every square part of that can be inverted, so
// it repairs any loss of up to parityShards shards.
func buildMatrixCauchy(dataShards, totalShards int) matrix {
	m := systematic(dataShards, totalShards)
	for r := dataShards; r < totalShards; r++ {
		for c := range m[r] {
			m[r][c] = fieldInv(byte(r ^ c))
		}
	}
	return m
}

// multiplyRowWithMatrix writes the product of row and m into dst.
func multiplyRowWithMatrix(dst, row []byte, m matrix) {
	clear(dst)
	for i, coef := range row {
		table := &mulTable[coef]
		rightRow := m[i]
		for j := range dst {
			dst[j] ^= table[rightRow[j]]
		}
	}
}

// invert returns the inverse of a square matrix, or [errSingular]. Gauss-Jordan elimination runs in one matrix: each
// step turns the column of its pivot into a column of the inverse.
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
		pivot := r
		for work[pivot][r] == 0 {
			if pivot++; pivot == size {
				return nil, errSingular
			}
		}
		pivots[r] = pivot
		work[r], work[pivot] = work[pivot], work[r]
		// From here on, column r belongs to the inverse, where it starts as a unit column.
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
	// Swapped rows of the matrix are swapped columns of its inverse. Undoing them takes the reverse order.
	for r := size - 1; r >= 0; r-- {
		if pivot := pivots[r]; pivot != r {
			for _, row := range work {
				row[r], row[pivot] = row[pivot], row[r]
			}
		}
	}
	return work, nil
}
