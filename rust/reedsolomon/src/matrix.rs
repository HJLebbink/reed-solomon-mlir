//! The coding matrices of the codec and the arithmetic over them.
//!
//! Both matrices here are the ones the Go package builds for the same shape, so the two codecs
//! agree on every parity byte. The tests compare them against the vectors the Go package wrote.

use crate::gf256;

/// A matrix of field elements, one `Vec` per row.
pub(crate) type Matrix = Vec<Vec<u8>>;

/// `vandermonde(rows, cols)` is the matrix whose entry at r and c is r to the power of c. Every
/// square part of it can be inverted, which is the property the coding matrix is built from.
fn vandermonde(rows: usize, cols: usize) -> Matrix {
    (0..rows)
        .map(|r| (0..cols).map(|c| gf256::gal_exp(r as u8, c)).collect())
        .collect()
}

/// `identity(size)` is the `size` by `size` identity matrix: row `r` is zero except for the 1 at
/// column `r`.
fn identity(size: usize) -> Matrix {
    (0..size)
        .map(|r| {
            let mut row = vec![0u8; size];
            row[r] = 1;
            row
        })
        .collect()
}

/// `build_matrix(data_shards, total_shards)` returns the coding matrix of a shape, which is the
/// default matrix of the Go package: a Vandermonde matrix scaled so that its top square became the
/// identity. The data shards therefore pass the encoder unchanged.
///
/// The top square of the product is the identity by construction, so it is written as the identity
/// and only the rows below it are multiplied.
///
/// It returns `None` when the top square cannot be inverted.
pub(crate) fn build_matrix(data_shards: usize, total_shards: usize) -> Option<Matrix> {
    let vm = vandermonde(total_shards, data_shards);
    let top: Vec<&[u8]> = vm[..data_shards].iter().map(Vec::as_slice).collect();
    let top_inv = invert(&top)?;
    let mut matrix = identity(data_shards);
    matrix.extend(multiply_matrices(&vm[data_shards..], &top_inv));
    Some(matrix)
}

/// `build_matrix_cauchy(data_shards, total_shards)` returns the coding matrix of the Cauchy variant.
/// The matrix is the identity on top of a Cauchy matrix. The entry of the Cauchy matrix at r and c is
/// 1 over the exclusive-or of r and c.
pub(crate) fn build_matrix_cauchy(data_shards: usize, total_shards: usize) -> Matrix {
    let mut matrix = identity(data_shards);
    for r in data_shards..total_shards {
        matrix.push(
            (0..data_shards)
                .map(|c| gf256::inv((r as u8) ^ (c as u8)))
                .collect(),
        );
    }
    matrix
}

/// `multiply_matrices(left, right)` is the product of the rows of `left` with a matrix over the
/// field, where adding is the binary exclusive-or. `left` is a range of rows, so a caller multiplies
/// the rows it needs without copying them out of a larger matrix. Every row of `left` holds one
/// entry per row of `right`.
fn multiply_matrices(left: &[Vec<u8>], right: &Matrix) -> Matrix {
    debug_assert!(left.iter().all(|row| row.len() == right.len()));
    let out_cols = right.first().map_or(0, Vec::len);
    let mut result = vec![vec![0u8; out_cols]; left.len()];
    for (out_row, left_row) in result.iter_mut().zip(left) {
        for (i, &coef) in left_row.iter().enumerate() {
            let table = &gf256::MUL_TABLE[usize::from(coef)];
            for (out, &src) in out_row.iter_mut().zip(&right[i]) {
                *out ^= table[usize::from(src)];
            }
        }
    }
    result
}

/// `multiply_row_with_matrix(row, m, result)` writes the product of one row with a matrix into
/// `result`, which is as wide as `m`. Entry j of the product is the sum over i of row[i] times
/// m[i][j]. The reconstruction of a parity shard uses it to fold the inverted data matrix into a
/// parity row.
pub(crate) fn multiply_row_with_matrix(row: &[u8], m: &Matrix, result: &mut [u8]) {
    debug_assert_eq!(row.len(), m.len());
    debug_assert!(m.iter().all(|matrix_row| matrix_row.len() == result.len()));
    result.fill(0);
    for (&coef, matrix_row) in row.iter().zip(m) {
        let table = &gf256::MUL_TABLE[usize::from(coef)];
        for (out, &src) in result.iter_mut().zip(matrix_row) {
            *out ^= table[usize::from(src)];
        }
    }
}

/// `invert(m)` returns the inverse of a square matrix over the field, by Gaussian elimination with
/// the identity augmented on the right. `m` holds its rows as views, which a caller takes from the
/// matrix it already has. It returns `None` when the matrix is not square or is singular, which for
/// a coding matrix means the shape cannot recover those shards.
pub(crate) fn invert(m: &[&[u8]]) -> Option<Matrix> {
    let size = m.len();
    if size == 0 || !m.iter().all(|row| row.len() == size) {
        return None;
    }

    // work[r] holds row r of the augmented matrix: the matrix itself, then the identity.
    let mut work: Vec<Vec<u8>> = Vec::with_capacity(size);
    for (r, row) in m.iter().enumerate() {
        let mut row = row.to_vec();
        row.resize(2 * size, 0);
        row[size + r] = 1;
        work.push(row);
    }

    for r in 0..size {
        // A zero on the diagonal needs a row from below with a non-zero entry in this column.
        if work[r][r] == 0 {
            let below = (r + 1..size).find(|&below| work[below][r] != 0)?;
            work.swap(r, below);
        }
        // Scale the diagonal entry to 1.
        if work[r][r] != 1 {
            let scale = gf256::inv(work[r][r]);
            for value in &mut work[r] {
                *value = gf256::multiply(*value, scale);
            }
        }
        // Clear the column in every other row, above and below the diagonal, by adding a multiple
        // of this row. Adding and subtracting are both the binary exclusive-or. The pivot row
        // leaves `work` while the other rows change, so no row is borrowed twice.
        let pivot = std::mem::take(&mut work[r]);
        for (index, row) in work.iter_mut().enumerate() {
            if index == r || row[r] == 0 {
                continue;
            }
            let table = &gf256::MUL_TABLE[usize::from(row[r])];
            for (out, &src) in row.iter_mut().zip(&pivot) {
                *out ^= table[usize::from(src)];
            }
        }
        work[r] = pivot;
    }

    // The right half of the augmented matrix is the inverse. Each row keeps its allocation.
    Some(
        work.into_iter()
            .map(|mut row| {
                row.drain(..size);
                row
            })
            .collect(),
    )
}
