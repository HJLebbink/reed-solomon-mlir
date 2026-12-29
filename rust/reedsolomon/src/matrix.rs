//! The coding matrices of the codec and the arithmetic over them.
//!
//! Every matrix here is the one the Go package builds for the same shape and the same options, so the two
//! codecs agree on every parity byte. The tests compare them against records the Go package wrote.

use crate::gf256;
use crate::{Error, Options};

/// Which coding matrix a codec builds, which decides the parity bytes and the recovery of a shape. The
/// Go package offers the same matrices as options of `New`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MatrixKind {
    /// The default matrix of the Go package: a Vandermonde matrix scaled so that its top square
    /// became the identity.
    #[default]
    Vandermonde,
    /// The Cauchy matrix of the Go option `WithCauchyMatrix`: the identity on top of a Cauchy
    /// matrix.
    Cauchy,
    /// The matrix of the PAR1 format, which the Go option `WithPAR1Matrix` asks for. Its first parity
    /// shard is the binary exclusive-or of the data shards. Some sets of lost shards have no rebuild
    /// with this matrix, which a rebuild answers with [`Error::SingularMatrix`].
    Par1,
    /// The matrix of the Jerasure library, which the Go option `WithJerasureMatrix` asks for. Its first
    /// parity shard is the binary exclusive-or of the data shards.
    Jerasure,
}

/// The coding matrix of a shape as `options` chose it, the data rows above the parity rows. The rows of
/// the caller decide first, then the row of ones of a shape with one parity shard, then the matrix kind.
pub(crate) fn coding_matrix(
    options: &Options,
    data_shards: usize,
    total_shards: usize,
) -> Result<Matrix, Error> {
    let parity_shards = total_shards - data_shards;
    if parity_shards == 0 {
        return Ok(identity(data_shards));
    }
    if let Some(rows) = &options.custom_matrix {
        let mut matrix = identity(data_shards);
        for index in 0..parity_shards {
            let row = rows.get(index).and_then(|row| row.get(..data_shards));
            matrix.push(row.ok_or(Error::CustomMatrixTooSmall)?.to_vec());
        }
        return Ok(matrix);
    }
    if options.fast_one_parity && parity_shards == 1 {
        let mut matrix = identity(data_shards);
        matrix.push(vec![1; data_shards]);
        return Ok(matrix);
    }
    match options.matrix {
        MatrixKind::Vandermonde => build_matrix(data_shards, total_shards),
        MatrixKind::Cauchy => Some(build_matrix_cauchy(data_shards, total_shards)),
        MatrixKind::Par1 => Some(build_matrix_par1(data_shards, total_shards)),
        MatrixKind::Jerasure => build_matrix_jerasure(data_shards, total_shards),
    }
    .ok_or(Error::SingularMatrix)
}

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
fn build_matrix(data_shards: usize, total_shards: usize) -> Option<Matrix> {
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
fn build_matrix_cauchy(data_shards: usize, total_shards: usize) -> Matrix {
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

/// `build_matrix_par1(data_shards, total_shards)` returns the coding matrix of the PAR1 format. The
/// matrix is the identity on top of a transposed Vandermonde matrix whose bases start at one: column c
/// holds the powers of c plus one, from the power of zero down.
fn build_matrix_par1(data_shards: usize, total_shards: usize) -> Matrix {
    let mut matrix = identity(data_shards);
    for power in 0..total_shards - data_shards {
        matrix.push(
            (1..=data_shards)
                .map(|base| gf256::gal_exp(base as u8, power))
                .collect(),
        );
    }
    matrix
}

/// `build_matrix_jerasure(data_shards, total_shards)` returns the coding matrix of the Jerasure library.
/// The matrix starts as a Vandermonde matrix with a unit row at its head and at its foot. Column
/// operations bring its top square to the identity. The first parity row and the first column of the
/// parity rows are then scaled to ones.
///
/// It returns `None` where a pivot or a divisor is zero, which no Vandermonde matrix of the field has.
fn build_matrix_jerasure(data_shards: usize, total_shards: usize) -> Option<Matrix> {
    let mut vm = vandermonde(total_shards, data_shards);
    vm[0].fill(0);
    vm[0][0] = 1;
    vm[total_shards - 1].fill(0);
    vm[total_shards - 1][data_shards - 1] = 1;

    for i in 0..data_shards {
        let pivot = (i..total_shards).find(|&row| vm[row][i] != 0)?;
        vm.swap(i, pivot);
        // Scaling column i takes the diagonal entry to 1.
        let scale = gf256::inv(vm[i][i]);
        for row in &mut vm {
            row[i] = gf256::multiply(row[i], scale);
        }
        // Adding a multiple of column i to every other column empties row i beside its pivot.
        let factors = vm[i].clone();
        for row in &mut vm {
            let value = row[i];
            for (j, &factor) in factors.iter().enumerate() {
                if j != i {
                    row[j] ^= gf256::multiply(factor, value);
                }
            }
        }
    }

    let (_, parity) = vm.split_at_mut(data_shards);
    let divisors = parity[0].clone();
    if divisors.contains(&0) {
        return None;
    }
    for row in parity.iter_mut() {
        for (value, &divisor) in row.iter_mut().zip(&divisors) {
            *value = gf256::multiply(*value, gf256::inv(divisor));
        }
    }
    for row in &mut parity[1..] {
        if row[0] == 0 {
            return None;
        }
        let scale = gf256::inv(row[0]);
        for value in row {
            *value = gf256::multiply(*value, scale);
        }
    }
    Some(vm)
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
