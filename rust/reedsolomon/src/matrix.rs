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

/// The coding matrix of a shape as `options` chose it: the identity, so that the data shards pass the encoder
/// unchanged, above the parity rows. The rows of the caller decide first, then the row of ones of a shape with one
/// parity shard, then the matrix kind.
pub(crate) fn coding_matrix(
    options: &Options,
    data_shards: usize,
    total_shards: usize,
) -> Result<Matrix, Error> {
    let parity_shards = total_shards - data_shards;
    let parity = if parity_shards == 0 {
        Vec::new()
    } else if let Some(rows) = &options.custom_matrix {
        let row = |index: usize| Some(rows.get(index)?.get(..data_shards)?.to_vec());
        let rows: Option<Matrix> = (0..parity_shards).map(row).collect();
        rows.ok_or(Error::CustomMatrixTooSmall)?
    } else if options.fast_one_parity && parity_shards == 1 {
        vec![vec![1; data_shards]]
    } else {
        let rows = match options.matrix {
            MatrixKind::Vandermonde => Some(interpolation(data_shards, total_shards)),
            MatrixKind::Cauchy => Some(cauchy(data_shards, total_shards)),
            MatrixKind::Par1 => Some(par1(data_shards, parity_shards)),
            MatrixKind::Jerasure => jerasure(data_shards, total_shards),
        };
        rows.ok_or(Error::SingularMatrix)?
    };
    let mut matrix = identity(data_shards);
    matrix.extend(parity);
    Ok(matrix)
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

/// The parity rows of `matrix` scaled so that its top square becomes the identity. The default matrix of the Go
/// package is the Vandermonde matrix in this form.
///
/// It returns `None` when the top square cannot be inverted.
fn systematic(matrix: &Matrix, data_shards: usize) -> Option<Matrix> {
    let (top, below) = matrix.split_at(data_shards);
    let top: Vec<&[u8]> = top.iter().map(Vec::as_slice).collect();
    Some(multiply_matrices(below, &invert(&top)?))
}

/// The parity rows of the default matrix of the Go package, a Vandermonde matrix scaled so that its top square is the
/// identity. A row of that matrix takes the values of a polynomial at the data shards to its value at a parity shard,
/// which is the interpolation of Lagrange. The entry at r and c is the product of r^j over every data shard j other
/// than c, divided by the same product at c.
fn interpolation(data_shards: usize, total_shards: usize) -> Matrix {
    // The logarithm of the product at x. The table holds 0 for the element 0, which leaves x itself out.
    let log = |x: usize| usize::from(gf256::LOG_TABLE[x]);
    let product = |x: usize| (0..data_shards).map(|j| log(x ^ j)).sum::<usize>();
    let below: Vec<usize> = (0..data_shards).map(product).collect();
    let row = |r: usize| {
        let above = product(r) + 256 * 255;
        let entry = |c: usize| gf256::EXP_TABLE[(above - below[c] - log(r ^ c)) % 255];
        (0..data_shards).map(entry).collect()
    };
    (data_shards..total_shards).map(row).collect()
}

/// The parity rows of the Cauchy matrix. The entry at r and c is 1 over the exclusive-or of r and c, where r counts
/// from the head of the coding matrix.
fn cauchy(data_shards: usize, total_shards: usize) -> Matrix {
    let entry = |r: usize, c: usize| gf256::inv(r as u8 ^ c as u8);
    (data_shards..total_shards)
        .map(|r| (0..data_shards).map(|c| entry(r, c)).collect())
        .collect()
}

/// The parity rows of the PAR1 format. They are a transposed Vandermonde matrix whose bases start at one: column c
/// holds the powers of c plus one, from the power of zero down.
fn par1(data_shards: usize, parity_shards: usize) -> Matrix {
    let entry = |power: usize, c: usize| gf256::gal_exp((c + 1) as u8, power);
    (0..parity_shards)
        .map(|power| (0..data_shards).map(|c| entry(power, c)).collect())
        .collect()
}

/// The parity rows of the Jerasure library. The matrix starts as a Vandermonde matrix with a unit row at its foot.
/// The parity rows of its systematic form are then scaled, so that the first row and the first column hold ones.
///
/// It returns `None` where a pivot or a divisor is zero, which no Vandermonde matrix of the field has.
fn jerasure(data_shards: usize, total_shards: usize) -> Option<Matrix> {
    let mut matrix = vandermonde(total_shards, data_shards);
    let foot = matrix.last_mut()?;
    foot.fill(0);
    foot[data_shards - 1] = 1;
    let mut parity = systematic(&matrix, data_shards)?;
    let divisors = parity[0].clone();
    if divisors.contains(&0) {
        return None;
    }
    for row in &mut parity {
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
    Some(parity)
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
