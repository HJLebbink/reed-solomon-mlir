//! The coding matrices. Each one is the matrix that the Go package builds for the same options, so both write the same
//! parity bytes.

use crate::gf256;
use crate::{Error, Options};

/// The coding matrix of a codec. Encoder and decoder must use the same one.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MatrixKind {
    /// A Vandermonde matrix, multiplied by the inverse of its top square. It repairs any loss of up to as many shards
    /// as there are parity shards.
    #[default]
    Vandermonde,
    /// A Cauchy matrix. It repairs any loss of up to as many shards as there are parity shards. In Go, this is
    /// `WithCauchyMatrix`.
    Cauchy,
    /// The matrix of the PAR1 format. The first parity shard is the XOR of the data shards. Some losses give
    /// [`Error::SingularMatrix`] even though enough shards are left. In Go, this is `WithPAR1Matrix`.
    Par1,
    /// The matrix of the Jerasure library. The first parity shard is the XOR of the data shards. In Go, this is
    /// `WithJerasureMatrix`.
    Jerasure,
}

/// The matrix that `options` choose: the identity above the parity rows. The rows of the caller win over
/// `fast_one_parity`, and that wins over the matrix kind.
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

/// Elements of GF(2^8), one `Vec` per row.
pub(crate) type Matrix = Vec<Vec<u8>>;

/// r^c at row r and column c. Every square part of it can be inverted.
fn vandermonde(rows: usize, cols: usize) -> Matrix {
    (0..rows)
        .map(|r| (0..cols).map(|c| gf256::gal_exp(r as u8, c)).collect())
        .collect()
}

fn identity(size: usize) -> Matrix {
    (0..size)
        .map(|r| {
            let mut row = vec![0u8; size];
            row[r] = 1;
            row
        })
        .collect()
}

/// The parity rows of `matrix` times the inverse of its top square, or `None` when that has no inverse.
fn systematic(matrix: &Matrix, data_shards: usize) -> Option<Matrix> {
    let (top, below) = matrix.split_at(data_shards);
    let top: Vec<&[u8]> = top.iter().map(Vec::as_slice).collect();
    Some(multiply_matrices(below, &invert(&top)?))
}

/// The parity rows of the default matrix, without an inversion.
///
/// Row r of a Vandermonde matrix evaluates a polynomial at r. The scaled row therefore evaluates at r the polynomial
/// that takes given values at the data shards. By the formula of Lagrange, its entry at c is the product of r^j over
/// all data shards j other than c, divided by the product of c^j over the same j. Here ^ is the XOR, which is the
/// subtraction of the field.
fn interpolation(data_shards: usize, total_shards: usize) -> Matrix {
    // The table holds 0 for the element 0, so j == x adds nothing.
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

/// 1/(r^c) at row r and column c, where ^ is the XOR and r counts from the top of the coding matrix.
fn cauchy(data_shards: usize, total_shards: usize) -> Matrix {
    let entry = |r: usize, c: usize| gf256::inv(r as u8 ^ c as u8);
    (data_shards..total_shards)
        .map(|r| (0..data_shards).map(|c| entry(r, c)).collect())
        .collect()
}

/// The powers of c + 1 in column c, from the power 0 down.
fn par1(data_shards: usize, parity_shards: usize) -> Matrix {
    let entry = |power: usize, c: usize| gf256::gal_exp((c + 1) as u8, power);
    (0..parity_shards)
        .map(|power| (0..data_shards).map(|c| entry(power, c)).collect())
        .collect()
}

/// The parity rows of the Jerasure library: those of a Vandermonde matrix, scaled so that the first row and the first
/// column hold ones. `None` would mean a division by zero, which cannot happen with a Vandermonde matrix.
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

/// The product of some rows with a matrix.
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

/// Writes the product of `row` and `m` into `result`.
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

/// The inverse of a square matrix, or `None` when it has none. Gaussian elimination runs on the matrix with the
/// identity to its right.
pub(crate) fn invert(m: &[&[u8]]) -> Option<Matrix> {
    let size = m.len();
    if size == 0 || !m.iter().all(|row| row.len() == size) {
        return None;
    }

    let mut work: Vec<Vec<u8>> = Vec::with_capacity(size);
    for (r, row) in m.iter().enumerate() {
        let mut row = row.to_vec();
        row.resize(2 * size, 0);
        row[size + r] = 1;
        work.push(row);
    }

    for r in 0..size {
        if work[r][r] == 0 {
            let below = (r + 1..size).find(|&below| work[below][r] != 0)?;
            work.swap(r, below);
        }
        if work[r][r] != 1 {
            let scale = gf256::inv(work[r][r]);
            for value in &mut work[r] {
                *value = gf256::multiply(*value, scale);
            }
        }
        // Adding a multiple of the pivot row clears the column in every other row. The pivot row leaves `work` for that
        // time, because Rust does not lend out two rows at once.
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

    // The right half is now the inverse.
    Some(
        work.into_iter()
            .map(|mut row| {
                row.drain(..size);
                row
            })
            .collect(),
    )
}
