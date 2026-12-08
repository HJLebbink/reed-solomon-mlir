//! The arithmetic of GF(2^8) that the codec multiplies with.
//!
//! The field has 256 elements and comes from the polynomial 0x11d, which is x^8 + x^4 + x^3 + x^2 +
//! 1. Every table here is built at compile time from that polynomial, and the test in
//! `tests/vectors.rs` compares each one against the table of the Go package, which the vector file
//! carries.

/// The number of elements in the field, and the largest number of data and parity shards.
pub const FIELD_SIZE: usize = 256;

/// The reduction polynomial without its high bit, which is where the field comes from.
const POLYNOMIAL: u16 = 0x11d;

/// `EXP_TABLE[i]` is 2 to the power of i. The last entry repeats the first one, because 2 has
/// order 255 in this field, so an index of 255 reads the same byte as index 0.
pub const EXP_TABLE: [u8; FIELD_SIZE] = build_exp_table();

/// `LOG_TABLE[e]` is the exponent that gives the element e. Index 0 is never used, because 0 has no
/// logarithm, and it holds 0.
pub const LOG_TABLE: [u8; FIELD_SIZE] = build_log_table(&EXP_TABLE);

/// `INV_TABLE[e]` is the element that gives 1 when multiplied with e. Index 0 holds 0.
pub const INV_TABLE: [u8; FIELD_SIZE] = build_inv_table(&EXP_TABLE, &LOG_TABLE);

/// `MUL_TABLE[c][b]` is the product of c and b, which is the table method of the codec: a
/// 256-entry table per coefficient.
///
/// It is a static, not a const, because it holds 64 KiB, which a const would place in every
/// function that reads it.
pub static MUL_TABLE: [[u8; FIELD_SIZE]; FIELD_SIZE] = build_mul_table(&EXP_TABLE, &LOG_TABLE);

const fn build_exp_table() -> [u8; FIELD_SIZE] {
    let mut table = [0u8; FIELD_SIZE];
    let mut x: u16 = 1;
    let mut i = 0;
    while i < FIELD_SIZE - 1 {
        table[i] = x as u8;
        x <<= 1;
        if x & 0x100 != 0 {
            x ^= POLYNOMIAL;
        }
        i += 1;
    }
    table[FIELD_SIZE - 1] = table[0];
    table
}

const fn build_log_table(exp: &[u8; FIELD_SIZE]) -> [u8; FIELD_SIZE] {
    let mut table = [0u8; FIELD_SIZE];
    let mut i = 0;
    while i < FIELD_SIZE - 1 {
        table[exp[i] as usize] = i as u8;
        i += 1;
    }
    table
}

const fn build_inv_table(exp: &[u8; FIELD_SIZE], log: &[u8; FIELD_SIZE]) -> [u8; FIELD_SIZE] {
    let mut table = [0u8; FIELD_SIZE];
    let mut e = 1;
    while e < FIELD_SIZE {
        // The logarithm of the inverse is 255 minus the logarithm, which is what an exclusive-or
        // with 255 gives for a value below 255.
        table[e] = exp[(log[e] as usize) ^ 255];
        e += 1;
    }
    table
}

const fn build_mul_table(
    exp: &[u8; FIELD_SIZE],
    log: &[u8; FIELD_SIZE],
) -> [[u8; FIELD_SIZE]; FIELD_SIZE] {
    let mut table = [[0u8; FIELD_SIZE]; FIELD_SIZE];
    let mut a = 1;
    while a < FIELD_SIZE {
        let mut b = 1;
        while b < FIELD_SIZE {
            // The two logarithms add to at most 508, and 2 to the power of 255 is 1 again, so the
            // sum reduces modulo 255.
            table[a][b] = exp[(log[a] as usize + log[b] as usize) % (FIELD_SIZE - 1)];
            b += 1;
        }
        a += 1;
    }
    table
}

/// `gal_exp(a, n)` returns a to the power of n, the entry the Vandermonde matrix is built from.
pub(crate) fn gal_exp(a: u8, n: usize) -> u8 {
    if n == 0 {
        return 1;
    }
    if a == 0 {
        return 0;
    }
    let log_result = usize::from(LOG_TABLE[usize::from(a)]) * n % (FIELD_SIZE - 1);
    EXP_TABLE[log_result]
}

/// `inv(e)` is the element that gives 1 when multiplied with e. The caller never asks for the
/// inverse of 0, which has none, and the table answers 0 for it.
pub(crate) fn inv(e: u8) -> u8 {
    INV_TABLE[usize::from(e)]
}

/// `multiply(a, b)` is the product of two field elements.
pub(crate) fn multiply(a: u8, b: u8) -> u8 {
    MUL_TABLE[usize::from(a)][usize::from(b)]
}
