//! The arithmetic of GF(2^8), the field with 256 elements. Adding is the XOR. The element 2 generates all others, so a
//! product is a sum of logarithms.

/// The count of elements.
pub const FIELD_SIZE: usize = 256;

/// x^8 + x^4 + x^3 + x^2 + 1. Another polynomial would give other parity bytes.
const POLYNOMIAL: u16 = 0x11d;

/// `EXP_TABLE[i]` is 2^i. Entry 255 repeats entry 0, because the powers of 2 repeat after 255 steps.
pub const EXP_TABLE: [u8; FIELD_SIZE] = build_exp_table();

/// `LOG_TABLE[e]` is the exponent of `e`. The element 0 has none, and its entry is 0.
pub const LOG_TABLE: [u8; FIELD_SIZE] = build_log_table(&EXP_TABLE);

/// `INV_TABLE[e]` is 1/e. Entry 0 is 0.
pub const INV_TABLE: [u8; FIELD_SIZE] = build_inv_table(&EXP_TABLE, &LOG_TABLE);

/// `MUL_TABLE[a][b]` is the product of `a` and `b`. It is a static, because a const of 64 KiB would be copied into
/// every function that reads it.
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
        // The exponent of the inverse is 255 minus that of e. For a value below 256, ^255 computes that.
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
            table[a][b] = exp[(log[a] as usize + log[b] as usize) % (FIELD_SIZE - 1)];
            b += 1;
        }
        a += 1;
    }
    table
}

/// a^n.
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

/// Returns 1/e, and 0 for the element 0, which has no inverse.
pub fn inv(e: u8) -> u8 {
    INV_TABLE[usize::from(e)]
}

/// Returns the product of `a` and `b`.
pub fn multiply(a: u8, b: u8) -> u8 {
    MUL_TABLE[usize::from(a)][usize::from(b)]
}
