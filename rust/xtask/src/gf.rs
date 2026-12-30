//! The arithmetic of GF(2^8) that the coefficient-bit family builds its matrices and its networks
//! with.
//!
//! - The multiply.
//! - The default encode matrix of a shape.
//! - The bit matrix the affine transform reads.
//! - The coordinates of an element in the basis of a beta.

/// The low byte of the reduction polynomial of GF(2^8). That polynomial is
/// x^8 + x^4 + x^3 + x^2 + 1 = 0x11D, and the byte tables of the package are built with it.
const GF_POLY_LOW: u8 = 0x1d;

/// The product of two field elements: carry-less multiply, reduced by the polynomial.
pub(crate) fn gf_mul(a: u8, b: u8) -> u8 {
    let mut p = 0u8;
    let mut x = a;
    let mut y = b;
    while y != 0 {
        if y & 1 != 0 {
            p ^= x;
        }
        if x & 0x80 != 0 {
            x = (x << 1) ^ GF_POLY_LOW;
        } else {
            x <<= 1;
        }
        y >>= 1;
    }
    p
}

/// The element that multiplied by `a` gives 1.
fn gf_inv(a: u8) -> u8 {
    let inverse = (1..=255).find(|b| gf_mul(a, *b) == 1);
    inverse.expect("zero has no inverse")
}

/// The parity rows of the default encode matrix of a shape: row `i`, column `j` is the coefficient of input `j` of
/// output `i`.
///
/// Upstream multiplies a Vandermonde matrix by the inverse of its top square. A row of that product evaluates, at the
/// point of its shard, the polynomial that holds input `j` at the point `j`. The entries are therefore the basis
/// polynomials of Lagrange.
pub(crate) fn gf_encode_matrix(inputs: i32, outputs: i32) -> Vec<Vec<u8>> {
    let points = 0..inputs as u8;
    let entry = |at: u8, j: u8| {
        let others = points.clone().filter(|m| *m != j);
        others.fold(1, |p, m| gf_mul(p, gf_mul(at ^ m, gf_inv(j ^ m))))
    };
    let rows = points.end..points.end + outputs as u8;
    rows.map(|at| points.clone().map(|j| entry(at, j)).collect())
        .collect()
}

/// The 8x8 bit matrix of the multiply by `c`, in the form the affine transform reads it as its matrix
/// operand. Byte k of the word holds the bits of the operand that XOR into output bit 7-k. The matrix
/// of 1 is the identity 0x0102040810204080.
pub(crate) fn gf_affine(c: u8) -> u64 {
    let mut w = 0u64;
    for k in 0..8 {
        let mut row = 0u8;
        for b in 0..8 {
            if gf_mul(c, 1 << b) & (1 << (7 - k)) != 0 {
                row |= 1 << b;
            }
        }
        w |= (row as u64) << (8 * k);
    }
    w
}

/// The coordinate of every field element in the basis 1, beta, beta^2, ..., beta^7: the eight bits
/// a_k with c = sum of a_k * beta^k. The eight powers have to be independent over GF(2). That
/// independence is what makes every element have one coordinate. The enumeration below takes the 256
/// combinations of the basis and reports the failure when two of them give the same element.
pub(crate) fn cbit_coords(beta: u8) -> Result<[u8; 256], String> {
    let mut basis = [0u8; 8];
    basis[0] = 1;
    for k in 1..8 {
        basis[k] = gf_mul(basis[k - 1], beta);
    }
    let mut coords = [0u8; 256];
    let mut seen = [false; 256];
    for a in 0..256usize {
        let mut v = 0u8;
        for (k, &b) in basis.iter().enumerate() {
            if a & (1 << k) != 0 {
                v ^= b;
            }
        }
        if seen[v as usize] {
            return Err(format!(
                "the eight powers of beta {:#x} are no basis of the field",
                beta
            ));
        }
        seen[v as usize] = true;
        coords[v as usize] = a as u8;
    }
    Ok(coords)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The multiply agrees with the tables of the field: 0 is the neutral element of addition, 1 of
    /// multiplication, and every nonzero element has one inverse.
    #[test]
    fn multiply_is_a_field() {
        for a in 0..=255u8 {
            assert_eq!(gf_mul(a, 0), 0, "multiply by zero");
            assert_eq!(gf_mul(a, 1), a, "multiply by one");
            for b in 0..=255u8 {
                assert_eq!(gf_mul(a, b), gf_mul(b, a), "multiply is commutative");
            }
        }
        for a in 1..=255u8 {
            assert_eq!(gf_mul(a, gf_inv(a)), 1, "the inverse of {a}");
        }
    }

    /// docs/kernels.md names the matrix of 2.
    #[test]
    fn affine_matrix_of_two() {
        assert_eq!(gf_affine(2), 0x8001828488102040);
        assert_eq!(gf_affine(1), 0x0102040810204080);
    }

    /// The 240 betas whose eight powers are independent give every element exactly one coordinate.
    /// The 16 betas that are not a basis are the ones with eight dependent powers.
    #[test]
    fn coords_only_for_a_basis() {
        let mut bases = 0;
        for beta in 0..=255u8 {
            if cbit_coords(beta).is_ok() {
                bases += 1;
                let coords = cbit_coords(beta).unwrap();
                assert_eq!(coords[0], 0, "zero has the zero coordinate");
                let mut power = 1;
                for k in 0..8 {
                    assert_eq!(coords[power as usize], 1 << k, "beta^{k}");
                    power = gf_mul(power, beta);
                }
            }
        }
        assert_eq!(bases, 240, "the count of betas that are a basis");
        assert!(cbit_coords(0).is_err(), "zero is no basis");
        assert!(cbit_coords(1).is_err(), "one is no basis");
    }
}
