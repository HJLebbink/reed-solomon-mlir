//! The arithmetic of GF(2^8) for the coefficient-bit kernels.

/// The low byte of the polynomial x^8 + x^4 + x^3 + x^2 + 1.
const GF_POLY_LOW: u8 = 0x1d;

/// Multiplies as polynomials and reduces after every step.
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

/// 1/a.
fn gf_inv(a: u8) -> u8 {
    let inverse = (1..=255).find(|b| gf_mul(a, *b) == 1);
    inverse.expect("zero has no inverse")
}

/// The parity rows of the default matrix: entry (i, j) is the coefficient of input `j` in output `i`.
///
/// Upstream multiplies a Vandermonde matrix by the inverse of its top square. A row of that product evaluates, at the
/// point of its shard, the polynomial with given values at the points of the data shards. The entries are therefore the
/// basis polynomials of Lagrange, which need no inversion.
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

/// The bit matrix with which GFNI multiplies by `c`. Byte k of the word says which input bits reach output bit 7-k. The
/// matrix of 1 is 0x0102040810204080.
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

/// Writes every element c as a sum of a_k * beta^k and returns the bits a_k. This fails for a beta whose eight powers
/// do not form a basis, which shows as two sums that give the same element.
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

    /// 0 and 1 are the neutral elements, and every other element has one inverse.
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

    /// The matrix of 2, as in docs/kernels.md.
    #[test]
    fn affine_matrix_of_two() {
        assert_eq!(gf_affine(2), 0x8001828488102040);
        assert_eq!(gf_affine(1), 0x0102040810204080);
    }

    /// 240 betas form a basis. The other 16 are the elements of the subfield GF(16), whose powers never leave it.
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
