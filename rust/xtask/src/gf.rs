//! The arithmetic of GF(2^8) that the coefficient-bit family builds its matrices and its networks
//! with: the multiply, the default encode matrix of a shape, the bit matrix the affine transform
//! reads, and the coordinates of an element in the basis of a beta.

/// The low byte of the reduction polynomial x^8 + x^4 + x^3 + x^2 + 1 = 0x11D of GF(2^8), the
/// polynomial the byte tables of the package are built with.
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

/// `a` to the power `n` the way `galExp` of the package does: a to the power 0 is 1, and 0 to any
/// positive power is 0.
pub(crate) fn gf_pow(a: u8, n: i32) -> u8 {
    if n == 0 {
        return 1;
    }
    if a == 0 {
        return 0;
    }
    let mut r = 1u8;
    let mut x = a;
    let mut n = n;
    while n > 0 {
        if n & 1 != 0 {
            r = gf_mul(r, x);
        }
        x = gf_mul(x, x);
        n >>= 1;
    }
    r
}

/// The element that multiplied by `a` gives 1, which is a to the power 254 of the cyclic group of
/// the field.
pub(crate) fn gf_inv(a: u8) -> u8 {
    assert_ne!(a, 0, "gf_inv of zero");
    gf_pow(a, 254)
}

/// The inverse of a square matrix of the field by Gauss-Jordan elimination over the matrix
/// augmented with the identity.
fn gf_invert(m: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
    let n = m.len();
    let mut a: Vec<Vec<u8>> = Vec::with_capacity(n);
    for r in 0..n {
        let mut row = vec![0u8; 2 * n];
        row[..n].copy_from_slice(&m[r]);
        row[n + r] = 1;
        a.push(row);
    }
    // Clear the part below the diagonal, with the diagonal itself at 1, then the part above it.
    for r in 0..n {
        if a[r][r] == 0 {
            for below in r + 1..n {
                if a[below][r] != 0 {
                    a.swap(r, below);
                    break;
                }
            }
        }
        if a[r][r] == 0 {
            return Err("the top square of the Vandermonde matrix is singular".to_string());
        }
        if a[r][r] != 1 {
            let scale = gf_inv(a[r][r]);
            for row in a[r].iter_mut() {
                *row = gf_mul(*row, scale);
            }
        }
        for below in r + 1..n {
            if a[below][r] != 0 {
                let scale = a[below][r];
                for c in 0..2 * n {
                    a[below][c] ^= gf_mul(scale, a[r][c]);
                }
            }
        }
    }
    for r in 0..n {
        for above in 0..r {
            if a[above][r] != 0 {
                let scale = a[above][r];
                for c in 0..2 * n {
                    a[above][c] ^= gf_mul(scale, a[r][c]);
                }
            }
        }
    }
    Ok(a.into_iter().map(|row| row[n..].to_vec()).collect())
}

/// The parity rows of the default encode matrix of the shape: row `i`, column `j` is the coefficient
/// of input `j` of output `i`. The matrix is the Vandermonde matrix of the total number of shards
/// multiplied by the inverse of its own top square, which is what leaves the data shards as they are.
pub(crate) fn gf_encode_matrix(inputs: i32, outputs: i32) -> Result<Vec<Vec<u8>>, String> {
    let total = (inputs + outputs) as usize;
    let inputsusize = inputs as usize;
    let vm: Vec<Vec<u8>> = (0..total)
        .map(|r| {
            (0..inputsusize)
                .map(|c| gf_pow(r as u8, c as i32))
                .collect()
        })
        .collect();
    let top: Vec<Vec<u8>> = vm[..inputsusize].to_vec();
    let inv = gf_invert(&top)?;
    Ok((inputsusize..total)
        .map(|r| {
            (0..inputsusize)
                .map(|c| {
                    let mut v = 0u8;
                    for k in 0..inputsusize {
                        v ^= gf_mul(vm[r][k], inv[k][c]);
                    }
                    v
                })
                .collect()
        })
        .collect())
}

/// The 8x8 bit matrix of the multiply by `c` in the form the affine transform reads it as its matrix
/// operand: byte k of the word holds the bits of the operand that XOR into output bit 7-k. The matrix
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

/// The product of every byte of a word with the same coefficient `c`, which is the multiply by the
/// beta of an output of one eight byte block.
pub(crate) fn gf_mul_word(c: u8, w: u64) -> u64 {
    let mut out = 0u64;
    for b in 0..8 {
        out |= (gf_mul(c, (w >> (8 * b)) as u8) as u64) << (8 * b);
    }
    out
}

/// The coordinate of every field element in the basis 1, beta, beta^2, ..., beta^7: the eight bits
/// a_k with c = sum of a_k * beta^k. The eight powers have to be independent over GF(2), which is
/// what makes every element have one coordinate; the enumeration below takes the 256 combinations
/// of the basis and reports the failure when two of them give the same element.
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

/// The word output `i` must hold on the words of one block: every input word multiplied by its
/// coefficient, XORed together, the way the package multiplies. `coef` is the row of output `i`.
pub(crate) fn naive_word(coef: &[u8], input: &[u64]) -> u64 {
    let mut out = 0u64;
    for b in 0..8 {
        let mut v = 0u8;
        for (j, c) in coef.iter().enumerate() {
            v ^= gf_mul(*c, (input[j] >> (8 * b)) as u8);
        }
        out |= (v as u64) << (8 * b);
    }
    out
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

    /// The matrix of 2 is the one docs/kernels.md names, and the multiply of a word by a coefficient
    /// is the same product byte by byte.
    #[test]
    fn affine_matrix_of_two() {
        assert_eq!(gf_affine(2), 0x8001828488102040);
        assert_eq!(gf_affine(1), 0x0102040810204080);
        let w = 0x0123456789abcdef;
        assert_eq!(gf_mul_word(2, w), {
            let mut out = 0u64;
            for b in 0..8 {
                out |= (gf_mul(2, (w >> (8 * b)) as u8) as u64) << (8 * b);
            }
            out
        });
    }

    /// The parity rows of the default encode matrix of a shape: the Vandermonde row of the parity
    /// shard times the inverse of the top square, which is what leaves the data shards as they are.
    #[test]
    fn encode_matrix_of_every_shape() {
        for (inputs, outputs) in [(5, 4), (12, 4), (13, 3), (14, 2), (1, 1), (3, 7)] {
            let m = gf_encode_matrix(inputs, outputs).expect("an invertible top square");
            assert_eq!(m.len(), outputs as usize);
            for row in &m {
                assert_eq!(row.len(), inputs as usize);
            }
            let total = (inputs + outputs) as usize;
            let n = inputs as usize;
            let vm: Vec<Vec<u8>> = (0..total)
                .map(|r| (0..n).map(|c| gf_pow(r as u8, c as i32)).collect())
                .collect();
            let inv = gf_invert(&vm[..n]).expect("an invertible top square");
            for (i, row) in m.iter().enumerate() {
                for (j, &got) in row.iter().enumerate() {
                    let mut want = 0u8;
                    for k in 0..n {
                        want ^= gf_mul(vm[n + i][k], inv[k][j]);
                    }
                    assert_eq!(
                        want, got,
                        "row {i}, column {j} of the {inputs}x{outputs} matrix"
                    );
                }
            }
        }
    }

    /// The 240 betas whose eight powers are independent give every element exactly one coordinate;
    /// the 16 that are not a basis are the ones with eight dependent powers.
    #[test]
    fn coords_only_for_a_basis() {
        let mut bases = 0;
        for beta in 0..=255u8 {
            if cbit_coords(beta).is_ok() {
                bases += 1;
                let coords = cbit_coords(beta).unwrap();
                assert_eq!(coords[0], 0, "zero has the zero coordinate");
                for k in 0..8 {
                    assert_eq!(coords[gf_pow(beta, k) as usize], 1 << k, "beta^{k}");
                }
            }
        }
        assert_eq!(bases, 240, "the count of betas that are a basis");
        assert!(cbit_coords(0).is_err(), "zero is no basis");
        assert!(cbit_coords(1).is_err(), "one is no basis");
    }
}
