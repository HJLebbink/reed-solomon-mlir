//! The forms in which a generated kernel reads the multiply by one constant.
//!
//! A multiply by a constant is linear over the bits of an element, in the field of the matrix codec and in the
//! fields of the Leopard codecs. Both forms therefore need only the products of some bytes, which the caller
//! gives as a function.

use std::array::from_fn;

/// The form in which a kernel reads the multiply of one byte into one byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// The matrix of the affine transform of GFNI.
    #[allow(dead_code)] // arm64 has no GFNI.
    Matrix,
    /// The two nibble tables of a byte shuffle, each as long as a vector of this many bytes.
    Nibbles(usize),
}

impl Form {
    /// The 64-bit words of one such multiply.
    pub(crate) const fn words(self) -> usize {
        match self {
            Form::Matrix => 1,
            Form::Nibbles(vector) => 2 * vector / size_of::<u64>(),
        }
    }

    /// Writes the multiply that `product` answers byte by byte into `words`.
    pub(crate) fn fill(self, product: impl Fn(u8) -> u8, words: &mut [u64]) {
        match self {
            Form::Matrix => words[0] = gfni_word(product),
            Form::Nibbles(_) => nibble_words(product, words),
        }
    }
}

/// The 8x8 bit matrix of a multiply, in the form the affine transform of a GFNI kernel reads. Counted from the
/// high byte, byte `k` holds the input bits whose product reaches output bit `k`. The word of the multiply by 1
/// is the identity 0x0102040810204080.
fn gfni_word(product: impl Fn(u8) -> u8) -> u64 {
    let mut word = 0u64;
    for bit in 0..8 {
        let image = product(1 << bit);
        for k in 0..8 {
            if image & (1 << (7 - k)) != 0 {
                word |= 1 << (8 * k + bit);
            }
        }
    }
    word
}

/// Fills `words` with the two nibble tables of a multiply, of 16 bytes each. Copies of the table of the low nibble
/// fill the first half, and copies of the table of the high nibble fill the second one. A shuffle looks a nibble
/// up in the table of its own 16-byte part of a vector, so a half is as long as the vector that loads it.
fn nibble_words(product: impl Fn(u8) -> u8, words: &mut [u64]) {
    let table = |shift: usize| -> [u64; 2] {
        from_fn(|word| {
            u64::from_le_bytes(from_fn(|byte| product(((8 * word + byte) << shift) as u8)))
        })
    };
    let (low, high) = words.split_at_mut(words.len() / 2);
    for (half, table) in [(low, table(0)), (high, table(4))] {
        for copy in half.chunks_exact_mut(table.len()) {
            copy.copy_from_slice(&table);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gf256::MUL_TABLE;

    /// The two forms of the multiply by 2 in GF(2^8), written out. The kernels read their constants in these
    /// layouts.
    #[test]
    fn the_forms_of_a_multiply_by_two() {
        let double = |byte: u8| MUL_TABLE[2][usize::from(byte)];
        assert_eq!(gfni_word(|byte| byte), 0x0102_0408_1020_4080);
        assert_eq!(gfni_word(double), 0x8001_8284_8810_2040);
        let mut words = [0; 8];
        nibble_words(double, &mut words);
        let low = [0x0e0c_0a08_0604_0200, 0x1e1c_1a18_1614_1210];
        let high = [0xe0c0_a080_6040_2000, 0xfddd_bd9d_7d5d_3d1d];
        assert_eq!(words, [low, low, high, high].concat()[..]);
    }
}
