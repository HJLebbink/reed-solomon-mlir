//! How a generated kernel reads the constant that it multiplies with.
//!
//! Multiplying by a constant is linear over the bits of a byte. A few products therefore determine all others, in the
//! field of the matrix codec and in those of the Leopard codecs.

use std::array::from_fn;

/// A multiply from one byte to one byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// The bit matrix that GFNI multiplies with.
    #[allow(dead_code)] // arm64 has no GFNI.
    Matrix,
    /// The products of the 16 low nibbles, then those of the 16 high nibbles, each repeated to fill a vector of this
    /// many bytes.
    Nibbles(usize),
}

impl Form {
    /// The size of the constant in 64-bit words.
    pub(crate) const fn words(self) -> usize {
        match self {
            Form::Matrix => 1,
            Form::Nibbles(vector) => 2 * vector / size_of::<u64>(),
        }
    }

    /// Writes the constant. `product` returns the product of the constant and a byte.
    pub(crate) fn fill(self, product: impl Fn(u8) -> u8, words: &mut [u64]) {
        match self {
            Form::Matrix => words[0] = gfni_word(product),
            Form::Nibbles(_) => nibble_words(product, words),
        }
    }
}

/// Byte `k` of the word, counted from the high byte, says which input bits reach output bit `k`.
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

/// A shuffle instruction looks up each 16 bytes of a vector on its own. Each table is therefore repeated until it fills
/// half of `words`.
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

    /// The layouts for the constant 2, written out.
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
