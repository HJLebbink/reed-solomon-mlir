//! The field GF(2^16) of the Leopard codec.
//!
//! A shard holds its elements in units of 64 bytes. The first 32 bytes of a unit are the low bytes of 32 elements,
//! and the next 32 bytes are the high bytes of the same elements.

use super::UNIT;
use super::field::{Element, Tables, nibble_products};
use super::kernel::constants;
use crate::constant::Form;
use std::sync::OnceLock;

/// The bytes of one half of a unit.
const HALF: usize = UNIT / 2;

/// The products of one constant with every element, split over the two bytes of an element.
#[derive(Debug)]
pub(super) struct Row {
    /// The products of the elements that hold only a low byte.
    pub(super) low: [u16; 256],
    /// The products of the elements that hold only a high byte.
    pub(super) high: [u16; 256],
}

impl Element for u16 {
    const BITS: u32 = 16;
    const ORDER: Self = u16::MAX;
    /// x^16 + x^5 + x^3 + x^2 + 1.
    const POLYNOMIAL: usize = 0x1002d;
    const MAX_CHUNK: usize = 64 << 10;
    const BASIS: &'static [Self] = &[
        0x0001, 0xacca, 0x3c0e, 0x163e, 0xc582, 0xed2e, 0x914c, 0x4012, 0x6c98, 0x10d8, 0x6a72,
        0xb900, 0xfdb8, 0xfb34, 0xff38, 0x991e,
    ];

    fn from_low_bits(value: usize) -> Self {
        value as u16
    }

    fn tables() -> &'static Tables<Self> {
        static TABLES: OnceLock<Tables<u16>> = OnceLock::new();
        TABLES.get_or_init(Tables::build)
    }

    fn constants(form: Form) -> &'static [u64] {
        static MATRICES: OnceLock<Vec<u64>> = OnceLock::new();
        static NIBBLES: OnceLock<Vec<u64>> = OnceLock::new();
        let words = match form {
            Form::Matrix => &MATRICES,
            Form::Nibbles(_) => &NIBBLES,
        };
        words.get_or_init(|| constants::<u16>(form))
    }

    fn multiply_add(output: &mut [u8], input: &[u8], exponent: u16) {
        let row = Row::of(exponent);
        let (output, input) = (
            output.as_chunks_mut::<UNIT>().0,
            input.as_chunks::<UNIT>().0,
        );
        for (output, input) in output.iter_mut().zip(input) {
            let (output_low, output_high) = output.split_at_mut(HALF);
            let (input_low, input_high) = input.split_at(HALF);
            for i in 0..HALF {
                let [low, high] = row.product(input_low[i], input_high[i]);
                output_low[i] ^= low;
                output_high[i] ^= high;
            }
        }
    }
}

impl Row {
    /// The products of the element of `exponent`. A row for every constant of the field would take 64 MiB,
    /// so each call builds the one it needs.
    pub(super) fn of(exponent: u16) -> Self {
        let [q0, q1, q2, q3] = nibble_products(exponent);
        Self {
            low: std::array::from_fn(|byte| q0[byte & 15] ^ q1[byte >> 4]),
            high: std::array::from_fn(|byte| q2[byte & 15] ^ q3[byte >> 4]),
        }
    }

    /// The product of the element with these two bytes, low byte first.
    #[inline(always)]
    fn product(&self, low: u8, high: u8) -> [u8; 2] {
        (self.low[usize::from(low)] ^ self.high[usize::from(high)]).to_le_bytes()
    }
}
