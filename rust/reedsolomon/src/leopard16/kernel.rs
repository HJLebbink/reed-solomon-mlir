//! The field GF(2^16) of the Leopard codec, and its operations in plain Rust.

use crate::leopard::field::{nibble_products, Element, Tables};
use crate::leopard::kernel::constants;
use crate::leopard::UNIT;
use crate::machine_leo::Form;
use std::sync::OnceLock;

/// The bytes of one half of a unit. The first half holds the low bytes of the elements of the unit, and
/// the second half holds their high bytes.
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
        static CONSTANTS: [OnceLock<Vec<u64>>; 2] = [const { OnceLock::new() }; 2];
        CONSTANTS[form as usize].get_or_init(|| constants::<u16>(form))
    }

    fn multiply(output: &mut [u8], input: &[u8], exponent: u16) {
        for_each_product(output, input, exponent, |output, product| *output = product);
    }

    fn multiply_add(output: &mut [u8], input: &[u8], exponent: u16) {
        for_each_product(output, input, exponent, |output, product| {
            *output ^= product
        });
    }

    fn inverse_butterfly(x: &mut [u8], y: &mut [u8], exponent: u16) {
        let row = Row::of(exponent);
        for (x, y) in x.chunks_exact_mut(UNIT).zip(y.chunks_exact_mut(UNIT)) {
            let (x_low, x_high) = halves_mut(x);
            let (y_low, y_high) = halves_mut(y);
            for i in 0..HALF {
                y_low[i] ^= x_low[i];
                y_high[i] ^= x_high[i];
                let [low, high] = row.product(y_low[i], y_high[i]);
                x_low[i] ^= low;
                x_high[i] ^= high;
            }
        }
    }

    fn forward_butterfly(x: &mut [u8], y: &mut [u8], exponent: u16) {
        let row = Row::of(exponent);
        for (x, y) in x.chunks_exact_mut(UNIT).zip(y.chunks_exact_mut(UNIT)) {
            let (x_low, x_high) = halves_mut(x);
            let (y_low, y_high) = halves_mut(y);
            for i in 0..HALF {
                let [low, high] = row.product(y_low[i], y_high[i]);
                x_low[i] ^= low;
                x_high[i] ^= high;
                y_low[i] ^= x_low[i];
                y_high[i] ^= x_high[i];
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

/// Splits a unit into its low bytes and its high bytes.
#[inline(always)]
fn halves(unit: &[u8]) -> (&[u8; HALF], &[u8; HALF]) {
    let (low, high) = unit.split_at(HALF);
    (as_half(low), as_half(high))
}

#[inline(always)]
fn as_half(bytes: &[u8]) -> &[u8; HALF] {
    bytes.try_into().expect("a unit has two halves")
}

/// Splits a unit into its low bytes and its high bytes.
#[inline(always)]
fn halves_mut(unit: &mut [u8]) -> (&mut [u8; HALF], &mut [u8; HALF]) {
    let (low, high) = unit.split_at_mut(HALF);
    (as_half_mut(low), as_half_mut(high))
}

#[inline(always)]
fn as_half_mut(bytes: &mut [u8]) -> &mut [u8; HALF] {
    bytes.try_into().expect("a unit has two halves")
}

/// Hands every byte of `output` to `write` with the byte of the product of `input` at the same place.
#[inline(always)]
fn for_each_product(output: &mut [u8], input: &[u8], exponent: u16, write: impl Fn(&mut u8, u8)) {
    let row = Row::of(exponent);
    for (output, input) in output.chunks_exact_mut(UNIT).zip(input.chunks_exact(UNIT)) {
        let (output_low, output_high) = halves_mut(output);
        let (input_low, input_high) = halves(input);
        for i in 0..HALF {
            let [low, high] = row.product(input_low[i], input_high[i]);
            write(&mut output_low[i], low);
            write(&mut output_high[i], high);
        }
    }
}
