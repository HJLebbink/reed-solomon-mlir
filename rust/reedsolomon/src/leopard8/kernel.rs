//! The field GF(2^8) of the Leopard codec, and its operations in plain Rust.

use crate::leopard::field::{nibble_products, Element, Tables};
use crate::leopard::kernel::constants;
use crate::machine_leo::Form;
use std::sync::OnceLock;

/// The products of one constant with every element.
type Row = [u8; 256];

impl Element for u8 {
    const BITS: u32 = 8;
    const ORDER: Self = u8::MAX;
    /// x^8 + x^4 + x^3 + x^2 + 1, which is the polynomial of [`crate::gf256`] too.
    const POLYNOMIAL: usize = 0x11d;
    const BASIS: &'static [Self] = &[0x01, 0xd6, 0x98, 0x92, 0x56, 0xc8, 0x58, 0xe6];

    fn from_low_bits(value: usize) -> Self {
        value as u8
    }

    fn tables() -> &'static Tables<Self> {
        static TABLES: OnceLock<Tables<u8>> = OnceLock::new();
        TABLES.get_or_init(Tables::build)
    }

    fn constants(form: Form) -> &'static [u64] {
        static CONSTANTS: [OnceLock<Vec<u64>>; 2] = [const { OnceLock::new() }; 2];
        CONSTANTS[form as usize].get_or_init(|| constants::<u8>(form))
    }

    fn multiply(output: &mut [u8], input: &[u8], exponent: u8) {
        let row = row(exponent);
        for (output, &input) in output.iter_mut().zip(input) {
            *output = row[usize::from(input)];
        }
    }

    fn multiply_add(output: &mut [u8], input: &[u8], exponent: u8) {
        let row = row(exponent);
        for (output, &input) in output.iter_mut().zip(input) {
            *output ^= row[usize::from(input)];
        }
    }

    fn inverse_butterfly(x: &mut [u8], y: &mut [u8], exponent: u8) {
        let row = row(exponent);
        for (x, y) in x.iter_mut().zip(y) {
            *y ^= *x;
            *x ^= row[usize::from(*y)];
        }
    }

    fn forward_butterfly(x: &mut [u8], y: &mut [u8], exponent: u8) {
        let row = row(exponent);
        for (x, y) in x.iter_mut().zip(y) {
            *x ^= row[usize::from(*y)];
            *y ^= *x;
        }
    }
}

/// The multiply table of the field: one row per exponent. The rows of 0 and of 255 hold the products of
/// the element 1.
pub(super) fn rows() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| {
        (0..=u8::MAX)
            .map(|exponent| {
                let [low, high] = nibble_products(exponent);
                std::array::from_fn(|element| low[element & 15] ^ high[element >> 4])
            })
            .collect()
    })
}

/// The row of one constant.
fn row(exponent: u8) -> &'static Row {
    &rows()[usize::from(exponent)]
}
