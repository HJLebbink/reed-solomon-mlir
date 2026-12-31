//! Encoding and rebuilding are the same operation: a matrix of coefficients times the input shards gives the output
//! shards.
//!
//! ```text
//! output[o] = XOR over c of coefs[o][c] * input[c]
//! ```

use crate::gf256;

/// Multiplies a matrix with shards. [`Options::kernel`] returns the fastest one for this CPU, and
/// [`ReedSolomon::with_kernel`] takes one of the caller.
///
/// [`Options::kernel`]: crate::Options::kernel
/// [`ReedSolomon::with_kernel`]: crate::ReedSolomon::with_kernel
pub trait Kernel: std::fmt::Debug + Send + Sync {
    /// The name of the kernel, for logs and benchmarks.
    fn name(&self) -> &'static str;

    /// Multiplies `coefs` with `inputs` into `outputs`. With `clear` it overwrites the outputs, and without it adds to
    /// them. All shards of a call have one length.
    ///
    /// `coefs` holds one row per output, with one coefficient per input: `coefs[o * inputs.len() + c]` belongs to
    /// output `o` and input `c`. The matrix and its shape can differ from call to call, because a rebuild has another
    /// matrix than an encode.
    ///
    /// Without inputs, the outputs keep their bytes.
    ///
    /// # Panics
    ///
    /// When `coefs` is shorter than one row per output.
    fn code(&self, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], clear: bool);
}

/// The kernel in plain Rust. It looks every product up in [`gf256::MUL_TABLE`].
#[derive(Debug, Default, Clone, Copy)]
pub struct TableKernel;

impl Kernel for TableKernel {
    fn name(&self) -> &'static str {
        "table"
    }

    fn code(&self, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], clear: bool) {
        let width = inputs.len();
        debug_assert_eq!(coefs.len(), outputs.len() * width);
        for (o, output) in outputs.iter_mut().enumerate() {
            let row = &coefs[o * width..o * width + width];
            for (c, input) in inputs.iter().enumerate() {
                let table = &gf256::MUL_TABLE[usize::from(row[c])];
                if c == 0 && clear {
                    for (dst, &src) in output.iter_mut().zip(*input) {
                        *dst = table[usize::from(src)];
                    }
                } else {
                    for (dst, &src) in output.iter_mut().zip(*input) {
                        *dst ^= table[usize::from(src)];
                    }
                }
            }
        }
    }
}
