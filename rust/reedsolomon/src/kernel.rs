//! The kernel that turns input shards into output shards, and the portable one that does it today.
//!
//! One call multiplies a matrix of coefficients with the input shards and writes the output shards:
//!
//! ```text
//! output[o] = over c of  coef[o][c] * input[c]
//! ```
//!
//! where adding is the binary exclusive-or. [`ReedSolomon::new`] picks the kernel once, so a faster
//! kernel only has to implement [`Kernel`] and be chosen there, which is how the dispatch of the Go
//! package works.
//!
//! [`ReedSolomon::new`]: crate::ReedSolomon::new

use crate::gf256;
use crate::options::IsaSet;

/// The kernel that codes the shards of a block.
///
/// A kernel holds no state that a call depends on, so one value serves every call of the encoder
/// that owns it, from any thread.
pub trait Kernel: std::fmt::Debug + Send + Sync {
    /// The name of the kernel, for the report of a benchmark and for a test failure.
    fn name(&self) -> &'static str;

    /// Multiplies `coefs` with `inputs` into `outputs`.
    ///
    /// `coefs` holds the coefficient matrix flat and row-major, one row per output, so
    /// `coefs[o * inputs.len() + c]` is the coefficient of `inputs[c]` in `outputs[o]`, and
    /// `coefs.len()` is `outputs.len()` times `inputs.len()`. A kernel reads the coefficients in the
    /// same order for every byte of the block, which is what lets it keep one table per coefficient.
    ///
    /// With `clear`, the first input assigns to an output instead of adding into it, so an output
    /// starts empty and the caller does not have to zero it. With `clear` and no input at all an
    /// output keeps the bytes it came with, as it does in the Go package.
    ///
    /// # Panics
    ///
    /// When `coefs` does not hold one row of `inputs.len()` coefficients per output. The encoder only
    /// calls this with the coefficients it built in `new`, and with shards of one block, which are
    /// all the same length.
    fn code(&self, coefs: &[u8], inputs: &[&[u8]], outputs: &mut [&mut [u8]], clear: bool);
}

/// The portable kernel: one 256-entry multiplication table per coefficient, which is the table
/// method. It needs no instruction set beyond the base of the target.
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

/// The fastest kernel of the running CPU that needs no instruction set of `isa_off`.
///
/// On Linux for arm64 it is `neon::NeonKernel`, and on Linux or Windows for amd64 it is
/// `x86::X86Kernel`. Both run the machine code that `cargo xtask lower` wrote, and both pick their table
/// once from the CPU features. Every other target starts with the portable kernel. macOS for amd64 is one
/// of them, because a Mach-O object names its symbols with a leading underscore and the generated labels
/// have none. The kernels read shard lists of 64-bit pointers, so the targets with other pointers start
/// with the portable kernel too.
pub(crate) fn best(isa_off: IsaSet) -> Box<dyn Kernel> {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_os = "linux"
    ))]
    {
        Box::new(crate::neon::NeonKernel::allowed(isa_off))
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        any(target_os = "linux", target_os = "windows")
    ))]
    {
        Box::new(crate::x86::X86Kernel::allowed(isa_off))
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_pointer_width = "64",
            target_os = "linux"
        ),
        all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            any(target_os = "linux", target_os = "windows")
        ),
    )))]
    {
        let _ = isa_off;
        Box::new(TableKernel)
    }
}
