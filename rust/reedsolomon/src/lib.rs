#![doc = include_str!("../README.md")]
// Only the modules `machine` and `machine_leo` call machine code, and they allow `unsafe` for that.
#![deny(unsafe_code)]
// Without machine code, nothing uses the code that chooses it.
#![cfg_attr(
    not(any(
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
    )),
    allow(dead_code)
)]

mod cache;
mod codec;
mod constant;
mod error;
/// The tables of GF(2^8), for a caller that writes a [`Kernel`].
pub mod gf256;
pub mod gf65536;
mod kernel;
mod layout;
mod leopard;
mod matrix;
mod options;
mod pool;
mod shard;
mod stream;

mod machine;
mod machine_leo;

// macOS has no kernels: its object files name symbols with a leading underscore, which the generated labels lack. The
// kernels read 64-bit pointers.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    target_os = "linux"
))]
mod neon;
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    target_os = "linux"
))]
use neon as arch;
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(target_os = "linux", target_os = "windows")
))]
mod x86;
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(target_os = "linux", target_os = "windows")
))]
use x86 as arch;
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
#[path = "portable.rs"]
mod arch;

pub use codec::ReedSolomon;
pub use error::Error;
pub use kernel::Kernel;
pub use kernel::TableKernel;
pub use layout::AlignedShards;
pub use matrix::MatrixKind;
pub use options::{CodecKind, Options};
pub use shard::Shard;
pub use stream::{StreamEncoder, StreamError};

/// The most shards of a matrix codec, data and parity together. [`CodecKind`] names the codecs for more.
pub const MAX_SHARDS: usize = 256;
