//! A Reed-Solomon erasure codec that writes the bytes of the Go package
//! `github.com/klauspost/reedsolomon`.
//!
//! A codec cuts a block into data shards and adds parity shards. Any shards of the block, as many as it has
//! data shards, give the whole block back. A reader written in Rust can therefore decode an object that
//! MinIO encoded with the Go package. The tests compare the crate with records that the Go package wrote.
//!
//! - [`ReedSolomon`] codes shards in memory, and [`StreamEncoder`] codes shards behind readers and writers.
//! - [`Options`] chooses the coding matrix, the Leopard codecs for more than 256 shards, the threads of a
//!   call and the instruction sets.
//! - [`gf256`] and [`gf65536`] hold the arithmetic of the two fields.
//!
//! On Linux for arm64, and on Linux and Windows for x86-64, the codecs run generated machine code. On every
//! other target they compute in plain Rust.
//!
//! ```
//! use reedsolomon::ReedSolomon;
//!
//! let (data, parity) = (4, 2);
//! let rs = ReedSolomon::new(data, parity).unwrap();
//! let block = vec![7u8; 4096];
//!
//! // One buffer for the block and its parity, as a caller that reuses its buffer does.
//! let mut buf = vec![0u8; rs.split_buffer_len(block.len())];
//! buf[..block.len()].copy_from_slice(&block);
//! let mut shards = rs.split(&mut buf, block.len()).unwrap();
//! rs.encode(&mut shards).unwrap();
//! assert!(rs.verify(&shards.iter().map(|s| &s[..]).collect::<Vec<_>>()).unwrap());
//! ```

// The machine code of the generated kernels is called through `unsafe`, which the three modules `machine`,
// `machine_leo` and `machine_xor` allow themselves. Everywhere else the crate holds no `unsafe`.
#![deny(unsafe_code)]

mod cache;
mod codec;
mod constant;
mod error;
/// The field tables the codec multiplies with, which a kernel of its own also needs.
pub mod gf256;
pub mod gf65536;
mod kernel;
mod layout;
mod leopard;
mod leopard16;
mod leopard8;
mod matrix;
mod options;
mod shard;
mod stream;

#[cfg(any(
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
))]
mod machine;
#[allow(dead_code)]
// The sets of one architecture need not use every form, and some targets have no set.
mod machine_leo;
mod machine_xor;
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    target_os = "linux"
))]
pub mod neon;
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(target_os = "linux", target_os = "windows")
))]
pub mod x86;

pub use codec::ReedSolomon;
pub use error::Error;
pub use kernel::Kernel;
pub use kernel::TableKernel;
pub use layout::AlignedShards;
pub use matrix::MatrixKind;
pub use options::{CodecKind, Options};
pub use shard::Shard;
pub use stream::{StreamEncoder, StreamError};

/// The largest number of data and parity shards together that the matrix codec codes, which is the number
/// of elements of its field. [`CodecKind`] names the codecs for more shards.
pub const MAX_SHARDS: usize = 256;
