//! The arithmetic of GF(2^16), the field of the Leopard codec for more than 256 shards.
//!
//! A buffer holds its elements in units of 64 bytes, as a shard of that codec does. The first 32 bytes of
//! a unit are the low bytes of 32 elements, and the next 32 bytes are their high bytes.

pub use crate::leopard16::{multiply, multiply_slice_add};
