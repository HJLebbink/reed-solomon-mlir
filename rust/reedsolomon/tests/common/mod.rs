//! The generator that fills the shards of the vector test and the buffer of the block benchmark.
//!
//! The vector test needs the same bytes as the Go test that wrote `testdata/vectors.bin`. This
//! generator therefore follows the arithmetic of that Go test exactly. The benchmark includes this
//! file with a `#[path]` attribute.

/// Rand is splitmix64, which fills a shard or a buffer with bytes that never change.
pub struct Rand {
    pub state: u64,
}

impl Rand {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Writes the drawn bytes over `target`, eight bytes per draw, from the low byte up.
    pub fn fill(&mut self, target: &mut [u8]) {
        let mut i = 0;
        while i < target.len() {
            let word = self.next();
            for k in 0..8 {
                if i == target.len() {
                    break;
                }
                target[i] = (word >> (8 * k)) as u8;
                i += 1;
            }
        }
    }
}

/// Folds the bytes of `text` into a 64-bit FNV-1a hash, which is the seed of a generator.
pub fn fnv1a(text: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in text {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
