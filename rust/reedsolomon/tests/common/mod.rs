//! What the tests and the benchmark share: the generator of their bytes, the forms of a shard list, and the reader
//! of the record files.
//!
//! The Go tests that wrote the record files drew their inputs with the same generator, so it follows the arithmetic
//! of those tests exactly. The benchmark and the unit tests include this file with a `#[path]` attribute.

#![allow(dead_code)] // Every test uses a part of this file.

pub mod records;

/// Rand is splitmix64, which fills a shard or a buffer with bytes that never change.
pub struct Rand {
    pub state: u64,
}

impl Rand {
    pub fn next_u64(&mut self) -> u64 {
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
            let word = self.next_u64();
            for k in 0..8 {
                if i == target.len() {
                    break;
                }
                target[i] = (word >> (8 * k)) as u8;
                i += 1;
            }
        }
    }

    /// Draws a buffer of `count` bytes.
    pub fn bytes(&mut self, count: usize) -> Vec<u8> {
        let mut bytes = vec![0; count];
        self.fill(&mut bytes);
        bytes
    }

    /// Draws `count` different numbers below `total`, which are the lost shards of a block.
    pub fn distinct(&mut self, count: usize, total: usize) -> Vec<usize> {
        let mut drawn = Vec::new();
        while drawn.len() < count {
            let candidate = (self.next_u64() % total as u64) as usize;
            if !drawn.contains(&candidate) {
                drawn.push(candidate);
            }
        }
        drawn
    }

    /// Draws `count` shards of `size` bytes.
    pub fn shards(&mut self, count: usize, size: usize) -> Vec<Vec<u8>> {
        (0..count).map(|_| self.bytes(size)).collect()
    }
}

/// The shards of a list, to write into.
pub fn views(shards: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    shards.iter_mut().map(Vec::as_mut_slice).collect()
}

/// The shards of a list, to read.
pub fn refs(shards: &[Vec<u8>]) -> Vec<&[u8]> {
    shards.iter().map(Vec::as_slice).collect()
}

/// The shards of `block`, with `None` for the ones that `lost` names.
pub fn without(block: &[Vec<u8>], lost: &[usize]) -> Vec<Option<Vec<u8>>> {
    let shards = block.iter().enumerate();
    shards
        .map(|(index, shard)| (!lost.contains(&index)).then(|| shard.clone()))
        .collect()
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
