//! What several tests share. The benchmark and the unit tests include this file by its path.

#![allow(dead_code)] // Each test uses only a part of this file.

pub mod records;

/// splitmix64. The Go tests that wrote the records use it too, so its order of draws must not change.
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

    pub fn bytes(&mut self, count: usize) -> Vec<u8> {
        let mut bytes = vec![0; count];
        self.fill(&mut bytes);
        bytes
    }

    /// Returns `count` different numbers below `total`.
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

    pub fn shards(&mut self, count: usize, size: usize) -> Vec<Vec<u8>> {
        (0..count).map(|_| self.bytes(size)).collect()
    }
}

pub fn views(shards: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    shards.iter_mut().map(Vec::as_mut_slice).collect()
}

pub fn refs(shards: &[Vec<u8>]) -> Vec<&[u8]> {
    shards.iter().map(Vec::as_slice).collect()
}

/// The shards of `block`, without those of `lost`.
pub fn without(block: &[Vec<u8>], lost: &[usize]) -> Vec<Option<Vec<u8>>> {
    let shards = block.iter().enumerate();
    shards
        .map(|(index, shard)| (!lost.contains(&index)).then(|| shard.clone()))
        .collect()
}

/// FNV-1a over `text`, for a seed.
pub fn fnv1a(text: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in text {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
