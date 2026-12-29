//! The binary exclusive-or of two buffers.
//!
//! [`xor_slices`] adds one buffer into another. A set of generated kernels codes the whole passes of a call. A
//! portable loop codes the bytes below the last pass, and the whole call of a codec without a set.
//!
//! The modules `x86` and `neon` list the sets of their architecture. Every other target has none.

// This module calls the generated machine code, so it allows the `unsafe` the crate denies. Every `unsafe` block
// names the invariant its call rests on.
#![allow(unsafe_code)]

use crate::options::IsaSet;

// The signature of a kernel. Rust on Windows uses another convention for `extern "C"`, so the kernels of
// x86-64 name the System V convention outright.
#[cfg(target_arch = "x86_64")]
pub(crate) type IntoFn = unsafe extern "sysv64" fn(dst: *mut u8, src: *const u8, bytes: usize);
#[cfg(not(target_arch = "x86_64"))]
pub(crate) type IntoFn = unsafe extern "C" fn(dst: *mut u8, src: *const u8, bytes: usize);

/// The binary XOR kernels of one instruction set. [`XorKernels::allowed`] is the one way a codec gets a set, so
/// the CPU can run every set a codec holds.
pub(crate) struct XorKernels {
    pub(crate) name: &'static str,
    /// The bytes one pass of a kernel covers.
    pub(crate) bytes: usize,
    /// The instruction sets the kernels are built with. A codec whose caller took one of them away skips the set.
    pub(crate) needs: IsaSet,
    /// Whether the CPU can run the kernels.
    pub(crate) ready: fn() -> bool,
    /// Adds the second buffer into the first one.
    pub(crate) into: IntoFn,
}

impl std::fmt::Debug for XorKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

impl XorKernels {
    /// The first set, in the order of preference, that the CPU can run and that needs no instruction set of
    /// `isa_off`. `None` leaves every call to the portable loop.
    pub(crate) fn allowed(isa_off: IsaSet) -> Option<&'static Self> {
        sets()
            .iter()
            .find(|set| (set.ready)() && !set.needs.meets(isa_off))
    }

    /// The largest multiple of one pass that `bytes` holds.
    fn whole(&self, bytes: usize) -> usize {
        bytes - bytes % self.bytes
    }
}

/// The sets of this architecture, in the order of preference.
fn sets() -> &'static [XorKernels] {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_os = "linux"
    ))]
    {
        &crate::neon::XOR
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        any(target_os = "linux", target_os = "windows")
    ))]
    {
        &crate::x86::XOR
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
        &[]
    }
}

/// Adds the bytes of `src` into those of `dst`, over the length of the shorter one.
pub(crate) fn xor_slices(kernels: Option<&XorKernels>, dst: &mut [u8], src: &[u8]) {
    let bytes = dst.len().min(src.len());
    let whole = kernels.map_or(0, |set| set.whole(bytes));
    if let Some(set) = kernels.filter(|_| whole != 0) {
        // SAFETY: both buffers hold at least `whole` bytes, and the kernel touches no byte above that count.
        // `XorKernels::allowed` gave the set, so the CPU has its instructions. The kernel follows the convention
        // its type names, opens its own frame, and calls nothing, which `xtask lower` checked.
        unsafe { (set.into)(dst.as_mut_ptr(), src.as_ptr(), whole) }
    }
    for (dst, src) in dst[whole..bytes].iter_mut().zip(&src[whole..bytes]) {
        *dst ^= src;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leopard::records::{fnv1a, Rand};

    /// Every set the CPU runs, and the portable loop, give the bytes of the definition. The lengths stand around
    /// the passes, every buffer starts at another address, and the bytes next to the destination stay as they
    /// were.
    #[test]
    fn every_set_gives_the_sum_of_two_buffers() {
        let mut gen = Rand {
            state: fnv1a(b"binary xor of two buffers"),
        };
        let ready = sets().iter().filter(|set| (set.ready)()).map(Some);
        for set in ready.chain([None]) {
            let name = set.map_or("portable", |set| set.name);
            let lengths = (0..=400).chain([4096 - 1, 4096, 4096 + 127, 87360]);
            for bytes in lengths {
                let [old, left] = [0; 2].map(|_: u8| {
                    let mut buffer = vec![0u8; bytes + 128];
                    gen.fill(&mut buffer);
                    buffer
                });
                let (at, l) = (1 + bytes % 63, 1 + bytes % 31);
                let left = &left[l..l + bytes];

                let mut want = old.clone();
                let mut have = old.clone();
                for (i, byte) in want[at..at + bytes].iter_mut().enumerate() {
                    *byte ^= left[i];
                }
                xor_slices(set, &mut have[at..at + bytes], left);
                assert!(have == want, "{name} adds {bytes} bytes");
            }
            eprintln!("{name}: checked");
        }
    }

    /// A call covers the shortest of its buffers and leaves the longer ones as they were behind it.
    #[test]
    fn a_call_covers_the_shortest_buffer() {
        let set = XorKernels::allowed(IsaSet::default());
        let mut dst = [1u8; 300];
        xor_slices(set, &mut dst, &[2; 257]);
        assert!(dst[..257] == [3; 257] && dst[257..] == [1; 43]);
    }

    /// A codec gets the first set of the order that the CPU runs and that needs nothing the caller took away.
    #[test]
    fn a_set_that_needs_a_set_taken_away_is_skipped() {
        let base = IsaSet::AVX2.with(IsaSet::NEON);
        assert!(XorKernels::allowed(base).is_none());
        let name = |isa_off| XorKernels::allowed(isa_off).map(|set| set.name);
        let ready: Vec<&str> = sets()
            .iter()
            .filter(|set| (set.ready)())
            .map(|set| set.name)
            .collect();
        assert_eq!(name(IsaSet::default()), ready.first().copied());
        assert_eq!(
            name(IsaSet::GFNI512.with(IsaSet::SVE)),
            ready.first().copied()
        );
        assert_eq!(name(IsaSet::AVX512), ready.last().copied());
    }
}
