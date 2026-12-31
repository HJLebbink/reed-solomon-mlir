//! The generated kernels for x86-64. `cargo xtask lower` wrote the files beside this one, from the same run of LLVM as
//! the Go assembly.

use crate::machine::KernelSet;
use crate::options::IsaSet;

// The lint `unsafe_code` rejects naked functions, whose body is machine code. The kernels have the names of the Go
// package.
#[path = "x86_avx2.rs"]
#[allow(unsafe_code, non_snake_case)]
mod avx2;
#[path = "x86_avx512bw.rs"]
#[allow(unsafe_code, non_snake_case)]
mod avx512bw;
#[path = "x86_gfni256.rs"]
#[allow(unsafe_code, non_snake_case)]
mod gfni256;
#[path = "x86_gfni512.rs"]
#[allow(unsafe_code, non_snake_case)]
mod gfni512;
#[path = "x86_leo.rs"]
#[allow(unsafe_code, non_snake_case)]
mod leo;
#[path = "x86_xor.rs"]
#[allow(unsafe_code, non_snake_case)]
mod xor;

/// The fastest first.
pub(crate) static SETS: [&KernelSet; 4] =
    [&gfni512::SET, &gfni256::SET, &avx512bw::SET, &avx2::SET];

/// The instruction sets of this CPU. The macro also checks that the system saves the registers. `AVX512` stands for
/// AVX-512 F, BW and VL, and BMI1 and BMI2, which the masked kernels use.
pub(crate) fn cpu() -> IsaSet {
    use std::arch::is_x86_feature_detected as has;
    let gfni = has!("gfni");
    let avx512 =
        has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("bmi1") && has!("bmi2");
    IsaSet::from([
        (has!("avx2"), IsaSet::AVX2),
        (gfni, IsaSet::GFNI256),
        (avx512, IsaSet::AVX512),
        (gfni && has!("avx512dq"), IsaSet::GFNI512),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::MachineKernel;

    /// Without an instruction set, exactly the tables that need it are gone. Without AVX2, none is left.
    #[test]
    fn a_table_that_needs_a_set_taken_away_is_skipped() {
        let names = |isa_off| MachineKernel::allowed(isa_off).table_names();
        let ready = names(IsaSet::default());
        for (isa_off, gone) in [
            (IsaSet::GFNI512, &["gfni512"][..]),
            (IsaSet::GFNI256, &["gfni256"]),
            (IsaSet::AVX512, &["gfni512", "avx512bw"]),
            (IsaSet::AVX2, &ready),
            (IsaSet::NEON.with(IsaSet::SVE), &[]),
        ] {
            let mut left = ready.clone();
            left.retain(|name| !gone.contains(name));
            assert_eq!(names(isa_off), left, "{isa_off:?} taken away");
        }
        assert_eq!(MachineKernel::allowed(IsaSet::AVX2).table_name(), "table");
    }
}
