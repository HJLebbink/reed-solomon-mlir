//! The generated kernels for arm64. `cargo xtask lower` wrote the files beside this one, from the same run of LLVM as
//! the Go assembly.

use crate::machine::{KernelSet, sve_bytes};
use crate::options::IsaSet;

// The lint `unsafe_code` rejects naked functions, whose body is machine code. The kernels have the names of the Go
// package.
#[path = "neon_leo.rs"]
#[allow(unsafe_code, non_snake_case)]
mod leo;
#[path = "neon_nosha3.rs"]
#[allow(unsafe_code, non_snake_case)]
mod neon_nosha3;
#[path = "neon_sha3.rs"]
#[allow(unsafe_code, non_snake_case)]
mod neon_sha3;
#[path = "neon_sve256.rs"]
#[allow(unsafe_code, non_snake_case)]
mod neon_sve256;
#[path = "neon_xor.rs"]
#[allow(unsafe_code, non_snake_case)]
mod xor;

/// The length of an SVE register that the SVE kernels are built for.
const SVE_VECTOR: usize = 32;

/// The fastest first.
pub(crate) static SETS: [&KernelSet; 3] = [&neon_sve256::SET, &neon_sha3::SET, &neon_nosha3::SET];

/// The instruction sets of this CPU. On SVE registers of another length, the SVE kernels would write wrong bytes
/// without a fault.
pub(crate) fn cpu() -> IsaSet {
    IsaSet::from([
        (true, IsaSet::NEON),
        (sve_bytes() == SVE_VECTOR, IsaSet::SVE),
        (have_sha3(), IsaSet::SHA3),
    ])
}

fn have_sha3() -> bool {
    std::arch::is_aarch64_feature_detected!("sha3")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::MachineKernel;

    /// Without an instruction set, exactly the tables that need it are gone. Without NEON, none is left.
    #[test]
    fn a_table_that_needs_a_set_taken_away_is_skipped() {
        let names = |isa_off| MachineKernel::allowed(isa_off).table_names();
        let ready = names(IsaSet::default());
        let mut without_sve = ready.clone();
        without_sve.retain(|&name| name != "sve256");
        assert_eq!(names(IsaSet::SVE), without_sve);
        assert_eq!(names(IsaSet::NEON), [""; 0]);
        assert_eq!(names(IsaSet::AVX2.with(IsaSet::AVX512)), ready);
        assert_eq!(MachineKernel::allowed(IsaSet::NEON).table_name(), "table");
    }

    /// The SVE table comes first exactly on a CPU with SHA3 and registers of 32 bytes.
    #[test]
    fn the_register_length_decides_over_the_sve_table() {
        let bytes = sve_bytes();
        eprintln!(
            "SVE registers of {bytes} bytes, SHA3 {}: the head table is {}",
            have_sha3(),
            MachineKernel::new().table_name()
        );
        assert_eq!(
            bytes != 0,
            std::arch::is_aarch64_feature_detected!("sve"),
            "a CPU with SVE has registers of at least 16 bytes"
        );
        assert_eq!(
            MachineKernel::new().table_name() == "sve256",
            bytes == SVE_VECTOR && have_sha3()
        );
    }
}
