//! The dispatch table of amd64 that the crate picks on this CPU, checked against the conditions the Go
//! package detects its four tables with.
//!
//! The crate asks the standard library about the features of the CPU, and the package reads CPUID and
//! XGETBV itself in `galois_cpu_amd64.go`. This file runs the reads of that file here, one leaf at a
//! time. The file turns the four feature variables of those reads into the table at the head of the
//! order of preference. That table is the one the package would choose. The two answers have to agree,
//! because the machine code a table holds is built with the instructions of that gate and with nothing
//! else.
//!
//! The test names both picks, which is the line that tells a reader of a run log which table the machine
//! ran. The file is x86-64 only: the module that runs the machine code of the four tables exists on no
//! other target.

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use reedsolomon::x86::{Table, X86Kernel};

/// The leaf that reports the largest leaf CPUID answers.
const LEAF_MAX: u32 = 0;

/// The leaf with the feature bits of the base instruction set.
const LEAF_HINTS: u32 = 1;

/// The structured feature leaf, whose subleaf 0 holds the bits below.
const LEAF_FEATURES: u32 = 7;

/// The bit of leaf 1 ECX that says XGETBV may run, which every read of the operating system state is
/// gated on.
const HINT_OSXSAVE: u32 = 1 << 27;

/// The bit of leaf 1 ECX that reports the AVX instructions, whose registers the operating system must
/// keep for every one of the four tables.
const HINT_AVX: u32 = 1 << 28;

/// The AVX2 bit of the structured feature leaf.
const FEATURE_AVX2: u32 = 1 << 5;

/// The AVX-512 foundation bit.
const FEATURE_512F: u32 = 1 << 16;

/// The AVX-512 bit for the doubleword and quadword forms.
const FEATURE_512DQ: u32 = 1 << 17;

/// The AVX-512 bit for the byte and word forms.
const FEATURE_512BW: u32 = 1 << 30;

/// The AVX-512 bit for the forms on 128-bit and 256-bit vectors.
const FEATURE_512VL: u32 = 1 << 31;

/// The GFNI bit of the structured feature leaf, which covers both the 256-bit and the 512-bit form of
/// the affine transform.
const FEATURE_GFNI: u32 = 1 << 8;

/// The bit 3 of EBX of the structured feature leaf: BMI1, the first set of scalar bit manipulation.
const FEATURE_BMI1: u32 = 1 << 3;

/// The bit 8 of EBX of the structured feature leaf: BMI2, the second set of scalar bit manipulation. The
/// bit shares its number with FEATURE_GFNI, which sits in ECX of the same leaf.
const FEATURE_BMI2: u32 = 1 << 8;

/// The pair of bits of XCR0 that says the operating system keeps the upper halves of the vector
/// registers.
const XCR_AVX: u32 = 1 << 1 | 1 << 2;

/// The triple of bits of XCR0 that says the operating system keeps the mask registers and the upper
/// halves of the wide vector registers.
const XCR_AVX512: u32 = 1 << 5 | 1 << 6 | 1 << 7;

/// The four feature variables of `galois_cpu_amd64.go`, filled the way that file fills them.
#[derive(Default, Debug)]
struct Features {
    avx2: bool,
    gfni256: bool,
    avx512bw: bool,
    gfni512: bool,
}

/// The conditions of `detectCPU` of the Go package, read on this CPU. Every field starts false, so a CPU
/// that stops the walk early leaves no table behind.
fn detect() -> Features {
    let mut cpu = Features::default();
    let (max, _, _, _) = cpu_id(LEAF_MAX, 0);
    if max < LEAF_FEATURES {
        return cpu;
    }
    // The vector registers of every table are the AVX ones, and XGETBV only runs where the operating
    // system advertises it with OSXSAVE.
    let (_, _, hints, _) = cpu_id(LEAF_HINTS, 0);
    let vector = HINT_AVX | HINT_OSXSAVE;
    if hints & vector != vector {
        return cpu;
    }
    let state = xcr0_low();
    if state & XCR_AVX != XCR_AVX {
        return cpu;
    }
    let (_, ebx, ecx, _) = cpu_id(LEAF_FEATURES, 0);
    cpu.avx2 = ebx & FEATURE_AVX2 != 0;
    if !cpu.avx2 {
        return cpu;
    }
    let gfni = ecx & FEATURE_GFNI != 0;
    cpu.gfni256 = gfni;
    // The two AVX-512 tables ask for their features of the CPU and for the register state of the
    // operating system. An operating system that enables that state lazily can leave the AVX-512 bits
    // of XCR0 out on a CPU that reports the instructions. The walk then leaves both tables out.
    let gate = FEATURE_512F | FEATURE_512BW | FEATURE_512VL | FEATURE_BMI1 | FEATURE_BMI2;
    if ebx & gate != gate {
        return cpu;
    }
    if state & (XCR_AVX | XCR_AVX512) != (XCR_AVX | XCR_AVX512) {
        return cpu;
    }
    cpu.avx512bw = true;
    cpu.gfni512 = gfni && ebx & FEATURE_512DQ != 0;
    cpu
}

/// The invariant this guards: the crate and the Go package put the same table at the head of their
/// order. Every one of the four gates of the tables agrees with the gate of the package.
#[test]
fn the_cpu_detection_of_the_crate_and_of_the_package_pick_the_same_table() {
    let cpu = detect();
    let want = chosen(&cpu);
    let got = X86Kernel::new().table_name();
    eprintln!(
        "the crate picks the {got} table on this CPU, where the conditions of galois_cpu_amd64.go pick \
         the {want} table: {cpu:?}",
    );
    assert_eq!(got, want, "the two reads of the CPU chose different tables");

    for table in Table::ALL {
        let gate = match table {
            Table::Gfni512 => cpu.gfni512,
            Table::Gfni256 => cpu.gfni256,
            Table::Avx512Bw => cpu.avx512bw,
            Table::Avx2 => cpu.avx2,
            Table::Auto => continue,
        };
        assert_eq!(
            table.ready(),
            gate,
            "{table:?}: the gate of the table is not the gate of the package"
        );
    }
}

/// The table the order of preference of the package puts at the head for these features. The answer is
/// the first table whose features the CPU has, and the portable kernel where the CPU has none of them.
fn chosen(cpu: &Features) -> &'static str {
    if cpu.gfni512 {
        "gfni512"
    } else if cpu.gfni256 {
        "gfni256"
    } else if cpu.avx512bw {
        "avx512bw"
    } else if cpu.avx2 {
        "avx2"
    } else {
        "table"
    }
}

/// CPUID with EAX set to `leaf` and ECX set to `sub`, which answers the four registers.
fn cpu_id(leaf: u32, sub: u32) -> (u32, u32, u32, u32) {
    // The instruction answers every leaf count it is given: a leaf above the largest the CPU reports
    // answers the highest one it knows, which the caller reads as such.
    // Older Rust versions declare CPUID unsafe, and newer versions declare it safe.
    #[allow(unused_unsafe)]
    // SAFETY: CPUID exists on every x86-64 CPU and only reads.
    let id = unsafe { std::arch::x86_64::__cpuid_count(leaf, sub) };
    (id.eax, id.ebx, id.ecx, id.edx)
}

/// The low half of XCR0, which lists the register state the operating system keeps across a task switch.
/// The caller runs this only where CPUID reported OSXSAVE, which is what makes XGETBV legal.
fn xcr0_low() -> u32 {
    let (eax, _edx): (u32, u32);
    // SAFETY: XGETBV reads the control register named in ECX into EAX and EDX. The caller proved that
    // the operating system allows XGETBV to run, by the OSXSAVE bit of leaf 1. XGETBV keeps the flags
    // and needs no stack.
    unsafe {
        std::arch::asm!(
            "xgetbv",
            in("ecx") 0u32,
            lateout("eax") eax,
            lateout("edx") _edx,
            options(nomem, nostack, preserves_flags),
        );
    }
    eax
}
