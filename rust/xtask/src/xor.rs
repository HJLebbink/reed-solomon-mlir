//! The XOR kernels: one adds a buffer into another, and one writes the XOR of two buffers into a third.
//! `kernels/mlir/xor-body.mlir` holds their loop.

use crate::kernels::{AVX2, AVX512BW, Kernel, NEON, Target, bound};

/// One form of the kernel.
struct XorForm {
    /// The part of the names of its kernels that names the form.
    name: &'static str,
    file: &'static str,
    params: &'static str,
    args: &'static [(&'static str, i32)],
    frame: i32,
    rust: Option<&'static str>,
}

static XOR_FORMS: [XorForm; 2] = [
    XorForm {
        name: "to",
        file: "xor-to.mlir",
        params: "(dst []byte, left []byte, right []byte)",
        args: &[
            ("dst_base", 0),
            ("left_base", 24),
            ("right_base", 48),
            ("dst_len", 8),
        ],
        frame: 72,
        rust: None,
    },
    XorForm {
        name: "into",
        file: "xor-into.mlir",
        params: "(dst []byte, src []byte)",
        args: &[("dst_base", 0), ("src_base", 24), ("dst_len", 8)],
        frame: 48,
        rust: Some("dst: *mut u8, src: *const u8, bytes: usize"),
    },
];

/// One target: the start of its names and the data vectors per pass.
struct XorFamily {
    target: &'static Target,
    prefix: &'static str,
    vectors: i32,
}

/// The widest registers of each architecture, and AVX2 for the x86 CPUs without AVX-512.
///
/// The counts of data vectors are the fastest of 1, 2, 4 and 8 at 4096 and at 87360 bytes, on an Intel Core i9-11900K
/// for x86 and on both cores of an NVIDIA GB10 for NEON. On AVX-512 the four counts lie within 2%, so the family
/// takes one vector. Its pass of 64 bytes is one block of a Leopard shard and leaves no tail.
static XOR_FAMILIES: [XorFamily; 3] = [
    XorFamily {
        target: &AVX512BW,
        prefix: "xorAvx512",
        vectors: 1,
    },
    XorFamily {
        target: &AVX2,
        prefix: "xorAvx2",
        vectors: 4,
    },
    XorFamily {
        target: &NEON,
        prefix: "xorNeon",
        vectors: 4,
    },
];

/// Both forms of every family.
pub(crate) fn xor_kernels() -> Vec<Kernel> {
    XOR_FAMILIES
        .iter()
        .flat_map(|f| XOR_FORMS.iter().map(|form| xor_kernel(f, form)))
        .collect()
}

fn xor_kernel(f: &'static XorFamily, form: &'static XorForm) -> Kernel {
    let width = f.target.width;
    let name = format!("{}_{}_{width}_u{}", f.prefix, form.name, f.vectors);
    let mut k = Kernel::new(f.target, name, f.vectors * width);
    k.aliases += &bound("U", f.vectors);
    k.files = vec!["access.mlir", "xor-body.mlir", form.file];
    k.params = form.params.to_string();
    k.args = form.args;
    k.frame = form.frame;
    k.rust = form.rust;
    k
}
