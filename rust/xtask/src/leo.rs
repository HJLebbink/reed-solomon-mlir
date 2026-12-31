//! The Leopard kernels: the layers of the transforms of a Leopard codec, and its multiplies.
//!
//! The files of `kernels/mlir/` that start with `leo-` hold them. `leo-unit.mlir` explains how a shard of each field holds
//! its elements.

use crate::kernels::{AVX2, GFNI256, GFNI512, Kernel, NEON_NOSHA3, Target, bound, index};

/// The bytes of a shard that a pass codes.
const UNIT: i32 = 64;

/// The targets with Leopard kernels. The other targets of a CPU leave this work to them.
const LEO_TARGETS: [&Target; 4] = [&GFNI512, &GFNI256, &AVX2, &NEON_NOSHA3];

/// The Leopard kernels of every target.
pub(crate) fn leo_kernels() -> Vec<Kernel> {
    let sets = LEO_TARGETS.map(|t| [16, 8].map(|bits| leo_set(t, bits)));
    sets.into_iter().flatten().flatten().flatten().collect()
}

/// The kernels of the target `t` for the field of `bits` bits, as the lists of `leoKernels` in `leopard_kernel.go`: the
/// layers of a transform, the layers for a block with zeros, and the multiplies. A list without kernels is empty.
pub(crate) fn leo_set(t: &Target, bits: i32) -> [Vec<Kernel>; 3] {
    let Some(t) = LEO_TARGETS.into_iter().find(|of| of.name == t.name) else {
        return Default::default();
    };
    let layers = [
        ("ifft4", 4, &["leo-ifft.mlir", "leo-ifft4.mlir"]),
        ("fft4", 4, &["leo-fft.mlir", "leo-fft4.mlir"]),
        ("ifft4Add", 4, &["leo-ifft.mlir", "leo-ifft4.mlir"]),
        ("ifft2", 2, &["leo-ifft.mlir", "leo-one.mlir"]),
        ("fft2", 2, &["leo-fft.mlir", "leo-one.mlir"]),
    ];
    let zeros = [
        ("ifft4Zero", 4, &["leo-ifft.mlir", "leo-ifft4.mlir"]),
        ("fft4Zero", 4, &["leo-fft.mlir", "leo-fft4.mlir"]),
    ];
    let layer = |(form, group, files): (&str, i32, &[&'static str; 2])| {
        let mut k = leo_kernel(t, bits, form);
        k.aliases += &(format!("!group = vector<{group} x {UNIT} x i8>\n") + &bound("G", group));
        k.files.extend(files);
        k.files.push("leo-layers.mlir");
        k.params = "(dst, src [][]byte, stride, n int, consts []uint64)".to_string();
        // The buffers are lists of slice headers, so the arguments fit the registers of both conventions.
        k.args = &[
            ("dst_base", 0),
            ("src_base", 24),
            ("stride", 48),
            ("n", 56),
            ("consts_base", 64),
        ];
        k.frame = 88;
        k.rust = Some(
            "to: *const crate::machine::SliceHeader, from: *const crate::machine::SliceHeader, stride: usize, \
             bytes: usize, constants: *const u64",
        );
        k
    };
    let multiply = |form| {
        let mut k = leo_kernel(t, bits, form);
        k.files.push("leo-mul.mlir");
        k.params = "(matrix []uint64, in []byte, out []byte, n int)".to_string();
        k.args = &[
            ("matrix_base", 0),
            ("in_base", 24),
            ("out_base", 48),
            ("n", 72),
        ];
        k.frame = 80;
        k.rust = Some("constant: *const u64, input: *const u8, output: *mut u8, bytes: usize");
        k
    };
    [
        layers.map(layer).into(),
        // With GFNI, a multiply costs too little for a kernel that saves some.
        if t.affine() {
            Vec::new()
        } else {
            zeros.map(layer).into()
        },
        // In GF(2^8), the 1x1 kernels of the matrix codec multiply.
        if bits == 8 {
            Vec::new()
        } else {
            ["mul", "mulAdd"].map(multiply).into()
        },
    ]
}

/// The kernel of a form without its body and its arguments.
fn leo_kernel(t: &'static Target, bits: i32, form: &str) -> Kernel {
    let width = t.width;
    let mut k = Kernel::new(t, format!("leo{bits}{}_{form}", t.go_name), UNIT);

    // A constant has one part for each pair of a byte of the input and a byte of the output. A part is one bit matrix, or
    // two tables of 16 products. A constant of GF(2^8) holds each table twice, because the 1x1 kernels of the matrix codec
    // read it that way.
    let parts = (bits / 8) * (bits / 8);
    let tables = if t.affine() { parts } else { 2 * parts };
    let step = if bits == 8 { 32 } else { 16 };
    let words = if t.affine() { parts } else { tables * step / 8 };
    let rows = UNIT / width;
    k.aliases += &format!(
        "!unit = vector<{UNIT} x i8>\n!rows = vector<{rows} x {width} x i8>\n\
         !coef = vector<{tables} x {width} x i8>\n!pairs = vector<{parts} x 2 x {width} x i8>\n\
         #add = {}\n#first = {}\n",
        form.ends_with("Add"),
        !form.ends_with("Zero"),
    );
    for (name, value) in [
        ("halfrows", rows / 2),
        ("words", words),
        ("tablestep", step),
    ] {
        k.aliases += &index(name, value);
    }
    for (name, value) in [("T", tables), ("P", rows), ("H", rows / 2)] {
        k.aliases += &bound(name, value);
    }

    k.files = vec!["leo-unit.mlir"];
    k.files.extend(t.multiply_files());
    k.files.extend(match (width == UNIT, t.affine(), bits) {
        (true, _, 16) => &["leo-gfni.mlir", "leo-gfni16-wide.mlir"],
        (_, true, 16) => &["leo-gfni.mlir", "leo-gf16.mlir"],
        (_, true, _) => &["leo-gfni.mlir", "leo-gf8.mlir"],
        (_, _, 16) => &["leo-nibble.mlir", "leo-gf16.mlir"],
        _ => &["leo-nibble.mlir", "leo-gf8.mlir"],
    });
    // With -O3, LLVM repeats the loop over the groups for every case of the byte count.
    k.opt = &["-O2", "-unroll-runtime=false"];
    k
}
