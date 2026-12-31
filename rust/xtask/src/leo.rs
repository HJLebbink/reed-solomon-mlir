//! The Leopard kernels: the butterflies and the multiplies of the radix-4 FFT of a Leopard codec.
//!
//! A family is a target and a field. The files of `kernels/mlir/` that start with `leo-` hold the kernels: one body
//! for two buffers, one for four, and one small file per form. `leo-shard.mlir` explains how a shard of each field
//! holds its elements.

use crate::kernels::{AVX2, GFNI256, GFNI512, Kernel, NEON, NEON_NOSHA3, Target, bound, index};

/// One form of the family.
struct LeoForm {
    /// The part of the names of its kernels that names the form.
    name: &'static str,
    /// The operation that the kernel does. The lists of both libraries are built by it.
    field: &'static str,
    /// The bits of an element of the field.
    bits: i32,
    /// The file that codes one step of the form.
    file: &'static str,
}

const fn form(name: &'static str, field: &'static str, bits: i32, file: &'static str) -> LeoForm {
    LeoForm {
        name,
        field,
        bits,
        file,
    }
}

impl LeoForm {
    /// Whether the form codes two layers of a transform on four buffers.
    fn four(&self) -> bool {
        self.file.contains("fft4")
    }
}

static LEO_FORMS: [LeoForm; 14] = [
    form("fftDIT2", "fft", 16, "leo-fft2.mlir"),
    form("ifftDIT2", "ifft", 16, "leo-ifft2.mlir"),
    form("mulgf16Xor", "mulXor", 16, "leo-muladd.mlir"),
    form("mulgf16", "mul", 16, "leo-mul.mlir"),
    form("fftDIT28", "fft", 8, "leo-fft2.mlir"),
    form("ifftDIT28", "ifft", 8, "leo-ifft2.mlir"),
    form("ifftDIT4", "ifft4", 16, "leo-ifft4.mlir"),
    form("ifftDIT4No12", "ifft4No12", 16, "leo-ifft4-no12.mlir"),
    form("fftDIT4", "fft4", 16, "leo-fft4.mlir"),
    form("fftDIT4No12", "fft4No12", 16, "leo-fft4-no12.mlir"),
    form("ifftDIT48", "ifft4", 8, "leo-ifft4.mlir"),
    form("ifftDIT48No12", "ifft4No12", 8, "leo-ifft4-no12.mlir"),
    form("fftDIT48", "fft4", 8, "leo-fft4.mlir"),
    form("fftDIT48No12", "fft4No12", 8, "leo-fft4-no12.mlir"),
];

/// The bytes of one side of a block of a GF(2^16) shard: the low or the high bytes of 32 elements.
const SIDE: i32 = 32;

/// The targets with Leopard kernels.
const LEO_TARGETS: [&Target; 5] = [&GFNI256, &GFNI512, &AVX2, &NEON, &NEON_NOSHA3];

/// The Leopard kernels of every target.
pub(crate) fn leo_kernels() -> Vec<Kernel> {
    let mut all = Vec::new();
    for bits in [16, 8] {
        for t in LEO_TARGETS {
            all.extend(leo_set(t, bits).into_iter().map(|(_, kernel)| kernel));
        }
    }
    all
}

/// The kernels of the target `t` for the field of `bits` bits, each behind its operation.
///
/// On GF(2^16), only the 512-bit target has the butterflies of four buffers. On 256-bit registers and on NEON, they
/// were 6 to 13% slower than those of two buffers on shards of 4096 bytes, on an Intel Core i9-11900K and on an NVIDIA
/// GB10.
pub(crate) fn leo_set(t: &Target, bits: i32) -> Vec<(&'static str, Kernel)> {
    let Some(t) = LEO_TARGETS.into_iter().find(|of| of.name == t.name) else {
        return Vec::new();
    };
    let forms = LEO_FORMS.iter().filter(|f| f.bits == bits);
    let runs = |f: &&LeoForm| !f.four() || bits == 8 || t.name == GFNI512.name;
    forms
        .filter(runs)
        .map(|f| (f.field, leo_kernel(t, f)))
        .collect()
}

/// The kernel of the form `f` on the target `t`.
fn leo_kernel(t: &'static Target, f: &'static LeoForm) -> Kernel {
    let width = t.width;
    // A pass codes at least one block of 64 bytes of a shard. One step of the loop over U reads two data vectors.
    let steps = (SIDE / width).max(1);
    let name = format!(
        "leo{}_{}_{width}_u{steps}",
        t.prefix.trim_start_matches("mul"),
        f.name
    );
    let mut k = Kernel::new(t, name, 2 * steps * width);

    // The layout of a shard, as leo-shard.mlir explains it.
    let split = f.bits == 16;
    let side = if split { width.min(SIDE) } else { width };
    let gap = if split { SIDE } else { width };
    let stride = if split && width < SIDE {
        width
    } else {
        2 * width
    };
    let sides = width / side;
    let tables = tables(t, f.bits);
    k.aliases += &format!(
        "!side = vector<{side} x i8>\n!sides = vector<{sides} x {side} x i8>\n\
         !coef = vector<{tables} x {width} x i8>\n!pairs = vector<{} x 2 x {width} x i8>\n",
        (tables / 2).max(1)
    );
    k.aliases += &index("gap", gap);
    k.aliases += &index("stride", stride);
    k.aliases += &index("words", words(t, f.bits));
    for (name, value) in [("S", sides), ("T", tables), ("U", steps)] {
        k.aliases += &bound(name, value);
    }

    k.files = vec!["access.mlir", "leo-shard.mlir"];
    k.files.extend(t.multiply_files());
    k.files.extend(match (t.affine(), split) {
        (true, true) => ["leo-gfni.mlir", "leo-gfni16.mlir"],
        (true, false) => ["leo-gfni.mlir", "leo-gfni8.mlir"],
        (false, true) => ["leo-nibble.mlir", "leo-nibble16.mlir"],
        (false, false) => ["leo-nibble.mlir", "leo-nibble8.mlir"],
    });
    if f.four() {
        k.files.push("leo-body4.mlir");
        // One Go type serves every target, so it holds the widest constants: eight tables of 16 bytes each.
        k.params = "(shards [][]byte, n int, consts *[3 * 16]uint64)".to_string();
        // The four buffers are a list of slice headers, so the arguments fit the registers of both conventions.
        k.args = &[("shards_base", 0), ("consts", 32), ("n", 24)];
        k.frame = 40;
        k.rust = Some("buffers: *const [*mut u8; 3], constants: *const u64, bytes: usize");
    } else {
        k.files.push("leo-body.mlir");
        k.params = "(x []byte, y []byte, table []uint64)".to_string();
        k.args = &[("x_base", 0), ("y_base", 24), ("table", 48), ("x_len", 8)];
        k.frame = 72;
        k.rust = Some("x: *mut u8, y: *mut u8, constant: *const u64, bytes: usize");
    }
    k.files.push(f.file);
    k
}

/// The count of data vectors that hold the tables of one constant.
fn tables(t: &Target, bits: i32) -> i32 {
    match (t.affine(), bits) {
        (true, 16) => 4,
        (true, _) => 1,
        (false, 16) => 8,
        (false, _) => 2,
    }
}

/// The 64-bit words of the tables of one constant in memory. A table of 16 products is two words.
fn words(t: &Target, bits: i32) -> i32 {
    tables(t, bits) * if t.affine() { 1 } else { 2 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the AVX-512 set of GF(2^16) runs the forms of four buffers. Every set of GF(2^8) runs them.
    #[test]
    fn every_target_has_the_forms_that_the_package_runs() {
        let names: Vec<String> = leo_kernels().into_iter().map(|k| k.name).collect();
        for (start, count) in [
            ("leoGFNI_", 14),
            ("leoGFNI256_", 10),
            ("leoAvx2_", 10),
            ("leoNeon_", 10),
            ("leoNeonNoSHA3_", 10),
        ] {
            let of_target = names.iter().filter(|n| n.starts_with(start));
            assert_eq!(of_target.count(), count, "{start}");
        }
        assert!(names.contains(&"leoGFNI_fftDIT4No12_64_u1".to_string()));
        assert!(!names.contains(&"leoAvx2_fftDIT4_32_u1".to_string()));
    }
}
