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
    /// The bits of an element of the field.
    bits: i32,
    /// The file that codes one step of the form.
    file: &'static str,
}

const fn form(name: &'static str, bits: i32, file: &'static str) -> LeoForm {
    LeoForm { name, bits, file }
}

impl LeoForm {
    /// Whether the form codes two layers of a transform on four buffers.
    fn four(&self) -> bool {
        self.file.contains("fft4")
    }
}

static LEO_FORMS: [LeoForm; 14] = [
    form("fftDIT2", 16, "leo-fft2.mlir"),
    form("ifftDIT2", 16, "leo-ifft2.mlir"),
    form("mulgf16Xor", 16, "leo-muladd.mlir"),
    form("mulgf16", 16, "leo-mul.mlir"),
    form("fftDIT28", 8, "leo-fft2.mlir"),
    form("ifftDIT28", 8, "leo-ifft2.mlir"),
    form("ifftDIT4", 16, "leo-ifft4.mlir"),
    form("ifftDIT4No12", 16, "leo-ifft4-no12.mlir"),
    form("fftDIT4", 16, "leo-fft4.mlir"),
    form("fftDIT4No12", 16, "leo-fft4-no12.mlir"),
    form("ifftDIT48", 8, "leo-ifft4.mlir"),
    form("ifftDIT48No12", 8, "leo-ifft4-no12.mlir"),
    form("fftDIT48", 8, "leo-fft4.mlir"),
    form("fftDIT48No12", 8, "leo-fft4-no12.mlir"),
];

/// The bytes of one side of a block of a GF(2^16) shard: the low or the high bytes of 32 elements.
const SIDE: i32 = 32;

/// The Leopard kernels of every target. On GF(2^16), only the AVX-512 set of the package runs forms of four buffers.
pub(crate) fn leo_kernels() -> Vec<Kernel> {
    let mut all = Vec::new();
    for bits in [16, 8] {
        for t in [&GFNI256, &GFNI512, &AVX2, &NEON, &NEON_NOSHA3] {
            let forms = LEO_FORMS.iter().filter(|f| f.bits == bits);
            let runs = |f: &&LeoForm| !f.four() || bits == 8 || t.name == GFNI512.name;
            all.extend(forms.filter(runs).map(|f| leo_kernel(t, f)));
        }
    }
    all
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
    let slice = if t.arm() { 8 } else { 24 };
    if f.four() {
        k.files.push("leo-body4.mlir");
        k.params = format!(
            "(shards [][]byte, n int, consts *{})",
            constants_type(t, f.bits)
        );
        // The four buffers are a list of slice headers, so the arguments fit the registers of both conventions.
        k.args = &[("shards_base", 0), ("consts", 32), ("n", 24)];
        k.frame = 40;
        k.rust = Some("buffers: *const [*mut u8; 3], constants: *const u64, bytes: usize");
    } else {
        k.files.push("leo-body.mlir");
        k.params = format!("(x []byte, y []byte, table {})", constant_type(t, f.bits));
        k.args = &[("x_base", 0), ("y_base", 24), ("table", 48), ("x_len", 8)];
        k.frame = 48 + slice;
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

/// The Go type of the constant of a kernel of two buffers.
fn constant_type(t: &Target, bits: i32) -> String {
    match t.arm() {
        true => format!("*[{} * 16]byte", tables(t, bits)),
        false => "[]uint64".to_string(),
    }
}

/// The Go type of the three constants of a kernel of four buffers. The kernels of one architecture and field share
/// the type, so it holds the widest constants of them, which are those of a target without GFNI.
fn constants_type(t: &Target, bits: i32) -> String {
    let tables = if bits == 16 { 8 } else { 2 };
    match t.arm() {
        true => format!("[3 * {tables} * 16]byte"),
        false => format!("[3 * {}]uint64", 2 * tables),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One set of kernels of an architecture and field names one Go type for the constants of a kernel, so the type
    /// must hold the widest constant of the set.
    #[test]
    fn the_type_of_three_constants_holds_the_widest_ones() {
        let count = |text: String| {
            let factors = text.trim_start_matches('[').split(']').next().unwrap();
            let factors = factors.split(" * ").map(|n| n.parse::<i32>().unwrap());
            factors.product::<i32>()
        };
        for bits in [8, 16] {
            for t in [&GFNI256, &GFNI512, &AVX2, &NEON] {
                let bytes = count(constants_type(t, bits)) * if t.arm() { 1 } else { 8 };
                assert!(bytes >= 3 * 8 * words(t, bits), "{} {bits}", t.name);
            }
            assert_eq!(count(constants_type(&AVX2, bits)), 3 * words(&AVX2, bits));
        }
    }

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
