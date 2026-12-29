//! The binary XOR family holds two loops: the loop that adds one buffer into another, and the loop
//! that writes the binary XOR of two buffers into a third. The two loops are written from the MLIR
//! body `xor-body.mlir`, with the steps that every other kernel of this tool shares.
//!
//! A codec needs the binary XOR of two buffers in four places. The transforms of GF(2^16) merge a
//! difference into a shard. The transforms of GF(2^8) run the XOR of a butterfly layer, and the
//! layer that writes the XOR of two buffers into a third one. The update of a shard turns the old
//! version of a block into the difference of the two versions. Each of these loops runs over a whole
//! shard, at the width of a machine word or of one byte. The widest buffers of a block are those of
//! a shard.
//!
//! Two forms share the body, and the two lines that name the source of each load pick which one a
//! kernel is. The form that adds a buffer into what it writes reads the destination as one of its
//! two sources, so one call hands the kernel two buffers. The form that writes into a third buffer
//! reads neither of the two buffers it writes, so its call hands the kernel three. Both forms write
//! whole groups of G bytes and leave the bytes a call holds below the last group to the caller, as
//! the other families of this tool do.
//!
//! The lower command writes these kernels with the steps of the other kernels. The two x86 targets
//! go into `galois_xor_amd64.s` and its Go file beside that file, and the NEON target goes into
//! `galois_xor_arm64.s` and its Go file beside that one. The file of the target of a family holds
//! the two hooks that the body names, so the loads and the stores of a data vector are written
//! there. No family of this one therefore needs a hook file of its own.

use crate::kernels::{Kernel, KernelFamily, Target, AVX2, AVX512BW, NEON};
use crate::lower::replace_after;

/// The start of the names of the generated files of the XOR family, one pair per architecture.
pub(crate) const XOR_STEM: &str = "galois_xor";

/// The body the kernels of the family share. The file of the target supplies the two accesses of a
/// data vector that the body calls.
pub(crate) const XOR_BODY_FILE: &str = "xor-body.mlir";

/// Starts the comment that names a line of the XOR body the lower command rewrites.
pub(crate) const XOR_MARKER: &str = "// xor:";

/// The Go arguments of a kernel of the form that writes into a third buffer. The list is in the
/// order of the registers of the target, and each entry carries the offset in the argument frame
/// where the compiler left that argument. A slice takes three words of that frame: the pointer, the
/// length and the capacity. The pointer of a buffer therefore stands 24 bytes above the pointer of
/// the buffer before it. The glue reads the byte count of a call from the word beside the pointer of
/// the buffer the kernel writes. Every buffer of a call of the family has one length, so that length
/// is the count of bytes that every load of the kernel reaches.
const XOR_ARGS_TO: &[(&str, i32)] = &[
    ("dst_base", 0),
    ("left_base", 24),
    ("right_base", 48),
    ("dst_len", 8),
];

/// The Go arguments of a kernel of the form that adds a buffer into what it writes: the destination,
/// the source beside it, and the length of the destination.
const XOR_ARGS_INTO: &[(&str, i32)] = &[("dst_base", 0), ("src_base", 24), ("dst_len", 8)];

/// One form of the family. The fields carry:
///
/// - The part of a kernel name that names the form.
/// - The two pointers of the body that the loads of the form read.
/// - The parameters those pointers give the kernel function.
/// - The arguments the glue loads.
/// - The parameters of the Rust declaration, in the order of the registers, or `None` for a form that the
///   Rust crate does not call.
/// - The two sentences of the comment that say what the form writes.
pub(crate) struct XorForm {
    pub name: &'static str,
    pub sources: [&'static str; 2],
    pub params: &'static str,
    pub decl: &'static str,
    pub args: &'static [(&'static str, i32)],
    pub rust: Option<&'static str>,
    /// The size of the argument frame Go builds for the declaration. The `TEXT` line of the glue has
    /// to repeat that size: 24 bytes for every slice, whether or not the glue reads the word of the
    /// capacity of that slice.
    pub frame: i32,
    /// Says what the form computes, after the name of one of its kernels.
    pub lead: &'static str,
    /// Says which of the buffers a call hands the kernel are left alone.
    pub aside: &'static str,
}

/// The forms of the family. The parameters of a form name the buffers in the order the glue loads them,
/// and the last of them is always the byte count of the call.
static XOR_FORMS: &[&XorForm] = &[
    &XorForm {
        name: "to",
        sources: ["%y", "%z"],
        params: "%x: !p, %y: !p, %z: !p, %n: index",
        decl: "(dst []byte, left []byte, right []byte)",
        args: XOR_ARGS_TO,
        rust: None,
        frame: 3 * 24,
        lead: "writes the binary XOR of the two buffers it is given second and third over the bytes of \
               the buffer it is given first",
        aside: "Neither source is written.",
    },
    &XorForm {
        name: "into",
        sources: ["%x", "%y"],
        params: "%x: !p, %y: !p, %n: index",
        decl: "(dst []byte, src []byte)",
        args: XOR_ARGS_INTO,
        rust: Some("dst: *mut u8, src: *const u8, bytes: usize"),
        frame: 2 * 24,
        lead: "adds the buffer it is given second into the buffer it is given first, which is one of \
               the two buffers its loads read",
        aside: "The second buffer is left as the caller filled it.",
    },
];

/// The family and the form a kernel of the family is.
pub(crate) struct XorKernel {
    pub fam: &'static XorFamily,
    pub form: &'static XorForm,
}

/// One target of the family. The fields carry:
///
/// - The target.
/// - The prefix of the names of the kernels of the target.
/// - The words the comments of those kernels use for the registers they write on.
/// - The settings of the U knob that the command writes.
pub(crate) struct XorFamily {
    pub t: &'static Target,
    pub prefix: &'static str,
    pub phrase: &'static str,
    pub vectors: &'static [i32],
}

/// The targets the kernels of the family are written for. A binary XOR needs no multiply and no
/// table, so the widest target of an architecture is the one its family is written on. The x86
/// family takes AVX-512 without GFNI, because the widest XOR of x86 is one instruction of the
/// AVX-512 foundation. The arm64 family takes the 128-bit registers of Advanced SIMD, which is the
/// vector base of every arm64 CPU this package runs on. The setting of the U knob of a family is the
/// one that measured fastest on the machines of the target. The comment beside the setting names the
/// setting, the sizes and the cores the setting was timed at.
pub(crate) static XOR_FAMILIES: &[&XorFamily] = &[
    &XorFamily {
        t: &AVX512BW,
        prefix: "xorAvx512",
        phrase: "on the 512-bit registers of AVX-512",
        // The setting of the U knob that ran fastest on core 2 of an Intel Core
        // i9-11900K, at 4096 and at 87360 bytes. The setting is one data vector, so one iteration of
        // the block loop covers 64 bytes. That count is the unit of a shard of both Leopard codecs,
        // which leaves no byte of a chunk of a shard to the loop of xor_kernel.go. The medians of
        // five runs of the form that adds a buffer into what it writes were 163841 MB/s at 4096
        // bytes and 78546 at 87360. The medians of the form that writes into a third buffer were
        // 158749 and 55113. The eight-byte loop of this package gave 16580 and 17266. No setting of
        // the knob lost more than 1.9 percent of any other at either size, because the loop already
        // reads and writes a register of the width per instruction. The family therefore keeps the
        // narrowest iteration, the one that hands no tail to the loop.
        vectors: &[1],
    },
    &XorFamily {
        t: &AVX2,
        prefix: "xorAvx2",
        phrase: "on the 256-bit registers of AVX2",
        // The setting of the U knob that ran fastest on core 2 of an Intel Core
        // i9-11900K. The medians come from five runs at the same two sizes, taken beside the AVX-512
        // family above. The setting is four data vectors, so one iteration of the block loop covers
        // 128 bytes. The medians of the form that adds a buffer into what it writes were 102986 MB/s
        // at 4096 bytes and 71867 at 87360. The medians of the form that writes into a third buffer
        // were 101099 and 58288. The eight-byte loop of this package gave 16553 and 17376. One vector
        // lost 7.11 percent of the widest setting at 4096 bytes of the first form. Four vectors lost
        // 0.76 percent of the widest setting at the same size of either form. Eight vectors lost
        // 1.31 percent of the widest setting at 87360 bytes of the first form. The family therefore
        // keeps the middle of the four.
        vectors: &[4],
    },
    &XorFamily {
        t: &NEON,
        prefix: "xorNeon",
        phrase: "on the 128-bit registers of Advanced SIMD",
        // The setting of the U knob that ran fastest on both cores of the GB10 at 4096 and at 87360
        // bytes. The setting is four data vectors, so one iteration of the block loop covers 64
        // bytes. That count is the unit of a shard of both Leopard codecs, and it leaves no byte of
        // a chunk of a shard to the loop of xor_kernel.go. Core 2 (the Cortex-A725) decides the
        // choice, because there the unroll is what carries the call. The medians of five runs of the
        // form that adds a buffer into what it writes give the four settings at 4096 bytes. One
        // vector gave 34379 MB/s, two gave 37354, four gave 40254 and eight gave 40200. The medians
        // of the form that writes into a third buffer were 31320, 34313, 37737 and 38630 at the same
        // size. Four vectors gave 17 and 20 percent more than one vector. On core 8 (the
        // Cortex-X925) the four settings of either form came within 1.3 percent of the widest of
        // them at either size. Four vectors lost the least of the four settings wherever a call
        // landed: 2.3 percent at 4096 bytes on core 2. Eight vectors lost 2.4 percent at 87360 bytes
        // on the same core. The eight-byte loop of this package gave 10207 and 10604 MB/s on core 2
        // and 18829 and 19015 on core 8.
        vectors: &[4],
    },
];

/// The kernels of one family: both forms of every setting of its U knob.
pub(crate) fn xor_kernels_of(f: &'static XorFamily) -> Vec<Kernel> {
    let mut out = Vec::new();
    for form in XOR_FORMS {
        for &vectors in f.vectors {
            out.push(xor_kernel(f, form, vectors));
        }
    }
    out
}

/// Builds the kernel of the family `f`, the form `form`, and `vectors` data vectors of the target
/// per group. The body, the arguments and the name come from the family. The target and the setting
/// of the U knob set the bytes of one group.
pub(crate) fn xor_kernel(f: &'static XorFamily, form: &'static XorForm, vectors: i32) -> Kernel {
    let mut k = Kernel::blank(
        f.t,
        0,
        0,
        vectors,
        false,
        format!("{}_{}_{}_u{}", f.prefix, form.name, f.t.width, vectors),
    );
    k.family = KernelFamily::Xor(XorKernel { fam: f, form });
    k.args = Some(form.args);
    let doc = xor_doc_text(&k);
    k.declare_xor(form, doc);
    k
}

/// The comment of the Go declaration of the glue of `k` as one paragraph. The form, the bytes of a
/// group and the width of the target all come from the kernel, so one text covers every kernel of the
/// family.
fn xor_doc_text(k: &Kernel) -> String {
    let xor = k.xor().expect("a kernel of the XOR family names its form");
    format!(
        "{} {}. The kernel writes {} bytes at a time, {}. One iteration of the block loop reads {} \
         bytes of each source of the call and writes that count into the destination. {} A kernel \
         writes whole groups of {} bytes, so the bytes a call leaves below one group, from \
         n>>{}<<{} on, are left as they were.",
        k.name,
        xor.form.lead,
        k.bytes(),
        xor.fam.phrase,
        k.bytes(),
        xor.form.aside,
        k.bytes(),
        k.shift(),
        k.shift(),
    )
}

/// Returns the code of a marked line of the XOR body, as `k` wants it. The line keeps its own text,
/// and only the number or the name the marker stands for goes in. The body therefore stays the one
/// place that writes its loop and its constants.
pub(crate) fn xor_marked(k: &Kernel, code: &str, mark: &str) -> Result<String, String> {
    let xor = k
        .xor()
        .ok_or_else(|| format!("{}: no XOR family", k.name))?;
    let f = xor.form;
    let constant = |value: i32| replace_after(code, "arith.constant ", value);
    match mark {
        "name" => {
            let line = crate::lower::replace_name(code, &k.name)?;
            replace_params(&line, f.params)
        }
        "vec" => Ok(format!("!vec = vector<{} x i8>", k.target.width)),
        "cG" => constant(k.bytes()),
        "cW" => constant(k.target.width),
        "forU" => replace_after(code, " to ", k.vectors),
        "srcA" => replace_operand(code, "func.call @loadv(", f.sources[0]),
        "srcB" => replace_operand(code, "func.call @loadv(", f.sources[1]),
        _ => Err(format!(
            "{}: the marker xor:{mark:?} names no knob of the XOR family",
            k.name
        )),
    }
}

/// Returns the line with the parameters of its first function, between the parentheses, set to
/// `params`. A form of the family names the buffers and the length that its kernel is entered with
/// in those parameters.
fn replace_params(line: &str, params: &str) -> Result<String, String> {
    let open = line
        .find('(')
        .ok_or_else(|| format!("no parameter list in {line:?}"))?;
    let close = open
        + line[open..]
            .find(')')
            .ok_or_else(|| format!("the parameter list of {line:?} reaches no close"))?;
    Ok(format!("{}{params}{}", &line[..open + 1], &line[close..]))
}

/// Returns the line with the name that follows `anchor` set to `name`. That is how a form of the
/// family says which buffer one of its two loads reads. The anchor ends at the percent of the name,
/// so a line whose access changed fails the run instead of lowering a kernel that reads another
/// buffer.
fn replace_operand(line: &str, anchor: &str, name: &str) -> Result<String, String> {
    let at = line
        .find(anchor)
        .ok_or_else(|| format!("no {anchor:?} in {line:?}"))?;
    let start = at + anchor.len();
    let end = start
        + line[start..]
            .bytes()
            .take_while(|c| *c == b'%' || c.is_ascii_alphanumeric() || *c == b'_')
            .count();
    if end == start {
        return Err(format!("no name after {anchor:?} in {line:?}"));
    }
    Ok(format!("{}{name}{}", &line[..start], &line[end..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{arg_size, glue};
    use crate::lower::{substitute, tool_dir, Lowering};
    use std::path::Path;

    /// Checks the name, the declaration and the bytes of a group of every kernel the family writes,
    /// both forms of every setting of every family.
    #[test]
    fn kernel_names_name_the_target_the_form_and_the_unroll() {
        let mut names: Vec<String> = Vec::new();
        for f in XOR_FAMILIES {
            for form in XOR_FORMS {
                for &vectors in f.vectors {
                    let k = xor_kernel(f, form, vectors);
                    names.push(k.name.clone());
                    assert_eq!(
                        k.name,
                        format!("{}_{}_{}_u{}", f.prefix, form.name, f.t.width, vectors)
                    );
                    assert_eq!(k.sig, format!("{}{}", k.name, form.decl), "{}", k.name);
                    assert_eq!(k.bytes(), vectors * f.t.width, "{}", k.name);
                    assert_eq!(1i32 << k.shift(), k.bytes(), "{}", k.name);
                    assert_eq!(k.args, Some(form.args), "{}", k.name);
                }
            }
        }
        let mut seen = names.clone();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), names.len(), "two kernels share a name");
    }

    /// Checks that the arguments of a form name the buffers of its declaration at the offsets the
    /// compiler leaves them. The test also checks that the frame the glue declares covers every
    /// argument the glue reads.
    #[test]
    fn the_arguments_of_a_form_are_those_of_its_declaration() {
        for f in XOR_FAMILIES {
            for form in XOR_FORMS {
                for &vectors in f.vectors {
                    let k = xor_kernel(f, form, vectors);
                    let body = glue(f.t, &k, 0);
                    for (name, off) in form.args {
                        assert!(
                            body.contains(&format!("{name}+{off}(FP)")),
                            "the glue of {} holds no {name}+{off}(FP):\n{body}",
                            k.name
                        );
                    }
                    // The frame the `TEXT` line declares is the one the Go declaration of the form
                    // builds. The frame holds 24 bytes for every buffer of the call, whether or not
                    // the glue reads the word of the capacity of that buffer. One length argument
                    // stands below the last pointer.
                    let buffers = form.args.len() as i32 - 1;
                    assert_eq!(arg_size(&k), buffers * 24, "{}", k.name);
                    assert_eq!(arg_size(&k), form.frame, "{}", k.name);
                }
            }
        }
    }

    /// Covers every marked line of the body with every kernel of the family. A knob the family does
    /// not carry shows up here as an error of the lowering.
    #[test]
    fn markers_of_the_body_name_a_knob() {
        let dir = mlir_dir();
        let text = read(&dir.join(XOR_BODY_FILE));
        let marked = crate::tools::split_lines(&text)
            .iter()
            .filter(|line| !line.trim_start().starts_with("//") && line.contains(XOR_MARKER))
            .count();
        assert!(marked > 0, "the body of the family holds no marker");
        for f in XOR_FAMILIES {
            for form in XOR_FORMS {
                for &vectors in f.vectors {
                    let k = xor_kernel(f, form, vectors);
                    let got = substitute(&k.name, &k, &text)
                        .unwrap_or_else(|e| panic!("{}: {e}", k.name));
                    assert!(
                        got.contains(&format!("func.func @{}({}", k.name, form.params)),
                        "{}: the name marker left no function of that name and those parameters",
                        k.name
                    );
                    assert!(
                        !got.contains("%z") || form.name == "to",
                        "{}: the body of the form that writes into what it reads still names a third \
                         buffer",
                        k.name
                    );
                }
            }
        }
    }

    /// The body of the form that adds a buffer into what it writes reads the destination as one of
    /// its two sources. The body of the form that writes into a third buffer reads neither source it
    /// writes.
    #[test]
    fn a_form_names_its_own_two_sources() {
        let f = XOR_FAMILIES[1];
        let to = xor_kernel(f, XOR_FORMS[0], 2);
        let into = xor_kernel(f, XOR_FORMS[1], 2);
        let body = "      %va = func.call @loadv(%y, %o) : (!p, index) -> !vec";
        assert_eq!(
            xor_marked(&to, body, "srcB").unwrap(),
            "      %va = func.call @loadv(%z, %o) : (!p, index) -> !vec"
        );
        assert_eq!(
            xor_marked(&into, body, "srcA").unwrap(),
            "      %va = func.call @loadv(%x, %o) : (!p, index) -> !vec"
        );
        assert_eq!(
            xor_marked(&into, body, "srcB").unwrap(),
            "      %va = func.call @loadv(%y, %o) : (!p, index) -> !vec"
        );
    }

    /// The knobs of the family go into the lines of the body that name them.
    #[test]
    fn xor_marked_writes_the_knobs_of_the_kernel() {
        let k = xor_kernel(XOR_FAMILIES[0], XOR_FORMS[0], 4);
        assert_eq!(
            xor_marked(&k, "  %cG = arith.constant 32 : index", "cG").unwrap(),
            "  %cG = arith.constant 256 : index"
        );
        assert_eq!(
            xor_marked(&k, "  %cW = arith.constant 32 : index", "cW").unwrap(),
            "  %cW = arith.constant 64 : index"
        );
        assert_eq!(
            xor_marked(&k, "  affine.for %u = 0 to 1 {", "forU").unwrap(),
            "  affine.for %u = 0 to 4 {"
        );
        assert_eq!(
            xor_marked(&k, "!vec = vector<32 x i8>", "vec").unwrap(),
            "!vec = vector<64 x i8>"
        );
    }

    /// The marker of a knob the family does not have fails the run instead of lowering a kernel with
    /// the line of the body still in it.
    #[test]
    fn xor_marked_fails_an_unknown_marker() {
        let k = xor_kernel(XOR_FAMILIES[0], XOR_FORMS[0], 1);
        let err = xor_marked(&k, "  %x = arith.constant 0 : index", "cZ")
            .expect_err("an unknown marker passed");
        assert!(err.contains("names no knob"), "{err}");
    }

    /// The comment of a kernel names what its form writes, the bytes of one iteration, the registers
    /// of its target and the bytes a call leaves below its last group.
    #[test]
    fn doc_names_the_form_the_bytes_of_a_group_and_the_tail() {
        let k = xor_kernel(XOR_FAMILIES[0], XOR_FORMS[1], 4);
        let text = k.doc.join(" ");
        assert!(
            text.contains("adds the buffer it is given second"),
            "{text}"
        );
        assert!(text.contains("256 bytes at a time"), "{text}");
        assert!(text.contains("512-bit registers of AVX-512"), "{text}");
        assert!(text.contains("from n>>8<<8 on"), "{text}");
        let k = xor_kernel(XOR_FAMILIES[2], XOR_FORMS[0], 2);
        let text = k.doc.join(" ");
        assert!(
            text.contains("writes the binary XOR of the two buffers"),
            "{text}"
        );
        assert!(
            text.contains("128-bit registers of Advanced SIMD"),
            "{text}"
        );
        assert!(text.contains("from n>>5<<5 on"), "{text}");
    }

    /// Checks the MLIR of one kernel of each family for the constants the generator wrote into the
    /// marked lines. A knob that the family should not carry shows up in the body here.
    #[test]
    fn kernel_text_holds_the_constants_of_the_family() {
        for f in XOR_FAMILIES {
            for form in XOR_FORMS {
                for &vectors in f.vectors {
                    let k = xor_kernel(f, form, vectors);
                    let text = Lowering::kernel_text_of(&k)
                        .expect("the sources of the family are readable");
                    let s = String::from_utf8_lossy(&text);
                    for want in [
                        format!("!vec = vector<{} x i8> {XOR_MARKER}vec", f.t.width),
                        format!("arith.constant {} : index {XOR_MARKER}cG", k.bytes()),
                        format!("arith.constant {} : index {XOR_MARKER}cW", f.t.width),
                        format!("0 to {vectors} {{ {XOR_MARKER}forU"),
                        format!("func.func @{}({}", k.name, form.params),
                        format!("func.call @loadv({}, %o)", form.sources[0]),
                        format!("func.call @loadv({}, %o)", form.sources[1]),
                        "func.call @storev(%x, %o, %s)".to_string(),
                        "func.func private @loadv".to_string(),
                        "func.func private @storev".to_string(),
                    ] {
                        assert!(
                            s.contains(&want),
                            "{}: the kernel text holds no {want:?}",
                            k.name
                        );
                    }
                }
            }
        }
    }

    /// Reads one source of the family.
    fn read(path: &Path) -> String {
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    /// The directory of the MLIR sources of the repository.
    fn mlir_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(tool_dir("mlir").expect("the MLIR sources"))
    }
}
