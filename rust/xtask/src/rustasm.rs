//! The Rust crate side of the lowering. The module writes the machine code of every kernel that the six
//! dispatch tables name into the source of the crate. A row, a kernel pair or a masked tail of a table
//! names the kernel.
//!
//! The Go package gets the bytes of a kernel as `WORD` lines of a Go assembly file. The Rust crate gets
//! the same bytes of the same run as the operand of `core::arch::global_asm!`, beside the rows and the
//! pairs of the table that names those kernels. The module `rows` holds both, for the Go package too.
//!
//! A kernel of an arm64 table and an x86 table both take five arguments. The first three are the
//! coefficient argument, the list of input slice headers and the list of output slice headers. The last
//! two are the start offset and the byte count. The Arm procedure call standard passes them in X0 to X4.
//! The System V convention of x86-64 passes them in RDI, RSI, RDX, RCX and R8. The module `machine` of
//! the crate declares the types of the rows and the pairs. The module `machine` is the one place that
//! calls a kernel of either table.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use crate::gf::gf_encode_matrix;
use crate::kernels::{grid_shapes, Target, AVX2, AVX512BW, GFNI256, GFNI512, NEON, NEON_NOSHA3};
use crate::rows::{dispatch_rows, grid_pair, DispatchRow};

/// The directory of the crate whose kernels this module writes, under the root of the repository.
pub(crate) const RUST_SRC_DIR: &str = "rust/reedsolomon/src";

/// The command that writes the generated files, in the line that says so at the head of each one.
const GENERATOR: &str = "xtask lower of github.com/HJLebbink/reed-solomon-mlir";

/// The most bytes of stack an x86 kernel may reach below the pointer it is entered with.
///
/// Windows commits the stack of a thread one page at a time, when code touches the guard page right below
/// the committed part. The kernels do not probe the stack, so a kernel that reaches more than one page
/// below its entry can skip the guard page and fault.
const WINDOWS_GUARD: i64 = 4096;

/// The machine code of one kernel, as the assembler wrote it.
pub(crate) struct Machine {
    /// The whole `.text`: the code and, behind it, the constant pool that code reads by loads relative to
    /// the instruction pointer.
    pub bytes: Vec<u8>,
    /// The deepest byte of stack the kernel reaches below the pointer it is entered with. `llc` laid the
    /// stack out, and `xtask lower` read the depth out of the listing.
    pub depth: i64,
}

/// The targets of the six dispatch tables whose kernels the crate runs, and the file of the crate that
/// holds each table.
const RUST_TABLES: [(&Target, &str); 6] = [
    (&NEON, "neon_sha3.rs"),
    (&NEON_NOSHA3, "neon_nosha3.rs"),
    (&GFNI512, "x86_gfni512.rs"),
    (&GFNI256, "x86_gfni256.rs"),
    (&AVX512BW, "x86_avx512bw.rs"),
    (&AVX2, "x86_avx2.rs"),
];

/// The signature every generated kernel is declared with, which is `KernelFn` of the crate.
const DECL: &str = "matrix: *const u8, inputs: *const SliceHeader, outputs: *mut SliceHeader, \
                    start: usize, bytes: usize";

/// One kernel pair of the grid of a target. The pair names the shape, the bytes of one block pass and
/// the two kernels of that pass. Where the pair has a wider pass, the pair also names that pass and its
/// two kernels.
#[derive(Debug)]
struct Pair {
    inputs: usize,
    outputs: usize,
    bytes: usize,
    kernel: String,
    add_kernel: String,
    /// The bytes one pass of the wide kernels covers, the wide kernel that writes the outputs and the one
    /// that XORs into them.
    wide: Option<(usize, String, String)>,
}

/// One dispatch table as the crate holds it.
pub(crate) struct RustTable {
    target: &'static Target,
    file: &'static str,
    rows: Vec<DispatchRow>,
    pairs: Vec<Pair>,
}

impl RustTable {
    /// The calling convention of the symbols of this table. Rust on Windows x86-64 uses another convention
    /// for `extern "C"`, so the x86 tables name the System V one outright. One declaration then serves
    /// every x86-64 system.
    fn abi(&self) -> &'static str {
        if self.target.arm() {
            "C"
        } else {
            "sysv64"
        }
    }

    /// Whether the file of this table holds the kernel pairs of the grid, which is what the target holds
    /// kernels of the table family for.
    fn holds_pairs(&self) -> bool {
        self.target.holds_pairs()
    }

    /// Whether the kernels of this table run on x86-64, where a kernel must stay above the guard page of a
    /// Windows stack.
    fn x86(&self) -> bool {
        !self.target.arm()
    }
}

/// The six dispatch tables the crate runs, with the pairs of the grid of their targets.
pub(crate) fn tables() -> [RustTable; 6] {
    RUST_TABLES.map(|(target, file)| RustTable {
        target,
        file,
        rows: dispatch_rows(target),
        pairs: if target.holds_pairs() {
            grid(target)
        } else {
            Vec::new()
        },
    })
}

/// Returns the name of every kernel of all six tables. The lowering looks each name up in the bytes the
/// run wrote.
pub(crate) fn wanted(tables: &[RustTable; 6]) -> HashSet<String> {
    tables
        .iter()
        .flat_map(kernel_names)
        .map(str::to_string)
        .collect()
}

/// Returns the name of every kernel of one table, in the order its rows and then its pairs name them. A
/// name that two of them share is listed once.
fn kernel_names(t: &RustTable) -> Vec<&str> {
    let rows = t.rows.iter().flat_map(|r| {
        std::iter::once(r.kernel.as_str())
            .chain(r.add.as_deref())
            .chain(r.tail.as_deref())
    });
    let pairs = t.pairs.iter().flat_map(|p| {
        let wide = p
            .wide
            .iter()
            .flat_map(|(_, w, wa)| [w.as_str(), wa.as_str()]);
        [p.kernel.as_str(), p.add_kernel.as_str()]
            .into_iter()
            .chain(wide)
    });
    let mut names: Vec<&str> = Vec::new();
    for name in rows.chain(pairs) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

/// Writes the file of every table into `dir` and returns their names. The bytes of a kernel come from
/// `codes`, which the lowering of this run filled; a name of a table that the run did not write fails.
pub(crate) fn write(
    tables: &[RustTable; 6],
    codes: &HashMap<String, Machine>,
    dir: &Path,
) -> Result<Vec<String>, String> {
    let mut names = Vec::with_capacity(tables.len());
    for t in tables {
        let text = table_text(t, codes)?;
        let path = dir.join(t.file);
        fs::write(&path, text.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
        names.push(t.file.to_string());
    }
    Ok(names)
}

/// The deepest byte of stack below its entry of the deepest x86 kernel of `tables` that `codes` holds,
/// which is the number the run of the command reports. An arm64 kernel is entered on a frame Go checked.
pub(crate) fn deepest_x86(tables: &[RustTable; 6], codes: &HashMap<String, Machine>) -> i64 {
    let mut deepest = 0;
    for t in tables {
        if !t.x86() {
            continue;
        }
        for name in kernel_names(t) {
            if let Some(m) = codes.get(name) {
                deepest = deepest.max(m.depth);
            }
        }
    }
    deepest
}

/// The text of the file of one table: the machine code of its kernels, the declarations of those symbols,
/// the parity coefficients of its coefficient-bit rows, and its tables.
fn table_text(t: &RustTable, codes: &HashMap<String, Machine>) -> Result<String, String> {
    let names = kernel_names(t);
    for name in &names {
        let m = codes.get(*name).ok_or_else(|| {
            format!(
                "{}: the lowering of {} wrote no kernel named {name}",
                t.file, t.target.name
            )
        })?;
        if t.x86() && m.depth > WINDOWS_GUARD {
            return Err(format!(
                "{}: the kernel {name} of {} reaches {depth} bytes of stack below its entry, past the \
                 {WINDOWS_GUARD} bytes a kernel may reach before it writes into the guard page of a \
                 Windows stack",
                t.file,
                t.target.name,
                depth = m.depth
            ));
        }
    }
    // The parity coefficients of the default matrix of every coefficient-bit shape of the table, by the
    // name the file gives them. Two rows of one shape share one constant.
    let mut fixed: Vec<(i32, i32)> = Vec::new();
    for r in t.rows.iter().filter(|r| r.cbit) {
        if !fixed.contains(&(r.inputs, r.outputs)) {
            fixed.push((r.inputs, r.outputs));
        }
    }

    let mut s = String::new();
    s.push_str(&head(t));

    s.push_str(
        "\n// The machine code of every kernel of the table, one operand per kernel.\n\
         #[rustfmt::skip]\n\
         core::arch::global_asm!(\n",
    );
    for name in &names {
        s.push_str(&format!(
            "    \"{}\",\n",
            escape(&asm_of(name, &codes[*name], t.x86()))
        ));
    }
    s.push_str(");\n");

    s.push_str(&format!("\n#[rustfmt::skip]\nextern \"{}\" {{\n", t.abi()));
    for name in &names {
        s.push_str(&format!("    fn {name}({DECL});\n"));
    }
    s.push_str("}\n");

    for (inputs, outputs) in fixed {
        s.push_str(&format!(
            "\n// The parity coefficients of the default matrix of {inputs}x{outputs}, held inside the\n\
             // coefficient-bit kernel.\n\
             #[rustfmt::skip]\n\
             static FIXED_{inputs}X{outputs}: &[u8] = &[{}];\n",
            hex_list(&gf_encode_matrix(inputs, outputs)?.concat())
        ));
    }

    s.push_str(&rows_of(t));
    if t.holds_pairs() {
        s.push_str(&pairs_of(&t.pairs));
    }
    Ok(s)
}

/// The head of the file of one table: the generated-by line, the doc comment about the bytes, and the
/// import of the types its tables use. The arm64 text and the x86 text are written out in full, because
/// each names its own calling convention.
fn head(t: &RustTable) -> String {
    if t.x86() {
        // The pairs sentence shares the paragraph of the rows sentence. rustfmt takes an empty doc line
        // away there, and `lower --check` compares bytes.
        let grid = if t.holds_pairs() {
            "//! The pairs are the grid pairs of the target.\n"
        } else {
            "//! The file holds no grid pairs. A grouped coding of its CPU runs the pairs of the avx2 table,\n\
             //! as the dispatch of the package does.\n"
        };
        return format!(
            "// Code generated by command: {GENERATOR}. DO NOT EDIT.\n\n\
             //! The generated kernels of the `{}` dispatch table of amd64.\n\
             //!\n\
             //! Each kernel here is the machine code that `xtask lower` took out of LLVM for the `{}`\n\
             //! target, the same bytes the Go assembly of the package got. The rows come from\n\
             //! the files of rows/.\n\
             {grid}//!\n\
             //! The arguments come in the registers of the System V convention. The coefficient\n\
             //! argument is in RDI, the input slice headers in RSI and the output slice headers in RDX.\n\
             //! The start offset is in RCX and the byte count is in R8. The block loop codes the whole\n\
             //! iterations of that count, and the kernel calls nothing. The kernel lowers the stack\n\
             //! pointer before any store. The caller therefore needs no frame of its own. No kernel\n\
             //! reaches deeper than the guard page of a Windows stack. `xtask lower` checks the depth of\n\
             //! every kernel against that guard page.\n\n\
             use crate::machine::{{{}}};\n",
            t.target.go_rows,
            t.target.name,
            if t.holds_pairs() {
                "Pair, Row, SliceHeader"
            } else {
                "Row, SliceHeader"
            }
        );
    }
    format!(
        "// Code generated by command: {GENERATOR}. DO NOT EDIT.\n\n\
         //! The generated NEON kernels of the `{}` dispatch table of arm64.\n\
         //!\n\
         //! Each kernel here is the machine code that `xtask lower` took out of LLVM for the `{}` target,\n\
         //! the same bytes the Go assembly of the package got. The rows come from the files of\n\
         //! rows/. The pairs are the grid pairs of the target.\n\
         //!\n\
         //! The arguments come in the registers of the Arm procedure call standard. The coefficient\n\
         //! argument is in X0, the input slice headers in X1 and the output slice headers in X2. The\n\
         //! start offset is in X3 and the byte count is in X4. The block loop codes the whole iterations\n\
         //! of that count. The kernel opens its own frame below the pointer the kernel is entered with.\n\
         //! The kernel calls nothing.\n\n\
         use crate::machine::{{Pair, Row, SliceHeader}};\n",
        t.target.go_rows, t.target.name
    )
}

/// The table of the rows of one generated file. The table holds one entry per row of the Go literal, in
/// the order of the literal. The dispatch of the package walks that order of preference.
fn rows_of(t: &RustTable) -> String {
    let rows = &t.rows;
    let mut s = String::from(
        "\n// The rows in the order of preference a coding walks: the first row of a shape whose\n\
         // coefficients it may run.\n\
         #[rustfmt::skip]\n\
         pub(crate) static ROWS: [Row; ",
    );
    s.push_str(&format!("{}] = [\n", rows.len()));
    for r in rows {
        let fixed = if r.cbit {
            format!("Some(FIXED_{}X{})", r.inputs, r.outputs)
        } else {
            "None".to_string()
        };
        let add = match &r.add {
            None => "None".to_string(),
            Some(name) => format!("Some({name})"),
        };
        let tail = match &r.tail {
            None => "None".to_string(),
            Some(name) => format!("Some({name})"),
        };
        s.push_str(&format!(
            "    Row {{ name: \"{}\", inputs: {}, outputs: {}, bytes: {}, fixed: {fixed}, kernel: {}, \
             add: {add}, tail: {tail} }},\n",
            r.kernel, r.inputs, r.outputs, r.bytes, r.kernel
        ));
    }
    s.push_str("];\n");
    s
}

/// The table of the kernel pairs of the grid of one generated file. The table is in the order of the
/// count of outputs and then of the count of inputs. That is the order of the Go table of the same name.
fn pairs_of(pairs: &[Pair]) -> String {
    let mut s = String::from(
        "\n// The grid pairs of 1 to 10 inputs and 1 to 10 outputs, for a corner of a shape no row\n\
         // of the table covers. A pair with a wide pass codes the head of a count with its wide kernels\n\
         // and the rest with its narrow ones.\n\
         #[rustfmt::skip]\n\
         pub(crate) static PAIRS: [Pair; ",
    );
    s.push_str(&format!("{}] = [\n", pairs.len()));
    for p in pairs {
        let wide = match &p.wide {
            None => "None".to_string(),
            Some((bytes, w, wa)) => format!("Some(({bytes}, {w}, {wa}))"),
        };
        s.push_str(&format!(
            "    Pair {{ inputs: {}, outputs: {}, bytes: {}, kernel: {}, add: {}, wide: {wide} }},\n",
            p.inputs, p.outputs, p.bytes, p.kernel, p.add_kernel
        ));
    }
    s.push_str("];\n");
    s
}

/// The assembly text of one kernel. The text holds the aligned label the crate calls. Behind the label
/// stand the bytes `llc` wrote and the constant pool those bytes read by loads relative to the
/// instruction pointer.
///
/// The label is the entry of the kernel. Nothing stands behind the label. The code opens its own frame
/// by lowering the stack pointer before any store. A call of the kernel is therefore an ordinary call
/// of a function of the calling convention of the target.
///
/// An arm64 label is hidden: the crate that holds the label is the only object that calls the label. An
/// x86 label is a plain global one, because the COFF object of Windows has no visibility directive.
fn asm_of(name: &str, m: &Machine, x86: bool) -> String {
    let mut s = if x86 {
        format!(".p2align 6\n.globl {name}\n{name}:\n")
    } else {
        format!(".p2align 6\n.globl {name}\n.hidden {name}\n{name}:\n")
    };
    for chunk in m.bytes.chunks(16) {
        s.push_str(".byte ");
        for (i, b) in chunk.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("0x{b:02x}"));
        }
        s.push('\n');
    }
    s
}

/// Puts in the escapes a Rust string literal needs.
fn escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// The bytes of a coefficient list as the operand of a slice literal.
fn hex_list(bs: &[u8]) -> String {
    bs.iter()
        .map(|b| format!("0x{b:02x}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Returns the rows of one Go literal of the dispatch file, in the order of the literal. A row the reader
/// cannot follow is an error that names the file, the line and the text of the row.
/// The kernel pairs of the grid of one target. The order is the order of the table the lowering writes
/// into the package. The shapes of 1 output come first by ascending input count, and so on up to `GRID`.
fn grid(target: &'static Target) -> Vec<Pair> {
    grid_shapes()
        .into_iter()
        .map(|sh| {
            let ((over, add), wide) = grid_pair(target, sh);
            Pair {
                inputs: sh.inputs as usize,
                outputs: sh.outputs as usize,
                bytes: over.bytes() as usize,
                kernel: over.name,
                add_kernel: add.name,
                wide: wide
                    .map(|(wide, wide_add)| (wide.bytes() as usize, wide.name, wide_add.name)),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(target: &'static Target, rows: Vec<DispatchRow>) -> RustTable {
        RustTable {
            target,
            file: "table.rs",
            rows,
            pairs: Vec::new(),
        }
    }

    fn row(kernel: &str, tail: Option<&str>) -> DispatchRow {
        DispatchRow {
            inputs: 1,
            outputs: 1,
            bytes: 32,
            cbit: false,
            kernel: kernel.to_string(),
            add: None,
            tail: tail.map(str::to_string),
        }
    }

    fn machine() -> Machine {
        Machine {
            bytes: vec![0x90; 4],
            depth: 0,
        }
    }

    /// The label of a kernel is the entry of the kernel. The first byte of the code stands on the line
    /// right behind the label, and nothing stands between the two. A line holds sixteen bytes.
    #[test]
    fn the_machine_code_of_a_kernel_starts_at_its_label() {
        let bytes: Vec<u8> = (0..24).collect();
        let m = Machine { bytes, depth: 0 };
        let asm = asm_of("k", &m, false);
        assert_eq!(
            asm,
            ".p2align 6\n.globl k\n.hidden k\nk:\n\
             .byte 0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f\n\
             .byte 0x10,0x11,0x12,0x13,0x14,0x15,0x16,0x17\n",
            "{asm}"
        );
        assert!(!asm.contains("k_llvm"), "a second label: {asm}");
        // The COFF object of Windows knows no visibility directive.
        let asm = asm_of("k", &m, true);
        assert_eq!(
            asm.lines().next().unwrap(),
            ".p2align 6",
            "the entry of an x86 kernel is not aligned"
        );
        assert!(!asm.contains(".hidden"), "{asm}");
    }

    /// A kernel of a table that the lowering did not write is an error, because the crate cannot call a name
    /// that has no bytes.
    #[test]
    fn a_row_that_names_an_unwritten_kernel_fails() {
        let t = table(
            &NEON,
            vec![row("gone", None), row("kept", Some("gone_tail"))],
        );
        let mut codes = HashMap::new();
        codes.insert("kept".to_string(), machine());
        let err = table_text(&t, &codes).expect_err("a missing kernel passed");
        assert!(err.contains("wrote no kernel named gone"), "{err}");
        let t = table(&NEON, vec![row("kept", Some("gone_tail"))]);
        let err = table_text(&t, &codes).expect_err("a missing tail passed");
        assert!(err.contains("wrote no kernel named gone_tail"), "{err}");
    }

    /// The x86 symbols use the System V convention, so one declaration serves the Windows convention too.
    /// A kernel that would reach past the guard page of a Windows stack fails the run.
    #[test]
    fn the_x86_declarations_follow_the_system_v_convention() {
        let t = table(&AVX2, vec![row("deep", None)]);
        let mut codes = HashMap::new();
        codes.insert(
            "deep".to_string(),
            Machine {
                bytes: vec![0x90; 4],
                depth: 4096,
            },
        );
        let text =
            table_text(&t, &codes).expect("a kernel of the guard page depth passed the check");
        assert!(text.contains("extern \"sysv64\""), "{text}");
        assert!(
            !text.contains("use crate::neon"),
            "an x86 file declares the types of the arm64 module"
        );
        codes.get_mut("deep").unwrap().depth = 4097;
        let err = table_text(&t, &codes).expect_err("a kernel past the guard page passed");
        assert!(err.contains("reaches 4097 bytes of stack"), "{err}");
        assert!(err.contains("guard page"), "{err}");
    }

    /// The file of the target that holds no grid pair holds no `PAIRS` table and no import of the pair
    /// type, so that the crate builds without an unused import.
    #[test]
    fn a_table_without_pairs_imports_no_pair_type() {
        let t = table(&AVX512BW, vec![row("kept", Some("kept_tail"))]);
        let mut codes = HashMap::new();
        codes.insert("kept".to_string(), machine());
        codes.insert("kept_tail".to_string(), machine());
        let text = table_text(&t, &codes).expect("the table of a target with no grid");
        assert!(!text.contains("static PAIRS"), "{text}");
        assert!(
            text.contains("use crate::machine::{Row, SliceHeader};"),
            "the import names the pair type of a table that holds none: {text}"
        );
        assert!(text.contains("the pairs of the avx2 table"), "{text}");
    }

    /// The committed file of every table declares each kernel its rows and its pairs name. The two wide
    /// kernels of a pair count too. The file of an x86 table builds only on an x86-64 host, and the tests
    /// of this command do not run there. A name the extern block lacks is therefore a call to a symbol
    /// nothing defines, and no build of this machine would notice that.
    #[test]
    fn every_kernel_a_committed_file_names_is_declared_in_it() {
        let dir = crate::lower::tool_dir(RUST_SRC_DIR).expect("the crate of this repository");
        let declared =
            regex::Regex::new(r"(?m)^    fn ([A-Za-z_][A-Za-z0-9_]*)\(").expect("the pattern");
        let named =
            regex::Regex::new(r"(?:kernel|add|tail): (?:Some\()?([A-Za-z_][A-Za-z0-9_]*)\)?[,}]")
                .expect("the pattern");
        let wide_named = regex::Regex::new(
            r"wide: Some\(\(\d+, ([A-Za-z_][A-Za-z0-9_]*), ([A-Za-z_][A-Za-z0-9_]*)\)\)",
        )
        .expect("the pattern");
        let mut wide = 0;
        for (_, file) in RUST_TABLES {
            let path = Path::new(&dir).join(file);
            let text =
                fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let held: Vec<String> = declared
                .captures_iter(&text)
                .map(|c| c[1].to_string())
                .collect();
            let wide_names = wide_named
                .captures_iter(&text)
                .flat_map(|c| [c[1].to_string(), c[2].to_string()]);
            for name in named
                .captures_iter(&text)
                .map(|c| c[1].to_string())
                .chain(wide_names)
            {
                if name == "None" {
                    continue;
                }
                assert!(
                    held.contains(&name),
                    "{}: a row or a pair names {name}, which the extern block of the file does not \
                     declare",
                    path.display()
                );
            }
            wide += wide_named.captures_iter(&text).count();
        }
        assert!(
            wide != 0,
            "no pair of the six tables names a kernel of a wider pass"
        );
    }
}
