//! The Rust crate side of the lowering. The module writes the machine code of every kernel that the six
//! dispatch tables name into the source of the crate. A row, a kernel pair or a masked tail of a table
//! names the kernel.
//!
//! The Go package gets the bytes of a kernel as `WORD` lines of a Go assembly file. The Rust crate gets
//! the same bytes of the same run as the operand of `core::arch::global_asm!`, beside the rows and the
//! pairs of the table that names those kernels. The rows come from the hand-written Go literal of the
//! dispatch file of the architecture, which stays the one place a developer writes them. The pairs come
//! from the tables of `kernels.rs`, which are the specification of the grid.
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

use crate::cbit::CBIT_SHAPES;
use crate::kernels::{
    grid_shapes, small_pair, wide_pair, Target, AVX2, AVX512BW, GFNI256, GFNI512, NEON, NEON_NOSHA3,
};
use crate::lower::read_text;

/// The directory of the crate whose kernels this module writes, under the root of the repository.
pub(crate) const RUST_SRC_DIR: &str = "rust/reedsolomon/src";

/// The file of the package that holds the hand-written dispatch table of arm64.
const DISPATCH_ARM64: &str = "galois_gf256_dispatch_arm64.go";

/// The file of the package that holds the four hand-written dispatch tables of amd64.
const DISPATCH_AMD64: &str = "galois_gf256_dispatch_amd64.go";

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

/// The six dispatch tables whose kernels the crate runs: the Go literal of their rows, the target of their
/// kernels, and the file of the crate that holds them.
const RUST_TABLES: [(&str, &Target, &str); 6] = [
    ("gf256NeonRows", &NEON, "neon_sha3.rs"),
    ("gf256NeonNoSHA3Rows", &NEON_NOSHA3, "neon_nosha3.rs"),
    ("gf256Gfni512Rows", &GFNI512, "x86_gfni512.rs"),
    ("gf256Gfni256Rows", &GFNI256, "x86_gfni256.rs"),
    ("gf256Avx512BWRows", &AVX512BW, "x86_avx512bw.rs"),
    ("gf256Avx2Rows", &AVX2, "x86_avx2.rs"),
];

/// The signature every generated kernel is declared with, which is `KernelFn` of the crate.
const DECL: &str = "matrix: *const u8, inputs: *const SliceHeader, outputs: *mut SliceHeader, \
                    start: usize, bytes: usize";

/// One row of a dispatch table, as the reader of the Go literal read it.
#[derive(Debug)]
struct Row {
    /// The name the row gives its kernel, which `KernelName` of the package reports. It names the setting
    /// of the shape, so two rows can share it where their symbols differ by a suffix.
    name: String,
    inputs: usize,
    outputs: usize,
    /// The bytes one pass of the block loop of the kernel covers.
    bytes: usize,
    /// The parity coefficients a kernel of the coefficient-bit family holds inside itself, which is what
    /// makes its row serve one matrix only. It is `None` for every other row.
    fixed: Option<Vec<u8>>,
    kernel: String,
    add_kernel: Option<String>,
    /// The masked kernel of the row, for the bytes below the last whole pass of `kernel`. It is `None` for
    /// every row of a target that writes no masked kernel.
    tail: Option<String>,
}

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

/// One dispatch table of the package, read from it and written into the crate.
pub(crate) struct RustTable {
    literal: &'static str,
    /// The target of the kernels of the table. It decides the dispatch file the rows came from, the
    /// calling convention of their symbols, and whether the table holds the pairs of the grid.
    target: &'static Target,
    file: &'static str,
    rows: Vec<Row>,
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

/// Reads the six dispatch tables of the package that the crate runs. The rows come out of the Go literals of the dispatch
/// file of their architecture. The pairs come out of the tables of the generator. `go` names the
/// directory of the committed package, which is the one source of the rows.
pub(crate) fn read_tables(go: &str) -> Result<[RustTable; 6], String> {
    let dir = Path::new(go);
    let arm64 = read_text(dir, DISPATCH_ARM64)?;
    let amd64 = read_text(dir, DISPATCH_AMD64)?;
    let mut tables = Vec::with_capacity(RUST_TABLES.len());
    for (literal, target, file) in RUST_TABLES {
        let (text, name) = if target.arm() {
            (&arm64, DISPATCH_ARM64)
        } else {
            (&amd64, DISPATCH_AMD64)
        };
        let path = dir.join(name);
        let pairs = if target.holds_pairs() {
            grid(target)
        } else {
            Vec::new()
        };
        tables.push(RustTable {
            literal,
            target,
            file,
            rows: read_rows(text, literal, &path)?,
            pairs,
        });
    }
    <[RustTable; 6]>::try_from(tables)
        .map_err(|_| "the count of tables the command reads changed".to_string())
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
            .chain(r.add_kernel.as_deref())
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
    let mut fixed: Vec<(usize, usize, String, Vec<u8>)> = Vec::new();
    for r in &t.rows {
        if let Some(coefs) = &r.fixed {
            if !fixed
                .iter()
                .any(|(i, o, _, _)| *i == r.inputs && *o == r.outputs)
            {
                fixed.push((
                    r.inputs,
                    r.outputs,
                    format!("FIXED_{}X{}", r.inputs, r.outputs),
                    coefs.clone(),
                ));
            }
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

    for (inputs, outputs, name, coefs) in &fixed {
        s.push_str(&format!(
            "\n// The parity coefficients of the default matrix of {inputs}x{outputs}, held inside the\n\
             // coefficient-bit kernel.\n\
             #[rustfmt::skip]\n\
             static {name}: &[u8] = &[{}];\n",
            hex_list(coefs)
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
             //! target, the same bytes the Go assembly of the package got. The rows come from the Go\n\
             //! literal `{}` of `{}`.\n\
             {grid}//!\n\
             //! The arguments come in the registers of the System V convention. The coefficient\n\
             //! argument is in RDI, the input slice headers in RSI and the output slice headers in RDX.\n\
             //! The start offset is in RCX and the byte count is in R8. The block loop codes the whole\n\
             //! iterations of that count, and the kernel calls nothing. The kernel lowers the stack\n\
             //! pointer before any store. The caller therefore needs no frame of its own. No kernel\n\
             //! reaches deeper than the guard page of a Windows stack. `xtask lower` checks the depth of\n\
             //! every kernel against that guard page.\n\n\
             use crate::machine::{{{}}};\n",
            t.literal,
            t.target.name,
            t.literal,
            DISPATCH_AMD64,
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
         //! the same bytes the Go assembly of the package got. The rows come from the Go literal `{}` of\n\
         //! `{}`. The pairs are the grid pairs of the target.\n\
         //!\n\
         //! The arguments come in the registers of the Arm procedure call standard. The coefficient\n\
         //! argument is in X0, the input slice headers in X1 and the output slice headers in X2. The\n\
         //! start offset is in X3 and the byte count is in X4. The block loop codes the whole iterations\n\
         //! of that count. The kernel opens its own frame below the pointer the kernel is entered with.\n\
         //! The kernel calls nothing.\n\n\
         use crate::machine::{{Pair, Row, SliceHeader}};\n",
        t.literal, t.target.name, t.literal, DISPATCH_ARM64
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
        let fixed = match &r.fixed {
            None => "None".to_string(),
            Some(_) => {
                let name = format!("FIXED_{}X{}", r.inputs, r.outputs);
                format!("Some({name})")
            }
        };
        let add = match &r.add_kernel {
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
            r.name, r.inputs, r.outputs, r.bytes, r.kernel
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
fn read_rows(text: &str, literal: &str, path: &Path) -> Result<Vec<Row>, String> {
    let head = format!("var {literal} = []gf256Row{{\n");
    let at = text
        .find(&head)
        .ok_or_else(|| format!("{}: no table `var {literal}`", path.display()))?;
    let rest = &text[at + head.len()..];
    let end = rest
        .find("\n}\n")
        .ok_or_else(|| format!("{}: the table `{literal}` never ends", path.display()))?;
    // The line of the file that holds the first line of the body, so that a failure names a line of the
    // file and not of the body.
    let first_line = text[..at + head.len()].matches('\n').count();
    let mut rows = Vec::new();
    let mut held: Vec<String> = Vec::new();
    // The line of the file of the first line of the row being read.
    let mut line = first_line + 1;
    for (i, one) in rest[..end].split('\n').enumerate() {
        let t = one.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if held.is_empty() {
            line = first_line + i + 1;
        }
        held.push(t.to_string());
        if !t.ends_with("},") {
            continue;
        }
        let joined = held.join(" ");
        held.clear();
        rows.push(read_row(&joined, &format!("{}:{line}", path.display()))?);
    }
    if !held.is_empty() {
        return Err(format!(
            "{}:{line}: the row {:?} does not end in `}}`,",
            path.display(),
            held.join(" ")
        ));
    }
    if rows.is_empty() {
        return Err(format!(
            "{}: the table `{literal}` holds no row",
            path.display()
        ));
    }
    Ok(rows)
}

/// Reads one row of a dispatch table out of the text of its Go struct literal, which the caller joined
/// into one line. `at` names the file and the line the row starts on.
fn read_row(text: &str, at: &str) -> Result<Row, String> {
    let bad = |why: String| Err(format!("{at}: the row {text:?} {why}"));
    // The comma that follows a row of the Go slice is not part of the struct literal.
    let body = text.strip_suffix(',').unwrap_or(text);
    if !body.starts_with("{name: ") || !body.ends_with('}') {
        return bad("is no row literal of the form `{name: \"..\", ..}`".to_string());
    }
    let text = body;
    let name = field(text, "name")
        .filter(|s| s.len() > 1 && s.starts_with('"') && s.ends_with('"'))
        .map(|s| s[1..s.len() - 1].to_string())
        .ok_or_else(|| format!("{at}: the row {text:?} names no kernel"))?;
    let count = |key: &str| {
        field(text, key).and_then(|s| {
            if !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()) {
                s.parse().ok()
            } else {
                None
            }
        })
    };
    let need = |key: &str| -> Result<usize, String> {
        count(key).ok_or_else(|| format!("{at}: the row {text:?} holds no count of {key}"))
    };
    let (inputs, outputs, bytes) = (need("inputs")?, need("outputs")?, need("bytes")?);
    if inputs == 0 || outputs == 0 {
        return bad("codes no shard".to_string());
    }
    if bytes < 16 || !bytes.is_power_of_two() {
        return bad("names a block of neither a power of two nor at least 16 bytes".to_string());
    }
    let cbit =
        match field(text, "cbit") {
            None => false,
            Some(bit) if bit == "true" => true,
            Some(_) => return bad(
                "asks for a kernel of the coefficient-bit family in a form other than `cbit: true`"
                    .to_string(),
            ),
        };
    let kernel = field(text, "kernel")
        .filter(|s| is_symbol(s))
        .ok_or_else(|| format!("{at}: the row {text:?} names no kernel function"))?;
    let named = |key: &str| -> Result<Option<String>, String> {
        match field(text, key) {
            None => Ok(None),
            Some(s) if is_symbol(&s) => Ok(Some(s)),
            Some(_) => Err(format!("{at}: the row {text:?} names no {key} function")),
        }
    };
    let add_kernel = named("addKernel")?;
    let tail = named("tail")?;
    let fixed = if cbit {
        Some(fixed_coefs(inputs, outputs, at)?)
    } else {
        None
    };
    Ok(Row {
        name,
        inputs,
        outputs,
        bytes,
        fixed,
        kernel,
        add_kernel,
        tail,
    })
}

/// Reports whether `s` is the name of a function that the lowering writes.
fn is_symbol(s: &str) -> bool {
    !s.is_empty()
        && !s.as_bytes()[0].is_ascii_digit()
        && s.bytes().all(|b| b == b'_' || b.is_ascii_alphanumeric())
}

/// Returns the text one field of a row literal holds: the text between `key:` and the comma or the brace
/// that ends it. A key counts only where a field starts with it, so reading `kernel` never reads
/// `addKernel`.
fn field(text: &str, key: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut at = 0;
    while let Some(found) = text[at..].find(key) {
        at += found;
        let joins_a_longer_name =
            at > 0 && matches!(bytes[at - 1], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_');
        if !joins_a_longer_name && bytes.get(at + key.len()) == Some(&b':') {
            let rest = &text[at + key.len() + 1..];
            let value = rest.split([',', '}']).next().unwrap_or(rest).trim();
            return (!value.is_empty()).then(|| value.to_string());
        }
        at += key.len();
    }
    None
}

/// The parity coefficients of the default matrix of a shape of the coefficient-bit family, flat and
/// row-major, which is the form a coding call hands a kernel.
fn fixed_coefs(inputs: usize, outputs: usize, at: &str) -> Result<Vec<u8>, String> {
    let shape = CBIT_SHAPES
        .iter()
        .find(|s| s.inputs as usize == inputs && s.outputs as usize == outputs)
        .ok_or_else(|| {
            format!("{at}: the generator holds no shape {inputs}x{outputs} of the coefficient-bit family")
        })?;
    let rows = shape.coef()?;
    if rows.len() != outputs || rows.iter().any(|r| r.len() != inputs) {
        return Err(format!(
            "{at}: the default matrix of {inputs}x{outputs} is {} rows, not {outputs} rows of {inputs} \
             coefficients",
            rows.len()
        ));
    }
    Ok(rows.iter().flatten().copied().collect())
}

/// The kernel pairs of the grid of one target. The order is the order of the table the lowering writes
/// into the package. The shapes of 1 output come first by ascending input count, and so on up to `GRID`.
fn grid(target: &'static Target) -> Vec<Pair> {
    grid_shapes()
        .into_iter()
        .map(|sh| {
            let (over, add) = small_pair(target, sh);
            Pair {
                inputs: sh.inputs as usize,
                outputs: sh.outputs as usize,
                bytes: over.bytes() as usize,
                kernel: over.name,
                add_kernel: add.name,
                wide: wide_pair(target, sh)
                    .map(|(wide, wide_add)| (wide.bytes() as usize, wide.name, wide_add.name)),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(literal: &'static str, target: &'static Target, rows: Vec<Row>) -> RustTable {
        RustTable {
            literal,
            target,
            file: "table.rs",
            rows,
            pairs: Vec::new(),
        }
    }

    fn row(kernel: &str, tail: Option<&str>) -> Row {
        Row {
            name: kernel.to_string(),
            inputs: 1,
            outputs: 1,
            bytes: 32,
            fixed: None,
            kernel: kernel.to_string(),
            add_kernel: None,
            tail: tail.map(str::to_string),
        }
    }

    fn machine() -> Machine {
        Machine {
            bytes: vec![0x90; 4],
            depth: 0,
        }
    }

    /// Reads the committed dispatch files the way the command does. A hand-written row the reader cannot
    /// follow fails here and names its line.
    #[test]
    fn the_committed_rows_of_all_six_tables_read() {
        let out = crate::lower::tool_dir("go").expect("the package of this repository");
        let tables = read_tables(&out).expect("the dispatch files read");
        const LITERALS: [&str; 6] = [
            "gf256NeonRows",
            "gf256NeonNoSHA3Rows",
            "gf256Gfni512Rows",
            "gf256Gfni256Rows",
            "gf256Avx512BWRows",
            "gf256Avx2Rows",
        ];
        for (t, literal) in tables.iter().zip(LITERALS) {
            assert_eq!(t.literal, literal, "the literal of the table");
            assert!(t.rows.len() >= 9, "{} holds few rows", t.literal);
            assert!(
                t.rows.iter().any(|r| r.inputs > 10 || r.outputs > 10),
                "{} holds no shape wider than the grid",
                t.literal
            );
            if t.holds_pairs() {
                assert_eq!(t.pairs.len(), 100, "{} holds no grid", t.literal);
            } else {
                assert!(t.pairs.is_empty(), "{} holds pairs of no grid", t.literal);
            }
            assert!(
                t.rows.iter().any(|r| r.fixed.is_some()),
                "{} holds no coefficient-bit row",
                t.literal
            );
            assert!(
                t.rows.iter().any(|r| r.add_kernel.is_some()),
                "{} holds no add kernel",
                t.literal
            );
        }
        // Only the two AVX-512 targets write a masked kernel, so only their rows name one.
        const MASKED: [bool; 6] = [false, false, true, false, true, false];
        for (t, names_tail) in tables.iter().zip(MASKED) {
            assert_eq!(
                t.rows.iter().any(|r| r.tail.is_some()),
                names_tail,
                "{} holds masked kernels that do not match the targets that write them",
                t.literal
            );
        }
        assert_eq!(
            tables[4].rows.iter().filter(|r| r.tail.is_some()).count(),
            tables[4].rows.len(),
            "every row of the avx512bw table names a masked kernel of its own"
        );
    }

    /// A row the reader cannot follow is an error that names the line of its file.
    #[test]
    fn a_row_that_the_reader_cannot_follow_names_its_line() {
        let err = read_row(
            "{name: \"k\", inputs: 4, outputs: 4, bytes: 32}",
            "dispatch.go:42",
        )
        .expect_err("a row with no kernel passed");
        assert!(err.contains("dispatch.go:42"), "{err}");
        assert!(err.contains("names no kernel function"), "{err}");
        let err = read_row(
            "{name: \"k\", inputs: 4, outputs: 4, bytes: 31, kernel: k}",
            "dispatch.go:9",
        )
        .expect_err("a row of a block that is no power of two passed");
        assert!(err.contains("power of two"), "{err}");
        let err = read_row(
            "{name: 4, inputs: 1, outputs: 1, bytes: 16, kernel: k}",
            "f:1",
        )
        .expect_err("a row whose name is no string passed");
        assert!(err.contains("names no kernel"), "{err}");
    }

    /// The reader tells `kernel`, `addKernel` and `tail` apart, and refuses a `cbit` in any other form than
    /// `true`.
    #[test]
    fn the_fields_of_a_row_are_read_apart() {
        let row = read_row(
            "{name: \"k\", inputs: 1, outputs: 1, bytes: 32, kernel: a, addKernel: b_xor, tail: c_t}",
            "f:1",
        )
        .expect("the row reads");
        assert_eq!(row.kernel, "a");
        assert_eq!(row.add_kernel.as_deref(), Some("b_xor"));
        assert_eq!(row.tail.as_deref(), Some("c_t"));
        assert!(row.fixed.is_none());
        let row = read_row(
            "{name: \"k\", inputs: 1, outputs: 1, bytes: 16, kernel: a, tail: a_tail}",
            "f:1",
        )
        .expect("the row of a masked kernel reads");
        assert!(row.tail.is_some(), "{row:?}");
        let err = read_row(
            "{name: \"k\", inputs: 1, outputs: 1, bytes: 16, kernel: a, tail: 3}",
            "f:1",
        )
        .expect_err("a masked kernel named by a number passed");
        assert!(err.contains("names no tail function"), "{err}");
        let err = read_row(
            "{name: \"k\", inputs: 1, outputs: 1, bytes: 16, cbit: false, kernel: k}",
            "f:1",
        )
        .expect_err("a cbit field in another form passed");
        assert!(err.contains("cbit: true"), "{err}");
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
            "gf256NeonRows",
            &NEON,
            vec![row("gone", None), row("kept", Some("gone_tail"))],
        );
        let mut codes = HashMap::new();
        codes.insert("kept".to_string(), machine());
        let err = table_text(&t, &codes).expect_err("a missing kernel passed");
        assert!(err.contains("wrote no kernel named gone"), "{err}");
        let t = table("gf256NeonRows", &NEON, vec![row("kept", Some("gone_tail"))]);
        let err = table_text(&t, &codes).expect_err("a missing tail passed");
        assert!(err.contains("wrote no kernel named gone_tail"), "{err}");
    }

    /// The x86 symbols use the System V convention, so one declaration serves the Windows convention too.
    /// A kernel that would reach past the guard page of a Windows stack fails the run.
    #[test]
    fn the_x86_declarations_follow_the_system_v_convention() {
        let t = table("gf256Avx2Rows", &AVX2, vec![row("deep", None)]);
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
        let t = table(
            "gf256Avx512BWRows",
            &AVX512BW,
            vec![row("kept", Some("kept_tail"))],
        );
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
        for (_, _, file) in RUST_TABLES {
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
