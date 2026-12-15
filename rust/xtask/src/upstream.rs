//! The export-upstream command: the kernel pairs of the grid of every table, written as the files
//! that the Go package github.com/klauspost/reedsolomon compiles in place of its avo matrix kernels.
//!
//! The command reads the committed files of `go/`, so every exported kernel holds the bytes that the
//! package of this repository runs and tests. It runs no LLVM tool.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;

use crate::bench::plural;
use crate::cli::Out;
use crate::kernels::{wrap, Target, AVX2, GFNI256, GFNI512, GRID_BLOCK, NEON, NEON_NOSHA3};
use crate::lower::{file_head, read_text, strip_cr, tool_dir, ASM_HEAD, GO_HEAD};

/// The command that writes the exported files, in the line Go's tools look for.
const GENERATOR: &str = "xtask export-upstream of github.com/HJLebbink/reed-solomon-mlir";

/// The build constraint of the files whose kernels use no byte shuffle: the GFNI tables.
const BUILD: &str = "!appengine && !noasm && !nogen && gc";

/// The build constraint of the files whose kernels look up nibbles with a byte shuffle, which the
/// `nopshufb` build of upstream leaves out.
const BUILD_PSHUFB: &str = "!appengine && !noasm && !nogen && !nopshufb && gc";

/// The largest count of inputs and of outputs of a shape of the grid. Upstream codes larger matrices
/// in groups of at most this many inputs and outputs.
const GRID: usize = crate::kernels::GRID as usize;

/// The columns of the text of a comment line of the exported Go files, after its `// `.
const WIDTH: usize = 97;

/// One table of the grid: the target whose Go literal of `go/` lists its pairs, the name of the
/// function upstream calls, and the form of the coefficient argument.
struct Table {
    /// The target of the kernels. Its `small` names the variable of
    /// `galois_gf256_dispatch_small_<goarch>.go` that lists the pairs.
    target: &'static Target,
    /// The function that picks the kernel of a shape. Its build that XORs into the outputs carries
    /// the suffix `Xor`.
    switch: &'static str,
    /// Whether the coefficients come as one GFNI bit matrix per word (`[]uint64`, filled by
    /// `genGFNIMatrix`) rather than as nibble tables (`[]byte`, filled by `genCodeGenMatrix`).
    gfni: bool,
    /// The extensions that some CPU upstream runs the table on lacks. A kernel that uses an
    /// instruction of one fails the export.
    lacks: &'static [Lack],
}

/// The instructions of an extension, found by a pattern on the line of machine code that starts an
/// instruction. That line is the only one with a comment, and the comment names the instruction.
struct Lack {
    pattern: &'static str,
    extension: &'static str,
}

/// AVX-512: an instruction whose first byte is the EVEX prefix 0x62. The first byte is the lowest
/// byte of the value of the line, so the last two digits of its hexadecimal value.
const AVX512: Lack = Lack {
    pattern: r"\$0x[0-9a-f]*62\t// ",
    extension: "AVX-512",
};

/// GFNI: the affine transforms and the multiply of GF(2^8).
const GFNI: Lack = Lack {
    pattern: r"\t// vgf2p8",
    extension: "GFNI",
};

/// SHA3: the vector instructions of the Arm SHA3 extension, such as the three-way XOR.
const SHA3: Lack = Lack {
    pattern: r"\t// (eor3|bcax|rax1|xar) ",
    extension: "SHA3",
};

/// One pair of exported files: the assembly and the Go file of the tables of one build.
struct Group {
    /// The name of both files without the extension.
    stem: &'static str,
    goarch: &'static str,
    build: &'static str,
    tables: &'static [Table],
}

/// The exported files and the tables each one holds.
const GROUPS: [Group; 3] = [
    Group {
        stem: "galois_mlir_amd64",
        goarch: "amd64",
        build: BUILD,
        tables: &[
            Table {
                target: &GFNI512,
                switch: "galMulSlicesGFNI",
                gfni: true,
                lacks: &[],
            },
            Table {
                target: &GFNI256,
                switch: "galMulSlicesAvxGFNI",
                gfni: true,
                lacks: &[AVX512],
            },
        ],
    },
    Group {
        stem: "galois_mlir_pshufb_amd64",
        goarch: "amd64",
        build: BUILD_PSHUFB,
        tables: &[Table {
            target: &AVX2,
            switch: "galMulSlicesAvx2",
            gfni: false,
            lacks: &[AVX512, GFNI],
        }],
    },
    Group {
        stem: "galois_mlir_arm64",
        goarch: "arm64",
        build: BUILD_PSHUFB,
        tables: &[
            Table {
                target: &NEON,
                switch: "galMulSlicesNeon",
                gfni: false,
                lacks: &[],
            },
            Table {
                target: &NEON_NOSHA3,
                switch: "galMulSlicesNeonNoSHA3",
                gfni: false,
                lacks: &[SHA3],
            },
        ],
    },
];

/// One kernel pair of a table. The pair names the shape, the bytes of one pass of its block loop, the
/// kernel that writes the outputs and the kernel that XORs into them. A pair whose setting codes more
/// than `GRID_BLOCK` bytes per pass carries that wide pass and its two kernels beside the narrow ones.
/// A pair without such kernels names none and gives 0 for the wide pass.
#[derive(Debug, PartialEq)]
struct Pair {
    inputs: usize,
    outputs: usize,
    bytes: usize,
    kernel: String,
    add_kernel: String,
    wide: usize,
    wide_kernel: String,
    wide_add: String,
}

impl Pair {
    /// The names of the kernels of the pair, with the bytes one pass of each covers. The two of a wide
    /// pair come last, and a pair without a wide kernel names none.
    fn kernels(&self) -> Vec<(&str, usize)> {
        let mut ks = vec![
            (self.kernel.as_str(), self.bytes),
            (self.add_kernel.as_str(), self.bytes),
        ];
        if self.wide != 0 {
            ks.push((self.wide_kernel.as_str(), self.wide));
            ks.push((self.wide_add.as_str(), self.wide));
        }
        ks
    }
}

/// The export-upstream command.
pub(crate) struct ExportCmd {
    /// The directory the files go into: the root of a checkout of upstream.
    pub out: String,
    /// Compare instead of writing, and fail when a file differs.
    pub check: bool,
}

impl ExportCmd {
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let files = export(Path::new(&tool_dir("go")?))?;
        let out = Path::new(&self.out);
        if self.check {
            let mut differ = Vec::new();
            for (name, text) in &files {
                // A missing file differs too.
                let same =
                    fs::read(out.join(name)).is_ok_and(|bs| strip_cr(&bs) == text.as_bytes());
                if !same {
                    differ.push(name.as_str());
                }
            }
            if !differ.is_empty() {
                return Err(format!(
                    "these files differ from what the command writes: {}",
                    differ.join(", ")
                ));
            }
            x.step(&format!("{} files match", files.len()));
            return Ok(());
        }
        for (name, text) in &files {
            let path = out.join(name);
            fs::write(&path, text.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
        x.step(&format!("wrote {}", names.join(", ")));
        Ok(())
    }
}

/// The summary of the command, for its help.
pub(crate) const SUMMARY: &str =
    "write the kernel pairs of the grid of every table as Go files for github.com/klauspost/reedsolomon";

/// The detail of the help of the command, beside its summary.
pub(crate) const DETAIL: &str = "\
The command reads the generated files of go/ and writes six files into --out:
galois_mlir_amd64 (the two GFNI tables), galois_mlir_pshufb_amd64 (the AVX2
table) and galois_mlir_arm64 (the two NEON tables), each as a .s file with the
kernels and a .go file with their declarations and the functions upstream calls.
Each table holds one kernel pair for every shape of 1 to 10 inputs by 1 to 10
outputs. The machine code is that of go/, byte for byte. --check writes nothing
and fails when a file in --out differs from what the command writes.";

/// The text of the file that holds the kernel pairs of the grid of one architecture, keyed by GOARCH.
fn pair_tables(go: &Path) -> Result<HashMap<&'static str, String>, String> {
    let mut texts = HashMap::new();
    for g in &GROUPS {
        if !texts.contains_key(g.goarch) {
            texts.insert(
                g.goarch,
                read_text(go, &format!("galois_gf256_dispatch_small_{}.go", g.goarch))?,
            );
        }
    }
    Ok(texts)
}

/// The pairs of every table of the export and the block its functions round the count down to, by
/// the literal of the table. The guard runs over every table before the command fails, so one run
/// names each pair above `GRID_BLOCK`.
fn table_blocks(
    texts: &HashMap<&'static str, String>,
) -> Result<HashMap<&'static str, (Vec<Pair>, usize)>, String> {
    let mut blocks = HashMap::new();
    let mut wide = Vec::new();
    for g in &GROUPS {
        let small = texts
            .get(g.goarch)
            .expect("pair_tables reads the pairs of every architecture of the export");
        for t in g.tables {
            let literal = t.target.small;
            let pairs = read_pairs(small, literal)?;
            match largest_block(&pairs, literal) {
                Ok(block) => {
                    blocks.insert(literal, (pairs, block));
                }
                Err(e) => wide.push(e),
            }
        }
    }
    if !wide.is_empty() {
        return Err(wide.join("\n"));
    }
    Ok(blocks)
}

/// The blocks of the generated assembly file and of the generated Go file of one architecture.
type GoBlocks = (HashMap<String, String>, HashMap<String, String>);

/// Returns the name and the text of every exported file, read from the package in `go`.
fn export(go: &Path) -> Result<Vec<(String, String)>, String> {
    let blocks = table_blocks(&pair_tables(go)?)?;
    // Two groups share the files of amd64, which are the largest of the package, so each architecture
    // reads and splits its files once.
    let mut by_goarch: HashMap<&str, GoBlocks> = HashMap::new();
    let mut files = Vec::new();
    for g in &GROUPS {
        if !by_goarch.contains_key(g.goarch) {
            let asm = asm_blocks(&read_text(go, &format!("galois_gf256_{}.s", g.goarch))?)?;
            let decl = decl_blocks(&read_text(go, &format!("galois_gf256_{}.go", g.goarch))?)?;
            by_goarch.insert(g.goarch, (asm, decl));
        }
        let (asm, decl) = &by_goarch[g.goarch];
        let mut s = file_head(GENERATOR, g.build) + ASM_HEAD;
        let mut d = file_head(GENERATOR, g.build) + GO_HEAD + "\nimport \"fmt\"\n";
        let mut seen = HashSet::new();
        for t in g.tables {
            let (pairs, block) = blocks
                .get(t.target.small)
                .expect("table_blocks holds the pairs of every table");
            let (pairs, block) = (pairs.as_slice(), *block);
            d.push_str(&switch(t, pairs, block, false));
            d.push_str(&switch(t, pairs, block, true));
            d.push_str(&kernels_doc(t)?);
            for p in pairs {
                for (name, bytes) in p.kernels() {
                    let code = format!("{name}Kernel");
                    let b = asm
                        .get(&code)
                        .ok_or_else(|| format!("no TEXT {code} in galois_gf256_{}.s", g.goarch))?;
                    check_lacks(b, name, t)?;
                    if !seen.insert(name.to_string()) {
                        continue;
                    }
                    for sym in [code, name.to_string()] {
                        let b = asm.get(&sym).ok_or_else(|| {
                            format!("no TEXT {sym} in galois_gf256_{}.s", g.goarch)
                        })?;
                        check_symbols(b, name)?;
                        s.push('\n');
                        s.push_str(&retype(b, t.gfni)?);
                    }
                    let b = decl
                        .get(name)
                        .ok_or_else(|| format!("no func {name} in galois_gf256_{}.go", g.goarch))?;
                    d.push('\n');
                    d.push_str(&stub(p, name, b, bytes, t.gfni)?);
                }
            }
        }
        files.push((format!("{}.s", g.stem), s));
        files.push((format!("{}.go", g.stem), d));
    }
    Ok(files)
}

/// The line that starts the constant pool of a kernel. The pool is a block of data after the block of
/// machine code. The code reads the pool by loads relative to the instruction pointer.
const POOL_HEAD: &str = "// The constant pool";

/// Splits a generated assembly file into its blocks of lines between empty lines, and returns them by
/// the TEXT symbol each one defines. The constant pool of a kernel joins the block of its machine
/// code, because the code reaches the pool at a fixed distance. Any other block after the first TEXT
/// fails, and so do two blocks of one name.
fn asm_blocks(text: &str) -> Result<HashMap<String, String>, String> {
    let mut map: HashMap<String, String> = HashMap::new();
    let mut last: Option<String> = None;
    for block in text.split("\n\n") {
        let block = block.trim_matches('\n');
        if block.is_empty() {
            continue;
        }
        if let Some(n) = text_name(block)? {
            if map.insert(n.clone(), format!("{block}\n")).is_some() {
                return Err(format!("two blocks define {n}"));
            }
            last = Some(n);
        } else if let Some(n) = &last {
            if !block.starts_with(POOL_HEAD) {
                return Err(format!("a block after {n} defines no TEXT: {block:.60}"));
            }
            let code = map.get_mut(n).expect("the last block is in the map");
            code.push('\n');
            code.push_str(block);
            code.push('\n');
        }
    }
    Ok(map)
}

/// Splits a generated Go file into its blocks of lines between empty lines, and returns the blocks that
/// declare a function, by its name. Two blocks of one name fail.
fn decl_blocks(text: &str) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    for block in text.split("\n\n") {
        let block = block.trim_matches('\n');
        if let Some(n) = func_name(block) {
            if map.insert(n.clone(), format!("{block}\n")).is_some() {
                return Err(format!("two blocks define {n}"));
            }
        }
    }
    Ok(map)
}

/// The name of the TEXT symbol a block of assembly defines, if it defines one. A block that defines
/// two fails, because the command copies whole blocks.
fn text_name(block: &str) -> Result<Option<String>, String> {
    let names: Vec<&str> = block
        .lines()
        .filter_map(|l| l.strip_prefix("TEXT ·"))
        .filter_map(|l| l.split_once("(SB)").map(|(n, _)| n))
        .collect();
    match names.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some(one.to_string())),
        _ => Err(format!(
            "one block of assembly defines {}",
            names.join(" and ")
        )),
    }
}

/// The name of the function a block of Go declares, if it declares one.
fn func_name(block: &str) -> Option<String> {
    block
        .lines()
        .filter_map(|l| l.strip_prefix("func "))
        .find_map(|l| l.split_once('(').map(|(n, _)| n.to_string()))
}

/// A symbol of the Go assembler that a line of a block refers to.
static SYMBOL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"·(\w+)\(SB\)").expect("the pattern is valid"));

/// Fails when a block of the kernel `name` refers to a symbol other than the kernel and its machine
/// code, which the exported file would then lack.
fn check_symbols(block: &str, name: &str) -> Result<(), String> {
    let code = format!("{name}Kernel");
    for c in SYMBOL.captures_iter(block) {
        let s = &c[1];
        if s != name && s != code {
            return Err(format!("the block of {name} refers to {s}"));
        }
    }
    Ok(())
}

/// The pattern of every extension a table can lack, compiled once, by the text of the pattern.
static LACK_PATTERNS: LazyLock<HashMap<&'static str, Regex>> = LazyLock::new(|| {
    [AVX512, GFNI, SHA3]
        .iter()
        .map(|l| {
            (
                l.pattern,
                Regex::new(l.pattern).expect("the pattern is valid"),
            )
        })
        .collect()
});

/// Fails when the machine code of the kernel `name` uses an instruction of an extension that some CPU of
/// the table `t` lacks. The dispatch of upstream would still run the kernel on such a CPU.
fn check_lacks(block: &str, name: &str, t: &Table) -> Result<(), String> {
    for lack in t.lacks {
        let re = &LACK_PATTERNS[lack.pattern];
        if let Some(line) = block.lines().find(|l| re.is_match(l)) {
            return Err(format!(
                "the kernel {name} of {} uses {}, which some CPUs of the table lack: {}",
                t.target.small,
                lack.extension,
                line.trim()
            ));
        }
    }
    Ok(())
}

/// Gives code the coefficient type of its table. A kernel of the AVX2 table takes its nibble tables as
/// `[]uint64` in `go/`; upstream passes them as `[]byte`. The machine code reads the base pointer
/// alone, so it stays the same.
fn retype(code: &str, gfni: bool) -> Result<String, String> {
    if gfni {
        if code.contains("matrix []byte") {
            return Err("a kernel of a GFNI table takes matrix []byte".to_string());
        }
        return Ok(code.to_string());
    }
    Ok(code.replace("matrix []uint64", "matrix []byte"))
}

/// What every exported kernel codes, and what the parts of its name say.
const NAMES: &str = "A kernel codes the bytes from start up to start+n, rounded down to the bytes \
                     of one pass, and leaves the rest of out as it was. In its name, u2 means that it \
                     codes 2 vectors of each input per pass. An h after that count means that it reads \
                     the coefficients before its block loop, and an l means inside it. A last part such \
                     as znver4 names the scheduling model of LLVM. A name that ends in _xor XORs the \
                     products into out.";

/// The comment above the kernels of the table `t`. The words are the ones `xtask lower` gives each
/// kernel in `go/`. The comment says what the kernels multiply with, what matrix holds, what they code
/// and what their names say.
fn kernels_doc(t: &Table) -> Result<String, String> {
    let k = t.target;
    let mut matrix = k.matrix.replace("{o}", "outputs");
    if !t.gfni && k.matrix_type == "[]uint64" {
        // Upstream passes the nibble tables that go/ passes as words as bytes.
        let word = "begins at word 8*(j*outputs+i)";
        if !matrix.contains(word) {
            return Err(format!(
                "{}: the matrix of a nibble kernel names no word offset",
                k.small
            ));
        }
        matrix = matrix.replace(word, "begins at byte 64*(j*outputs+i)");
    }
    let width = if k.named_width {
        " The number after the shape is the bytes of one vector."
    } else {
        ""
    };
    let text = format!(
        "The kernels of {} multiply {}. {matrix} {NAMES}{width}",
        t.switch, k.phrase
    );
    Ok(format!("\n// {}\n", wrap(&text, WIDTH).join("\n// ")))
}

/// The declaration of the kernel `name` of the pair `p`. The kernel codes `bytes` per pass. The text is
/// one sentence of comment and the signature of the declaration `decl` in `go/`, with the coefficient
/// type of the table of `p`.
fn stub(p: &Pair, name: &str, decl: &str, bytes: usize, gfni: bool) -> Result<String, String> {
    let sig = decl
        .lines()
        .find(|l| l.starts_with("func "))
        .ok_or_else(|| format!("the declaration of {name} has no func line"))?;
    let text = format!(
        "{name} codes {} {} into {} {}, {bytes} bytes per pass.",
        p.inputs,
        plural(p.inputs as i64, "input"),
        p.outputs,
        plural(p.outputs as i64, "output"),
    );
    Ok(format!(
        "// {}\n//\n//go:noescape\n{}\n",
        wrap(&text, WIDTH).join("\n// "),
        retype(sig, gfni)?
    ))
}

/// One row of a Go literal of pairs: the shape, the pass, the two kernels, the wide pass and its two
/// kernels.
static PAIR_ROW: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\t\{(\d+), (\d+), (\d+), (\w+), (\w+), (\d+), (\w+), (\w+)\},$")
        .expect("the pattern is valid")
});

/// Reads the pairs of the Go literal `literal` and checks that they cover every shape of the grid
/// once. A pair that names no wide kernel gives 0 for the wide pass and `nil` for both of its kernels.
fn read_pairs(text: &str, literal: &str) -> Result<Vec<Pair>, String> {
    let head = format!("var {literal} = []gf256Small{{\n");
    let at = text
        .find(&head)
        .ok_or_else(|| format!("no literal {literal}"))?;
    let body = &text[at + head.len()..];
    let body = &body[..body
        .find("\n}\n")
        .ok_or_else(|| format!("{literal} has no end"))?];
    let mut pairs = Vec::new();
    for line in body.lines().filter(|l| !l.trim_start().starts_with("//")) {
        let c = PAIR_ROW
            .captures(line)
            .ok_or_else(|| format!("{literal}: a line reads {line:?}"))?;
        let num = |i: usize| c[i].parse::<usize>().map_err(|e| format!("{literal}: {e}"));
        let pair = Pair {
            inputs: num(1)?,
            outputs: num(2)?,
            bytes: num(3)?,
            kernel: c[4].to_string(),
            add_kernel: c[5].to_string(),
            wide: num(6)?,
            wide_kernel: c[7].to_string(),
            wide_add: c[8].to_string(),
        };
        check_wide(&pair, literal)?;
        pairs.push(pair);
    }
    let shapes: HashSet<(usize, usize)> = pairs.iter().map(|p| (p.inputs, p.outputs)).collect();
    let full = (1..=GRID).all(|i| (1..=GRID).all(|o| shapes.contains(&(i, o))));
    if pairs.len() != GRID * GRID || !full {
        return Err(format!(
            "{literal} holds {} pairs, not one for each shape up to {GRID}x{GRID}",
            pairs.len()
        ));
    }
    Ok(pairs)
}

/// Fails when the pair `p` names wide kernels that do not belong to it. A pair codes its wide pass with
/// two kernels of that pass. A pair whose narrow pass already stays within `GRID_BLOCK` names no wide
/// kernel.
fn check_wide(p: &Pair, literal: &str) -> Result<(), String> {
    let named = p.wide_kernel != NO_KERNEL || p.wide_add != NO_KERNEL;
    if p.wide == 0 {
        if named {
            return Err(format!(
                "{literal}: the pair of {}x{} names the wide kernels {} and {} of no pass",
                p.inputs, p.outputs, p.wide_kernel, p.wide_add
            ));
        }
        return Ok(());
    }
    if !p.wide.is_power_of_two() || p.wide % p.bytes != 0 || p.wide as i32 <= GRID_BLOCK {
        return Err(format!(
            "{literal}: the pair of {}x{} codes {} bytes with its wide kernels of {} bytes per pass",
            p.inputs, p.outputs, p.bytes, p.wide
        ));
    }
    if !named || p.wide_kernel == p.kernel || p.wide_add != format!("{}_xor", p.wide_kernel) {
        return Err(format!(
            "{literal}: the wide pair of {}x{} names {} and {}, which are no build of one kernel",
            p.inputs, p.outputs, p.wide_kernel, p.wide_add
        ));
    }
    Ok(())
}

/// The text a row of the pair table gives a kernel the pair does not hold.
const NO_KERNEL: &str = "nil";

/// The bytes the functions of a table round the count down to. The block is the largest pass of the
/// narrow kernels of its pairs. Every pass is a power of two. A count that is a multiple of the largest
/// pass is therefore a multiple of every pass, and a narrow kernel then codes exactly that count. Every
/// call of one coding returns the same count, which upstream relies on when it codes a matrix in groups.
/// The block stays within `GRID_BLOCK`, because upstream gives a kernel the bytes of one piece of its
/// work and codes the bytes a kernel leaves with its own loop. The wide kernels of a pair are no part of
/// the block. A call rounds the count down to a multiple of their pass on its own and the rest is a
/// multiple of the block.
fn largest_block(pairs: &[Pair], literal: &str) -> Result<usize, String> {
    if let Some(p) = pairs.iter().find(|p| !p.bytes.is_power_of_two()) {
        return Err(format!(
            "{literal}: the block of {} is {} bytes, not a power of two",
            p.kernel, p.bytes
        ));
    }
    let block = pairs.iter().map(|p| p.bytes).max().unwrap_or(1);
    let wide: Vec<String> = pairs
        .iter()
        .filter(|p| p.bytes as i32 > GRID_BLOCK)
        .map(|p| format!("{}x{} at {} bytes", p.inputs, p.outputs, p.bytes))
        .collect();
    if !wide.is_empty() {
        return Err(format!(
            "{literal}: the largest block of the table is {block} bytes, above the {} bytes that \
             upstream codes in one piece. Pairs above it: {}",
            GRID_BLOCK,
            wide.join(", ")
        ));
    }
    Ok(block)
}

/// The Go function that picks the kernel of a shape of the table, in its build that writes the
/// outputs or in the one that XORs into them.
fn switch(t: &Table, pairs: &[Pair], block: usize, xor: bool) -> String {
    let name = if xor {
        format!("{}Xor", t.switch)
    } else {
        t.switch.to_string()
    };
    let what = if xor {
        "XORs the products into out"
    } else {
        "writes the products into out"
    };
    let matrix = if t.gfni { "[]uint64" } else { "[]byte" };
    let block_name = format!("{}Block", t.switch);
    let holds_wide = pairs.iter().any(|p| p.wide != 0);
    let mut s = String::new();
    if !xor {
        s.push_str(&format!(
            "\n// {block_name} is the multiple of bytes that {name} and {name}Xor code: the\n\
             // largest block of their kernels.\n\
             const {block_name} = {block}\n"
        ));
    }
    s.push_str(&format!(
        "\n// {name} multiplies in by matrix and {what}. It runs the kernel\n\
         // of the shape len(in) by len(out) on the bytes from start up to stop, rounded down to a\n\
         // multiple of {block_name}, and returns the count of bytes it coded.{}\n\
         func {name}(matrix {matrix}, in, out [][]byte, start, stop int) int {{\n\
         \tn := (stop - start) & (maxInt - ({block_name} - 1))\n\
         \tif n == 0 {{\n\t\treturn 0\n\t}}\n\
         \tif raceEnabled {{\n\
         \t\traceReadSlices(in, start, n)\n\
         \t\traceWriteSlices(out, start, n)\n\
         \t}}\n\
         \tswitch len(in) {{\n",
        if holds_wide {
            " A shape whose pair holds a wider kernel codes the largest multiple of\n\
             // that pass with the wide kernel and the rest with the kernel of the table."
        } else {
            ""
        }
    ));
    for i in 1..=GRID {
        s.push_str(&format!("\tcase {i}:\n\t\tswitch len(out) {{\n"));
        for o in 1..=GRID {
            let p = pairs
                .iter()
                .find(|p| p.inputs == i && p.outputs == o)
                .expect("read_pairs checked every shape");
            let kernel = if xor { &p.add_kernel } else { &p.kernel };
            if p.wide == 0 {
                s.push_str(&format!(
                    "\t\tcase {o}:\n\t\t\t{kernel}(matrix, in, out, start, n)\n\t\t\treturn n\n"
                ));
                continue;
            }
            let wide_kernel = if xor { &p.wide_add } else { &p.wide_kernel };
            // The count n is a multiple of the block of the table. The narrow pass of the pair divides
            // the block. The check of the pair makes the wide pass a multiple of the narrow pass, so w
            // is a multiple of the narrow pass too. The narrow kernel of the pair sees whole passes of
            // its own. In the table that holds wide pairs the wide pass is twice GRID_BLOCK and the
            // block is GRID_BLOCK, so that count is 0 or GRID_BLOCK bytes.
            s.push_str(&format!(
                "\t\tcase {o}:\n\
                 \t\t\tw := n & (maxInt - ({wide} - 1))\n\
                 \t\t\tif w != 0 {{\n\t\t\t\t{wide_kernel}(matrix, in, out, start, w)\n\t\t\t}}\n\
                 \t\t\tif w != n {{\n\t\t\t\t{kernel}(matrix, in, out, start+w, n-w)\n\t\t\t}}\n\
                 \t\t\treturn n\n",
                wide = p.wide
            ));
        }
        s.push_str("\t\t}\n");
    }
    s.push_str("\t}\n\tpanic(fmt.Sprintf(\"unhandled size: %dx%d\", len(in), len(out)))\n}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_literal(name: &str, bytes: impl Fn(usize, usize) -> usize) -> String {
        grid_literal_wide(name, |_, _| 0, bytes)
    }

    /// The literal of a table of the grid, where `wide` gives the bytes per pass of the wide pair of a
    /// shape and `bytes` those of its narrow pair. A shape with no wide pair gives 0.
    fn grid_literal_wide(
        name: &str,
        wide: impl Fn(usize, usize) -> usize,
        bytes: impl Fn(usize, usize) -> usize,
    ) -> String {
        let mut s = format!("var {name} = []gf256Small{{\n\t// The shapes of 1 outputs.\n");
        for o in 1..=GRID {
            for i in 1..=GRID {
                let b = bytes(i, o);
                let w = wide(i, o);
                let (wn, wa) = if w == 0 {
                    ("nil".to_string(), "nil".to_string())
                } else {
                    (format!("w_{i}x{o}"), format!("w_{i}x{o}_xor"))
                };
                s.push_str(&format!(
                    "\t{{{i}, {o}, {b}, k_{i}x{o}, k_{i}x{o}_xor, {w}, {wn}, {wa}}},\n"
                ));
            }
        }
        s.push_str("}\n");
        s
    }

    #[test]
    fn reads_every_shape_once() {
        let text = grid_literal("gf256Avx2Small", |_, _| 32);
        let pairs = read_pairs(&text, "gf256Avx2Small").unwrap();
        assert_eq!(pairs.len(), 100);
        assert_eq!(
            pairs[0],
            Pair {
                inputs: 1,
                outputs: 1,
                bytes: 32,
                kernel: "k_1x1".to_string(),
                add_kernel: "k_1x1_xor".to_string(),
                wide: 0,
                wide_kernel: "nil".to_string(),
                wide_add: "nil".to_string(),
            }
        );
        assert_eq!(pairs[0].kernels(), vec![("k_1x1", 32), ("k_1x1_xor", 32)]);
    }

    #[test]
    fn a_missing_shape_fails() {
        let text = grid_literal("gf256Avx2Small", |_, _| 32)
            .replace("\t{10, 10, 32, k_10x10, k_10x10_xor, 0, nil, nil},\n", "");
        assert!(read_pairs(&text, "gf256Avx2Small").is_err());
    }

    #[test]
    fn rounds_to_the_largest_block() {
        let text = grid_literal("gf256Gfni512Small", |i, _| if i % 2 == 0 { 64 } else { 32 });
        let pairs = read_pairs(&text, "gf256Gfni512Small").unwrap();
        assert_eq!(largest_block(&pairs, "x").unwrap(), 64);
        let t = &GROUPS[0].tables[0];
        let s = switch(t, &pairs, 64, true);
        assert!(s.contains(
            "func galMulSlicesGFNIXor(matrix []uint64, in, out [][]byte, start, stop int) int {"
        ));
        assert!(s.contains("n := (stop - start) & (maxInt - (galMulSlicesGFNIBlock - 1))"));
        assert!(switch(t, &pairs, 64, false).contains("const galMulSlicesGFNIBlock = 64\n"));
        assert!(
            s.contains("\t\tcase 7:\n\t\t\tk_3x7_xor(matrix, in, out, start, n)\n\t\t\treturn n\n")
        );
        let odd = grid_literal("x", |_, _| 48);
        assert!(largest_block(&read_pairs(&odd, "x").unwrap(), "x").is_err());
    }

    /// A table whose largest block is above `GRID_BLOCK` fails the export. The block of a table is the
    /// count every call of one coding returns, and a piece of upstream's work holds `GRID_BLOCK` bytes.
    #[test]
    fn a_block_above_the_block_of_upstream_fails() {
        let wide = |i: usize, o: usize| {
            if (i, o) == (8, 4) || (i, o) == (2, 1) {
                128
            } else {
                64
            }
        };
        let pairs = read_pairs(&grid_literal("x", wide), "x").unwrap();
        let e = largest_block(&pairs, "gf256Gfni512Small").unwrap_err();
        assert!(
            e.starts_with("gf256Gfni512Small: the largest block of the table is 128 bytes"),
            "{e}"
        );
        assert_eq!(
            &e[e.find("Pairs above it:").expect("the pairs are named")..],
            "Pairs above it: 2x1 at 128 bytes, 8x4 at 128 bytes"
        );
        assert!(!e.contains("8x3"), "{e}");
        let amd64 = format!(
            "{}{}{}",
            grid_literal("gf256Gfni512Small", wide),
            grid_literal("gf256Gfni256Small", wide),
            grid_literal("gf256Avx2Small", wide),
        );
        let arm64 = format!(
            "{}{}",
            grid_literal("gf256NeonSmall", |_, _| 64),
            grid_literal("gf256NeonNoSHA3Small", |_, _| 64),
        );
        let mut texts: HashMap<&str, String> = HashMap::new();
        texts.insert("amd64", amd64);
        texts.insert("arm64", arm64);
        let e = table_blocks(&texts).unwrap_err();
        assert!(e.contains("gf256Gfni512Small"), "{e}");
        assert!(e.contains("gf256Gfni256Small"), "{e}");
        assert!(e.contains("gf256Avx2Small"), "{e}");
        assert!(!e.contains("gf256NeonSmall"), "{e}");
        let fits = grid_literal("x", |_, _| GRID_BLOCK as usize);
        let pairs = read_pairs(&fits, "x").unwrap();
        assert_eq!(largest_block(&pairs, "x").unwrap(), GRID_BLOCK as usize);
    }

    #[test]
    fn a_block_with_a_foreign_symbol_fails() {
        let ok = "TEXT ·k(SB), $16-88\n\tCALL\t·kKernel(SB)\n\tRET\n";
        assert!(check_symbols(ok, "k").is_ok());
        let bad = "TEXT ·k(SB), $16-88\n\tCALL\t·other(SB)\n\tRET\n";
        assert!(check_symbols(bad, "k").is_err());
        assert!(text_name("TEXT ·a(SB)\nTEXT ·b(SB)").is_err());
    }

    #[test]
    fn a_constant_pool_joins_its_kernel() {
        let text = "#include \"textflag.h\"\n\nTEXT ·kKernel(SB), NOSPLIT\n\tBYTE\t$0xc3\n\n\
                    // The constant pool the kernel reads.\n\tLONG\t$0x0f0f0f0f\n\n\
                    TEXT ·k(SB), $0-88\n\tRET\n";
        let blocks = asm_blocks(text).unwrap();
        assert_eq!(
            blocks["kKernel"],
            "TEXT ·kKernel(SB), NOSPLIT\n\tBYTE\t$0xc3\n\n\
             // The constant pool the kernel reads.\n\tLONG\t$0x0f0f0f0f\n"
        );
        assert_eq!(blocks["k"], "TEXT ·k(SB), $0-88\n\tRET\n");
        let stray = "TEXT ·k(SB), $0-88\n\tRET\n\nDATA ·x+0(SB)/8, $0\n";
        assert!(asm_blocks(stray).is_err());
    }

    #[test]
    fn a_kernel_with_an_instruction_its_cpus_lack_fails() {
        let avx2 = &GROUPS[1].tables[0];
        let gfni256 = &GROUPS[0].tables[1];
        let nosha3 = &GROUPS[2].tables[1];
        let vex = "TEXT ·kKernel(SB), NOSPLIT\n\tLONG\t$0xceede3c4\t// vgf2p8affineqb ymm3, ymm2, ymm0, 0x0\n";
        let evex = "TEXT ·kKernel(SB), NOSPLIT\n\tQUAD\t$0xfd18542548fdb362\t// vpternlogq zmm2, zmm0, zmmword ptr [rax], 0x9\n";
        let pool = "TEXT ·kKernel(SB), NOSPLIT\n\tBYTE\t$0xc3\t// ret\n\n// The constant pool\n\tLONG\t$0x0f0f0f62\n";
        let eor3 = "TEXT ·kKernel(SB), NOSPLIT\n\tWORD\t$0xce0318a3\t// eor3 v3.16b, v5.16b, v3.16b, v6.16b\n";
        assert!(check_lacks(vex, "k", avx2).is_err());
        assert!(check_lacks(vex, "k", gfni256).is_ok());
        assert!(check_lacks(evex, "k", gfni256).is_err());
        assert!(check_lacks(evex, "k", &GROUPS[0].tables[0]).is_ok());
        assert!(check_lacks(pool, "k", avx2).is_ok());
        assert!(check_lacks(eor3, "k", nosha3).is_err());
        assert!(check_lacks(eor3, "k", &GROUPS[2].tables[0]).is_ok());
    }

    #[test]
    fn a_nibble_kernel_takes_bytes() {
        let decl = "// k reads more.\n//\n//go:noescape\nfunc k(matrix []uint64, in [][]byte, out [][]byte, start int, n int)\n";
        let p = Pair {
            inputs: 1,
            outputs: 4,
            bytes: 64,
            kernel: "k".to_string(),
            add_kernel: "k_xor".to_string(),
            wide: 0,
            wide_kernel: "nil".to_string(),
            wide_add: "nil".to_string(),
        };
        assert_eq!(
            stub(&p, "k", decl, 64, false).unwrap(),
            "// k codes 1 input into 4 outputs, 64 bytes per pass.\n//\n//go:noescape\n\
             func k(matrix []byte, in [][]byte, out [][]byte, start int, n int)\n"
        );
        // The export looks every declaration up by the name of its own kernel, wide kernels included.
        let wide_decl = "// k_wide reads more.\n//\n//go:noescape\nfunc k_wide(matrix []uint64, in [][]byte, out [][]byte, start int, n int)\n";
        assert_eq!(
            stub(&p, "k_wide", wide_decl, 128, false).unwrap(),
            "// k_wide codes 1 input into 4 outputs, 128 bytes per pass.\n//\n//go:noescape\n\
             func k_wide(matrix []byte, in [][]byte, out [][]byte, start int, n int)\n"
        );
        assert!(retype("func k(matrix []byte)", true).is_err());
        let avx2 = kernels_doc(&GROUPS[1].tables[0]).unwrap();
        assert!(avx2.starts_with("\n// The kernels of galMulSlicesAvx2 multiply with the vpshufb"));
        assert!(avx2
            .replace("\n// ", " ")
            .contains("begins at byte 64*(j*outputs+i)"));
        assert!(!avx2.contains("word"));
    }

    /// A pair whose wide pass is above `GRID_BLOCK` keeps the block of its table within the count that
    /// upstream gives a kernel for one piece of its work. The exported function codes such a pair in two
    /// calls. It runs the wide kernel over the largest multiple of its pass and the narrow kernel over
    /// what that leaves.
    #[test]
    fn a_wide_pair_codes_the_head_of_the_count_and_the_narrow_kernel_the_rest() {
        let text = grid_literal_wide(
            "x",
            |i, o| if (i, o) == (8, 4) { 128 } else { 0 },
            |_, _| 64,
        );
        let pairs = read_pairs(&text, "x").unwrap();
        assert_eq!(largest_block(&pairs, "x").unwrap(), GRID_BLOCK as usize);
        let t = &GROUPS[0].tables[0];
        let s = switch(t, &pairs, GRID_BLOCK as usize, false);
        assert!(
            s.contains(
                "\t\tcase 4:\n\
                 \t\t\tw := n & (maxInt - (128 - 1))\n\
                 \t\t\tif w != 0 {\n\t\t\t\tw_8x4(matrix, in, out, start, w)\n\t\t\t}\n\
                 \t\t\tif w != n {\n\t\t\t\tk_8x4(matrix, in, out, start+w, n-w)\n\t\t\t}\n\
                 \t\t\treturn n\n"
            ),
            "{s}"
        );
        assert!(
            s.contains("\t\tcase 4:\n\t\t\tk_3x4(matrix, in, out, start, n)\n\t\t\treturn n\n"),
            "{s}"
        );
        assert!(s.contains("A shape whose pair holds a wider kernel codes the largest multiple of"));
        let x = switch(t, &pairs, GRID_BLOCK as usize, true);
        assert!(
            x.contains(
                "\t\t\tif w != 0 {\n\t\t\t\tw_8x4_xor(matrix, in, out, start, w)\n\t\t\t}\n"
            ),
            "{x}"
        );
        assert!(
            x.contains(
                "\t\t\tif w != n {\n\t\t\t\tk_8x4_xor(matrix, in, out, start+w, n-w)\n\t\t\t}\n"
            ),
            "{x}"
        );
        let plain = switch(
            t,
            &read_pairs(&grid_literal("x", |_, _| 64), "x").unwrap(),
            64,
            false,
        );
        assert!(!plain.contains("A shape whose pair holds a wider kernel"));
    }

    /// A pair that names one wide kernel, or a wide pass that is no whole count of the narrow pass, is a
    /// table the export cannot build.
    #[test]
    fn a_wide_pair_that_names_no_pair_of_kernels_fails() {
        let text = grid_literal_wide(
            "x",
            |i, o| if (i, o) == (8, 4) { 128 } else { 0 },
            |_, _| 64,
        )
        .replace(", w_8x4_xor},", ", nil},");
        assert!(read_pairs(&text, "x").is_err());
        let text = grid_literal_wide("x", |i, o| if (i, o) == (8, 4) { 96 } else { 0 }, |_, _| 64);
        assert!(read_pairs(&text, "x").is_err());
        let text = grid_literal_wide("x", |i, o| if (i, o) == (8, 4) { 64 } else { 0 }, |_, _| 64);
        assert!(read_pairs(&text, "x").is_err());
    }

    /// The export of the committed package: six files, each kernel of the grid in them once, the
    /// machine code of `go/` unchanged, and nothing upstream would not compile.
    #[test]
    fn exports_the_committed_package() {
        let go = tool_dir("go").unwrap();
        let files = export(Path::new(&go)).unwrap();
        let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "galois_mlir_amd64.s",
                "galois_mlir_amd64.go",
                "galois_mlir_pshufb_amd64.s",
                "galois_mlir_pshufb_amd64.go",
                "galois_mlir_arm64.s",
                "galois_mlir_arm64.go",
            ]
        );
        for (name, text) in &files {
            assert!(
                text.starts_with(&format!(
                    "// Code generated by command: {GENERATOR}. DO NOT EDIT.\n"
                )),
                "{name}"
            );
            assert!(
                !text.contains("matrix []uint64") || name.contains("galois_mlir_amd64"),
                "{name}"
            );
        }
        let s = &files[2].1;
        let go_s = read_text(Path::new(&go), "galois_gf256_amd64.s").unwrap();
        // Every line of machine code of the AVX2 file is a line of the package.
        let lines: HashSet<&str> = go_s.lines().collect();
        assert!(s
            .lines()
            .filter(|l| l.starts_with("\tBYTE"))
            .all(|l| lines.contains(l)));
        // One hundred shapes in two builds. Nine pairs of a pass above the block of upstream add a wide
        // build each, and every build is a wrapper and a kernel body.
        assert_eq!(s.matches("\nTEXT ·").count(), 2 * (2 * 100 + 2 * 9));
        // The AVX2 kernels read their nibble mask out of their constant pool.
        assert!(s.contains(POOL_HEAD));
    }
}
