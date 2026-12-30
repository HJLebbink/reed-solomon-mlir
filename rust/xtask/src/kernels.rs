//! The targets, the kernel that the tool lowers, and the table kernels of the GF(2^8) matrix multiply.

use std::fmt;

use crate::rows::{Setting, dispatch_pairs, rows_of};

/// A scheduling model of LLVM: its `-mcpu` name and the short name that a kernel lowered for it carries.
#[derive(PartialEq, Debug)]
pub(crate) struct Model {
    pub mcpu: &'static str,
    pub short: &'static str,
}

/// What every target of one architecture shares.
pub(crate) struct Arch {
    /// The GOARCH, which ends the names of the generated files.
    pub go: &'static str,
    pub triple: &'static str,
    /// The registers of the C calling convention that hold the arguments of a kernel, in order.
    pub regs: [&'static str; 5],
    /// Says in the comment of a kernel which convention that is.
    pub entry: &'static str,
    /// The registers of the platform and of the Go runtime that LLVM must not allocate.
    pub reserved: &'static [&'static str],
    /// The models that a line of `kernels/rows/` may name and that the search times.
    pub models: &'static [Model],
}

pub(crate) static AMD64: Arch = Arch {
    go: "amd64",
    triple: "x86_64-unknown-linux-gnu",
    regs: ["DI", "SI", "DX", "CX", "R8"],
    entry: "The glue hands the arguments to the kernel in the registers of the System V\n// calling convention.",
    reserved: &[],
    models: &[
        Model {
            mcpu: "sapphirerapids",
            short: "spr",
        },
        Model {
            mcpu: "znver4",
            short: "znver4",
        },
    ],
};

pub(crate) static ARM64: Arch = Arch {
    go: "arm64",
    triple: "aarch64-unknown-linux-gnu",
    regs: ["R0", "R1", "R2", "R3", "R4"],
    entry: "The glue hands the arguments to the kernel in the argument registers of the Arm\n// procedure call standard.",
    reserved: &[
        "+reserve-x18",
        "+reserve-x26",
        "+reserve-x27",
        "+reserve-x28",
    ],
    models: &[
        Model {
            mcpu: "cortex-x925",
            short: "x925",
        },
        Model {
            mcpu: "cortex-a725",
            short: "a725",
        },
        Model {
            mcpu: "neoverse-v2",
            short: "nv2",
        },
        Model {
            mcpu: "neoverse-n1",
            short: "n1",
        },
    ],
};

/// How a target multiplies a data vector by a coefficient.
#[derive(Clone, Copy)]
pub(crate) enum Multiply {
    /// One affine transform by the 8x8 bit matrix of the coefficient, with this intrinsic.
    Affine(&'static str),
    /// Two lookups in tables of 16 products, with this intrinsic.
    Lookup(&'static str),
    /// The same two lookups with the table lookup of SVE.
    LookupSve,
}

/// One instruction set that the kernels are lowered to.
pub(crate) struct Target {
    pub name: &'static str,
    pub arch: &'static Arch,
    /// The bytes of one data vector.
    pub width: i32,
    pub multiply: Multiply,
    /// Whether one instruction XORs three registers.
    pub ternary: bool,
    /// The count of vector registers.
    pub vector_regs: i32,
    /// The settings of the U knob: the data vectors of one input per pass.
    pub vectors: &'static [i32],
    /// The model that orders a kernel whose row names none.
    pub mcpu: &'static str,
    /// The features that `opt` and `llc` get. A feature that the dispatch gate does not promise is off, because the
    /// model of a row may have it.
    pub attrs: &'static [&'static str],
    /// The flags of the target that both `opt` and `llc` get.
    pub flags: &'static [&'static str],
    /// The flags that only `llc` gets.
    pub llc: &'static [&'static str],
    /// The kernels that `llc` lowers without the flags of `llc`, by the name of the form that overwrites.
    pub llc_skip: &'static [&'static str],
    /// The start of the names of the kernels.
    pub prefix: &'static str,
    /// The name of the target inside the names of its Go tables.
    pub go_name: &'static str,
    /// The Go variable that holds the CPU gate of the target. It is empty where the base of the architecture is
    /// enough.
    pub gate: &'static str,
    /// How the comment of a kernel names the multiply.
    pub phrase: &'static str,
    /// The text of the file of `kernels/rows/` that lists the kernels of the target.
    pub rows: &'static str,
    /// Whether the kernels follow the models that the rows name. Without it, `mcpu` orders all of them.
    pub row_models: bool,
    /// The target whose coefficient-bit kernels the dispatch table names, where that is another target.
    pub cbit_of: Option<&'static Target>,
    /// Whether the target has the kernel pairs of the grid. A target without them runs those of the table behind
    /// it.
    pub pairs: bool,
    /// Whether a pair keeps a wide build where its setting codes more than `GRID_BLOCK` bytes per pass. The wide
    /// builds of the AVX2 table rebuild a shard of 12+4 5 to 7% faster on an Intel Core i9-11900K and an Intel Xeon
    /// w5-2455X. Those of the GFNI tables gained nothing on either CPU.
    pub wide_pairs: bool,
}

/// The fields that most targets leave alone.
const BASE: Target = Target {
    name: "",
    arch: &AMD64,
    width: 0,
    multiply: Multiply::LookupSve,
    ternary: false,
    vector_regs: 32,
    vectors: &[1, 2, 4],
    mcpu: "",
    attrs: &[],
    flags: &[],
    llc: &[],
    llc_skip: &[],
    prefix: "",
    go_name: "",
    gate: "",
    phrase: "",
    rows: "",
    row_models: true,
    cbit_of: None,
    pairs: true,
    wide_pairs: false,
};

/// AVX-512 with GFNI.
pub(crate) static GFNI512: Target = Target {
    name: "gfni512",
    width: 64,
    multiply: Multiply::Affine("llvm.x86.vgf2p8affineqb.512"),
    ternary: true,
    vectors: &[1, 2],
    mcpu: "sapphirerapids",
    attrs: &["+avx512f", "+avx512bw", "+avx512vl", "+gfni"],
    prefix: "mulGFNI",
    go_name: "Gfni512",
    gate: "cpuGfni512",
    phrase: "with the AVX-512 GFNI affine transform",
    rows: include_str!("../../../kernels/rows/gfni512.txt"),
    ..BASE
};

/// The machine combiner regroups the XOR chain of an output to shorten it, which keeps the products of early inputs
/// alive across the later ones. With 16 vector registers the sums then spill to the stack in every pass.
///
/// A kernel of an `llc_skip` list runs faster with the combiner. The flag slowed the rows of those kernels by 2.5 to
/// 6% on an Intel Core i9-11900K.
const MACHINE_COMBINER_OFF: &[&str] = &["-x86-machine-combiner=false"];

/// 256-bit AVX with GFNI and no AVX-512, as Alder Lake has it.
pub(crate) static GFNI256: Target = Target {
    name: "gfni256",
    width: 32,
    multiply: Multiply::Affine("llvm.x86.vgf2p8affineqb.256"),
    vector_regs: 16,
    mcpu: "alderlake",
    attrs: &["+avx2", "+gfni", "-avx512f"],
    llc: MACHINE_COMBINER_OFF,
    llc_skip: &[
        "mulGFNI256_5x5_32_mlir_u2h",
        "mulGFNI256_6x4_32_mlir_u2h",
        "mulGFNI256_12x4_32_cbit_u2",
    ],
    prefix: "mulGFNI256",
    go_name: "Gfni256",
    gate: "cpuGfni256",
    phrase: "with the GFNI affine transform of a 256-bit register",
    rows: include_str!("../../../kernels/rows/gfni256.txt"),
    ..BASE
};

/// AVX2. GFNI is off, because LLVM would otherwise shift a byte with `vgf2p8affineqb` in a kernel ordered for Zen 4.
pub(crate) static AVX2: Target = Target {
    name: "avx2",
    width: 32,
    multiply: Multiply::Lookup("llvm.x86.avx2.pshuf.b"),
    vector_regs: 16,
    mcpu: "haswell",
    attrs: &["+avx2", "-avx512f", "-gfni"],
    llc: MACHINE_COMBINER_OFF,
    llc_skip: &[
        "mulAvx2_9x4_mlir_u1l",
        "mulAvx2_10x5_mlir_u1l",
        "mulAvx2_6x3_cbit2_u4",
        "mulAvx2_7x2_cbit2_u4",
    ],
    prefix: "mulAvx2",
    go_name: "Avx2",
    gate: "cpuAvx2",
    phrase: "with the vpshufb lookups of both nibbles",
    rows: include_str!("../../../kernels/rows/avx2.txt"),
    wide_pairs: true,
    ..BASE
};

/// AVX-512 F, BW and VL without GFNI, as the servers of the Skylake generation have it.
pub(crate) static AVX512BW: Target = Target {
    name: "avx512bw",
    width: 64,
    multiply: Multiply::Lookup("llvm.x86.avx512.pshuf.b.512"),
    ternary: true,
    mcpu: "skylake-avx512",
    attrs: &["+avx512f", "+avx512bw", "+avx512vl", "-avx512dq", "-gfni"],
    prefix: "mulAvx512BW",
    go_name: "Avx512BW",
    gate: "cpuAvx512BW",
    phrase: "with the vpshufb lookups of both nibbles",
    rows: include_str!("../../../kernels/rows/avx512bw.txt"),
    pairs: false,
    ..BASE
};

/// The scheduler before register allocation, run from the top of a block down. It keeps each table load near the
/// multiply that uses it. The default order loads the tables of many inputs at the head of the loop and then spills
/// vectors to the stack in every pass.
const TOP_DOWN: &[&str] = &["--misched-prera-direction=topdown"];

/// What the two NEON targets share, among it their rows.
const NEON_BASE: Target = Target {
    arch: &ARM64,
    width: 16,
    multiply: Multiply::Lookup("llvm.aarch64.neon.tbl1.v16i8"),
    llc: TOP_DOWN,
    phrase: "with the NEON table lookups of both nibbles",
    rows: include_str!("../../../kernels/rows/neon.txt"),
    ..BASE
};

/// NEON with SHA3, whose `eor3` XORs three registers. SVE is off, because LLVM would otherwise mask a nibble with an
/// SVE instruction.
pub(crate) static NEON: Target = Target {
    name: "neon",
    ternary: true,
    mcpu: "cortex-x925",
    attrs: &["+neon", "-sve", "-sve2", "-sme", "+sha3"],
    prefix: "mulNeon",
    go_name: "Neon",
    gate: "cpuSHA3",
    ..NEON_BASE
};

/// NEON of a core without SHA3, such as the Neoverse N1.
pub(crate) static NEON_NOSHA3: Target = Target {
    name: "neonnosha3",
    mcpu: "neoverse-n1",
    attrs: &["+neon", "-sve", "-sve2", "-sme", "-sha3"],
    prefix: "mulNeonNoSHA3",
    go_name: "NeonNoSHA3",
    row_models: false,
    ..NEON_BASE
};

/// SVE registers of exactly 256 bits, as the Neoverse V1 of AWS Graviton 3 has them. SHA3 is off, because `eor3` works
/// on 128 bits. The gate asks for SHA3 all the same, because the dispatch table names NEON kernels.
pub(crate) static SVE256: Target = Target {
    name: "sve256",
    arch: &ARM64,
    width: 32,
    multiply: Multiply::LookupSve,
    vectors: &[1, 2],
    mcpu: "neoverse-v1",
    attrs: &["+neon", "+sve", "-sve2", "-sme", "-sha3"],
    flags: &[
        "-aarch64-sve-vector-bits-min=256",
        "-aarch64-sve-vector-bits-max=256",
    ],
    llc: TOP_DOWN,
    prefix: "mulSve256",
    go_name: "Sve256",
    gate: "cpuSVE256",
    phrase: "with the 256-bit SVE table lookups of both nibbles",
    rows: include_str!("../../../kernels/rows/sve256.txt"),
    cbit_of: Some(&NEON),
    pairs: false,
    ..BASE
};

/// The targets in the order in which a generated file holds their kernels.
pub(crate) static KERNEL_TARGETS: &[&Target] = &[
    &GFNI512,
    &GFNI256,
    &AVX2,
    &AVX512BW,
    &NEON,
    &NEON_NOSHA3,
    &SVE256,
];

impl Target {
    pub(crate) fn arm(&self) -> bool {
        self.arch.go == ARM64.go
    }

    /// Whether a coefficient is the bit matrix of an affine transform.
    pub(crate) fn affine(&self) -> bool {
        matches!(self.multiply, Multiply::Affine(_))
    }

    /// The bytes that one table of a coefficient fills in the matrix argument of a target that looks products up.
    /// The NEON kernels read the first 16 bytes of the layout for 32.
    pub(crate) fn table_bytes(&self) -> i32 {
        self.width.max(32)
    }

    /// Says in the comment of a kernel with `outputs` outputs what the matrix argument holds.
    fn matrix_text(&self, outputs: i32) -> String {
        if self.affine() {
            return format!(
                "matrix holds the 8x8 bit matrix of input j by output i at matrix[j*{outputs}+i], as \
                 gf256Argument fills it."
            );
        }
        let (width, table) = (self.width, self.table_bytes());
        let tables = match width < table {
            true => "tables",
            false => "table vectors",
        };
        let block = 2 * table;
        let words = block / 8;
        format!(
            "matrix holds the two {width}-byte nibble {tables} of input j by output i in the block of {block} bytes \
             that begins at word {words}*(j*{outputs}+i). The low-nibble table of a coefficient stands at the head of the block, and the high-nibble \
             table stands {table} bytes into the block. gf256Argument fills the block for the vector length of \
             {table}."
        )
    }

    /// The files of `kernels/mlir/` that hold the multiply of the target.
    pub(crate) fn multiply_files(&self) -> &'static [&'static str] {
        match self.multiply {
            Multiply::Affine(_) => &["gfni.mlir"],
            Multiply::Lookup(_) => &["lookup.mlir", "nibble.mlir"],
            Multiply::LookupSve => &["lookup-sve.mlir", "nibble.mlir"],
        }
    }

    /// The aliases that the files of `multiply_files` and the access of a data vector read.
    pub(crate) fn aliases(&self) -> String {
        let width = self.width;
        let mut s = format!("!vec = vector<{width} x i8>\n") + &index("width", width);
        if let Multiply::Affine(intrinsic) = self.multiply {
            return s + &format!(
                "!words = vector<{} x i64>\n#affine = \"{intrinsic}\"\n",
                width / 8
            );
        }
        if let Multiply::Lookup(intrinsic) = self.multiply {
            s += &format!("#lookup = \"{intrinsic}\"\n");
        }
        s += &format!(
            "!pair = vector<2 x {width} x i8>\n!lanes = vector<{} x 16 x i8>\n",
            width / 16
        );
        s + &index("half", self.table_bytes()) + &index("block", 2 * self.table_bytes())
    }

    /// The features that `llvm-mc` gets: those that the target turns on.
    pub(crate) fn mc_attrs(&self) -> String {
        let on: Vec<&str> = self
            .attrs
            .iter()
            .copied()
            .filter(|a| a.starts_with('+'))
            .collect();
        on.join(",")
    }

    /// The flags that only `llc` lowers the kernel `name` with.
    pub(crate) fn llc_flags(&self, name: &str) -> &'static [&'static str] {
        match self
            .llc_skip
            .contains(&name.strip_suffix("_xor").unwrap_or(name))
        {
            true => &[],
            false => self.llc,
        }
    }
}

/// An alias for a value that a file reads as `arith.constant #name`.
pub(crate) fn index(name: &str, value: i32) -> String {
    format!("#{name} = {value} : index\n")
}

/// An alias for the bound of a loop, which a file reads as `0 to #name()`.
pub(crate) fn bound(name: &str, value: i32) -> String {
    format!("#{name} = affine_map<() -> ({value})>\n")
}

/// One kernel: what LLVM lowers and what the writers of the generated files say about it.
pub(crate) struct Kernel {
    pub name: String,
    pub target: &'static Target,
    /// The model that orders the instructions, where it is not the one of the target.
    pub model: Option<&'static Model>,
    /// The bytes that one pass of the block loop codes.
    pub bytes: i32,
    /// The values of the kernel, which stand in front of its MLIR files.
    pub aliases: String,
    /// The files of `kernels/mlir/` that make up the kernel, after `common.mlir`.
    pub files: Vec<&'static str>,
    /// The MLIR behind those files. Only a coefficient-bit kernel has a body of its own.
    pub body: String,
    /// The comment of the Go declaration, as one paragraph.
    pub doc: String,
    /// The parameters of the Go declaration.
    pub params: String,
    /// The Go arguments that the glue loads, in the order of the registers, with their offsets in the frame.
    pub args: &'static [(&'static str, i32)],
    /// The bytes of the argument frame of the Go declaration.
    pub frame: i32,
    /// Whether the kernel has a slice entry: the shape 1x1 of the table family has.
    pub slice: bool,
    /// The parameters of the Rust declaration. `None` keeps the kernel out of the crate.
    pub rust: Option<&'static str>,
}

/// The arguments of the glue of a kernel that a dispatch table may name.
pub(crate) const MATRIX_ARGS: &[(&str, i32)] = &[
    ("matrix_base", 0),
    ("in_base", 24),
    ("out_base", 48),
    ("start", 72),
    ("n", 80),
];

/// The parameters of `KernelFn` of the crate.
const MATRIX_RUST: &str = "matrix: *const u8, inputs: *const SliceHeader, outputs: *mut SliceHeader, \
                           start: usize, bytes: usize";

impl Kernel {
    /// A kernel with the arguments of a dispatch table. The caller fills in the rest, and a family that no table names
    /// also replaces the arguments.
    pub(crate) fn new(target: &'static Target, name: String, bytes: i32) -> Kernel {
        Kernel {
            name,
            target,
            model: None,
            bytes,
            aliases: target.aliases() + &index("pass", bytes),
            files: Vec::new(),
            body: String::new(),
            doc: String::new(),
            params: "(matrix []uint64, in [][]byte, out [][]byte, start int, n int)".to_string(),
            args: MATRIX_ARGS,
            frame: 88,
            slice: false,
            rust: Some(MATRIX_RUST),
        }
    }

    /// The shift that turns a byte count into a count of whole passes.
    pub(crate) fn shift(&self) -> u32 {
        assert!(
            self.bytes.count_ones() == 1,
            "{}: a pass of {} bytes",
            self.name,
            self.bytes
        );
        self.bytes.trailing_zeros()
    }
}

/// The name of a kernel of a shape. The names of a target with GFNI also carry the width of a data vector.
pub(crate) fn kernel_name(t: &Target, sh: Shape, tail: &str) -> String {
    match t.affine() {
        true => format!("{}_{sh}_{}_{tail}", t.prefix, t.width),
        false => format!("{}_{sh}_{tail}", t.prefix),
    }
}

/// The files that access a data vector: `masked` picks the access of the bytes below one pass.
pub(crate) fn access_file(masked: bool) -> &'static str {
    if masked { "masked.mlir" } else { "access.mlir" }
}

/// The counts of inputs and outputs of a matrix multiply, written as 12x4.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct Shape {
    pub inputs: i32,
    pub outputs: i32,
}

pub(crate) const fn shape(inputs: i32, outputs: i32) -> Shape {
    Shape { inputs, outputs }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.inputs, self.outputs)
    }
}

impl Shape {
    pub(crate) fn parse(text: &str) -> Option<Shape> {
        let (inputs, outputs) = text.split_once('x')?;
        Some(shape(inputs.parse().ok()?, outputs.parse().ok()?))
    }

    pub(crate) fn coefs(self) -> i32 {
        self.inputs * self.outputs
    }
}

/// Where a table kernel reads its coefficients: the H knob.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Hoist {
    /// All of them before the block loop.
    All,
    /// Those that fit the vector registers before the loop, and the rest inside it.
    Fit,
    /// All of them inside the loop, right before their use.
    None,
}

/// A setting of the two knobs of the table body, written as `u2l`: two data vectors per input in one pass, and the
/// coefficients read inside the loop. The letter is `h`, `p` or `l` for the three values of [`Hoist`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Knob {
    pub vectors: i32,
    pub hoist: Hoist,
}

impl fmt::Display for Knob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "u{}{}", self.vectors, self.hoist.letter())
    }
}

impl Hoist {
    fn letter(self) -> char {
        match self {
            Hoist::All => 'h',
            Hoist::Fit => 'p',
            Hoist::None => 'l',
        }
    }
}

impl Knob {
    pub(crate) fn parse(text: &str) -> Option<Knob> {
        let mut chars = text.strip_prefix('u')?.chars();
        let vectors = chars.next()?.to_digit(10)? as i32;
        let letter = chars.next()?;
        let hoist = [Hoist::All, Hoist::Fit, Hoist::None]
            .into_iter()
            .find(|h| h.letter() == letter)?;
        (vectors > 0 && chars.next().is_none()).then_some(Knob { vectors, hoist })
    }
}

/// The settings that a target allows for a shape: U ascending, and for each U the hoisted reads first.
///
/// A shape whose coefficients fill more than twice the vector registers would spend the loop spilling them, so it
/// does not read all of them before the loop. With `partial`, the setting `p` stands between the other two where it
/// holds some of the coefficients and not all.
pub(crate) fn settings(t: &Target, sh: Shape, partial: bool) -> Vec<Knob> {
    let whole = sh.coefs() * coef_vectors(t) <= 2 * t.vector_regs;
    let mut knobs = Vec::new();
    for &vectors in t.vectors {
        let some = (1..sh.coefs()).contains(&fitting(t, sh, vectors));
        for (hoist, allowed) in [
            (Hoist::All, whole),
            (Hoist::Fit, partial && some),
            (Hoist::None, true),
        ] {
            if allowed {
                knobs.push(Knob { vectors, hoist });
            }
        }
    }
    knobs
}

/// The vectors that one coefficient fills.
fn coef_vectors(t: &Target) -> i32 {
    if t.affine() { 1 } else { 2 }
}

/// The count of coefficients that the setting `p` holds in vector registers.
///
/// The registers that are left after the needs of the loop hold two tables per coefficient. The loop needs an
/// accumulator per output and data vector, three registers per data vector (the vector and its two nibbles), the two
/// tables that it reads itself, the mask of 0x0F and one product. A target with GFNI has no such setting.
fn fitting(t: &Target, sh: Shape, vectors: i32) -> i32 {
    if t.affine() {
        return 0;
    }
    let loop_needs = sh.outputs * vectors + 3 * vectors + 2 + 2;
    ((t.vector_regs - loop_needs) / 2).clamp(0, sh.coefs())
}

/// What a table kernel does with its outputs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Form {
    Overwrite,
    /// XORs the result into the bytes that the outputs hold.
    Xor,
    /// Overwrites the bytes that a call leaves below one whole pass, one data vector at a time.
    Masked,
}

/// One table kernel, ordered for `model` or for the model of its target.
pub(crate) fn table_kernel(
    t: &'static Target,
    sh: Shape,
    kn: Knob,
    model: Option<&'static Model>,
    form: Form,
) -> Kernel {
    let short = model.map_or(String::new(), |m| format!("_{}", m.short));
    let (vectors, tail) = match form {
        Form::Overwrite => (kn.vectors, format!("mlir_{kn}{short}")),
        Form::Xor => (kn.vectors, format!("mlir_{kn}{short}_xor")),
        Form::Masked => (1, format!("tail_{}{short}", kn.hoist.letter())),
    };
    let mut k = Kernel::new(t, kernel_name(t, sh, &tail), vectors * t.width);
    let held = match kn.hoist {
        Hoist::All => sh.coefs(),
        Hoist::Fit => fitting(t, sh, vectors),
        Hoist::None => 0,
    };
    let Shape { inputs, outputs } = sh;
    let coef = match t.affine() {
        true => format!("{} x i8", t.width),
        false => format!("2 x {} x i8", t.width),
    };
    k.aliases += &format!(
        "!coef = vector<{coef}>\n!coefs = vector<{inputs} x {outputs} x {coef}>\n\
         !data = vector<{vectors} x {width} x i8>\n!acc = vector<{outputs} x {vectors} x {width} x i8>\n",
        width = t.width,
    );
    k.aliases += &index("outputs", outputs);
    k.aliases += &index("held", held);
    k.aliases += &index("add", i32::from(form == Form::Xor));
    for (name, value) in [("I", inputs), ("O", outputs), ("U", vectors), ("K", held)] {
        k.aliases += &bound(name, value);
    }
    k.files = [t.multiply_files(), &["body.mlir"]].concat();
    k.files.insert(0, access_file(form == Form::Masked));
    k.model = model;
    k.slice = sh == shape(1, 1);
    k.doc = table_doc(&k, sh, kn.hoist, held, form);
    k
}

/// The comment of the declaration of a table kernel.
fn table_doc(k: &Kernel, sh: Shape, hoist: Hoist, held: i32, form: Form) -> String {
    let count = sh.coefs();
    let coefs = match hoist {
        Hoist::All => {
            format!("The kernel reads the {count} coefficients of the shape before the block loop.")
        }
        Hoist::None => {
            format!("The kernel reads the {count} coefficients of the shape inside the block loop.")
        }
        Hoist::Fit => format!(
            "The kernel reads the {count} coefficients of the shape in two places. It reads {held} of \
             them before the block loop, the ones the vector registers of the target reach. The kernel \
             reads the rest inside the loop, right before their use."
        ),
    };
    let adds = match form {
        Form::Xor => {
            " It reads an output where it writes it and XORs its result into the bytes that stood there."
        }
        _ => "",
    };
    format!(
        "{} takes {} inputs and produces {} outputs of a GF(2^8) matrix multiply. {}One pass of the \
         block loop covers {} bytes, and the kernel multiplies {}. {} {coefs}{adds} {}",
        k.name,
        sh.inputs,
        sh.outputs,
        masked_text(form == Form::Masked),
        k.bytes,
        k.target.phrase,
        k.target.matrix_text(sh.outputs),
        left_text(k, form == Form::Masked),
    )
}

/// Names the bytes that a masked kernel codes.
pub(crate) fn masked_text(masked: bool) -> &'static str {
    match masked {
        true => {
            "The kernel codes the bytes a call leaves below one whole iteration of the kernel of the shape. "
        }
        false => "",
    }
}

/// Names the bytes that a kernel leaves alone.
pub(crate) fn left_text(k: &Kernel, masked: bool) -> String {
    match masked {
        true => {
            "The kernel loads and stores every data vector through a mask built from n. The kernel \
                 reads and writes no byte below start and no byte at or above start+n."
                .to_string()
        }
        false => format!(
            "The kernel leaves the bytes of out from start+(n>>{s})<<{s} on unchanged.",
            s = k.shift()
        ),
    }
}

/// The table kernels of every target, each once: first the kernels of the rows with their masked kernels, then the
/// rows that XOR into their outputs, and then the pairs of the grid in the same way.
pub(crate) fn table_kernels() -> Vec<Kernel> {
    let mut all: Vec<Kernel> = Vec::new();
    for t in KERNEL_TARGETS {
        let mut wanted = Vec::new();
        for form in [Form::Overwrite, Form::Xor] {
            for r in rows_of(t) {
                let Setting::Table(kn) = r.setting else {
                    continue;
                };
                if form == Form::Overwrite || r.xor {
                    wanted.push(table_kernel(t, r.shape, kn, r.model, form));
                }
                if form == Form::Overwrite && r.tail {
                    wanted.push(table_kernel(t, r.shape, kn, r.model, Form::Masked));
                }
            }
        }
        let pairs = dispatch_pairs(t);
        for form in [Form::Overwrite, Form::Xor] {
            for p in &pairs {
                for kn in [Some(p.slim), p.wide].into_iter().flatten() {
                    wanted.push(table_kernel(t, p.shape, kn, p.model, form));
                }
            }
        }
        for k in wanted {
            if !all.iter().any(|held| held.name == k.name) {
                all.push(k);
            }
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    const U2L: Knob = Knob {
        vectors: 2,
        hoist: Hoist::None,
    };

    /// A renamed kernel cannot drop out of an `llc_skip` list unseen.
    #[test]
    fn every_kernel_of_an_llc_skip_list_is_written() {
        let mut names: Vec<String> = table_kernels().into_iter().map(|k| k.name).collect();
        names.extend(crate::cbit::cbit_kernel_names());
        for t in KERNEL_TARGETS {
            for skipped in t.llc_skip {
                assert!(names.iter().any(|n| n == skipped), "{skipped}");
                assert!(t.llc_flags(skipped).is_empty());
                assert!(t.llc_flags(&format!("{skipped}_xor")).is_empty());
            }
            assert_eq!(t.llc_flags("another kernel"), t.llc);
        }
    }

    /// A model of a row can be a CPU with AVX-512. `llc` would then use registers that a CPU of the target lacks.
    #[test]
    fn a_target_without_avx512_turns_it_off() {
        for t in KERNEL_TARGETS.iter().filter(|t| !t.arm()) {
            assert!(
                t.attrs.contains(&"+avx512f") || t.attrs.contains(&"-avx512f"),
                "{}",
                t.name
            );
        }
    }

    #[test]
    fn a_setting_reads_back_from_its_text() {
        for text in ["u1h", "u2p", "u4l"] {
            assert_eq!(Knob::parse(text).unwrap().to_string(), text);
        }
        for text in ["", "u", "u1", "u1x", "uh", "u01h", "u0h", "u1hh", "v1h"] {
            assert_eq!(Knob::parse(text), None, "{text}");
        }
    }

    /// 10x2 at two data vectors leaves 18 of the 32 registers for the tables of 9 coefficients.
    #[test]
    fn the_partial_setting_holds_the_tables_that_fit() {
        assert_eq!(fitting(&NEON, shape(10, 2), 2), 9);
        assert_eq!(fitting(&NEON, shape(8, 4), 4), 0);
        assert_eq!(fitting(&NEON, shape(2, 2), 1), 4);
        assert_eq!(fitting(&GFNI512, shape(10, 2), 2), 0);
    }

    #[test]
    fn a_shape_with_too_many_coefficients_reads_none_of_them_early() {
        let names = |t, sh, partial| {
            let knobs = settings(t, sh, partial);
            knobs.iter().map(Knob::to_string).collect::<Vec<_>>()
        };
        assert_eq!(
            names(&NEON, shape(4, 4), false),
            ["u1h", "u1l", "u2h", "u2l", "u4h", "u4l"]
        );
        assert_eq!(names(&NEON, shape(12, 4), false), ["u1l", "u2l", "u4l"]);
        assert_eq!(
            names(&NEON, shape(12, 3), true),
            ["u1p", "u1l", "u2p", "u2l", "u4p", "u4l"]
        );
        assert_eq!(names(&NEON, shape(2, 2), true).len(), 6);
        assert_eq!(names(&GFNI512, shape(10, 2), true).len(), 4);
    }

    #[test]
    fn the_name_of_a_kernel_carries_its_shape_setting_model_and_form() {
        let model = &AMD64.models[1];
        let name = |t, form| table_kernel(t, shape(8, 4), U2L, Some(model), form).name;
        assert_eq!(name(&AVX2, Form::Overwrite), "mulAvx2_8x4_mlir_u2l_znver4");
        assert_eq!(name(&AVX2, Form::Xor), "mulAvx2_8x4_mlir_u2l_znver4_xor");
        assert_eq!(name(&GFNI512, Form::Masked), "mulGFNI_8x4_64_tail_l_znver4");
    }

    #[test]
    fn the_comment_of_a_kernel_names_the_bytes_it_leaves_alone() {
        let doc = |form| table_kernel(&GFNI512, shape(5, 4), U2L, None, form).doc;
        assert!(doc(Form::Overwrite).contains("start+(n>>7)<<7"));
        assert!(doc(Form::Xor).contains("XORs its result into the bytes that stood there"));
        assert!(doc(Form::Masked).contains("no byte at or above start+n"));
    }
}
