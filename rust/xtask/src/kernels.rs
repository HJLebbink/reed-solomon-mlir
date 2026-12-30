//! The module holds the kernels of the table family: the targets that the machine code of
//! `galois_gf256_amd64.s` is written for, and the shapes and knob settings each target holds. The
//! module also holds the text of the assembly and of the glue of one kernel.

use crate::rows::{Setting, grid_pair, rows_of, table_kernel};

/// Where the block loop of a kernel reads the coefficients of its shape: the H knob of a kernel name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Hoist {
    /// Every coefficient is read before the block loop.
    All,
    /// The coefficients whose tables the vector registers of the target reach are read before the
    /// block loop and the rest inside it, right before their use.
    Fit,
    /// Every coefficient is read inside the block loop, right before its use.
    None,
}

impl From<bool> for Hoist {
    /// The setting of the two settings the kernel table pins, which name the place a coefficient is
    /// read and nothing else.
    fn from(flag: bool) -> Hoist {
        if flag { Hoist::All } else { Hoist::None }
    }
}

/// One setting of the two knobs of the body.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Knob {
    pub vectors: i32,
    pub hoist: Hoist,
}

impl Knob {
    /// The two knobs as a variant names them. `u2l` stands for two data vectors of one input per
    /// iteration and the coefficients read inside the block loop. `u2p` stands for two of them with
    /// the coefficients the registers reach read before the loop and the rest inside it.
    pub fn impl_(&self) -> String {
        let read = match self.hoist {
            Hoist::All => "h",
            Hoist::Fit => "p",
            Hoist::None => "l",
        };
        format!("u{}{}", self.vectors, read)
    }
}

/// One shape of the matrix multiply: its inputs and its outputs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Shape {
    pub inputs: i32,
    pub outputs: i32,
}

pub(crate) const fn shape(inputs: i32, outputs: i32) -> Shape {
    Shape { inputs, outputs }
}

pub(crate) const fn knob(vectors: i32, hoist: bool) -> Knob {
    Knob {
        vectors,
        hoist: if hoist { Hoist::All } else { Hoist::None },
    }
}

/// One scheduling model of a CPU. `opt`, `llc` and `llvm-mca` get its `mcpu` name, and a kernel
/// lowered for the model carries its short name beside the knobs of the kernel name. The search of
/// the kernels names a variant of one scheduling model by the same short name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Model {
    pub mcpu: &'static str,
    pub short: &'static str,
}

/// The scheduling model of the Zen 4 cores. The search of amd64 times it, and the AVX2 and the 256-bit
/// GFNI tables pin it for some of their rows.
pub(crate) const ZNVER4: Model = Model {
    mcpu: "znver4",
    short: "znver4",
};

/// The scheduling model of the Sapphire Rapids cores. The search of amd64 times it, the 512-bit GFNI
/// target lowers on it, and the table of the AVX-512 target without GFNI pins it for some of its rows.
pub(crate) const SPR: Model = Model {
    mcpu: "sapphirerapids",
    short: "spr",
};

/// The scheduling model of the Cortex-A725 cores. The search of arm64 times it, and the table of the
/// NEON target that asks for SHA3 pins it for some of its rows.
pub(crate) const CORTEX_A725: Model = Model {
    mcpu: "cortex-a725",
    short: "a725",
};

/// One instruction set the body of the kernels is lowered to. The target names the file of the
/// target under the MLIR directory. That file holds the hooks the body names and the types of one
/// data vector and one coefficient. The target also names the bytes one of its data vectors holds.
/// It names the flags the tools are given that lower it, and the words the generated comment uses
/// for it.
pub(crate) struct Target {
    pub name: &'static str,
    pub file: &'static str,
    /// The GOARCH the kernels of the target run on, which names their files.
    pub goarch: &'static str,
    /// The bytes of one data vector.
    pub width: i32,
    /// How the comment of a kernel of this target names the multiply it does.
    pub phrase: &'static str,
    /// The sentence that says what the matrix argument of its kernels holds. `{o}` stands for the
    /// count of outputs of the shape.
    pub matrix: &'static str,
    /// The type of that argument in the Go declaration.
    pub matrix_type: &'static str,
    /// The prefix of the names of its kernels.
    pub prefix: &'static str,
    /// Whether the bytes of one data vector stand between the shape and the knobs of a name.
    pub named_width: bool,
    pub triple: &'static str,
    pub mcpu: &'static str,
    /// What `opt` and `llc` are given: the features the kernel may use, among them the registers of
    /// the Go runtime that the register allocator keeps away from.
    pub attrs: &'static [&'static str],
    /// The features `llvm-mc` is given. The registers the allocator is told to keep away from are no
    /// features of the machine, so they are not in the list.
    pub mc: &'static [&'static str],
    /// Whether the listing of the target is in Intel syntax, as every x86-64 one is.
    pub intel: bool,
    /// The flags of the target that both `opt` and `llc` are given, after its CPU and its features.
    pub tool: &'static [&'static str],
    /// The flags only `llc` is given, after the shared ones of `tool_flags`.
    pub llc: &'static [&'static str],
    /// The kernels `llc` lowers without the flags of `llc`, each named by its overwrite form. The form
    /// that XORs into its outputs follows the overwrite form of its kernel.
    pub llc_skip: &'static [&'static str],
    /// The registers of the calling convention the glue loads the Go arguments into, in the order of
    /// `KERNEL_ARGS`.
    pub regs: &'static [&'static str],
    /// The comment of the kernel bytes that says how the kernel is entered, broken at the column the
    /// comment of the generated file wraps at.
    pub entry: &'static str,
    /// The type of one coefficient as the body writes it. For the nibble targets a coefficient is the
    /// pair of its tables, and for GFNI it is the affine transform, which is one data vector of the
    /// target.
    pub coef_shape: &'static str,
    /// The count of 64-bit elements one data vector of the target holds. The affine transform of a
    /// coefficient-bit kernel reads the bit matrix of a beta broadcast over these elements. A target
    /// whose multiply reads no operand has no such spread and names no lanes.
    pub lanes: i32,
    /// The settings of the U knob: the data vectors of one input per block iteration. They stop where
    /// the widest iteration covers two cache lines of an input, 128 bytes.
    pub vectors: &'static [i32],
    /// The bytes one coefficient holds, which with the bytes of one data vector says how many vector
    /// registers the coefficients of a shape fill.
    pub coef_bytes: i32,
    /// The count of vector registers a kernel of the target may hold values in, which says how many
    /// coefficients the block loop can keep before it starts to spill.
    pub vector_regs: i32,
    /// The text of the file of the `rows` directory that lists the kernels of the target. The module
    /// `rows` describes its lines.
    pub rows: &'static str,
    /// Whether the kernels follow the scheduling models that the lines name. At false every kernel of
    /// the target is ordered for `mcpu`.
    pub models: bool,
    /// The target whose coefficient-bit kernels the dispatch table of this target names, where that is
    /// another target.
    pub cbit_of: Option<&'static Target>,
    /// The name of the Go variable that holds the rows of the dispatch table.
    pub go_rows: &'static str,
    /// Whether a kernel pair of the grid of the target keeps a wide build where `wide_grid_knob` codes
    /// more than `GRID_BLOCK` bytes per pass. Only the AVX2 table keeps one. Upstream runs its pairs for
    /// every coding of more than 10 inputs with one goroutine. Their 128-byte builds of one output
    /// rebuild a shard of 12+4 5 to 7% faster on an Intel Core i9-11900K and an Intel Xeon w5-2455X.
    /// The 128-byte builds of the GFNI tables gained nothing on either CPU. The one of 8x4 of GFNI 512
    /// coded 8+4 with two goroutines 3% slower on the Core i9-11900K.
    pub wide_pairs: bool,
    /// The name of the Go table that holds the kernel pair of every shape of the grid of the target.
    /// The text is empty for a target that writes no kernel of the table family.
    pub small: &'static str,
    /// The rest of the comment of that table, the text that follows the name the comment starts with:
    /// what the table holds and the order of its rows.
    pub small_doc: &'static str,
    /// The name the table of the search gives the vector length that the nibble blocks of the target
    /// are built at. The dispatch table of the architecture names that constant for its own rows. The
    /// field holds 0 where a kernel of the target reads the word of a coefficient instead of a pair of
    /// nibble blocks.
    pub nibble: &'static str,
    /// The gate of the CPU features of the target as the table of the search writes it. The gate is a
    /// closure over the variable that the dispatch table of the target gates on. The text is empty
    /// where a kernel of the target needs no feature beyond the base of the architecture.
    pub ready: &'static str,
}

/// The AVX-512 GFNI target: one data vector holds 64 bytes, and one coefficient is one affine
/// transform.
pub(crate) static GFNI512: Target = Target {
    name: "gfni512",
    file: "gfni512.mlir",
    goarch: "amd64",
    width: 64,
    phrase: "with the AVX-512 GFNI affine transform",
    matrix: "matrix holds the 8x8 bit matrix of input j by output i at matrix[j*{o}+i], as genGFNIMatrix fills it.",
    matrix_type: "[]uint64",
    prefix: "mulGFNI",
    named_width: true,
    triple: "x86_64-unknown-linux-gnu",
    mcpu: "sapphirerapids",
    attrs: &["+avx512f", "+avx512bw", "+avx512vl", "+gfni"],
    mc: &["+avx512f", "+avx512bw", "+avx512vl", "+gfni"],
    intel: true,
    tool: &[],
    llc: &[],
    llc_skip: &[],
    regs: &["DI", "SI", "DX", "CX", "R8"],
    entry: "The glue hands the arguments to the kernel in the registers of the System V\n// calling convention.",
    coef_shape: "64 x i8",
    lanes: 8,
    vectors: &[1, 2],
    coef_bytes: 64,
    vector_regs: 32,
    rows: include_str!("../../../rows/gfni512.txt"),
    models: true,
    cbit_of: None,
    go_rows: "gf256Gfni512Rows",
    wide_pairs: false,
    small: "gf256Gfni512Small",
    small_doc: "are the kernel pairs of the grid of the AVX-512 GFNI table, in the order of the count of \
                outputs and then of the count of inputs.",
    nibble: "0",
    ready: "func() bool { return cpuGfni512 }",
};

/// The `llc` flag of the x86 targets with 16 vector registers. The machine combiner regroups the
/// XOR chain of each output to shorten it, which keeps the products of early inputs alive across the
/// later inputs. With 16 vector registers the sums then spill to the stack in every pass of the block
/// loop.
const MACHINE_COMBINER_OFF: &[&str] = &["-x86-machine-combiner=false"];

/// The 256-bit GFNI target: one data vector holds 32 bytes, and one coefficient is one affine
/// transform of those 32 bytes. The CPU model is Alder Lake, which has GFNI and no AVX-512. The
/// features turn AVX-512 off as well. A kernel lowered for another scheduling model, as the search
/// lowers one or a pinned model asks, then still uses only the 16 vector registers that AVX2 encodes.
pub(crate) static GFNI256: Target = Target {
    name: "gfni256",
    file: "gfni256.mlir",
    goarch: "amd64",
    width: 32,
    phrase: "with the GFNI affine transform of a 256-bit register",
    matrix: "matrix holds the 8x8 bit matrix of input j by output i at matrix[j*{o}+i], as genGFNIMatrix fills it.",
    matrix_type: "[]uint64",
    prefix: "mulGFNI256",
    named_width: true,
    triple: "x86_64-unknown-linux-gnu",
    mcpu: "alderlake",
    attrs: &["+avx2", "+gfni", "-avx512f"],
    mc: &["+avx2", "+gfni"],
    intel: true,
    tool: &[],
    llc: MACHINE_COMBINER_OFF,
    // The flag of `MACHINE_COMBINER_OFF` slowed rows these kernels run by 2.5 to 6% on an Intel Core
    // i9-11900K, with every kernel at a 64-byte boundary. The flag sped up none of them by more than
    // 2.5%.
    llc_skip: &[
        "mulGFNI256_5x5_32_mlir_u2h",
        "mulGFNI256_6x4_32_mlir_u2h",
        "mulGFNI256_12x4_32_cbit_u2",
    ],
    regs: &["DI", "SI", "DX", "CX", "R8"],
    entry: "The glue hands the arguments to the kernel in the registers of the System V\n// calling convention.",
    coef_shape: "32 x i8",
    lanes: 4,
    vectors: &[1, 2, 4],
    coef_bytes: 32,
    vector_regs: 16,
    rows: include_str!("../../../rows/gfni256.txt"),
    models: true,
    cbit_of: None,
    go_rows: "gf256Gfni256Rows",
    wide_pairs: false,
    small: "gf256Gfni256Small",
    small_doc: "are the kernel pairs of the grid of the GFNI table of the 256-bit registers. The rows \
                stand in the order of the count of outputs and then of the count of inputs.",
    nibble: "0",
    ready: "func() bool { return cpuGfni256 }",
};

/// The AVX2 target: one data vector holds 32 bytes, and one coefficient is the pair of its 32-byte
/// nibble table vectors. The matrix argument of its kernels is a word slice. The dispatch of the
/// architecture hands one slice to both of its matrix families. The bytes of the slice are the blocks
/// of 64 bytes that genCodeGenMatrix writes at the vector length of 32. The CPU model is Haswell, the
/// widest x86 the target may ask for: it has AVX2 and no AVX-512. The features turn AVX-512 off as
/// well, for the same reason as those of the 256-bit GFNI target, and they turn GFNI off beside it. A
/// row of the table can be lowered for another scheduling model, as [`MODELS_AVX2`] pins one, and the
/// Zen 4 model has GFNI. LLVM would then shift a byte with `vgf2p8affineqb`, an instruction whose
/// feature the gate of the dispatch table never asks the CPU for.
pub(crate) static AVX2: Target = Target {
    name: "avx2",
    file: "avx2.mlir",
    goarch: "amd64",
    width: 32,
    phrase: "with the vpshufb lookups of both nibbles",
    matrix: "matrix holds the two 32-byte nibble table vectors of input j by output i in the block \
             of 64 bytes that begins at word 8*(j*{o}+i). The low-nibble table of a coefficient stands \
             at the head of the block, and the high-nibble table stands 32 bytes into the block. \
             genCodeGenMatrix fills the block for the vector length of 32.",
    matrix_type: "[]uint64",
    prefix: "mulAvx2",
    named_width: false,
    triple: "x86_64-unknown-linux-gnu",
    mcpu: "haswell",
    attrs: &["+avx2", "-avx512f", "-gfni"],
    mc: &["+avx2"],
    intel: true,
    tool: &[],
    llc: MACHINE_COMBINER_OFF,
    // The flag of `MACHINE_COMBINER_OFF` slowed rows these kernels run by 2.5 to 6% on an Intel Core
    // i9-11900K, with every kernel at a 64-byte boundary. The flag sped up none of them by more than
    // 2.5%.
    llc_skip: &[
        "mulAvx2_9x4_mlir_u1l",
        "mulAvx2_10x5_mlir_u1l",
        "mulAvx2_6x3_cbit2_u4",
        "mulAvx2_7x2_cbit2_u4",
    ],
    regs: &["DI", "SI", "DX", "CX", "R8"],
    entry: "The glue hands the arguments to the kernel in the registers of the System V\n// calling convention.",
    coef_shape: "2 x 32 x i8",
    lanes: 0,
    vectors: &[1, 2, 4],
    coef_bytes: 64,
    vector_regs: 16,
    rows: include_str!("../../../rows/avx2.txt"),
    models: true,
    cbit_of: None,
    go_rows: "gf256Avx2Rows",
    wide_pairs: true,
    small: "gf256Avx2Small",
    small_doc: "are the kernel pairs of the grid of the AVX2 table, in the order of the count of outputs \
                and then of the count of inputs.",
    nibble: "gf256Avx2Vector",
    ready: "func() bool { return cpuAvx2 }",
};

/// The AVX-512 target of the servers that have no GFNI: one data vector holds 64 bytes and the
/// machine has AVX-512F, BW and VL only. One coefficient is the pair of its 64-byte nibble table
/// vectors. A kernel of the table family does the same two vpshufb lookups per input and output as
/// one of the AVX2 target, over twice the bytes of one data vector. The kernels of the
/// coefficient-bit family of the target hold the coefficients of the default matrix of their shape
/// inside themselves and read no matrix argument. The target names no kernel pair table, so it holds
/// no kernel of the grid. A shape with no row of the dispatch table of the target groups on the pairs
/// of the AVX2 table. The CPU model is Skylake-AVX512, the widest x86 the target may ask for. DQ and
/// GFNI are named off beside it. Neither `opt` nor `llc` can then reach an instruction the gate of the
/// dispatch does not promise the CPU has.
pub(crate) static AVX512BW: Target = Target {
    name: "avx512bw",
    file: "avx512bw.mlir",
    goarch: "amd64",
    width: 64,
    phrase: "with the vpshufb lookups of both nibbles",
    matrix: "matrix holds the two 64-byte nibble table vectors of input j by output i in the block \
             of 128 bytes that begins at word 16*(j*{o}+i). The low-nibble table of a coefficient \
             stands at the head of the block, and the high-nibble table stands 64 bytes into the \
             block. genCodeGenMatrix fills the block for the vector length of 64.",
    matrix_type: "[]uint64",
    prefix: "mulAvx512BW",
    named_width: false,
    triple: "x86_64-unknown-linux-gnu",
    mcpu: "skylake-avx512",
    attrs: &["+avx512f", "+avx512bw", "+avx512vl", "-avx512dq", "-gfni"],
    mc: &["+avx512f", "+avx512bw", "+avx512vl"],
    intel: true,
    tool: &[],
    llc: &[],
    llc_skip: &[],
    regs: &["DI", "SI", "DX", "CX", "R8"],
    entry: "The glue hands the arguments to the kernel in the registers of the System V\n// calling convention.",
    coef_shape: "2 x 64 x i8",
    lanes: 0,
    vectors: &[1, 2, 4],
    coef_bytes: 128,
    vector_regs: 32,
    rows: include_str!("../../../rows/avx512bw.txt"),
    models: true,
    cbit_of: None,
    go_rows: "gf256Avx512BWRows",
    wide_pairs: false,
    small: "",
    small_doc: "",
    nibble: "gf256Avx512BWVector",
    ready: "func() bool { return cpuAvx512BW }",
};

/// The NEON target: one data vector holds 16 bytes, and one coefficient is the pair of its 16-byte
/// nibble tables. The scheduling model is that of the Cortex-X925, and SHA3 is on, so that LLVM may
/// join three XORs into one `eor3`. SVE is off although that core has it. A kernel of this target is a
/// NEON kernel. With SVE on, LLVM masks a nibble with the SVE form of `and`. That instruction needs
/// the SVE registers of a machine the name of the kernel does not promise.
pub(crate) static NEON: Target = neon_target(
    "neon",
    "mulNeon",
    "cortex-x925",
    NEON_ATTRS_SHA3,
    &["+neon", "+sha3"],
    NEON_READY_SHA3,
    NEON_PINS,
);

/// The NEON target of the Arm cores that have no SHA3, such as the Neoverse N1. It lowers the kernels
/// of `NEON` with SHA3 off, so every sum is a plain `eor` instead of an `eor3`. `llvm-mc` gets no
/// SHA3 either, so a kernel that holds an `eor3` fails to assemble. The kernels carry their own
/// prefix, so that one binary holds both NEON families, and its shapes and pinned knobs are those of
/// `NEON`.
pub(crate) static NEON_NOSHA3: Target = neon_target(
    "neonnosha3",
    "mulNeonNoSHA3",
    "neoverse-n1",
    NEON_ATTRS_PLAIN,
    &["+neon"],
    "",
    NEON_NOSHA3_PINS,
);

/// The features the NEON targets give `opt` and `llc`. The list holds NEON on, the scalable
/// extensions off, and the SHA3 setting of the target. It also holds the registers of the platform and
/// of the Go runtime that the register allocator keeps away from.
const NEON_ATTRS_SHA3: &[&str] = &[
    "+neon",
    "-sve",
    "-sve2",
    "-sme",
    "+sha3",
    "+reserve-x18",
    "+reserve-x26",
    "+reserve-x27",
    "+reserve-x28",
];

/// The features of the NEON target of a core with no SHA3.
const NEON_ATTRS_PLAIN: &[&str] = &[
    "+neon",
    "-sve",
    "-sve2",
    "-sme",
    "-sha3",
    "+reserve-x18",
    "+reserve-x26",
    "+reserve-x27",
    "+reserve-x28",
];

/// The gate of the CPU features of the NEON target that asks for SHA3, as the table of the search writes
/// it. The other NEON target promises no instruction that the base of the architecture lacks, so it names
/// no gate.
const NEON_READY_SHA3: &str = "func() bool { return cpuSHA3 }";

/// The tables that the two NEON targets do not share. The struct holds the scheduling models that the
/// rows of the target pin, and the name and the comment of the kernel pair table of the target.
struct NeonPins {
    models: bool,
    go_rows: &'static str,
    small: &'static str,
    small_doc: &'static str,
}

/// The pins of the NEON target that asks for SHA3. The target pins some of its rows to the
/// Cortex-A725 schedule. The struct also holds the name and the comment of the table that holds the
/// pairs of its grid.
const NEON_PINS: NeonPins = NeonPins {
    models: true,
    go_rows: "gf256NeonRows",
    small: "gf256NeonSmall",
    small_doc: "are the kernel pairs of the grid of the table of a CPU with SHA3. The rows stand in the order \
                of the count of outputs and then of the count of inputs.",
};

/// The pins of the NEON target of a core with no SHA3. No row of the target is ordered for another
/// core. The pairs of its grid are the pairs of the other NEON target, built for a core that has no
/// ternary XOR of SHA3.
const NEON_NOSHA3_PINS: NeonPins = NeonPins {
    models: false,
    go_rows: "gf256NeonNoSHA3Rows",
    small: "gf256NeonNoSHA3Small",
    small_doc: "are the kernel pairs of the grid of the table of a core without the ternary XOR of \
                SHA3. The rows stand in the order of the count of outputs and then of the count of \
                inputs. Row for row the shape, the bytes and the knobs match gf256NeonSmall.",
};

/// The `llc` flag of the arm64 targets. It makes the scheduler that runs before the register allocator
/// work from the top of a block down.
const PRERA_TOPDOWN: &[&str] = &["--misched-prera-direction=topdown"];

/// The SVE target of the Arm cores whose SVE registers hold exactly 256 bits, such as the Neoverse V1
/// of AWS Graviton 3. One data vector holds 32 bytes, and one coefficient is the pair of its 32-byte
/// nibble table vectors. The matrix argument is the one the NEON targets read.
///
/// The kernels use vectors of a fixed length. `tool` tells LLVM that an SVE register holds 256 bits.
/// A kernel of this target codes wrong bytes on a CPU whose registers have another length, so the gate
/// of the dispatch table asks the CPU for that length. SVE2 and SME are off, because the Neoverse V1
/// has neither. SHA3 is off, because its `eor3` works on 128-bit registers only. The gate asks for SHA3
/// all the same, because of the NEON kernels that the dispatch table names.
///
/// The target holds a kernel for every shape a MinIO server runs. It names no kernel pair table, so it
/// holds no kernel of the grid. A shape with no row in the dispatch table of the target runs on the
/// pairs of the NEON table behind it. The target has no coefficient-bit kernel of its own. Its dispatch
/// table names the NEON ones instead.
pub(crate) static SVE256: Target = Target {
    name: "sve256",
    file: "sve256.mlir",
    goarch: "arm64",
    width: 32,
    phrase: "with the 256-bit SVE table lookups of both nibbles",
    matrix: "matrix holds the two 32-byte nibble table vectors of input j by output i in the block \
             of 64 bytes at matrix[64*(j*{o}+i):]. The low-nibble table of a coefficient stands at \
             the head of the block, and the high-nibble table stands 32 bytes into the block. \
             genCodeGenMatrix fills the block for the vector length of 32.",
    matrix_type: "[]byte",
    prefix: "mulSve256",
    named_width: false,
    triple: "aarch64-unknown-linux-gnu",
    mcpu: "neoverse-v1",
    attrs: &[
        "+neon",
        "+sve",
        "-sve2",
        "-sme",
        "-sha3",
        "+reserve-x18",
        "+reserve-x26",
        "+reserve-x27",
        "+reserve-x28",
    ],
    mc: &["+neon", "+sve"],
    intel: false,
    tool: &[
        "-aarch64-sve-vector-bits-min=256",
        "-aarch64-sve-vector-bits-max=256",
    ],
    // The flag keeps the vectors of these kernels in registers. Without it, most kernels of four or
    // more outputs spill vectors to the stack in every pass, and `max_stack_arm64` rejects a kernel
    // that spills an SVE register.
    llc: PRERA_TOPDOWN,
    llc_skip: &[],
    regs: &["R0", "R1", "R2", "R3", "R4"],
    entry: "The glue hands the arguments to the kernel in the argument registers of the Arm\n// procedure call standard.",
    coef_shape: "2 x 32 x i8",
    lanes: 0,
    vectors: &[1, 2],
    coef_bytes: 64,
    vector_regs: 32,
    rows: include_str!("../../../rows/sve256.txt"),
    models: true,
    cbit_of: Some(&NEON),
    go_rows: "gf256Sve256Rows",
    wide_pairs: false,
    small: "",
    small_doc: "",
    nibble: "gf256NeonVector",
    ready: "func() bool { return cpuSVE256 }",
};

/// One NEON target. The arguments name the fields the two targets share: the name, the kernel prefix,
/// the scheduling model and the SHA3 feature the two differ in. The arguments also name the features
/// `llvm-mc` is given and the gate of the CPU features of the target. Those features leave an `eor3`
/// unassemblable on the core that has no SHA3. The tables the two do not share come in the last
/// argument. The shapes, the pinned knobs and the pinned pair settings of the two are the same tables.
const fn neon_target(
    name: &'static str,
    prefix: &'static str,
    mcpu: &'static str,
    attrs: &'static [&'static str],
    mc: &'static [&'static str],
    ready: &'static str,
    pins: NeonPins,
) -> Target {
    Target {
        name,
        file: "neon.mlir",
        goarch: "arm64",
        width: 16,
        phrase: "with the NEON table lookups of both nibbles",
        matrix: "matrix holds the two 16-byte nibble tables of input j by output i in the block of \
                 64 bytes at matrix[64*(j*{o}+i):]. The low-nibble table of a coefficient stands at \
                 the head of the block, and the high-nibble table stands 32 bytes into the block. \
                 genCodeGenMatrix fills the block for the vector length of 32.",
        matrix_type: "[]byte",
        prefix,
        named_width: false,
        triple: "aarch64-unknown-linux-gnu",
        mcpu,
        attrs,
        mc,
        intel: false,
        tool: &[],
        // The pre-RA scheduler, run top-down, keeps each table load near the multiply that uses it.
        // Its default order loads the tables of many inputs at the head of the loop. That leaves too
        // few of the 32 vector registers and spills vectors to the stack in every pass.
        llc: PRERA_TOPDOWN,
        llc_skip: &[],
        regs: &["R0", "R1", "R2", "R3", "R4"],
        entry: "The glue hands the arguments to the kernel in the argument registers of the Arm\n// procedure call standard.",
        coef_shape: "2 x 16 x i8",
        lanes: 0,
        vectors: &[1, 2, 4],
        coef_bytes: 32,
        vector_regs: 32,
        rows: include_str!("../../../rows/neon.txt"),
        models: pins.models,
        cbit_of: None,
        go_rows: pins.go_rows,
        wide_pairs: false,
        small: pins.small,
        small_doc: pins.small_doc,
        nibble: "gf256NeonVector",
        ready,
    }
}

/// The targets whose kernels of the table this command writes, in the order the files of their
/// targets are written. The lower command writes the kernels of all targets of one architecture into
/// the one pair of files that names that architecture. A target added at the end of the list of its
/// architecture therefore appends its kernels behind those of the targets before it.
pub(crate) static KERNEL_TARGETS: &[&Target] = &[
    &GFNI512,
    &GFNI256,
    &AVX2,
    &AVX512BW,
    &NEON,
    &NEON_NOSHA3,
    &SVE256,
];

/// This is the widest shape of the small encoders. A set of drives has at most 10 of them, so one call
/// of a small encoder multiplies at most 10 inputs into at most 10 outputs. The dispatch of the Go
/// package splits a wider shape into groups of at most this many inputs and outputs. That is why every
/// shape of the grid has a kernel of both forms on every target that holds kernels of the table.
pub(crate) const GRID: i32 = 10;

/// The bytes of one piece of the work upstream gives a kernel. Upstream rounds such a piece up to a
/// multiple of this count. A kernel that codes more than this per pass would leave the bytes of a piece
/// to the byte loop that upstream runs beside the exported kernels. The pair of a shape of the grid
/// therefore codes at most this many bytes per pass.
pub(crate) const GRID_BLOCK: i32 = 64;

/// The shapes of the grid of 1 to `GRID` inputs and 1 to `GRID` outputs, counted by the outputs and
/// then by the inputs. The dispatch runs one kernel pair per shape of the grid, so such a shape takes
/// the one setting of the two knobs that `grid_knob` names.
pub(crate) fn grid_shapes() -> Vec<Shape> {
    let mut shapes = Vec::new();
    for outputs in 1..=GRID {
        for inputs in 1..=GRID {
            shapes.push(shape(inputs, outputs));
        }
    }
    shapes
}

/// The settings of the two knobs the target allows for a shape, U ascending and for each U the
/// hoisted reads first. H, the place the coefficients are read, is a free choice except where the
/// coefficients cannot be held before the block loop at all. A shape whose coefficients fill more than
/// twice the vector registers of the target would spend the loop spilling them. Such a shape reads the
/// coefficients inside the loop only.
pub(crate) fn search_knobs(t: &Target, inputs: i32, outputs: i32) -> Vec<Knob> {
    settings(t, inputs, outputs, false)
}

/// The settings of the two knobs the search of a shape times. These are those of `search_knobs`, plus a
/// third setting of the H knob: the setting that holds the coefficients `held_tables` counts and reads the
/// rest inside the block loop. A setting of the H knob that reaches the whole count of coefficients of the
/// shape, or none of them, is no third setting. The kernel of such a setting is the kernel of a setting
/// the pair already holds, under another letter.
pub(crate) fn ranked_knobs(t: &Target, inputs: i32, outputs: i32) -> Vec<Knob> {
    settings(t, inputs, outputs, true)
}

/// The settings of the two knobs that the target allows for the shape: U ascending, and for each U the
/// hoisted reads first. The list holds the pair of the H knob. With `partial` a third setting of that
/// knob stands between the two of the pair. That third setting is the partial hold, and it appears
/// wherever it holds a count of coefficients that is neither none of them nor all of them.
fn settings(t: &Target, inputs: i32, outputs: i32, partial: bool) -> Vec<Knob> {
    let coef_regs = (t.coef_bytes + t.width - 1) / t.width;
    let whole = inputs * outputs * coef_regs <= 2 * t.vector_regs;
    let mut knobs = Vec::new();
    for u in t.vectors {
        if whole {
            knobs.push(knob_h(*u, Hoist::All));
        }
        if partial {
            let held = held_tables(t, inputs, outputs, *u);
            if held > 0 && held < inputs * outputs {
                knobs.push(knob_h(*u, Hoist::Fit));
            }
        }
        knobs.push(knob_h(*u, Hoist::None));
    }
    knobs
}

/// The count of coefficients of the shape whose tables the block loop of a kernel of the partial hold
/// keeps in its vector registers. The count starts at the first coefficient of the shape. The kernel
/// reads the remaining coefficients inside the block loop.
///
/// The count means something only for a target whose multiply reads the pair of nibble tables of a
/// coefficient. Every one of those tables is a vector of its own. A kernel that holds more tables than
/// the registers of the machine reach spills the tables above this count into the frame of the call. The
/// kernel reads those tables back from the frame on every pass of the loop.
///
/// The count leaves the registers the loop needs for what it multiplies with. The rest of the registers
/// are shared between the tables. Every output and every data vector keeps its accumulator. The loop
/// holds the data vector of the input in hand with its two nibble copies. The loop holds the two tables
/// of the coefficient it reads inside itself. It holds the mask of `0x0F` that splits a byte, and the
/// product of the two lookups that the XOR of the multiply consumes. What is left holds two tables
/// apiece. For 10x2 at two data vectors that is 18 of the 40 tables of the shape, 9 of its 20
/// coefficients. The hand-written kernel of upstream of the same shape and setting keeps that count in
/// registers on the same machine.
pub(crate) fn held_tables(t: &Target, inputs: i32, outputs: i32, vectors: i32) -> i32 {
    let coef_regs = (t.coef_bytes + t.width - 1) / t.width;
    if coef_regs < 2 {
        return 0;
    }
    let held_for =
        outputs * vectors + DATA_VECTOR_WITH_NIBBLES * vectors + coef_regs + MASK_AND_PRODUCT;
    let free = t.vector_regs - held_for;
    if free < coef_regs {
        return 0;
    }
    (free / coef_regs).min(inputs * outputs)
}

/// The vector registers the data vector in hand and its two nibble copies fill, per data vector.
const DATA_VECTOR_WITH_NIBBLES: i32 = 3;

/// The vector registers the mask of `0x0F` and the product of the two lookups fill.
const MASK_AND_PRODUCT: i32 = 2;

/// One setting of the two knobs of the body.
pub(crate) const fn knob_h(vectors: i32, hoist: Hoist) -> Knob {
    Knob { vectors, hoist }
}

/// The Go arguments every kernel of this package takes. The glue reads each of them at the offset
/// named, and the target says which register it goes to.
pub(crate) const KERNEL_ARGS: &[(&str, i32)] = &[
    ("matrix_base", 0),
    ("in_base", 24),
    ("out_base", 48),
    ("start", 72),
    ("n", 80),
];

/// The family of a kernel. The families share no body and no marker, and the Leopard and the binary
/// XOR family take their arguments in registers of their own.
pub(crate) enum KernelFamily {
    /// The kernels of the table, of the coefficient-bit family, and the portable ones. They read the
    /// shared body, or a body of their own in `Kernel::body`, and the `gf256:` marker.
    Table,
    /// The kernels of the Leopard family, with the family and the form of the kernel. They read the
    /// Leopard body, the hook files of their family, and the `leo:` marker.
    Leo(crate::leo::LeoKernel),
    /// The kernels of the binary XOR family, with the family and the form of the kernel. They read the
    /// XOR body and the `xor:` marker.
    Xor(crate::xor::XorKernel),
}

/// One MLIR kernel: the Go function of its glue, the target, shape and knobs its body is written
/// with, and the Go declaration of the glue.
pub(crate) struct Kernel {
    pub name: String,
    pub target: &'static Target,
    /// The I, O and U of the body.
    pub inputs: i32,
    pub outputs: i32,
    pub vectors: i32,
    /// The H knob: the count of coefficients the block loop holds. The count decides where a
    /// coefficient is read.
    /// - `All`: the loop holds every coefficient of the shape.
    /// - `None`: the loop holds no coefficient.
    /// - `Fit`: the loop holds the coefficients that `held_tables` counts, and reads the remaining
    ///   coefficients inside itself.
    pub hoist: Hoist,
    /// The X knob: at true the kernel XORs what it writes into the bytes its outputs already hold.
    pub add: bool,
    /// The kernel of the bytes a call leaves below one whole iteration of the kernel of its shape.
    pub masked: bool,
    pub doc: Vec<String>,
    pub sig: String,
    /// The whole MLIR of the body, for the families that write a body of their own instead of filling
    /// the knobs into the shared body. The coefficient-bit family generates the network of its shape
    /// into such a body. `None` stands for the shared body with the knobs of this kernel written into
    /// it.
    pub body: Option<String>,
    /// The family of the kernel, which names its body, its hooks, its marker and its argument list.
    pub family: KernelFamily,
    /// The Go arguments of the kernel, in the order of the registers of the target. `None` takes the
    /// arguments every kernel of the table shares.
    pub args: Option<&'static [(&'static str, i32)]>,
    /// The scheduling model `opt` and `llc` are given, which takes the place of the one of the target.
    /// The search lowers one target on several CPUs this way. `None` is the model of the target, whose
    /// kernel carries nothing for it.
    pub mcpu: Option<&'static str>,
}

impl Kernel {
    /// The bytes one iteration of the block loop of the kernel covers. A block of a shard of a
    /// GF(2^16) Leopard codec holds the low bytes and the high bytes of its elements. Such a block is
    /// a pair of data vectors, not one.
    pub fn bytes(&self) -> i32 {
        let mut width = self.target.width;
        if let KernelFamily::Leo(_) = self.family {
            width *= 2;
        }
        self.vectors * width
    }

    /// The Leopard family and the form of the kernel, for a kernel of that family.
    pub(crate) fn leo(&self) -> Option<&crate::leo::LeoKernel> {
        match &self.family {
            KernelFamily::Leo(leo) => Some(leo),
            _ => None,
        }
    }

    /// The binary XOR family and the form of the kernel, for a kernel of that family.
    pub(crate) fn xor(&self) -> Option<&crate::xor::XorKernel> {
        match &self.family {
            KernelFamily::Xor(xor) => Some(xor),
            _ => None,
        }
    }

    /// The shift that turns n into the number of whole blocks of a shard the kernel writes, the log2
    /// of the bytes one iteration covers.
    pub fn shift(&self) -> u32 {
        let b = self.bytes();
        assert!(
            b > 0 && b & (b - 1) == 0,
            "{}: {b} bytes per iteration is no power of two",
            self.name
        );
        b.trailing_zeros()
    }

    /// The count of coefficients of the shape that the block loop of the kernel holds. This is the
    /// number the body reads before the block loop. At `All` the kernel holds every one of them, at
    /// `None` none of them, and at `Fit` those that the vector registers of the target reach.
    pub(crate) fn held(&self) -> i32 {
        match self.hoist {
            Hoist::All => self.inputs * self.outputs,
            Hoist::None => 0,
            Hoist::Fit => held_tables(self.target, self.inputs, self.outputs, self.vectors),
        }
    }

    /// The part of the name of the kernel that names its knobs.
    ///
    /// - `u1h`: one data vector per input, and the coefficients read before the block loop.
    /// - `u2l`: two data vectors per input, and the reads inside the block loop.
    /// - `u2p`: two data vectors per input, with the coefficients the registers reach read before the
    ///   loop.
    /// - `_xor`: beside those, for the kernel that XORs its result into its outputs.
    pub fn impl_(&self) -> String {
        let mut impl_ = knob_h(self.vectors, self.hoist).impl_();
        if self.add {
            impl_.push_str("_xor");
        }
        impl_
    }

    /// The part of the name of a masked kernel that names its setting: the H knob. The H knob is the
    /// only knob left to a kernel whose data vectors are the vectors of the target.
    fn tail_impl(&self) -> &'static str {
        match self.hoist {
            Hoist::All => "tail_h",
            Hoist::Fit => "tail_p",
            Hoist::None => "tail_l",
        }
    }

    /// Fills in the Go declaration of the glue of the kernel, whose name is set, and its comment from
    /// the text doc.
    pub(crate) fn declare(&mut self, doc: String) {
        self.sig = format!(
            "{}(matrix {}, in [][]byte, out [][]byte, start int, n int)",
            self.name, self.target.matrix_type
        );
        self.doc = wrap(&doc, DOC_WIDTH);
    }

    /// The name of a kernel of the target with the shape. The name is built from the prefix of the
    /// target, the shape, and the width of one data vector where the target asks for it in a name. The
    /// argument tail comes last, and it names the family and the knobs.
    pub(crate) fn kernel_name(t: &Target, inputs: i32, outputs: i32, tail: &str) -> String {
        if t.named_width {
            format!("{}_{}x{}_{}_{}", t.prefix, inputs, outputs, t.width, tail)
        } else {
            format!("{}_{}x{}_{}", t.prefix, inputs, outputs, tail)
        }
    }
    /// The kernel of a target with every setting a family does not name held at its unset value, so
    /// that a constructor names only the fields it sets.
    fn empty(target: &'static Target) -> Kernel {
        Kernel {
            name: String::new(),
            target,
            inputs: 0,
            outputs: 0,
            vectors: 0,
            hoist: Hoist::None,
            add: false,
            masked: false,
            doc: Vec::new(),
            sig: String::new(),
            body: None,
            family: KernelFamily::Table,
            args: None,
            mcpu: None,
        }
    }

    /// The kernel of the target and the shape with the settings of the two knobs, of the scheduling
    /// model `model` and of the form. At add false the kernel overwrites its outputs, at true it XORs
    /// its result into them, which its name tells with _xor at the end. The name of the model stands
    /// beside the knobs, where a variant of the search names its model, because the model belongs to
    /// the setting and not to the form. The empty model is the one of the target, whose kernel carries
    /// nothing for it in its name.
    pub(crate) fn new_form(
        target: &'static Target,
        inputs: i32,
        outputs: i32,
        vectors: i32,
        hoist: impl Into<Hoist>,
        model: &str,
        add: bool,
    ) -> Kernel {
        let hoist = hoist.into();
        let mut k = Kernel {
            inputs,
            outputs,
            vectors,
            hoist,
            add,
            ..Kernel::empty(target)
        };
        let mut tail = format!("mlir_{}", knob_h(vectors, hoist).impl_());
        if !model.is_empty() {
            tail.push('_');
            tail.push_str(model);
        }
        if add {
            tail.push_str("_xor");
        }
        k.name = Kernel::kernel_name(target, inputs, outputs, &tail);
        let doc = doc_text(&k);
        k.declare(doc);
        k
    }

    /// The kernel of a family that names its own body. The caller gives the target, the shape and the
    /// name. The two knobs that the rows of a table normally turn are held here at the setting those
    /// families always use.
    pub(crate) fn blank(
        target: &'static Target,
        inputs: i32,
        outputs: i32,
        vectors: i32,
        masked: bool,
        name: String,
    ) -> Kernel {
        Kernel {
            name,
            inputs,
            outputs,
            vectors,
            masked,
            ..Kernel::empty(target)
        }
    }

    /// The masked kernel of the bytes a call leaves below one whole iteration of the kernel. The masked
    /// kernel has the same body of the same shape, and it reads the coefficients where the kernel reads
    /// them. It writes one data vector per input, and the body accesses that vector through the masked
    /// hooks of the target. The lowering builds the kernel for the scheduling model that `model` names.
    /// That is the model of the kernel whose tail the masked kernel writes, so the two builds of a row
    /// are ordered for the same core. A row that names no model gives `None`, and the target orders both
    /// builds.
    pub(crate) fn tail_kernel(k: &Kernel, model: Option<&'static Model>) -> Kernel {
        let mut t = Kernel {
            inputs: k.inputs,
            outputs: k.outputs,
            vectors: 1,
            hoist: k.hoist,
            masked: true,
            mcpu: model.map(|m| m.mcpu),
            ..Kernel::empty(k.target)
        };
        let mut tail = t.tail_impl().to_string();
        if let Some(m) = model {
            tail.push('_');
            tail.push_str(m.short);
        }
        t.name = Kernel::kernel_name(k.target, t.inputs, t.outputs, &tail);
        let doc = tail_doc_text(&t);
        t.declare(doc);
        t
    }

    /// The Go arguments of the kernel, in the order of the registers of the target.
    pub fn call_args(&self) -> &'static [(&'static str, i32)] {
        self.args.unwrap_or(KERNEL_ARGS)
    }

    /// Fills in the Go declaration of the glue of the Leopard kernel, whose name is set, and its
    /// comment from the text doc. The declaration takes two shards and the table of one constant,
    /// which is what the callers of the family hand it.
    pub(crate) fn declare_leo(&mut self, doc: String) {
        let table = self
            .leo()
            .expect("a Leopard kernel names its family")
            .fam
            .table();
        self.sig = format!("{}(x []byte, y []byte, table {table})", self.name);
        self.doc = wrap(&doc, DOC_WIDTH);
    }

    /// Fills in the Go declaration of the glue of the kernel of the binary XOR family, whose name is
    /// set, and its comment from the text doc. The form names the buffers of the declaration. The form
    /// that writes into a third buffer takes the two sources and the destination. The form that adds a
    /// buffer into what it writes takes the destination and its source.
    pub(crate) fn declare_xor(&mut self, form: &crate::xor::XorForm, doc: String) {
        self.sig = format!("{}{}", self.name, form.decl);
        self.doc = wrap(&doc, DOC_WIDTH);
    }
}

/// The column the comment of a generated declaration is wrapped at.
const DOC_WIDTH: usize = 78;

/// The comment of the Go declaration of the glue of k as one paragraph. The shape, the bytes of an
/// iteration and the place the coefficients are read in all come from the knobs, so one text covers
/// every kernel of the table.
pub(crate) fn doc_text(k: &Kernel) -> String {
    let form = if k.add {
        " It reads an output where it writes it and XORs its result into the bytes that stood there."
    } else {
        ""
    };
    format!(
        "{} takes {} inputs and produces {} outputs of a GF(2^8) matrix multiply. One pass of the block \
         loop covers {} bytes, and the kernel multiplies {}. {} {}{} {}",
        k.name,
        k.inputs,
        k.outputs,
        k.bytes(),
        k.target.phrase,
        k.target.matrix.replace("{o}", &k.outputs.to_string()),
        coef_text(k),
        form,
        left_text(k),
    )
}

/// The comment of the Go declaration of the glue of a masked kernel. The kernel writes every byte of
/// the range it is given and no byte outside that range. The text of a masked kernel therefore names
/// the masks instead of the bytes an iteration leaves.
pub(crate) fn tail_doc_text(k: &Kernel) -> String {
    format!(
        "{} takes {} inputs and produces {} outputs of a GF(2^8) matrix multiply. The kernel codes {}. \
         One pass of the block loop covers {} bytes, and the kernel multiplies {}. {} {} {}",
        k.name,
        k.inputs,
        k.outputs,
        TAIL_BYTES_TEXT,
        k.bytes(),
        k.target.phrase,
        k.target.matrix.replace("{o}", &k.outputs.to_string()),
        coef_text(k),
        MASKED_LEFT_TEXT,
    )
}

/// Names the bytes a masked kernel works on, in the comments of the kernels of both families.
pub(crate) const TAIL_BYTES_TEXT: &str =
    "the bytes a call leaves below one whole iteration of the kernel of the shape";

/// Says what a masked kernel leaves alone.
pub(crate) const MASKED_LEFT_TEXT: &str = "The kernel loads and stores every data vector through a mask built from n. The kernel reads and \
     writes no byte below start and no byte at or above start+n.";

/// Says where the block loop of the kernel reads the coefficients of the shape, in sentences of their own.
fn coef_text(k: &Kernel) -> String {
    let count = k.inputs * k.outputs;
    match k.hoist {
        Hoist::All => {
            format!("The kernel reads the {count} coefficients of the shape before the block loop.")
        }
        Hoist::None => {
            format!("The kernel reads the {count} coefficients of the shape inside the block loop.")
        }
        Hoist::Fit => format!(
            "The kernel reads the {count} coefficients of the shape in two places. It reads {held} of \
             them before the block loop, the ones the vector registers of the target reach. The kernel \
             reads the rest inside the loop, right before their use.",
            held = k.held()
        ),
    }
}

/// Says which bytes of out a kernel that is not masked leaves as they were.
pub(crate) fn left_text(k: &Kernel) -> String {
    format!(
        "The kernel leaves the bytes of out from start+(n>>{s})<<{s} on unchanged.",
        s = k.shift()
    )
}

/// Splits the words of `text` into lines of at most `width` columns, breaking between words.
pub(crate) fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        if !line.is_empty() && line.len() + 1 + word.len() > width {
            lines.push(std::mem::take(&mut line));
            line = word.to_string();
            continue;
        }
        if line.is_empty() {
            line = word.to_string();
        } else {
            line.push(' ');
            line.push_str(word);
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// The table kernels of every target, in the order they are written. These are the kernels that a row of
/// the target or a pair of the grid names. The kernels of the rows come first, each with its masked
/// kernel. The forms that XOR into their outputs follow, and then the pairs in the same way. A kernel
/// that two of them name is written once.
pub(crate) fn table_kernels() -> Vec<Kernel> {
    let mut ks: Vec<Kernel> = Vec::new();
    for t in KERNEL_TARGETS {
        let mut wanted = Vec::new();
        for add in [false, true] {
            for r in rows_of(t) {
                let Setting::Table(kn) = r.setting else {
                    continue;
                };
                let k = table_kernel(t, r.shape, kn, r.model, add);
                let tail = (r.tail && !add).then(|| Kernel::tail_kernel(&k, r.model));
                if r.xor || !add {
                    wanted.push(k);
                }
                wanted.extend(tail);
            }
        }
        if t.holds_pairs() {
            let (mut over, mut adds) = (Vec::new(), Vec::new());
            for sh in grid_shapes() {
                let (slim, wide) = grid_pair(t, sh);
                for (k, add) in std::iter::once(slim).chain(wide) {
                    over.push(k);
                    adds.push(add);
                }
            }
            wanted.append(&mut over);
            wanted.append(&mut adds);
        }
        for k in wanted {
            if !ks.iter().any(|held| held.name == k.name) {
                ks.push(k);
            }
        }
    }
    ks
}

/// The file of the package that holds the kernel pair tables of the grid of one architecture, beside the
/// generated kernels of the targets of that architecture.
pub(crate) fn small_file(goarch: &str) -> String {
    format!("galois_gf256_dispatch_small_{goarch}.go")
}

/// The kernel pair tables of every target of `goarch` that holds kernels of the table family. The tables
/// come in the order of `KERNEL_TARGETS`. Each table carries the comment that says what a pair is and how
/// the lowering chooses one. The text follows the head that every generated Go file carries.
pub(crate) fn small_tables(goarch: &str) -> String {
    let lead = if goarch == "arm64" {
        SMALL_LEAD_ARM64
    } else {
        SMALL_LEAD_AMD64
    };
    let mut text = format!("\n{}\n", comment(lead));
    for (n, t) in KERNEL_TARGETS
        .iter()
        .filter(|t| t.goarch == goarch && t.holds_pairs())
        .enumerate()
    {
        if n > 0 {
            text.push('\n');
        }
        text.push_str(&small_table(t));
    }
    text
}

/// The kernel pair table of one target. The table opens with the comment that names it and says what it
/// holds. A row follows for every shape of the grid of 1 to `GRID` inputs and 1 to `GRID` outputs. The
/// rows come counted by the outputs and then by the inputs. A comment stands before the shapes of every
/// count of outputs.
fn small_table(t: &'static Target) -> String {
    let mut text = format!(
        "{}var {} = []gf256Small{{\n",
        comment(&format!("{} {}", t.small, t.small_doc)),
        t.small
    );
    for outputs in 1..=GRID {
        text.push_str(&format!("\t// The shapes of {outputs} outputs.\n"));
        for inputs in 1..=GRID {
            text.push_str(&small_row(t, shape(inputs, outputs)));
        }
    }
    text.push_str("}\n");
    text
}

/// The row of the table that holds the kernel pair of one shape. The row names the shape, the bytes one
/// iteration of its narrow block loop covers, and the two narrow kernels. The row names the two wide
/// kernels too, with the bytes their wider block loop covers. A pair without a wide kernel names none and
/// gives 0 for their pass.
fn small_row(t: &'static Target, sh: Shape) -> String {
    let ((over, add), wide) = grid_pair(t, sh);
    let (wide, wide_add, wide_bytes) = match wide {
        Some((wide, wide_add)) => {
            let bytes = wide.bytes();
            (wide.name, wide_add.name, bytes)
        }
        None => ("nil".to_string(), "nil".to_string(), 0),
    };
    format!(
        "\t{{{}, {}, {}, {}, {}, {}, {}, {}}},\n",
        sh.inputs,
        sh.outputs,
        over.bytes(),
        over.name,
        add.name,
        wide_bytes,
        wide,
        wide_add,
    )
}

/// The column the comment of a generated kernel pair table is broken at.
const SMALL_DOC_WIDTH: usize = 101;

/// The comment above the kernel pair tables of the amd64 architecture, one paragraph per blank line.
const SMALL_LEAD_AMD64: &str = "These are the kernel pairs of the grid that a grouped coding runs on \
     the amd64 tables. One pair stands per shape of 1 to gf256GroupMax inputs and 1 to gf256GroupMax \
     outputs, for each of the three targets that hold kernel pairs of the table family. The rows of \
     those shapes stand in galois_gf256_dispatch_amd64.go and are tried first. Each row holds the \
     setting of its shape that measured fastest over the whole shape. A pair here covers two cases: a \
     shape with no row of the table, and the corner of a matrix that no row of a wider shape \
     covers.\n\nA pair names two kernels that code at most 64 bytes in one pass. Upstream gives a \
     kernel the bytes of one piece of work, a multiple of 64. A pair of the avx2 table also names two \
     wide kernels where the setting of its shape codes more than 64 bytes in one pass. A coding of such a \
     pair runs the wide kernels over the largest multiple of their pass, then the narrow kernels over the \
     rest. The rest is 0 or 64 bytes, so the block of every table stays 64. Where the table has no row of \
     the shape, the pair names the setting that the search of the lowering ranks best for it. The \
     generator narrows that setting to the same count.\n\nThe \
     avx512bw target names no kernel pair table, so it has no pairs here. An encoder of that CPU groups \
     with the pairs of the avx2 table. The comment of gf256Dispatches says the same.";

/// The comment above the kernel pair tables of the arm64 architecture, one paragraph per blank line.
const SMALL_LEAD_ARM64: &str = "These are the kernel pairs of the grid that a grouped coding runs on \
     the NEON tables. One pair stands per shape of 1 to gf256GroupMax inputs and 1 to gf256GroupMax \
     outputs, for each of the two NEON targets. The rows of those shapes stand in \
     galois_gf256_dispatch_arm64.go and are tried first. Each row holds the setting of its shape that \
     measured fastest over the whole shape. A pair here covers two cases: a shape with no row of the \
     table, and the corner of a matrix that no row of a wider shape covers.\n\nA pair names two kernels \
     that code at most 64 bytes in one pass. A pair also names two wide kernels where the setting of its \
     shape codes more than that. A NEON pass holds four data vectors at most, which is 64 bytes. No pair \
     of these tables names a wide kernel. The overwrite kernel of a pair is the kernel that the row of \
     its shape names. The add kernel is the build of that same kernel that binary XORs into its outputs. \
     Where the table has no row of the shape, the pair names the setting that the search of the lowering \
     ranks best for it.\n\nThe pairs of the two tables have the same shape, bytes and knobs row by row, \
     as the rows of the two tables do. The pairs of the second table are the pairs of the first table \
     built for a core that has no ternary XOR of SHA3.";

/// The comment `text` as the lines of a Go comment block. The function breaks the words of every
/// paragraph at `SMALL_DOC_WIDTH` columns behind the `//` that opens a line. A bare `//` line
/// separates two paragraphs.
fn comment(text: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for (n, para) in text.split("\n\n").enumerate() {
        if n > 0 {
            lines.push("//".to_string());
        }
        lines.extend(
            wrap(para, SMALL_DOC_WIDTH)
                .into_iter()
                .map(|line| format!("// {line}")),
        );
    }
    lines.join("\n") + "\n"
}

/// The frame the glue of a kernel declares, and the number of bytes (spare) that the glue moves the
/// stack pointer up before it calls the kernel.
///
/// The kernel uses the stack below the pointer it is entered with. The kernel carries NOSPLIT, so it
/// never checks the stack bound itself. The only stack that Go checked is the frame of the glue. The
/// spare therefore covers the depth of the kernel and the stack the call uses, so that every byte the
/// kernel writes is inside that frame.
pub(crate) fn frame_plan(t: &Target, depth: i64) -> (i64, i64) {
    if depth == 0 {
        return (align_up(FRAME_MARGIN as i64, FRAME_UNIT), 0);
    }
    if t.arm() {
        let spare = align_up(depth + CALL_ARM64, FRAME_UNIT);
        return (
            align_up(spare + depth + FRAME_MARGIN as i64, FRAME_UNIT),
            spare,
        );
    }
    let spare = align_up(depth + CALL_AMD64, FRAME_UNIT);
    (align_up(spare + FRAME_MARGIN as i64, FRAME_UNIT), spare)
}

/// Stack that every frame of a glue function holds beyond what `frame_plan` computes for the call and
/// the kernel.
pub(crate) const FRAME_MARGIN: usize = 128;

/// The alignment of the frame the glue declares.
pub(crate) const FRAME_UNIT: i64 = 16;

/// The stack that an amd64 call uses below the pointer the glue moves to. The alignment moves the
/// pointer down by up to `FRAME_UNIT`-1 bytes, and the call stores the 8-byte return address below it.
const CALL_AMD64: i64 = FRAME_UNIT - 1 + 8;

/// The stack that an arm64 call keeps above the bottom 16 bytes of the frame of the glue, where the
/// prologue of the glue saves its return address.
const CALL_ARM64: i64 = 16;

/// The register in which the amd64 glue keeps the stack pointer of its call.
///
/// The register must be one that the System V convention makes the callee save. The kernel of the
/// call may use a callee-save register and returns that register unchanged at the end of the kernel.
/// The register is not BP. Go keeps BP as the frame pointer that the runtime, the profilers and the
/// debuggers unwind with. The Go assembler saves and restores BP on its own for a glue function with
/// a frame. The register is not R14 or R15 either. Go uses those two for the running goroutine and
/// for dynamic linking.
const SP_SAVE: &str = "BX";

/// The size of the argument frame of the kernel, the top of its last argument. A Leopard kernel holds
/// the bytes its constant argument takes in the family. The type of that argument is a slice of the
/// block on the x86 targets and a pointer to the block on the Arm ones. A kernel of the binary XOR
/// family takes the frame of its form instead. That is what the declaration of every buffer as a slice
/// costs. The glue reads the pointer and one length of the frame and leaves the word of a capacity
/// alone. The `TEXT` line still has to name the whole frame the Go declaration builds.
pub(crate) fn arg_size(k: &Kernel) -> i32 {
    if let KernelFamily::Xor(xor) = &k.family {
        return xor.form.frame;
    }
    let mut size = 0;
    for (name, off) in k.call_args() {
        let width = match &k.family {
            KernelFamily::Leo(leo) if *name == "table" => leo.fam.table_frame(),
            _ => 8,
        };
        size = size.max(off + width);
    }
    size
}

/// The body of the glue function of the kernel, whose `TEXT` line is already written with the frame
/// that holds the stack of the kernel. The glue loads the Go arguments into the registers the calling
/// convention of the target hands them in and calls the kernel bytes.
pub(crate) fn glue(t: &Target, k: &Kernel, spare: i64) -> String {
    if t.arm() {
        return arm64_glue(t, k, spare);
    }
    amd64_glue(t, k, spare)
}

/// The body of the glue function of the kernel, which follows the System V convention. The glue
/// moves the stack pointer up by spare bytes before it aligns the pointer and calls the kernel; see
/// `frame_plan`.
pub(crate) fn amd64_glue(t: &Target, k: &Kernel, spare: i64) -> String {
    let mut b = String::new();
    for (i, (name, off)) in k.call_args().iter().enumerate() {
        b.push_str(&format!("\tMOVQ\t{name}+{off}(FP), {}\n", t.regs[i]));
    }
    b.push_str(&amd64_call(k, spare));
    b
}

/// The lines of an amd64 glue that call the kernel and return. The glue keeps the stack pointer in
/// `SP_SAVE`. It moves the pointer `spare` bytes up, aligns it to 16 bytes, and calls the kernel. Then
/// the glue puts the pointer back before the return. The kernels align nothing themselves, so the
/// register holds the stack pointer the prologue left. That is the pointer the return puts back.
fn amd64_call(k: &Kernel, spare: i64) -> String {
    let mut b = format!("\tMOVQ\tSP, {SP_SAVE}\n");
    if spare > 0 {
        b.push_str(&format!("\tADDQ\t${spare}, SP\n"));
    }
    b.push_str("\tANDQ\t$-16, SP\n");
    b.push_str(&format!("\tCALL\t·{}Kernel(SB)\n", k.name));
    b.push_str(&format!("\tMOVQ\t{SP_SAVE}, SP\n\tRET\n"));
    b
}

/// The body of the glue function of an arm64 kernel. The body follows the Arm procedure call standard.
/// The arguments go into R0 to R4. The call leaves the kernel the return address that the kernel's own
/// `ret` reads, and the kernel saves that address and puts it back in its own frame. The kernel opens a
/// frame of its own below the pointer it is entered with. The glue moves the pointer `spare` bytes up
/// into the frame the `TEXT` line declares before the call, and moves it back down after the call. See
/// `frame_plan`. Go keeps the stack pointer a multiple of 16 across a call, and `spare` is a multiple of
/// 16. The pointer the kernel is entered with is therefore aligned as the pre-index stores of the kernel
/// need it.
pub(crate) fn arm64_glue(t: &Target, k: &Kernel, spare: i64) -> String {
    let mut b = String::new();
    for (i, (name, off)) in k.call_args().iter().enumerate() {
        b.push_str(&format!("\tMOVD\t{name}+{off}(FP), {}\n", t.regs[i]));
    }
    b.push_str(&arm64_call(k, spare));
    b
}

/// The lines of an arm64 glue that call the kernel and return. The glue moves the stack pointer `spare`
/// bytes up, calls the kernel, and moves the pointer back down before the return.
fn arm64_call(k: &Kernel, spare: i64) -> String {
    let mut b = String::new();
    if spare > 0 {
        b.push_str(&format!("\tADD\t${spare}, RSP\n"));
    }
    b.push_str(&format!("\tCALL\t·{}Kernel(SB)\n", k.name));
    if spare > 0 {
        b.push_str(&format!("\tSUB\t${spare}, RSP\n"));
    }
    b.push_str("\tRET\n");
    b
}

/// The count of inputs and the count of outputs of the shape whose kernel gets a slice entry beside it.
/// The shape is the multiply of one buffer by one coefficient. That is the shape of a low level call of
/// the package and of the buffer multiply of the GF(2^8) Leopard codec.
pub(crate) const SLICE_SHAPE: i32 = 1;

/// Reports whether the lowering writes a slice entry beside the kernel. The shape 1x1 does and no other
/// shape does. A kernel of the coefficient-bit family holds the parity coefficients of one matrix inside
/// itself and reads no argument. A kernel of the Leopard or the binary XOR family takes its buffers
/// outright. Neither is reached with the arguments of a low level call, so neither gets an entry.
pub(crate) fn has_slice_entry(k: &Kernel) -> bool {
    matches!(k.family, KernelFamily::Table)
        && k.body.is_none()
        && k.inputs == SLICE_SHAPE
        && k.outputs == SLICE_SHAPE
}

/// The name of the slice entry of the kernel: the name of the kernel with `_slice` behind it.
pub(crate) fn slice_name(k: &Kernel) -> String {
    format!("{}_slice", k.name)
}

/// The Go declaration of the slice entry of the kernel, which takes the coefficient argument, the two
/// shards as plain slices and the count of bytes to code.
pub(crate) fn slice_sig(k: &Kernel) -> String {
    format!(
        "{}(matrix {}, in []byte, out []byte, n int)",
        slice_name(k),
        k.target.matrix_type
    )
}

/// The comment of the Go declaration of the slice entry of the kernel.
pub(crate) fn slice_doc_text(k: &Kernel) -> String {
    let form = if k.add {
        " The kernel behind the entry reads each output where the kernel writes it. The kernel binary \
         XORs its result into the bytes that stood there."
    } else {
        ""
    };
    format!(
        "{} multiplies the bytes [0, n) of in by the coefficient the argument matrix holds and {} One \
         pass of the block loop covers {} bytes. The kernel of the shape reads its two shards as lists \
         of one entry each. One entry of such a list holds the three words of a slice header: the base \
         pointer, the count and the capacity of the bytes. The entry hands the kernel the address of its \
         own in argument as the list of one shard, and the same for out.{} {}",
        slice_name(k),
        if k.add {
            "adds the product into the bytes that stand in out."
        } else {
            "writes the product into out."
        },
        k.bytes(),
        form,
        slice_left_text(k),
    )
}

/// Says which bytes of out the slice entry of a kernel leaves as they were. The entry hands the kernel the
/// constant zero for the start of the range, so the count that names those bytes holds no start.
fn slice_left_text(k: &Kernel) -> String {
    left_text(k).replace("start+", "")
}

/// The comment of the Go declaration of the slice entry of the kernel. The comment is wrapped to the
/// width of the declaration and stands behind the `//` that opens a comment block.
pub(crate) fn slice_doc(k: &Kernel) -> String {
    wrap(&slice_doc_text(k), DOC_WIDTH).join("\n// ")
}

/// The offsets in the argument area of the slice entry of the two shards whose header the kernel reads
/// as its list, and of the byte count. The coefficient argument stands where it stands in the kernel of
/// the shape too, at the head of the area.
const SLICE_IN: i32 = 24;
const SLICE_OUT: i32 = 48;
const SLICE_N: i32 = 72;

/// The bytes of the argument area of the slice entry: the coefficient slice, the two shard slices and the
/// byte count.
pub(crate) const SLICE_ARG_SIZE: i32 = SLICE_N + 8;

/// The frame the slice entry of a kernel declares. A kernel that reaches no stack is entered by a jump,
/// so its entry allocates nothing of its own. The stack pointer the entry was started with is the one the
/// kernel is entered with. The return of the kernel goes back to the caller of the entry. A kernel that
/// does reach stack is called, and the call needs the frame that `frame_plan` computed.
pub(crate) fn slice_frame(depth: i64, frame: i64) -> i64 {
    if depth == 0 {
        return 0;
    }
    frame
}

/// The body of the glue function of the slice entry of the kernel. The `TEXT` line of the entry is
/// already written with the frame of `slice_frame`. The glue loads the coefficient argument and the byte
/// count out of its argument area. The glue hands the kernel the address of its own `in` argument and the
/// address of its own `out` argument. Those two addresses are the shard lists of one entry that the
/// kernel reads them in. The glue gives the kernel the start of the range as the constant zero, because a
/// slice entry starts at zero. `tail` says that the entry reaches the kernel with a jump of its own. An
/// entry whose kernel reaches no stack does that.
pub(crate) fn slice_glue(t: &Target, k: &Kernel, spare: i64, tail: bool) -> String {
    if t.arm() {
        return arm64_slice_glue(t, k, spare, tail);
    }
    amd64_slice_glue(t, k, spare, tail)
}

/// The body of the glue function of the slice entry of an x86-64 kernel. The body follows the System V
/// convention as `amd64_glue` does. The body zeroes the register that the kernel reads the start of the
/// range from, by binary XOR of that register with itself. The tail form jumps to the kernel, which needs
/// no spare and leaves the stack pointer of the caller of the entry untouched.
pub(crate) fn amd64_slice_glue(t: &Target, k: &Kernel, spare: i64, tail: bool) -> String {
    let mut b = String::new();
    b.push_str(&format!("\tMOVQ\tmatrix_base+0(FP), {}\n", t.regs[0]));
    b.push_str(&format!("\tLEAQ\tin_base+{SLICE_IN}(FP), {}\n", t.regs[1]));
    b.push_str(&format!(
        "\tLEAQ\tout_base+{SLICE_OUT}(FP), {}\n",
        t.regs[2]
    ));
    let start = t.regs[3];
    b.push_str(&format!("\tXORL\t{start}, {start}\n"));
    b.push_str(&format!("\tMOVQ\tn+{SLICE_N}(FP), {}\n", t.regs[4]));
    if tail {
        b.push_str(&format!("\tJMP\t·{}Kernel(SB)\n", k.name));
        return b;
    }
    b.push_str(&amd64_call(k, spare));
    b
}

/// The body of the glue function of the slice entry of an arm64 kernel. The body follows the Arm
/// procedure call standard as `arm64_glue` does. The body moves the constant zero into the register that
/// the kernel reads the start of the range from. The tail form branches to the kernel, which keeps the
/// link register of the caller of the entry in place for the return of the kernel.
pub(crate) fn arm64_slice_glue(t: &Target, k: &Kernel, spare: i64, tail: bool) -> String {
    let mut b = String::new();
    b.push_str(&format!("\tMOVD\tmatrix_base+0(FP), {}\n", t.regs[0]));
    b.push_str(&format!("\tMOVD\t$in_base+{SLICE_IN}(FP), {}\n", t.regs[1]));
    b.push_str(&format!(
        "\tMOVD\t$out_base+{SLICE_OUT}(FP), {}\n",
        t.regs[2]
    ));
    b.push_str(&format!("\tMOVD\t$0, {}\n", t.regs[3]));
    b.push_str(&format!("\tMOVD\tn+{SLICE_N}(FP), {}\n", t.regs[4]));
    if tail {
        b.push_str(&format!("\tB\t·{}Kernel(SB)\n", k.name));
        return b;
    }
    b.push_str(&arm64_call(k, spare));
    b
}

/// The lines of the table the Go package reads to reach the slice entry of a kernel of the shape 1x1.
/// The key of a row is the entry point of the list entry of the same kernel. `rows` holds one line per
/// kernel, as `slice_row` writes it. The key is the entry point of a function value, which is what the
/// dispatch table of a table kernel and the table below agree on.
pub(crate) fn slice_table(rows: &str) -> String {
    format!(
        "\n// gf256SliceOf1x1 holds the slice entry of every generated kernel of the shape 1x1 of this\n\
         // architecture, keyed on the entry point of the list entry of the same kernel. The lowering\n\
         // writes a kernel of the shape and its slice entry in one run. A dispatch table therefore\n\
         // never names a kernel whose slice entry is missing from gf256SliceOf1x1. This is why a low\n\
         // level call holds no name of a kernel.\n\
         var gf256SliceOf1x1 = map[uintptr]gf256SliceFunc{{\n{rows}}}\n"
    )
}

/// The key a kernel of the shape 1x1 is held under in that table, with the colon that closes it. The
/// key is the call of the helper that reads the entry point of a function value, and that call names
/// the kernel.
pub(crate) fn slice_key(k: &Kernel) -> String {
    format!("gf256FuncEntry({}):", k.name)
}

/// The line of that table for one kernel of the shape 1x1. The key is padded to `width` so that every
/// value of the table starts in the same column, which is what the formatter of Go writes.
pub(crate) fn slice_row(k: &Kernel, width: usize) -> String {
    format!("\t{:width$} {},\n", slice_key(k), slice_name(k))
}

/// Rounds `n` up to the next multiple of `unit`.
pub(crate) fn align_up(n: i64, unit: i64) -> i64 {
    (n + unit - 1) / unit * unit
}

impl Target {
    /// The flags only `llc` lowers the kernel named `name` with: those of `llc`, unless `llc_skip`
    /// names the kernel or its overwrite form.
    pub(crate) fn llc_flags(&self, name: &str) -> &'static [&'static str] {
        let overwrite = name.strip_suffix("_xor").unwrap_or(name);
        if self.llc_skip.contains(&overwrite) {
            &[]
        } else {
            self.llc
        }
    }

    /// Reports whether the target is a 64-bit Arm one, whose kernel bytes hold the machine code of
    /// the Arm procedure call standard and whose glue follows it.
    pub(crate) fn arm(&self) -> bool {
        self.goarch == "arm64"
    }

    /// Reports whether the target holds the kernel pairs of the grid of 1 to `GRID` inputs and 1 to
    /// `GRID` outputs. The `small` table of the target names those pairs. A target that names no such
    /// table holds no kernel of the grid either. The dispatch of the Go package reaches a target with
    /// no row of the shape only through those pairs. A target with no `small` table is therefore
    /// reached only by a row of its own shape. Every other shape of the CPU group of such a target
    /// runs on the pairs of the target behind it.
    pub(crate) fn holds_pairs(&self) -> bool {
        !self.small.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel of the table of kernels `ks` that carries `name`. The tests name a kernel by the text of
    /// the name its generated files carry.
    fn named<'a>(ks: &'a [Kernel], name: &str) -> Option<&'a Kernel> {
        ks.iter().find(|k| k.name == name)
    }

    /// Reports whether the table of kernels `ks` holds a kernel named `name`.
    fn holds(ks: &[Kernel], name: &str) -> bool {
        named(ks, name).is_some()
    }

    /// Every kernel an `llc_skip` list names is one the lower command writes for its target, so a
    /// renamed kernel cannot drop out of the list unseen.
    #[test]
    fn every_kernel_of_an_llc_skip_list_is_written_for_its_target() {
        let ks = table_kernels();
        for t in KERNEL_TARGETS {
            let cbit = crate::cbit::cbit_kernel_names(t.goarch);
            for name in t.llc_skip {
                let of_target = name.starts_with(&format!("{}_", t.prefix));
                let written = holds(&ks, name) || cbit.iter().any(|n| n == name);
                assert!(
                    of_target && written,
                    "{} skips {name}, which it does not write",
                    t.name
                );
            }
        }
    }

    /// A kernel of an `llc_skip` list takes none of the flags of `llc`, in both of its forms, and
    /// every other kernel of the target takes all of them.
    #[test]
    fn the_llc_flags_of_a_kernel_follow_the_skip_list() {
        let none: &[&str] = &[];
        assert_eq!(AVX2.llc_flags("mulAvx2_9x4_mlir_u1l"), none);
        assert_eq!(AVX2.llc_flags("mulAvx2_9x4_mlir_u1l_xor"), none);
        assert_eq!(
            AVX2.llc_flags("mulAvx2_10x4_mlir_u1l"),
            MACHINE_COMBINER_OFF
        );
        assert_eq!(
            AVX2.llc_flags("mulAvx2_10x4_mlir_u1l_xor"),
            MACHINE_COMBINER_OFF
        );
    }

    /// The settings of the two knobs as the names of the variants of the search that run them.
    fn setting_names(knobs: &[Knob]) -> Vec<String> {
        knobs.iter().map(|k| k.impl_()).collect()
    }

    /// Checks the count of coefficients that the block loop of a kernel of the partial hold keeps in its
    /// vector registers. The test also checks the settings of the H knob that the search of a shape
    /// therefore times.
    ///
    /// The count is the one the hand-written kernel of upstream holds for 10x2 at two data vectors. The
    /// count is nothing for a loop whose accumulators and data vectors fill every register. The count is
    /// the whole count of the shape where the registers reach all the tables of the shape. The count is
    /// nothing for a target whose coefficient is the word of an affine transform instead of the pair of
    /// nibble tables of a multiply that reads no operand.
    #[test]
    fn held_tables_counts_what_the_block_loop_holds() {
        // The iteration holds the accumulators of the two outputs and the two data vectors with their
        // nibble copies. With the tables of one coefficient, the mask and the product, these take 14 of
        // the 32 registers. The 18 left hold 18 of the 40 tables of the shape: 9 of its 20 coefficients.
        assert_eq!(held_tables(&NEON, 10, 2, 2), 9);
        // The widest iteration of 8x4 holds 16 accumulators and 12 registers of data.
        assert_eq!(held_tables(&NEON, 8, 4, 4), 0);
        // The registers reach every table of 2x2 at one data vector.
        assert_eq!(held_tables(&NEON, 2, 2, 1), 4);
        // A coefficient of a GFNI target is the affine transform of the multiply, which the loop reads
        // as an operand of the instruction it calls the multiply with.
        assert_eq!(held_tables(&GFNI512, 10, 2, 2), 0);
        // The partial hold stands between the two settings of the flag wherever it holds a count that
        // is neither none of the tables nor all of them.
        assert_eq!(
            setting_names(&ranked_knobs(&NEON, 10, 2)),
            [
                "u1h", "u1p", "u1l", "u2h", "u2p", "u2l", "u4h", "u4p", "u4l"
            ],
        );
        assert_eq!(
            setting_names(&ranked_knobs(&NEON, 2, 2)),
            ["u1h", "u1l", "u2h", "u2l", "u4h", "u4l"],
        );
        assert_eq!(
            setting_names(&ranked_knobs(&GFNI512, 10, 2)),
            ["u1h", "u1l", "u2h", "u2l"],
        );
        // The tables of 12x3 fill more than twice the registers of the NEON target, so its kernel table
        // reads every one of them inside the block loop. The partial hold is the setting that keeps the
        // search from timing only a kernel that reads all 72 tables in every pass.
        assert_eq!(
            setting_names(&ranked_knobs(&NEON, 12, 3)),
            ["u1p", "u1l", "u2p", "u2l", "u4p", "u4l"],
        );
    }

    /// A kernel of the shape of a GFNI kernel that keeps its coefficient matrices on the stack. The
    /// body opens with six pushes and one sub of the stack pointer. The body stores the matrices at the
    /// bottom of that area and ends with the epilogue that gives the area back.
    const SPILL_KERNEL: &str = r#"
	push rbp
	push r15
	push r14
	push r13
	push r12
	push rbx
	sub rsp, 0xe88
	vmovups zmm0, zmmword ptr [rsp]
	vmovups zmm1, zmmword ptr [rsp + 0x20]
	vmovups zmm2, zmmword ptr [rsp + 0x40]
	vpxorq zmm3, zmm3, zmm3
	vmovups zmmword ptr [rdi], zmm3
	add rsp, 0xe88
	pop rbx
	pop r12
	pop r13
	pop r14
	pop r15
	pop rbp
	ret
"#;

    /// Checks that `max_stack_amd64` counts the six pushes and the sub of the stack pointer: the
    /// bottom of the area is 3768 bytes below the pointer the kernel is entered with.
    #[test]
    fn max_stack_counts_the_spill() {
        let depth =
            crate::asm::max_stack_amd64(SPILL_KERNEL).expect("the spill kernel failed the follow");
        assert_eq!(depth, 6 * 8 + 0xe88);
    }

    /// Checks that every byte of a deep kernel stays inside the frame of its glue. The alignment
    /// moves the pointer down by up to FRAME_UNIT-1 bytes, the call stores the 8-byte return address,
    /// and the kernel then uses depth bytes. The frame is the only stack that Go checked, and the
    /// kernel never checks the stack bound itself.
    #[test]
    fn frame_plan_keeps_the_kernel_inside_the_frame() {
        let depth =
            crate::asm::max_stack_amd64(SPILL_KERNEL).expect("the spill kernel failed the follow");
        let (_, spare) = frame_plan(&GFNI512, depth);
        let deepest = spare - (FRAME_UNIT - 1) - 8 - depth;
        assert!(
            deepest >= 0,
            "a kernel of {depth} bytes reaches {} bytes below the bottom of the frame: the glue calls it with {spare} bytes of spare",
            -deepest
        );
    }

    /// Checks the order of the glue body:
    ///
    /// - load the arguments
    /// - save the pointer in the register that holds the pointer across the call
    /// - move the pointer up by the spare
    /// - align the pointer
    /// - call the kernel
    /// - put the pointer back from that register
    ///
    /// The body never names BP, which the prologue and the epilogue of the Go assembler own.
    #[test]
    fn glue_moves_the_pointer_into_the_frame() {
        let mut k = Kernel {
            name: "mulGFNI_8x8_64_mlir_u2h".into(),
            target: &GFNI512,
            inputs: 8,
            outputs: 8,
            vectors: 2,
            hoist: Hoist::All,
            add: false,
            masked: false,
            doc: Vec::new(),
            sig: String::new(),
            body: None,
            family: KernelFamily::Table,
            args: None,
            mcpu: None,
        };
        k.declare(String::new());
        let depth =
            crate::asm::max_stack_amd64(SPILL_KERNEL).expect("the spill kernel failed the follow");
        let (_, spare) = frame_plan(&GFNI512, depth);
        let body = amd64_glue(&GFNI512, &k, spare);

        let add = body
            .find(&format!("\tADDQ\t${spare}, SP\n"))
            .expect("the glue is missing a step");
        let and = body
            .find("\tANDQ\t$-16, SP\n")
            .expect("the glue is missing a step");
        let call = body
            .find("\tCALL\t·mulGFNI_8x8_64_mlir_u2hKernel(SB)\n")
            .expect("the glue is missing a step");
        let back = body
            .find(&format!("\tMOVQ\t{SP_SAVE}, SP\n"))
            .expect("the glue is missing a step");
        let save = body
            .find(&format!("\tMOVQ\tSP, {SP_SAVE}\n"))
            .expect("the glue is missing a step");
        assert!(
            add < and && and < call && call < back,
            "the glue must move the pointer up, align it, call and put the pointer back, in that order:\n{body}"
        );
        assert!(
            save < add,
            "the glue must save the pointer before it moves the pointer:\n{body}"
        );
        assert!(
            body.starts_with("\tMOVQ\tmatrix_base+0(FP), DI\n"),
            "the glue must load the arguments before it moves the pointer:\n{body}"
        );
        assert!(
            !body.contains("BP"),
            "the glue must leave the frame pointer to the assembler, which saves and restores it:\n{body}"
        );
    }

    /// Checks that an amd64 target without AVX-512 turns AVX-512 off in its features. The scheduling
    /// models of the search and a pinned model can be CPUs with AVX-512. Without the AVX-512 feature of
    /// the target, `llc` would use the registers above the 16 that AVX2 encodes. A CPU of the target
    /// lacks those registers.
    #[test]
    fn a_target_without_avx512_turns_it_off() {
        for t in [&GFNI512, &GFNI256, &AVX2, &AVX512BW] {
            assert!(
                t.attrs.contains(&"+avx512f") || t.attrs.contains(&"-avx512f"),
                "{} neither asks for AVX-512 nor turns it off: {:?}",
                t.name,
                t.attrs
            );
        }
    }

    /// Checks the order of the arm64 glue body:
    ///
    /// - load the arguments into R0 to R4
    /// - move the pointer up by the spare
    /// - call the kernel
    /// - put the pointer back
    /// - return
    ///
    /// The call leaves the kernel the return address its own `ret` reads, and the kernel saves that
    /// address in its own frame.
    #[test]
    fn arm64_glue_moves_the_pointer_into_the_frame() {
        let mut k = Kernel {
            name: "mulNeon_8x8_mlir_u2h".into(),
            target: &NEON,
            inputs: 8,
            outputs: 8,
            vectors: 2,
            hoist: Hoist::All,
            add: false,
            masked: false,
            doc: Vec::new(),
            sig: String::new(),
            body: None,
            family: KernelFamily::Table,
            args: None,
            mcpu: None,
        };
        k.declare(String::new());
        let depth = crate::asm::max_stack_arm64(ARM_SPILL_KERNEL)
            .expect("the spill kernel failed the follow");
        let (frame, spare) = frame_plan(&NEON, depth);
        let body = arm64_glue(&NEON, &k, spare);
        assert_eq!(
            spare % FRAME_UNIT,
            0,
            "the glue moves the pointer by {spare}"
        );
        assert_eq!(
            frame % FRAME_UNIT,
            0,
            "the frame of {frame} is no multiple of 16"
        );
        // The whole of the stack the kernel reaches must sit inside the frame. The glue moves the
        // pointer up by the spare before the call, and the kernel then works the depth below the pointer
        // it is entered with.
        assert!(
            frame >= spare + depth + FRAME_MARGIN as i64,
            "a kernel of {depth} bytes reaches past the frame of {frame} its glue declares"
        );
        let add = body
            .find(&format!("\tADD\t${spare}, RSP\n"))
            .expect("the glue is missing a step");
        let call = body
            .find("\tCALL\t·mulNeon_8x8_mlir_u2hKernel(SB)\n")
            .expect("the glue is missing a step");
        let sub = body
            .find(&format!("\tSUB\t${spare}, RSP\n"))
            .expect("the glue is missing a step");
        assert!(
            add < call && call < sub,
            "the glue must move the pointer up, call, and put the pointer back, in that order:\n{body}"
        );
        assert!(
            body.starts_with("\tMOVD\tmatrix_base+0(FP), R0\n"),
            "the glue must load the arguments before it moves the pointer:\n{body}"
        );
        assert!(
            body.ends_with("\tRET\n"),
            "the glue must end with the return:\n{body}"
        );
    }

    /// An arm64 kernel that opens a frame of its own with a pre-index store pair. The kernel works that
    /// frame with the vector registers it has no room for, and gives the space back with a post-index
    /// load pair.
    const ARM_SPILL_KERNEL: &str = r#"
	stp	x29, x30, [sp, #-0x50]!
	str	q29, [sp, #0x10]
	str	q30, [sp, #0x20]
	ldr	q29, [sp, #0x10]
	ldr	q30, [sp, #0x20]
	ldp	x29, x30, [sp], #0x50
	ret
"#;

    /// Checks that the frame of an arm64 glue function holds the stack its kernel reaches. The glue
    /// moves the pointer up by the spare before the call. The kernel then works `depth` bytes below the
    /// pointer it is entered with. The frame is the only stack that Go checked, and the kernel carries
    /// NOSPLIT.
    #[test]
    fn arm64_frame_plan_keeps_the_kernel_inside_the_frame() {
        let depth = crate::asm::max_stack_arm64(ARM_SPILL_KERNEL)
            .expect("the spill kernel failed the follow");
        assert_eq!(depth, 0x50 + 2 * crate::asm::STACK_ACCESS);
        let (frame, spare) = frame_plan(&NEON, depth);
        assert!(
            frame >= spare + depth,
            "a kernel of {depth} bytes reaches past the frame of {frame} its glue declares with \
             {spare} bytes of spare"
        );
    }

    /// Checks the glue of the slice entry of an arm64 kernel of the shape 1x1. The glue loads the
    /// coefficient argument and the byte count out of its own argument area. The glue moves the address
    /// of its own `in` argument and the address of its own `out` argument into the two registers the
    /// kernel reads its shard lists from. The glue gives the register of the start of the range the
    /// constant zero. The kernel of the shape reaches no stack, so the entry reaches the kernel with a
    /// branch of its own. The entry keeps no frame, so the link register of the caller of the entry
    /// stays in place for the return of the kernel.
    #[test]
    fn arm64_slice_glue_hands_the_call_its_own_arguments_to_the_kernel() {
        let k = Kernel::new_form(&NEON, SLICE_SHAPE, SLICE_SHAPE, 2, true, "", false);
        assert!(has_slice_entry(&k), "the shape 1x1 names no slice entry");
        assert_eq!(
            slice_sig(&k),
            "mulNeon_1x1_mlir_u2h_slice(matrix []byte, in []byte, out []byte, n int)"
        );
        let body = arm64_slice_glue(&NEON, &k, 0, true);
        assert!(
            body.starts_with("\tMOVD\tmatrix_base+0(FP), R0\n"),
            "the glue must load the coefficient argument first:\n{body}"
        );
        for want in [
            "\tMOVD\t$in_base+24(FP), R1\n",
            "\tMOVD\t$out_base+48(FP), R2\n",
            "\tMOVD\t$0, R3\n",
            "\tMOVD\tn+72(FP), R4\n",
            "\tB\t·mulNeon_1x1_mlir_u2hKernel(SB)\n",
        ] {
            assert!(body.contains(want), "the glue holds no {want:?}:\n{body}");
        }
        assert!(
            !body.contains("CALL") && !body.contains("RET"),
            "an entry that reaches its kernel with a branch names neither a call nor a return:\n{body}"
        );
        assert_eq!(
            slice_frame(0, 128),
            0,
            "the entry of a kernel that reaches no stack keeps no frame"
        );
        assert_eq!(
            slice_frame(64, 176),
            176,
            "the entry of a kernel that reaches stack keeps the frame of the call"
        );
        // The address of an argument stands inside the argument area of the slice entry, which holds the
        // two shard lists of one entry the kernel reads.
        assert_eq!(SLICE_ARG_SIZE, 80);
        assert_eq!(
            slice_row(&k, slice_key(&k).len()),
            "\tgf256FuncEntry(mulNeon_1x1_mlir_u2h): mulNeon_1x1_mlir_u2h_slice,\n"
        );
    }

    /// Checks the same glue of an x86-64 kernel, which follows the System V convention. The glue zeroes
    /// the register the kernel reads the start of the range from, by binary XOR of that register with
    /// itself. The tail form jumps to the kernel without touching the stack pointer. The form of a
    /// kernel that does reach stack moves the pointer up by the spare and aligns it before the call, as
    /// in `amd64_glue`. That form puts the pointer back from the register that holds the pointer across
    /// the call.
    #[test]
    fn amd64_slice_glue_hands_the_call_its_own_arguments_to_the_kernel() {
        let k = Kernel::new_form(&GFNI512, SLICE_SHAPE, SLICE_SHAPE, 1, true, "", true);
        assert!(has_slice_entry(&k), "the add form names no slice entry");
        assert_eq!(
            slice_sig(&k),
            "mulGFNI_1x1_64_mlir_u1h_xor_slice(matrix []uint64, in []byte, out []byte, n int)"
        );
        let tail = amd64_slice_glue(&GFNI512, &k, 0, true);
        for want in [
            "\tMOVQ\tmatrix_base+0(FP), DI\n",
            "\tLEAQ\tin_base+24(FP), SI\n",
            "\tLEAQ\tout_base+48(FP), DX\n",
            "\tXORL\tCX, CX\n",
            "\tMOVQ\tn+72(FP), R8\n",
            "\tJMP\t·mulGFNI_1x1_64_mlir_u1h_xorKernel(SB)\n",
        ] {
            assert!(
                tail.contains(want),
                "the tail form holds no {want:?}:\n{tail}"
            );
        }
        assert!(
            !tail.contains("SP") && !tail.contains("CALL"),
            "the tail form must leave the stack pointer of the caller alone:\n{tail}"
        );
        let called = amd64_slice_glue(&GFNI512, &k, 32, false);
        for want in [
            "\tMOVQ\tSP, BX\n",
            "\tADDQ\t$32, SP\n",
            "\tANDQ\t$-16, SP\n",
            "\tCALL\t·mulGFNI_1x1_64_mlir_u1h_xorKernel(SB)\n",
            "\tMOVQ\tBX, SP\n",
            "\tRET\n",
        ] {
            assert!(
                called.contains(want),
                "the called form holds no {want:?}:\n{called}"
            );
        }
        for body in [tail, called] {
            assert!(
                !body.contains("start+"),
                "a slice entry starts at zero and reads no start argument:\n{body}"
            );
        }
    }

    /// Checks which kernels the lowering writes a slice entry beside. The shape 1x1 of the table family
    /// gets one in both of its forms and with its masked partner. No other shape gets one, and no kernel
    /// of a family that reads no shard list of one entry gets one.
    #[test]
    fn only_the_kernels_of_the_shape_1x1_get_a_slice_entry() {
        let one = Kernel::new_form(&NEON, SLICE_SHAPE, SLICE_SHAPE, 2, true, "", false);
        assert!(has_slice_entry(&one));
        assert!(has_slice_entry(&Kernel::tail_kernel(&one, None)));
        assert!(has_slice_entry(&Kernel::new_form(
            &GFNI512,
            SLICE_SHAPE,
            SLICE_SHAPE,
            1,
            true,
            "",
            true
        )));
        assert!(
            !has_slice_entry(&Kernel::new_form(&NEON, 2, 1, 2, false, "", false)),
            "a kernel of another shape was given a slice entry"
        );
        // The coefficient-bit family writes its body itself and reads no coefficient argument.
        let mut cbit = Kernel::blank(
            &NEON,
            SLICE_SHAPE,
            SLICE_SHAPE,
            2,
            false,
            "cbitMatrix1x1".into(),
        );
        cbit.body = Some(String::new());
        assert!(
            !has_slice_entry(&cbit),
            "a kernel of the coefficient-bit family was given a slice entry"
        );
        let ks = table_kernels();
        let mut entries: Vec<&str> = Vec::new();
        for k in &ks {
            if has_slice_entry(k) {
                entries.push(k.name.as_str());
            }
        }
        for want in [
            "mulNeon_1x1_mlir_u2h",
            "mulNeon_1x1_mlir_u2h_xor",
            "mulNeonNoSHA3_1x1_mlir_u2h",
            "mulGFNI_1x1_64_mlir_u1h",
            "mulGFNI_1x1_64_mlir_u1h_xor",
            "mulGFNI256_1x1_32_mlir_u1h",
            "mulGFNI256_1x1_32_mlir_u1h_xor",
            "mulAvx2_1x1_mlir_u1h",
            "mulAvx2_1x1_mlir_u1h_xor",
        ] {
            assert!(
                entries.contains(&want),
                "the kernel {want} of the table holds no slice entry: {entries:?}"
            );
        }
        assert!(
            entries.iter().all(|n| n.contains("_1x1")),
            "a kernel of another shape was given a slice entry: {entries:?}"
        );
    }

    /// Checks the words of a generated comment: the shape, the bytes of an iteration, the place the
    /// coefficients are read, and the bytes the kernel leaves alone.
    #[test]
    fn doc_text_names_the_knobs() {
        let ks = table_kernels();
        let k = named(&ks, "mulGFNI_5x4_64_mlir_u2l").expect("the row of 5x4");
        assert_eq!(
            k.doc[0],
            "mulGFNI_5x4_64_mlir_u2l takes 5 inputs and produces 4 outputs of a GF(2^8)"
        );
        let doc = k.doc.join(" ");
        assert!(doc.contains("covers 128 bytes"), "{:?}", k.doc);
        assert!(
            doc.contains("coefficients of the shape inside the block loop"),
            "{:?}",
            k.doc
        );
        assert!(doc.contains("start+(n>>7)<<7"), "{:?}", k.doc);
    }
}
