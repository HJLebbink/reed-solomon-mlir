//! The module holds the kernels of the table family: the targets that the machine code of
//! `galois_gf256_amd64.s` is written for, and the shapes and knob settings each target holds. The
//! module also holds the text of the assembly and of the glue of one kernel.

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
        if flag {
            Hoist::All
        } else {
            Hoist::None
        }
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

const fn shape(inputs: i32, outputs: i32) -> Shape {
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
    /// Whether the target file holds the masked hooks `@loadvm` and `@storevm` of the bytes a call
    /// leaves. Those hooks let a kernel of this target have a masked kernel of those bytes.
    pub can_tail: bool,
    /// The count of vector registers a kernel of the target may hold values in, which says how many
    /// coefficients the block loop can keep before it starts to spill.
    pub vector_regs: i32,
    /// The shapes whose kernel beat what the package runs without that kernel, on a machine of the
    /// target. A timing search decided the list. The list covers the sets a storage server with 4
    /// parity shards runs. It covers the rebuild of a server of 4 to 11 data shards with one to three
    /// shards lost. It covers the encode of small, square and wide sets of up to 10 drives.
    /// `table_kernels` emits the kernels of these shapes first and adds the grid of small shapes that
    /// they leave out.
    pub shapes: &'static [Shape],
    /// The shapes whose add form a coding call of the package needs for its own shape. The add kernel
    /// reads each of its outputs where the kernel writes it and XORs its result into the bytes that
    /// stood there. Only the shapes of the calls that accumulate into their outputs are here.
    pub add_shapes: &'static [Shape],
    /// The settings of the two knobs the table pins for the overwrite form of a shape. The table keeps
    /// the variants of a shape whose machine code the target can pay for. The widest iteration costs
    /// one register per data vector of the target and about one instruction per coefficient and data
    /// vector. The kept pair holds the fastest variant of the shape on one of the machines of the
    /// target and the next of them. The next one is the setting to fall back on when the other
    /// measures worse on a later CPU. A shape that `shapes` holds and this table does not name keeps
    /// what `search_knobs` returns.
    pub knobs: &'static [(Shape, &'static [Knob])],
    /// The settings of the two knobs the table pins for the add form of a shape, the way `knobs` pins
    /// those of the overwrite form. The shapes of 12 inputs take the setting their overwrite row runs,
    /// because the extra read of an output costs a vector register beside theirs.
    pub add_knobs: &'static [(Shape, &'static [Knob])],
    /// The kernels of the table of the target that have a masked kernel of their own. A row names the
    /// shape and the knobs of the kernel whose tail that masked kernel writes. A call of such a shape
    /// leaves enough bytes below its last whole iteration that the masked pass measures faster than
    /// the byte loop the package runs instead. A kernel that no row names has no masked kernel, and
    /// the bytes its call leaves go the way the package otherwise goes.
    pub tail_rows: &'static [(Shape, Knob)],
    /// The scheduling models the table pins for a shape of the target, where a row is ordered for
    /// another core than the one of its target. The model of a row takes the place of the model of the
    /// target for every kernel of the shape. The name of such a kernel carries the short name of the
    /// model beside the knobs of its setting, the way a variant of the search carries it. A target
    /// whose rows name no model is lowered for its own model everywhere, and its kernels name no
    /// model.
    pub models: &'static [(Shape, &'static Model)],
    /// The settings of the two knobs that the kernel pair of a shape of the grid runs. An entry is
    /// there for a shape whose pair runs another setting than the one `grid_knob` arrives at without
    /// the entry. The shape has a row in the dispatch table of the Go package, and the pair of the
    /// shape runs the setting of that row. The ranking of the shape does not put that setting first.
    /// A shape whose pair runs that first setting is absent from this table.
    pub small_knobs: &'static [(Shape, Knob)],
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
    can_tail: true,
    vector_regs: 32,
    shapes: SHAPES_GFNI512,
    add_shapes: ADD_SHAPES_IDX,
    knobs: KNOBS_GFNI512,
    add_knobs: ADD_KNOBS_GFNI512,
    tail_rows: TAIL_ROWS_GFNI512,
    models: MODELS_GFNI512,
    small_knobs: SMALL_KNOBS_GFNI512,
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
    can_tail: false,
    vector_regs: 16,
    shapes: SHAPES_GFNI256,
    add_shapes: ADD_SHAPES_GFNI256,
    knobs: KNOBS_GFNI256,
    add_knobs: &[],
    tail_rows: &[],
    models: MODELS_GFNI256,
    small_knobs: SMALL_KNOBS_GFNI256,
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
    can_tail: false,
    vector_regs: 16,
    shapes: SHAPES_AVX2,
    add_shapes: ADD_SHAPES_AVX2,
    knobs: KNOBS_AVX2,
    add_knobs: &[],
    tail_rows: &[],
    models: MODELS_AVX2,
    small_knobs: &[],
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
    matrix:
        "matrix holds the two 64-byte nibble table vectors of input j by output i in the block \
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
    can_tail: true,
    vector_regs: 32,
    shapes: shapes_avx512bw(),
    add_shapes: add_shapes_avx512bw(),
    knobs: knobs_avx512bw(),
    add_knobs: &[],
    tail_rows: tail_rows_avx512bw(),
    models: models_avx512bw(),
    small_knobs: &[],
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
    models: &'static [(Shape, &'static Model)],
    small: &'static str,
    small_doc: &'static str,
}

/// The pins of the NEON target that asks for SHA3. The target pins some of its rows to the
/// Cortex-A725 schedule. The struct also holds the name and the comment of the table that holds the
/// pairs of its grid.
const NEON_PINS: NeonPins = NeonPins {
    models: MODELS_NEON,
    small: "gf256NeonSmall",
    small_doc:
        "are the kernel pairs of the grid of the table of a CPU with SHA3. The rows stand in the order \
                of the count of outputs and then of the count of inputs.",
};

/// The pins of the NEON target of a core with no SHA3. No row of the target is ordered for another
/// core. The pairs of its grid are the pairs of the other NEON target, built for a core that has no
/// ternary XOR of SHA3.
const NEON_NOSHA3_PINS: NeonPins = NeonPins {
    models: &[],
    small: "gf256NeonNoSHA3Small",
    small_doc:
        "are the kernel pairs of the grid of the table of a core without the ternary XOR of \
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
    can_tail: false,
    vector_regs: 32,
    shapes: &SHAPES_SVE256,
    add_shapes: &[],
    knobs: &KNOBS_SVE256,
    add_knobs: &[],
    tail_rows: &[],
    models: &[],
    small_knobs: &[],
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
        can_tail: false,
        vector_regs: 32,
        shapes: SHAPES_NEON,
        add_shapes: ADD_SHAPES_IDX,
        knobs: KNOBS_NEON,
        add_knobs: ADD_KNOBS_NEON,
        tail_rows: &[],
        models: pins.models,
        small_knobs: SMALL_KNOBS_NEON,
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

/// The shapes of the AVX-512 GFNI target. It has no 14x3, whose widest iteration is worth less
/// than ten percent on the Xeon. No call of the dispatch reaches a 1x1 kernel, because a multiply
/// of two shards is below codeGenMinShards.
static SHAPES_GFNI512: &[Shape] = &[
    shape(4, 4),
    shape(5, 4),
    shape(6, 4),
    shape(7, 4),
    shape(8, 4),
    shape(9, 4),
    shape(10, 4),
    shape(11, 4),
    shape(12, 4),
    shape(12, 1),
    shape(12, 2),
    shape(12, 3),
    shape(11, 1),
    shape(11, 2),
    shape(13, 2),
    shape(14, 2),
    shape(11, 3),
    shape(13, 3),
    // The shape of five outputs over eleven inputs, which is wider than the grid and would otherwise
    // run as a group of ten inputs and a group of one.
    shape(11, 5),
    // Small and square sets.
    shape(2, 2),
    shape(3, 3),
    shape(4, 2),
    shape(5, 5),
    shape(7, 3),
    shape(8, 8),
    shape(9, 1),
    shape(10, 6),
    shape(10, 10),
    // The sets of up to 10 inputs and 1 to 5 outputs that the shapes above leave out. Five shapes
    // of that set are left out: 5x1, 2x3, 5x3, 1x5 and 2x5. No setting of these five reached 0.98 of
    // the kernel of the code generation at both 4096 and 87360 bytes on an Intel Core i9-11900K.
    shape(2, 1),
    shape(3, 1),
    shape(4, 1),
    shape(6, 1),
    shape(7, 1),
    shape(8, 1),
    shape(10, 1),
    shape(1, 2),
    shape(3, 2),
    shape(5, 2),
    shape(6, 2),
    shape(7, 2),
    shape(8, 2),
    shape(9, 2),
    shape(10, 2),
    shape(1, 3),
    shape(4, 3),
    shape(6, 3),
    shape(8, 3),
    shape(9, 3),
    shape(10, 3),
    shape(1, 4),
    shape(2, 4),
    shape(3, 4),
    shape(3, 5),
    shape(4, 5),
    shape(6, 5),
    shape(7, 5),
    shape(8, 5),
    shape(9, 5),
    shape(10, 5),
    // The sets of up to 10 inputs and 6 to 10 outputs that the shapes above leave out. Fifteen
    // shapes of that set are left out: 1x6 to 1x8, 2x7, 3x7 to 3x10, 4x9, 4x10, 5x9, 5x10, 6x9,
    // 6x10 and 7x8. No setting of these fifteen reached 0.98 of the kernel of the code generation at
    // both 4096 and 87360 bytes on an Intel Core i9-11900K. The other five left out are 7x9, 7x10
    // and 9x8 to 9x10. Their encode of one 1 MiB block measured 4% to 7% faster on the kernel of the
    // code generation. BenchmarkGF256Block times that call.
    shape(1, 9),
    shape(1, 10),
    shape(2, 6),
    shape(2, 8),
    shape(2, 9),
    shape(2, 10),
    shape(3, 6),
    shape(4, 6),
    shape(4, 7),
    shape(4, 8),
    shape(5, 6),
    shape(5, 7),
    shape(5, 8),
    shape(6, 6),
    shape(6, 7),
    shape(6, 8),
    shape(7, 6),
    shape(7, 7),
    shape(8, 6),
    shape(8, 7),
    shape(8, 9),
    shape(8, 10),
    shape(9, 6),
    // Seven outputs over nine inputs. The search of the table measured the row of this shape above
    // the one group of pairs that covers it.
    shape(9, 7),
    shape(10, 7),
    shape(10, 8),
    shape(10, 9),
];

/// The shapes of the 256-bit GFNI target. The list holds every shape of up to 10 inputs and 10
/// outputs that the dispatch can reach. The kernel of such a shape reached at least 0.98 of the
/// kernel of the code generation of the same multiply. The timing ran at 4096 bytes and at 87360
/// bytes on an Intel Core i9-11900K. The three shapes at the head are the widest encode shape of the
/// storage layout and two narrow ones. The package otherwise runs each of those two with a pair of
/// code generation kernels. The lines are grouped by the count of outputs. The shapes of 12 inputs of
/// one and of three outputs are for a coding wider than the grid. That coding runs one call of the
/// shape instead of the two groups of ten that the grid leaves it.
static SHAPES_GFNI256: &[Shape] = &[
    shape(4, 4),
    shape(10, 4),
    shape(12, 4),
    shape(2, 1),
    shape(3, 1),
    shape(4, 1),
    shape(6, 1),
    shape(8, 1),
    shape(9, 1),
    shape(10, 1),
    shape(12, 1),
    shape(1, 2),
    shape(2, 2),
    shape(3, 2),
    shape(4, 2),
    shape(5, 2),
    shape(7, 2),
    shape(9, 2),
    shape(1, 3),
    shape(2, 3),
    shape(3, 3),
    shape(4, 3),
    shape(5, 3),
    shape(7, 3),
    shape(8, 3),
    shape(12, 3),
    shape(1, 4),
    shape(2, 4),
    shape(3, 4),
    shape(6, 4),
    shape(1, 5),
    shape(2, 5),
    shape(3, 5),
    shape(5, 5),
    shape(1, 6),
    shape(2, 6),
    shape(1, 7),
    shape(1, 8),
    shape(1, 9),
    shape(1, 10),
    // The shapes below are those beside the sets a storage server encodes, each of which the table of
    // the target holds a row for. They stand at the end so that a kernel of the grid keeps its place in
    // the generated files.
    shape(8, 2),
    shape(8, 4),
    shape(9, 4),
    shape(11, 4),
    shape(8, 6),
    shape(10, 6),
    shape(8, 8),
];

/// The shapes of the AVX2 target. The list holds the shapes up to 10 inputs and 10 outputs whose
/// kernel reached at least 0.98 of the kernel of the code generation of the same shape. The timing
/// ran at both 4096 and 87360 bytes on an Intel Core i9-11900K. Each shape stands with the one
/// setting of the two knobs that `Target::pinned_knobs` names for it. No call of the dispatch reaches
/// 1x1, because a multiply of two shards is below codeGenMinShards. The two shapes of 12 inputs at
/// the end are wider than the grid. A row of the table runs each of them in one kernel call, where
/// the grid would need two grouped calls. The shape 12x4 of this target keeps only its
/// coefficient-bit row. The call that decides a table row of these shapes is the rebuild of four
/// lost shards. The bar there is 4 to 5 percent more MB/s than the two grouped calls of the grid.
/// The table kernel of 12x4 gave 2.0 percent fewer MB/s at that call. The kernel gave 4.4 percent
/// more at the rebuild of one lost shard. The kernel gave 6.1 percent more at a 1 MiB shard of the
/// call over a matrix that the coefficient-bit row does not hold.
static SHAPES_AVX2: &[Shape] = &[
    shape(2, 1),
    shape(3, 1),
    shape(4, 1),
    shape(5, 1),
    shape(6, 1),
    shape(7, 1),
    shape(8, 1),
    shape(9, 1),
    shape(10, 1),
    shape(1, 2),
    shape(2, 2),
    shape(4, 2),
    shape(5, 2),
    shape(6, 2),
    shape(7, 2),
    shape(8, 2),
    shape(3, 3),
    shape(1, 4),
    shape(2, 4),
    shape(3, 4),
    shape(4, 4),
    shape(5, 4),
    shape(1, 5),
    shape(2, 5),
    shape(5, 5),
    shape(1, 6),
    shape(3, 6),
    // The shapes below are those beside the sets a storage server encodes, each of which the table of
    // the target holds a row for. They are by the count of outputs, as the rest of the list is.
    shape(10, 2),
    shape(10, 3),
    shape(11, 3),
    shape(6, 4),
    shape(6, 6),
    shape(10, 6),
    shape(8, 7),
    shape(9, 7),
    shape(8, 8),
    shape(1, 10),
    shape(12, 1),
    shape(12, 2),
];

/// The most shards of one erasure set of a MinIO server, data and parity together.
const MINIO_SHARDS: i32 = 16;

/// The number of shapes of `SHAPES_SVE256`.
const SVE256_SHAPES: usize = 64;

/// The shapes of the 256-bit SVE target, by the count of outputs and then by the count of inputs. The
/// list holds every shape of a MinIO erasure set: at most `MINIO_SHARDS` shards and at least as many
/// data shards as parity shards. The rebuild of such a set has one of these shapes too. A shape of 1x1
/// is left out, because a multiply of two shards is below codeGenMinShards. The last shape is 14x3. It
/// is no set of a MinIO server, but the NEON tables hold a row for it, and the grid ends at 10 inputs.
static SHAPES_SVE256: [Shape; SVE256_SHAPES] = {
    let mut shapes = [shape(14, 3); SVE256_SHAPES];
    let mut n = 0;
    let mut outputs = 1;
    while outputs <= MINIO_SHARDS / 2 {
        let mut inputs = if outputs == 1 { 2 } else { outputs };
        while inputs + outputs <= MINIO_SHARDS {
            shapes[n] = shape(inputs, outputs);
            n += 1;
            inputs += 1;
        }
        outputs += 1;
    }
    assert!(n + 1 == SVE256_SHAPES);
    shapes
};

/// The setting of the two knobs of every shape of the 256-bit SVE target: one data vector per input,
/// with the coefficients read inside the block loop. `llvm-mca` models this setting for the Neoverse V1
/// within 3 percent of the fastest setting of every shape. No kernel of the setting puts an SVE
/// register on the stack. No timing on a Neoverse V1 stands behind the choice.
static KNOBS_SVE256: [(Shape, &[Knob]); SVE256_SHAPES] = {
    let mut knobs: [(Shape, &[Knob]); SVE256_SHAPES] =
        [(shape(14, 3), &[knob(1, false)]); SVE256_SHAPES];
    let mut n = 0;
    while n < SVE256_SHAPES {
        knobs[n].0 = SHAPES_SVE256[n];
        n += 1;
    }
    knobs
};

/// The shapes of the two NEON targets, which lower the same shapes. The list holds the sets a storage
/// server with four parity shards runs and the rebuild of one to three shards of a server of four to
/// eleven data shards. The list also holds every other shape of up to 10 inputs and 10 outputs.
static SHAPES_NEON: &[Shape] = &[
    shape(4, 4),
    shape(5, 4),
    shape(6, 4),
    shape(7, 4),
    shape(8, 4),
    shape(9, 4),
    shape(11, 4),
    shape(12, 4),
    shape(12, 1),
    shape(12, 2),
    shape(12, 3),
    shape(4, 1),
    shape(5, 1),
    shape(6, 1),
    shape(7, 1),
    shape(8, 1),
    shape(9, 1),
    shape(10, 1),
    shape(11, 1),
    shape(4, 2),
    shape(5, 2),
    shape(6, 2),
    shape(7, 2),
    shape(8, 2),
    shape(9, 2),
    shape(10, 2),
    shape(4, 3),
    shape(5, 3),
    shape(6, 3),
    shape(7, 3),
    shape(8, 3),
    shape(9, 3),
    shape(10, 3),
    shape(2, 2),
    shape(3, 2),
    shape(11, 2),
    shape(13, 2),
    shape(14, 2),
    shape(2, 3),
    shape(3, 3),
    shape(11, 3),
    shape(13, 3),
    shape(14, 3),
    shape(8, 8),
    // Every other shape of up to 10 inputs and 10 outputs. Without these kernels, the arm64
    // code generation pads every set to 10 inputs and does the work of all 10. No call of the
    // dispatch reaches 1x1, because a multiply of two shards is below codeGenMinShards.
    shape(2, 1),
    shape(3, 1),
    shape(1, 2),
    shape(1, 3),
    shape(1, 4),
    shape(2, 4),
    shape(3, 4),
    shape(10, 4),
    shape(1, 5),
    shape(2, 5),
    shape(3, 5),
    shape(4, 5),
    shape(5, 5),
    shape(6, 5),
    shape(7, 5),
    shape(8, 5),
    shape(9, 5),
    shape(10, 5),
    shape(1, 6),
    shape(2, 6),
    shape(3, 6),
    shape(4, 6),
    shape(5, 6),
    shape(6, 6),
    shape(7, 6),
    shape(8, 6),
    shape(9, 6),
    shape(10, 6),
    shape(1, 7),
    shape(2, 7),
    shape(3, 7),
    shape(4, 7),
    shape(5, 7),
    shape(6, 7),
    shape(7, 7),
    shape(8, 7),
    shape(9, 7),
    shape(10, 7),
    shape(1, 8),
    shape(2, 8),
    shape(3, 8),
    shape(4, 8),
    shape(5, 8),
    shape(6, 8),
    shape(7, 8),
    shape(9, 8),
    shape(10, 8),
    shape(1, 9),
    shape(2, 9),
    shape(3, 9),
    shape(4, 9),
    shape(5, 9),
    shape(6, 9),
    shape(7, 9),
    shape(8, 9),
    shape(9, 9),
    shape(10, 9),
    shape(1, 10),
    shape(2, 10),
    shape(3, 10),
    shape(4, 10),
    shape(5, 10),
    shape(6, 10),
    shape(7, 10),
    shape(8, 10),
    shape(9, 10),
    shape(10, 10),
];

/// The add shapes of the AVX-512 GFNI target and of the two NEON targets. The first group is the one
/// data shard at a time of an encoder of four parity shards, which EncodeIdx does. The second group
/// is the rebuild of one to three shards of a server of 12 data shards, which DecodeIdx does.
static ADD_SHAPES_IDX: &[Shape] = &[shape(1, 4), shape(12, 1), shape(12, 2), shape(12, 3)];

/// The add shapes of the 256-bit GFNI target. The add form of a row of 12 inputs has no pair of the
/// grid to fall back on, because the grid is cut at 10 inputs. The row of the shape carries that build
/// itself.
static ADD_SHAPES_GFNI256: &[Shape] = &[shape(12, 1), shape(12, 3)];

/// The add shapes of the AVX2 target: the add form of its two rows of 12 inputs, for the same reason
/// as those of the 256-bit GFNI target.
static ADD_SHAPES_AVX2: &[Shape] = &[shape(12, 1), shape(12, 2)];

/// The shapes the kernel table holds for the AVX-512 target of the servers with no GFNI. The list
/// holds the two sets a storage server of that target encodes: 8 and 12 data shards with four parity
/// shards. It holds the rebuild of one to three shards of each of them. It holds the shapes the search
/// of the block measured above the code the dispatch runs for them on such a CPU today. Every shape of
/// the target has a row of its dispatch table. The target holds no kernel of the grid beside these
/// rows.
const fn shapes_avx512bw() -> &'static [Shape] {
    /// The shapes of the AVX-512 target with no GFNI. No call of the dispatch reaches 1x1, because a
    /// multiply of two shards is below codeGenMinShards. A shape that the search of the target
    /// measured below the code the table of the target runs today has no row and no kernel here.
    static SHAPES_AVX512BW: &[Shape] = &[
        shape(8, 1),
        shape(8, 2),
        shape(8, 3),
        shape(8, 4),
        shape(12, 1),
        shape(12, 2),
        shape(12, 3),
        shape(12, 4),
        // The shapes beside the two sets above. The pairs of the AVX2 table serve such a shape where no
        // row here covers it. A CPU with GFNI reaches them through one of the GFNI tables first. A row
        // of this group therefore serves a server whose CPU has no GFNI and whose codec names the
        // shape. Such a call is a rebuild of two or three shards, or an encode of a geometry the sets
        // above do not cover.
        shape(4, 2),
        shape(6, 2),
        shape(7, 2),
        shape(10, 2),
        shape(14, 2),
        shape(3, 3),
        shape(4, 3),
        shape(5, 3),
        shape(6, 3),
        shape(10, 3),
        shape(11, 3),
        shape(13, 3),
        shape(6, 4),
        shape(7, 4),
        shape(9, 4),
        shape(11, 4),
        shape(8, 5),
        shape(10, 5),
        shape(6, 6),
        shape(8, 6),
        shape(9, 6),
        shape(10, 6),
        shape(7, 7),
        shape(8, 7),
        shape(9, 7),
        shape(8, 8),
    ];
    SHAPES_AVX512BW
}

/// The add shapes of the AVX-512 target of the servers with no GFNI: every shape of its kernel table.
/// The target names no kernel pair table. The row of a shape therefore has no kernel pair of the grid
/// to take the coding that keeps what its outputs hold from. The row carries that build itself.
const fn add_shapes_avx512bw() -> &'static [Shape] {
    shapes_avx512bw()
}

/// The settings of the two knobs the kernel table pins for the overwrite form of a shape. The rows are
/// those of the AVX-512 target of the servers with no GFNI. A row of the dispatch table of the target
/// names one kernel, so the table pins the one setting of the shape that kernel runs.
///
/// The search of the lowering timed every setting the target allows for a shape on core 2 of an
/// Intel Core i9-11900K. The search ran at 4096 bytes, at the shard a block of 1 MiB gives the
/// shape, and at the whole of a block as one shard. The setting of a shape is the one that measured
/// most MB/s at the shard a block of 1 MiB gives the shape. Where two settings stood within 1
/// percent of each other there, the table takes the one that also measured most MB/s at the other
/// two sizes. [`models_avx512bw`] names the build of the setting a shape keeps.
const fn knobs_avx512bw() -> &'static [(Shape, &'static [Knob])] {
    static KNOBS_AVX512BW: &[(Shape, &[Knob])] = &[
        // The setting of four data vectors per input, with the coefficients read inside the block
        // loop, measured most at 131072 bytes. It stood 0.8 percent over the pinned setting of two
        // vectors that reads its coefficients inside the block loop. The pinned setting measured most
        // of the shape at 4096 bytes and at 87360, 0.7 and 2.8 percent over the setting of four vectors.
        (shape(8, 1), &[knob(2, false)]),
        // The settings of one and two data vectors stood 3.8 to 6.6 percent below the pinned setting
        // at 131072 bytes. The pinned setting of four vectors reads its coefficients before the block
        // loop. The pinned setting is also the fastest of the shape at 87360 and at 1048576 bytes.
        (shape(8, 2), &[knob(4, true)]),
        // The pinned setting of four vectors reads its coefficients inside the block loop. It wins by
        // 2.8 percent over the setting of two vectors that reads its coefficients inside the loop at
        // 131072 bytes. The pinned setting beats that setting at 87360 and at 1048576 bytes.
        (shape(8, 3), &[knob(4, false)]),
        // The pinned setting of four vectors reads its coefficients inside the block loop. It wins by
        // 1.0 percent over the setting of four hoisted vectors at 131072 bytes. The pinned setting
        // beats that setting at 4096 and at 87360 bytes.
        (shape(8, 4), &[knob(4, false)]),
        // The setting of two vectors with the coefficients hoisted measured 0.3 percent over the
        // pinned setting at 87382 bytes. The pinned setting of two vectors reads its coefficients
        // inside the block loop. The pinned setting measured most of the shape at 4096 bytes, at 87360
        // and at 1048576. It stood 0.9 percent over the setting of four vectors that reads its
        // coefficients inside the loop.
        (shape(12, 1), &[knob(2, false)]),
        // The setting of two vectors that reads its coefficients inside the loop stood 0.7 percent
        // below the pinned setting at 87382 bytes. That setting won only the 4096-byte size of the
        // four. The pinned setting of two vectors reads its coefficients before the block loop and won
        // the other three sizes.
        (shape(12, 2), &[knob(2, true)]),
        // The pinned setting of two vectors reads its coefficients inside the block loop. The setting
        // of four vectors stood 0.2 percent above it at 87382 bytes and 0.5 percent above it at 87360.
        // The setting of four vectors measured 1.7 and 2.1 percent below the pinned setting at 4096
        // and at 1048576 bytes.
        (shape(12, 3), &[knob(2, false)]),
        // The row of 12x4 is the encode of twelve data shards with four parity shards, the widest shape
        // the kernels of the target are built for. The 48 coefficients of 128 bytes do not fit the 32
        // vector registers of the target hoisted. Only the settings that read them inside the loop
        // measure at all. The pinned setting of two vectors that reads its coefficients inside the
        // block loop is 1.6 percent over the setting of four vectors at 87382 bytes.
        (shape(12, 4), &[knob(2, false)]),
        // The rows below belong to the shapes beside the two sets a storage server encodes. Each row
        // names a ratio: the setting over the kernel pairs that serve the shape where no row covers it.
        // The measurement ran on core 2 of an Intel Core i9-11900K at the shard a block of 1 MiB gives
        // the shape and at 4096 bytes. [`models_avx512bw`] names the build of the setting.
        // One vector that reads its coefficients before the block loop: 1.236 times the pairs at the
        // 349526-byte shard, 1.598 times them at 4096 bytes.
        (shape(3, 3), &[knob(1, true)]),
        // Four vectors that read their coefficients before the block loop: 1.285 times the pairs at the
        // 262144-byte shard, 1.595 times them at 4096 bytes.
        (shape(4, 2), &[knob(4, true)]),
        // Four vectors inside the block loop, as 4x2 beside it: 1.377 times the pairs at the
        // 262144-byte shard, 1.666 times them at 4096 bytes.
        (shape(4, 3), &[knob(4, false)]),
        // Four vectors before the block loop: 1.582 times the pairs at the 209716-byte shard, 1.910
        // times them at 4096 bytes.
        (shape(5, 3), &[knob(4, true)]),
        // Two vectors before the block loop. A third vector costs more in registers than the bytes it
        // carries. The setting gave 1.343 times the pairs at the 174763-byte shard and 1.617 times them
        // at 4096 bytes.
        (shape(6, 2), &[knob(2, true)]),
        // Four vectors before the block loop, as 5x3 beside it: 1.527 times the pairs at the
        // 174763-byte shard, 1.698 times them at 4096 bytes.
        (shape(6, 3), &[knob(4, true)]),
        // Four vectors inside the block loop: 1.576 times the pairs at the 174763-byte shard, 1.673
        // times them at 4096 bytes.
        (shape(6, 4), &[knob(4, false)]),
        // Two vectors inside the block loop. The setting is the widest one that keeps the coefficients
        // of the shape out of the registers the data needs. It gave 1.733 times the pairs at the
        // 174763-byte shard and 1.765 times them at 4096 bytes.
        (shape(6, 6), &[knob(2, false)]),
        // Two vectors before the block loop, as 6x2 beside it: 1.375 times the pairs at the
        // 149797-byte shard, 1.617 times them at 4096 bytes.
        (shape(7, 2), &[knob(2, true)]),
        // Four vectors before the block loop: 1.599 times the pairs at the 149797-byte shard, 1.647
        // times them at 4096 bytes.
        (shape(7, 4), &[knob(4, true)]),
        // Two vectors inside the block loop: 1.851 times the pairs at the 149797-byte shard, 1.869
        // times them at 4096 bytes.
        (shape(7, 7), &[knob(2, false)]),
        // Four vectors inside the block loop. Of the settings of the 40 coefficients of the shape, this
        // is the only one wide enough to pay for itself. It gave 1.690 times the pairs at the
        // 131072-byte shard and 1.671 times them at 4096 bytes.
        (shape(8, 5), &[knob(4, false)]),
        // Two vectors inside the block loop: 1.764 times the pairs at the 131072-byte shard, 1.756
        // times them at 4096 bytes.
        (shape(8, 6), &[knob(2, false)]),
        // Two vectors inside the block loop, as 8x6 beside it: 2.024 times the pairs at the
        // 131072-byte shard, 2.031 times them at 4096 bytes.
        (shape(8, 7), &[knob(2, false)]),
        // Two vectors inside the block loop, as 8x6 beside it: 2.253 times the pairs at the
        // 131072-byte shard, 2.246 times them at 4096 bytes. This is the widest gain of the table.
        (shape(8, 8), &[knob(2, false)]),
        // Four vectors inside the block loop, as 6x4 and 11x3 beside it: 1.694 times the pairs at
        // the 116509-byte shard, 1.698 times them at 4096 bytes.
        (shape(9, 4), &[knob(4, false)]),
        // Two vectors inside the block loop: 1.881 times the pairs at the 116509-byte shard, 1.872
        // times them at 4096 bytes.
        (shape(9, 6), &[knob(2, false)]),
        // Seven outputs over nine inputs, at 2.044 times the MB/s of the pairs at the 116509-byte shard
        // and 2.036 times them at 4096 bytes.
        (shape(9, 7), &[knob(2, false)]),
        // Two vectors before the block loop: 1.508 times the pairs at the 104858-byte shard, 1.680
        // times them at 4096 bytes.
        (shape(10, 2), &[knob(2, true)]),
        // Four vectors before the loop: 1.709 times the pairs at the 104858-byte shard, 1.734 times
        // them at 4096 bytes.
        (shape(10, 3), &[knob(4, true)]),
        // Five outputs over ten inputs: 1.791 times the pairs at the 104858-byte shard, 1.810 times
        // them at 4096 bytes.
        (shape(10, 5), &[knob(2, false)]),
        // Two vectors inside the block loop, as 10x5 beside it: 1.964 times the pairs at the
        // 104858-byte shard, 1.943 times them at 4096 bytes.
        (shape(10, 6), &[knob(2, false)]),
        // The rebuild of three shards of an eleven-shard set: 1.764 times the pairs at the 95326-byte
        // shard, 1.763 times them at 4096 bytes.
        (shape(11, 3), &[knob(4, false)]),
        // Two vectors inside the block loop: 1.866 times the pairs at the 95326-byte shard, 1.808
        // times them at 4096 bytes.
        (shape(11, 4), &[knob(2, false)]),
        // The rebuild of three shards of a thirteen-shard set: 1.714 times the pairs at the
        // 80660-byte shard, 1.808 times them at 4096 bytes.
        (shape(13, 3), &[knob(2, false)]),
        // The widest row of the table: 1.549 times the pairs at the 74899-byte shard of a 1 MiB block
        // of fourteen inputs, 1.664 times them at 4096 bytes.
        (shape(14, 2), &[knob(4, true)]),
    ];
    KNOBS_AVX512BW
}

/// The scheduling models the kernel table pins for a shape of the AVX-512 target of the servers with no
/// GFNI. The rule that chose them is that of [`knobs_avx512bw`]. The table keeps the model whose build of
/// the setting measured most MB/s at the shard a block of 1 MiB gives the shape.
///
/// The target itself lowers on `skylake-avx512`. The search lowers every setting on the two scheduling
/// models of the architecture and keeps the faster build of the setting. A row that names a model carries
/// the machine code of that model.
const fn models_avx512bw() -> &'static [(Shape, &'static Model)] {
    static MODEL_AVX512BW: &[(Shape, &Model)] = &[
        // The Sapphire Rapids build gave 0.4 percent more MB/s at 131072 bytes than the Zen 4 build of
        // the same setting.
        (
            shape(8, 1),
            &Model {
                mcpu: "sapphirerapids",
                short: "spr",
            },
        ),
        // The Zen 4 build gave 1.9 percent more MB/s at 131072 bytes than the Sapphire Rapids build.
        (
            shape(8, 2),
            &Model {
                mcpu: "znver4",
                short: "znver4",
            },
        ),
        (
            shape(8, 3),
            &Model {
                mcpu: "znver4",
                short: "znver4",
            },
        ),
        (
            shape(8, 4),
            &Model {
                mcpu: "sapphirerapids",
                short: "spr",
            },
        ),
        (
            shape(12, 1),
            &Model {
                mcpu: "sapphirerapids",
                short: "spr",
            },
        ),
        (
            shape(12, 2),
            &Model {
                mcpu: "znver4",
                short: "znver4",
            },
        ),
        (
            shape(12, 3),
            &Model {
                mcpu: "znver4",
                short: "znver4",
            },
        ),
        (
            shape(12, 4),
            &Model {
                mcpu: "znver4",
                short: "znver4",
            },
        ),
        // The rows below belong to the shapes beside the two sets a storage server encodes. The build of
        // the Sapphire Rapids schedule measured more MB/s at the shard that a block of 1 MiB gives 3x3,
        // 6x4 and 9x4. The build of the Zen 4 schedule of the same setting measured more at every other
        // shape of the list. That is the rule of [`knobs_avx512bw`].
        (shape(3, 3), &SPR),
        (shape(4, 2), &ZNVER4),
        (shape(4, 3), &ZNVER4),
        (shape(5, 3), &ZNVER4),
        (shape(6, 2), &ZNVER4),
        (shape(6, 3), &ZNVER4),
        (shape(6, 4), &SPR),
        (shape(6, 6), &ZNVER4),
        (shape(7, 2), &ZNVER4),
        (shape(7, 4), &ZNVER4),
        (shape(7, 7), &ZNVER4),
        (shape(8, 5), &ZNVER4),
        (shape(8, 6), &ZNVER4),
        (shape(8, 7), &ZNVER4),
        (shape(8, 8), &ZNVER4),
        (shape(9, 4), &SPR),
        (shape(9, 6), &ZNVER4),
        (shape(9, 7), &ZNVER4),
        (shape(10, 2), &ZNVER4),
        (shape(10, 3), &ZNVER4),
        (shape(10, 5), &ZNVER4),
        (shape(10, 6), &ZNVER4),
        (shape(11, 3), &ZNVER4),
        (shape(11, 4), &ZNVER4),
        (shape(13, 3), &ZNVER4),
        (shape(14, 2), &ZNVER4),
    ];
    MODEL_AVX512BW
}

/// The rows of the AVX-512 target without GFNI that get a masked kernel. Every row of the table of the
/// target appears here, each with the setting that [`knobs_avx512bw`] pins for its shape. The masked
/// kernel of a row is lowered for the scheduling model of the row in [`models_avx512bw`], so both builds
/// of a row are ordered for the same core.
///
/// Every shard of a 1 MiB block of 12+4 leaves 86 bytes after the last whole iteration of 128 bytes. A
/// row of 8 inputs covers the shard of a 1 MiB block in whole iterations. Such a row gets a tail only
/// from a shorter block, such as the last block of an object.
const fn tail_rows_avx512bw() -> &'static [(Shape, Knob)] {
    static TAIL_ROWS_AVX512BW: &[(Shape, Knob)] = &[
        (shape(8, 1), knob(2, false)),
        (shape(8, 2), knob(4, true)),
        (shape(8, 3), knob(4, false)),
        (shape(8, 4), knob(4, false)),
        (shape(12, 1), knob(2, false)),
        (shape(12, 2), knob(2, true)),
        (shape(12, 3), knob(2, false)),
        (shape(12, 4), knob(2, false)),
        // The rows below belong to the shapes beside the two sets a storage server encodes. Each of them
        // is the setting that [`knobs_avx512bw`] pins for its shape. The masked kernel of a row and the
        // kernel of that row therefore read the same number of data vectors per input.
        (shape(3, 3), knob(1, true)),
        (shape(4, 2), knob(4, true)),
        (shape(4, 3), knob(4, false)),
        (shape(5, 3), knob(4, true)),
        (shape(6, 2), knob(2, true)),
        (shape(6, 3), knob(4, true)),
        (shape(6, 4), knob(4, false)),
        (shape(6, 6), knob(2, false)),
        (shape(7, 2), knob(2, true)),
        (shape(7, 4), knob(4, true)),
        (shape(7, 7), knob(2, false)),
        (shape(8, 5), knob(4, false)),
        (shape(8, 6), knob(2, false)),
        (shape(8, 7), knob(2, false)),
        (shape(8, 8), knob(2, false)),
        (shape(9, 4), knob(4, false)),
        (shape(9, 6), knob(2, false)),
        (shape(9, 7), knob(2, false)),
        (shape(10, 2), knob(2, true)),
        (shape(10, 3), knob(4, true)),
        (shape(10, 5), knob(2, false)),
        (shape(10, 6), knob(2, false)),
        (shape(11, 3), knob(4, false)),
        (shape(11, 4), knob(2, false)),
        (shape(13, 3), knob(2, false)),
        (shape(14, 2), knob(4, true)),
    ];
    TAIL_ROWS_AVX512BW
}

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

/// The settings of the two knobs the kernel table pins for a shape of the AVX-512 GFNI target. The
/// kernel table runs the first setting of a shape. That setting measured fastest against the kernel of
/// the code generation on an Intel Core i9-11900K, at 4096 and 87360 bytes. The second setting is the
/// next fastest.
static KNOBS_GFNI512: &[(Shape, &[Knob])] = &[
    // The row of 4x4 runs the narrow iteration with the coefficients read before the block loop.
    // Beside the kernel of the code generation of the shape on an Intel Core i9-11900K, that
    // iteration measured wider of the two at 4096 bytes. The iteration measured better of the two at
    // 87360 bytes.
    (shape(4, 4), &[knob(1, true)]),
    // The rows of 5x4, 6x4 and 8x4 are the encode of five, six and eight data shards with four
    // parity shards. Each row runs the setting of its shape that has the larger worse ratio against
    // the kernel of the code generation of the shape. The measurement ran on an Intel Core i9-11900K,
    // at 4096 bytes and at 87360 bytes. The lowering writes four settings for a shape of this width.
    (shape(5, 4), &[knob(2, false)]),
    (shape(6, 4), &[knob(2, false)]),
    (shape(8, 4), &[knob(2, true)]),
    // A shape with two or three outputs spends most of its loop on the loads of the inputs and on the
    // loop itself. The widest iteration pays for itself at such a shape, and the narrow one does not.
    (shape(11, 1), &[knob(2, true)]),
    (shape(11, 2), &[knob(2, true), knob(2, false)]),
    (shape(13, 2), &[knob(2, true), knob(2, false)]),
    (shape(14, 2), &[knob(2, true), knob(2, false)]),
    (shape(11, 3), &[knob(2, true), knob(2, false)]),
    (shape(13, 3), &[knob(2, true), knob(2, false)]),
    // The row of 11x5 reads its coefficients inside the block loop. The row ran 1.451 times the MB/s
    // of the groups that cover the shape on core 2 of an Intel Core i9-11900K. The measurement ran at
    // the 95326-byte shard that a 1 MiB block of eleven inputs gives every shard, and at 4096 bytes
    // the ratio was 1.254. [`MODELS_GFNI512`] names the Zen 4 build of that setting. The search
    // measured that build ahead of the build of the target.
    (shape(11, 5), &[knob(2, false)]),
    (shape(2, 2), &[knob(1, true), knob(1, false)]),
    (shape(3, 3), &[knob(1, true), knob(2, true)]),
    (shape(4, 2), &[knob(2, false), knob(1, true)]),
    (shape(5, 5), &[knob(2, true), knob(2, false)]),
    (shape(7, 3), &[knob(2, false), knob(1, true)]),
    (shape(8, 8), &[knob(2, false), knob(1, false)]),
    (shape(9, 1), &[knob(1, true), knob(1, false)]),
    (shape(10, 6), &[knob(2, false), knob(1, true)]),
    (shape(10, 10), &[knob(2, false), knob(1, false)]),
    // The sets of up to 10 inputs and 1 to 5 outputs of the small encoders and of the rebuild of a
    // narrow server.
    (shape(2, 1), &[knob(2, false)]),
    (shape(3, 1), &[knob(2, false)]),
    (shape(4, 1), &[knob(1, true)]),
    (shape(6, 1), &[knob(1, true)]),
    (shape(7, 1), &[knob(1, true)]),
    (shape(8, 1), &[knob(1, true)]),
    (shape(10, 1), &[knob(1, true)]),
    (shape(1, 2), &[knob(2, false)]),
    (shape(3, 2), &[knob(2, false)]),
    (shape(5, 2), &[knob(2, false)]),
    (shape(6, 2), &[knob(2, false)]),
    (shape(7, 2), &[knob(1, true)]),
    (shape(8, 2), &[knob(1, true)]),
    (shape(9, 2), &[knob(2, false)]),
    (shape(10, 2), &[knob(2, false)]),
    (shape(1, 3), &[knob(1, true)]),
    (shape(4, 3), &[knob(2, false)]),
    (shape(6, 3), &[knob(2, false)]),
    (shape(8, 3), &[knob(2, false)]),
    (shape(9, 3), &[knob(1, true)]),
    (shape(10, 3), &[knob(2, false)]),
    (shape(1, 4), &[knob(1, true)]),
    // The search of 2x4 measured the reads inside the block loop ahead of the reads before it on an
    // i9-11900K: 234313 and 100274 MB/s against 229681 and 94311.
    (shape(2, 4), &[knob(1, false)]),
    (shape(3, 4), &[knob(2, false)]),
    (shape(3, 5), &[knob(1, true)]),
    (shape(4, 5), &[knob(2, false)]),
    (shape(6, 5), &[knob(2, false)]),
    (shape(7, 5), &[knob(2, false)]),
    (shape(8, 5), &[knob(2, false)]),
    (shape(9, 5), &[knob(2, false)]),
    // The row of 10x5 reads its coefficients before the block loop. The row ran 1.076 times the MB/s
    // of the groups that cover the shape on core 2 of an Intel Core i9-11900K. The measurement ran at
    // the 104858-byte shard that a 1 MiB block of ten inputs gives every shard, and at 4096 bytes the
    // ratio was 1.020. The second setting reads its coefficients inside the block loop.
    (shape(10, 5), &[knob(2, true), knob(2, false)]),
    // The sets of up to 10 inputs and 6 to 10 outputs. The narrow iteration with the coefficients
    // read before the block loop won for 1x9, 1x10, 2x6, 2x10 and 3x6. The wide iteration with the
    // reads inside the loop won for 2x8, 2x9 and every shape of four or more inputs.
    (shape(1, 9), &[knob(1, true)]),
    (shape(1, 10), &[knob(1, true)]),
    (shape(2, 6), &[knob(1, true)]),
    (shape(2, 8), &[knob(2, false)]),
    (shape(2, 9), &[knob(2, false)]),
    (shape(2, 10), &[knob(1, true)]),
    (shape(3, 6), &[knob(1, true)]),
    (shape(4, 6), &[knob(2, false)]),
    (shape(4, 7), &[knob(2, false)]),
    (shape(4, 8), &[knob(2, false)]),
    (shape(5, 6), &[knob(2, false)]),
    (shape(5, 7), &[knob(2, false)]),
    (shape(5, 8), &[knob(2, false)]),
    (shape(6, 6), &[knob(2, false)]),
    (shape(6, 7), &[knob(2, false)]),
    (shape(6, 8), &[knob(2, false)]),
    (shape(7, 6), &[knob(2, false)]),
    (shape(7, 7), &[knob(2, false)]),
    (shape(8, 6), &[knob(2, false)]),
    (shape(8, 7), &[knob(2, false)]),
    (shape(8, 9), &[knob(2, false)]),
    (shape(8, 10), &[knob(2, false)]),
    (shape(9, 6), &[knob(2, false)]),
    // Seven outputs over nine inputs. The row reads its coefficients inside the block loop and is
    // built for the Zen 4 model, as [`MODELS_GFNI512`] says. The row ran 1.141 times the MB/s of the
    // group of pairs that covers the shape on core 2 of an Intel Core i9-11900K. The measurement ran
    // at the 116509-byte shard that a 1 MiB block of nine inputs gives every shard, and at 4096 bytes
    // the ratio was 1.241.
    (shape(9, 7), &[knob(2, false)]),
    (shape(10, 7), &[knob(2, false)]),
    (shape(10, 8), &[knob(2, false)]),
    (shape(10, 9), &[knob(2, false)]),
];

/// The scheduling models the kernel table pins for a shape of the 512-bit GFNI target. The target itself
/// lowers on `sapphirerapids`. The build a shape keeps here is the one its name tells. A shape pinned to
/// that model needs no entry, because its kernel is the kernel of the target. The search of the block
/// timed the two models on core 2 of an Intel Core i9-11900K. The timing ran at the shard a block of 1
/// MiB gives the shape and at 4096 bytes.
static MODELS_GFNI512: &[(Shape, &Model)] = &[
    // The Zen 4 build of the row of 9x7 measured ahead of the build of the target. The two sizes of
    // that measurement are the two sizes that decide the pin of the row.
    (shape(9, 7), &ZNVER4),
    // The Zen 4 build of the row of 11x5 measured ahead of the build of the target at the
    // 95326-byte shard and at 4096 bytes.
    (shape(11, 5), &ZNVER4),
];

/// The pinned settings of the 256-bit GFNI target. A coefficient of this target is one 32-byte vector,
/// and the machine has 16 of them. The reads of the wide shapes therefore go inside the block loop.
/// One setting for each shape below the first three: two data vectors of one input per pass with
/// the coefficients read before the block loop.
static KNOBS_GFNI256: &[(Shape, &[Knob])] = &[
    (
        shape(4, 4),
        &[knob(1, true), knob(1, false), knob(2, false)],
    ),
    // The encode of ten data drives with four parity shards. The kernel pair of the shape runs the
    // setting of two data vectors that reads its coefficients inside the block loop. The row is that
    // setting in the build of the Sapphire Rapids schedule that [`MODELS_GFNI256`] names. The row ran
    // 1.043 times the MB/s of the pair on core 2 of an Intel Core i9-11900K. The measurement ran at
    // the 104858-byte shard that a 1 MiB block of ten inputs gives every shard. The ratio was 1.054 at
    // 4096 bytes. The setting of four vectors stands second so that the search of the block can time
    // it.
    (shape(10, 4), &[knob(2, false), knob(4, false)]),
    (shape(12, 4), &[knob(2, false), knob(4, false)]),
    (shape(2, 1), &[knob(2, true)]),
    (shape(3, 1), &[knob(2, true)]),
    (shape(4, 1), &[knob(2, true)]),
    (shape(6, 1), &[knob(2, true)]),
    (shape(8, 1), &[knob(2, true)]),
    // 9x1 takes the widest iteration the target allows. At two data vectors the row measured 0.974 of
    // the kernel of the code generation at 87360 bytes, under the bar. At four vectors the row
    // measured 1.013 there in the pilot and 0.984 in the run of the whole range, over it, beside 1.24
    // at 4096 bytes.
    (shape(9, 1), &[knob(4, true)]),
    (shape(10, 1), &[knob(2, true)]),
    // A coding of 12 inputs is wider than the grid, so the table runs it in two grouped calls unless
    // the table holds a row of the shape. The rows of the two shapes of 12 inputs below give the ratio
    // of the row over those two grouped calls. Core 2 of an Intel Core i9-11900K measured 1.070, 1.054
    // and 1.056 for 12x1 and 1.049, 1.155 and 1.125 for 12x3, at 4096, at 87360 and at 1048576 bytes.
    // The first setting of a row is the one the row runs, and the second is the runner up of the same
    // shape.
    (shape(12, 1), &[knob(2, true), knob(4, true)]),
    (shape(1, 2), &[knob(2, true)]),
    (shape(2, 2), &[knob(2, true)]),
    (shape(3, 2), &[knob(2, true)]),
    (shape(4, 2), &[knob(2, true)]),
    (shape(5, 2), &[knob(2, true)]),
    (shape(7, 2), &[knob(2, true)]),
    (shape(9, 2), &[knob(2, true)]),
    (shape(1, 3), &[knob(2, true)]),
    (shape(2, 3), &[knob(2, true)]),
    (shape(3, 3), &[knob(2, true)]),
    (shape(4, 3), &[knob(2, true)]),
    (shape(5, 3), &[knob(2, true)]),
    (shape(7, 3), &[knob(2, true)]),
    (shape(8, 3), &[knob(2, true)]),
    // The row of 12x3 reads its coefficients inside the block loop. The shape needs 36 of them and
    // the target has 16 vector registers, so the hoisted read is left to the narrower shapes.
    (shape(12, 3), &[knob(2, false), knob(4, false)]),
    (shape(1, 4), &[knob(2, true)]),
    (shape(2, 4), &[knob(2, true)]),
    (shape(3, 4), &[knob(2, true)]),
    (shape(6, 4), &[knob(2, true)]),
    // The encode of a set of 8 data drives with four parity shards. The row reads its coefficients
    // inside the block loop, where the pair of the shape reads them before the loop. See
    // MODELS_GFNI256 for the build of the row. The row ran 1.078 times the MB/s of that pair on core 2
    // of an Intel Core i9-11900K. The measurement ran at the 131072-byte shard that a 1 MiB block of
    // eight inputs gives every shard. The ratio was 1.193 at 4096 bytes. The setting of the pair
    // stands second so that the search of the block can time it.
    (shape(8, 4), &[knob(2, false), knob(2, true)]),
    (shape(1, 5), &[knob(2, true)]),
    (shape(2, 5), &[knob(2, true)]),
    (shape(3, 5), &[knob(2, true)]),
    (shape(5, 5), &[knob(2, true)]),
    (shape(1, 6), &[knob(2, true)]),
    (shape(2, 6), &[knob(2, true)]),
    (shape(1, 7), &[knob(2, true)]),
    (shape(1, 8), &[knob(2, true)]),
    (shape(1, 9), &[knob(2, true)]),
    (shape(1, 10), &[knob(2, true)]),
    // The rows below belong to the shapes beside the sets a storage server encodes. Each row names a
    // ratio: the row over the kernel pair that serves the shape where no row covers it. Core 2 of an
    // Intel Core i9-11900K measured the two at the shard a block of 1 MiB gives the shape and at 4096
    // bytes. [`MODELS_GFNI256`] names the build of the setting.
    //
    // The rebuild of two shards of a set of eight, on four data vectors per input: 1.032 times the pair
    // at the 131072-byte shard, 1.002 times it at 4096 bytes.
    (shape(8, 2), &[knob(4, true)]),
    // Two data vectors per input over nine inputs, with the coefficients read inside the block
    // loop. The row gave 1.083 times the pair at the 116509-byte shard and 1.107 times it at 4096
    // bytes.
    (shape(9, 4), &[knob(2, false)]),
    // The rebuild of four shards of a set of eleven, above the grid of the pairs. The row gave 1.173
    // times the two grouped calls at the 95326-byte shard and 1.084 times them at 4096 bytes. The shape
    // has no add form, so a coding that keeps what its outputs hold has no build of the row to run.
    (shape(11, 4), &[knob(2, false)]),
    // The rebuild of six shards of a set of eight: 1.035 times the pair at the 131072-byte shard, 0.990
    // times it at 4096 bytes.
    (shape(8, 6), &[knob(2, false)]),
    // The rebuild of six shards of a set of ten: 1.034 times the pair at the 104858-byte shard, 1.026
    // times it at 4096 bytes.
    (shape(10, 6), &[knob(2, false)]),
    // The square that the rebuild of a server of eight data shards and four parity shards runs when the
    // eight data shards are the lost ones. The row runs one data vector per input. The row gave 1.039
    // times the pair at the 131072-byte shard and 1.051 times it at 4096 bytes.
    (shape(8, 8), &[knob(1, false)]),
];

/// The settings of the two knobs the kernel table pins for a shape of the AVX2 target. The pilot of the
/// shape measured the pinned setting fastest against the kernel of the code generation of the shape on
/// an Intel Core i9-11900K, at 4096 and 87360 bytes. The kernel reads the coefficients before the block
/// loop up to nine of them, and inside the loop beyond that. One data vector per input covers most
/// shapes. A shape of one output takes four data vectors, and a shape of six, seven or eight inputs with
/// the reads inside the loop takes two.
static KNOBS_AVX2: &[(Shape, &[Knob])] = &[
    (shape(2, 1), &[knob(4, true)]),
    (shape(3, 1), &[knob(4, true)]),
    (shape(4, 1), &[knob(4, true)]),
    (shape(5, 1), &[knob(4, true)]),
    (shape(6, 1), &[knob(4, true)]),
    (shape(7, 1), &[knob(4, true)]),
    (shape(8, 1), &[knob(4, true)]),
    (shape(9, 1), &[knob(4, true)]),
    (shape(10, 1), &[knob(4, false)]),
    (shape(1, 2), &[knob(2, true)]),
    (shape(2, 2), &[knob(2, true)]),
    (shape(4, 2), &[knob(1, true)]),
    (shape(5, 2), &[knob(1, false)]),
    (shape(6, 2), &[knob(2, false)]),
    (shape(7, 2), &[knob(2, false)]),
    (shape(8, 2), &[knob(2, false)]),
    (shape(3, 3), &[knob(1, true)]),
    (shape(1, 4), &[knob(2, true)]),
    (shape(2, 4), &[knob(1, true)]),
    (shape(3, 4), &[knob(1, false)]),
    (shape(4, 4), &[knob(1, false)]),
    (shape(5, 4), &[knob(1, false)]),
    (shape(1, 5), &[knob(1, true)]),
    (shape(2, 5), &[knob(1, false)]),
    (shape(5, 5), &[knob(1, false)]),
    (shape(1, 6), &[knob(1, true)]),
    (shape(3, 6), &[knob(1, false)]),
    (shape(1, 10), &[knob(1, false)]),
    // The rows of 12 inputs need more coefficients than the 16 vector registers of the target hold, so
    // both read them inside the block loop. The measurement ran on core 2 of an Intel Core i9-11900K
    // against the two grouped calls of the grid, at 87382, 4096 and 1048576 bytes. The row of 12x1 gave
    // 5.1, 4.3 and 7.3 percent more MB/s. The row of 12x2 gave 10.3, 6.2 and 9.4 percent at the same
    // sizes. Both are built for the Zen 4, as `MODELS_AVX2` says.
    (shape(12, 1), &[knob(4, false)]),
    (shape(12, 2), &[knob(2, false)]),
    // The rows below belong to the shapes beside the sets a storage server encodes. Each row names a
    // ratio: the row over the kernel pair, or the two grouped calls, that serves the shape where no row
    // covers it. Core 2 of an Intel Core i9-11900K measured the two at the shard a block of 1 MiB gives
    // the shape and at 4096 bytes. [`MODELS_AVX2`] names the build of the setting. Each row reads its
    // coefficients inside the block loop. That is all the 16 vector registers of the target leave once
    // the data is held.
    //
    // The rebuild of two shards of a set of ten, on two data vectors per input. The row gave 1.058 times
    // the pairs at the 104858-byte shard and the same 1.058 times them at 4096 bytes.
    (shape(10, 2), &[knob(2, false)]),
    // The rebuild of three shards of a set of ten, on two vectors per input: 1.054 times the pairs at the
    // 104858-byte shard, 1.055 times them at 4096 bytes.
    (shape(10, 3), &[knob(2, false)]),
    // The rebuild of three shards of an eleven-shard set, above the grid of the pairs. The row gave
    // 1.102 times the two grouped calls at the 95326-byte shard and 1.032 times them at 4096 bytes.
    (shape(11, 3), &[knob(2, false)]),
    // The encode of six data drives with four parity shards, on one data vector per input: 1.065 times
    // the pair at the 174763-byte shard, 1.020 times it at 4096 bytes.
    (shape(6, 4), &[knob(1, false)]),
    // The square of the encoder of 6+6, on one vector per input: 1.030 times the pair at the
    // 174763-byte shard and the same 1.030 times it at 4096 bytes.
    (shape(6, 6), &[knob(1, false)]),
    // The rebuild of six shards of a set of ten: 1.045 times the pair at the 104858-byte shard, 1.043
    // times it at 4096 bytes.
    (shape(10, 6), &[knob(1, false)]),
    // The rebuild of seven shards of a set of eight: 1.043 times the pair at the 131072-byte shard, 1.048
    // times it at 4096 bytes.
    (shape(8, 7), &[knob(1, false)]),
    // The rebuild of seven shards of a set of nine: 1.050 times the pair at the 116509-byte shard, 1.041
    // times it at 4096 bytes.
    (shape(9, 7), &[knob(1, false)]),
    // The square that the rebuild of a server of eight data shards and four parity shards runs when the
    // eight data shards are the lost ones. The row gave 1.077 times the pair at the 131072-byte shard
    // and 1.085 times it at 4096 bytes.
    (shape(8, 8), &[knob(1, false)]),
];

/// The settings of the two knobs the kernel table pins for a shape of the two NEON targets. Both targets
/// lower the same shapes. The table pins the setting of a shape that ran fastest on the Cortex-X925 or
/// the Cortex-A725, and the comments of the rows name the core.
static KNOBS_NEON: &[(Shape, &[Knob])] = &[
    // The rebuild of a server of 4 to 11 data shards with one to three shards lost runs one
    // setting each: the one that ran fastest on the Cortex-X925.
    (shape(4, 1), &[knob(2, false)]),
    (shape(4, 2), &[knob(2, true)]),
    (shape(4, 3), &[knob(2, true)]),
    (shape(5, 1), &[knob(2, true)]),
    (shape(5, 2), &[knob(2, true)]),
    (shape(5, 3), &[knob(2, true)]),
    (shape(6, 1), &[knob(2, true)]),
    (shape(6, 2), &[knob(2, true)]),
    (shape(6, 3), &[knob(1, true)]),
    (shape(7, 1), &[knob(2, true)]),
    (shape(7, 2), &[knob(2, true)]),
    (shape(7, 3), &[knob(1, true)]),
    (shape(8, 1), &[knob(1, true)]),
    (shape(8, 2), &[knob(1, true)]),
    (shape(8, 3), &[knob(1, true)]),
    (shape(9, 1), &[knob(2, true)]),
    (shape(9, 2), &[knob(2, true)]),
    (shape(9, 3), &[knob(1, true)]),
    (shape(10, 1), &[knob(2, true)]),
    (shape(10, 2), &[knob(2, true)]),
    (shape(10, 3), &[knob(1, true)]),
    (shape(11, 1), &[knob(1, true)]),
    (shape(2, 2), &[knob(1, true), knob(2, false)]),
    (shape(3, 2), &[knob(1, true), knob(2, false)]),
    (shape(11, 2), &[knob(1, true), knob(2, false)]),
    (shape(13, 2), &[knob(1, true), knob(2, false)]),
    (shape(14, 2), &[knob(1, true), knob(2, false)]),
    (shape(2, 3), &[knob(1, true), knob(2, false)]),
    (shape(3, 3), &[knob(1, true), knob(2, false)]),
    // The tables of these shapes need more vector registers than the core has. The reads therefore go
    // inside the loop, where the kernel uses each read before it needs the register again.
    (shape(11, 3), &[knob(1, false), knob(2, false)]),
    (shape(13, 3), &[knob(1, false), knob(2, false)]),
    (shape(14, 3), &[knob(1, false), knob(2, false)]),
    (shape(8, 8), &[knob(1, false), knob(2, false)]),
    // One setting for each shape below. A shape takes the setting of the nearest shape above with the
    // same outputs. For example, 2x1 takes the setting of 4x1, and the shapes of 8 outputs take the
    // first setting of 8x8. The shape 1x8 is the one exception below. 1x2 takes the second setting of
    // 2x2, and llvm-mca models that setting more than 5% faster. Every other shape takes the setting
    // that llvm-mca models fastest on the Cortex-X925.
    //
    // The search timed 3x1 and the shapes of 1 input and 3 to 9 outputs on both cores of the GB10 at
    // 87360 bytes against every other allowed setting. A shape keeps its setting unless another setting
    // is at least 2% faster on both cores. Only 1x8 moved. The shape took the setting of four data
    // vectors per iteration with the coefficients read before the block loop, and that setting is 47%
    // to 78% faster.
    //
    // The pair of the shape 1x1 is what every low level call of the package multiplies with. The pair is
    // also what a grouped coding runs for a group of one input and one output. The measurement of the
    // pair compared its setting with the five other settings the two NEON targets allow, in both forms
    // of the pair. The timing ran on core 8 (Cortex-X925) and core 2 (Cortex-A725) of the GB10, at 4096
    // bytes, at 87360 bytes and at 1 MiB. The measurement has twelve columns per core. The setting of
    // two data vectors of one input per iteration, with the coefficients read before the block loop,
    // ranks first of the six on core 8. No column of that setting is more than 4 percent behind the best
    // of its own column. The setting is 3 to 16 percent ahead of the one-vector setting of the two
    // arm64 tables. Core 2 ranks the setting third of the six. The setting is 0.7 percent behind the
    // first over the same twelve columns and 7 to 9 percent ahead of the one-vector setting.
    (shape(1, 1), &[knob(2, true)]),
    (shape(2, 1), &[knob(2, false)]),
    (shape(3, 1), &[knob(2, false)]),
    (shape(1, 2), &[knob(2, false)]),
    (shape(1, 3), &[knob(2, false)]),
    (shape(1, 4), &[knob(2, true)]),
    (shape(2, 4), &[knob(2, false)]),
    (shape(3, 4), &[knob(2, false)]),
    (shape(10, 4), &[knob(1, false)]),
    (shape(1, 5), &[knob(2, true)]),
    (shape(2, 5), &[knob(2, false)]),
    (shape(3, 5), &[knob(2, false)]),
    (shape(4, 5), &[knob(1, true)]),
    (shape(5, 5), &[knob(1, true)]),
    (shape(6, 5), &[knob(1, true)]),
    (shape(7, 5), &[knob(1, false)]),
    (shape(8, 5), &[knob(1, false)]),
    (shape(9, 5), &[knob(1, false)]),
    (shape(10, 5), &[knob(1, false)]),
    (shape(1, 6), &[knob(2, true)]),
    (shape(2, 6), &[knob(2, true)]),
    (shape(3, 6), &[knob(2, false)]),
    (shape(4, 6), &[knob(1, true)]),
    (shape(5, 6), &[knob(1, true)]),
    (shape(6, 6), &[knob(1, false)]),
    (shape(7, 6), &[knob(1, false)]),
    (shape(8, 6), &[knob(1, false)]),
    (shape(9, 6), &[knob(1, false)]),
    (shape(10, 6), &[knob(1, false)]),
    (shape(1, 7), &[knob(2, true)]),
    (shape(2, 7), &[knob(2, false)]),
    (shape(3, 7), &[knob(1, true)]),
    (shape(4, 7), &[knob(1, false)]),
    (shape(5, 7), &[knob(1, false)]),
    (shape(6, 7), &[knob(1, false)]),
    (shape(7, 7), &[knob(1, false)]),
    (shape(8, 7), &[knob(1, false)]),
    (shape(9, 7), &[knob(1, false)]),
    (shape(10, 7), &[knob(1, false)]),
    (shape(1, 8), &[knob(4, true)]),
    (shape(2, 8), &[knob(1, false)]),
    (shape(3, 8), &[knob(1, false)]),
    (shape(4, 8), &[knob(1, false)]),
    (shape(5, 8), &[knob(1, false)]),
    (shape(6, 8), &[knob(1, false)]),
    (shape(7, 8), &[knob(1, false)]),
    (shape(9, 8), &[knob(1, false)]),
    (shape(10, 8), &[knob(1, false)]),
    (shape(1, 9), &[knob(2, true)]),
    (shape(2, 9), &[knob(2, false)]),
    (shape(3, 9), &[knob(1, false)]),
    (shape(4, 9), &[knob(1, false)]),
    (shape(5, 9), &[knob(1, false)]),
    (shape(6, 9), &[knob(1, false)]),
    (shape(7, 9), &[knob(1, false)]),
    (shape(8, 9), &[knob(1, false)]),
    (shape(9, 9), &[knob(1, false)]),
    (shape(10, 9), &[knob(1, false)]),
    (shape(1, 10), &[knob(2, false)]),
    (shape(2, 10), &[knob(2, false)]),
    (shape(3, 10), &[knob(1, false)]),
    (shape(4, 10), &[knob(1, false)]),
    (shape(5, 10), &[knob(1, false)]),
    (shape(6, 10), &[knob(1, false)]),
    (shape(7, 10), &[knob(1, false)]),
    (shape(8, 10), &[knob(1, false)]),
    (shape(9, 10), &[knob(1, false)]),
    (shape(10, 10), &[knob(1, false)]),
];

/// The settings of the two knobs the kernel table pins for the add form of a shape of the AVX-512 GFNI
/// target.
static ADD_KNOBS_GFNI512: &[(Shape, &[Knob])] = &[
    (
        shape(1, 4),
        &[knob(1, true), knob(1, false), knob(2, true), knob(2, false)],
    ),
    (shape(12, 1), &[knob(2, true)]),
    (shape(12, 2), &[knob(2, true)]),
    (shape(12, 3), &[knob(2, false)]),
];

/// The settings of the two knobs the kernel table pins for the add form of a shape of the two NEON
/// targets, which lower the same shapes. The 12 input shapes take the narrow iteration, because the extra
/// read of an output costs a vector register beside theirs.
static ADD_KNOBS_NEON: &[(Shape, &[Knob])] = &[
    (
        shape(1, 4),
        &[knob(1, true), knob(1, false), knob(2, true), knob(2, false)],
    ),
    (shape(12, 1), &[knob(1, true)]),
    (shape(12, 2), &[knob(1, true)]),
    (shape(12, 3), &[knob(1, false)]),
];

/// The table pins the setting of the two knobs that a kernel pair of the target runs. An entry is needed
/// only where the pair runs another setting than the one `grid_knob` arrives at. A pair follows the row of
/// its shape where the dispatch table of the Go package holds one. The row of these shapes runs a setting
/// other than the first that `Target::pinned_knobs` names, so the table pins the pair to the setting of
/// the row. A shape with no row needs no entry where the first setting that `search_knobs` allows for it
/// is also the fastest of the settings that stay within `GRID_BLOCK`. Where the search of the pair ranks
/// another of those settings fastest, the shape has an entry. The widest shapes of the grid need no entry
/// for their pair. The pair of 10x4 already takes the single vector per pass that the block allows. The
/// search gave 112053 and 74436 MB/s for that setting at 4096 and 87360 bytes, and 108444 and 70732 MB/s
/// with the coefficients read inside the block loop.
static SMALL_KNOBS_GFNI512: &[(Shape, Knob)] = &[
    // The search of 10x3 measured one vector with the reads before the block loop. That setting gave
    // 139667 and 80665 MB/s at 4096 and 87360 bytes. The setting of the reads inside the loop gave
    // 140082 and 79703 MB/s. The pair keeps the setting that is faster at 87360 bytes, the shard of a
    // 1 MiB block of 12 data shards.
    (shape(10, 3), knob(1, true)),
];

/// The setting of the two knobs that the kernel pair of a shape of the 256-bit GFNI target runs beyond
/// the setting `grid_knob` gives a shape of the grid.
static SMALL_KNOBS_GFNI256: &[(Shape, Knob)] = &[
    // The row of 4x4 runs the runner up of the shape, so the pair of the shape runs it too, where
    // `KNOBS_GFNI256` names the fastest of the three first.
    (shape(4, 4), knob(1, false)),
    // One data vector per input leaves 32 bytes for the pass of these two shapes, and the search of
    // the target measured two vectors ahead of one. On core 2 of an i9-11900K 10x3 gave 97451 and
    // 71271 MB/s at 4096 and 87360 bytes, against 86254 and 65802 at one vector.
    (shape(10, 3), knob(2, false)),
    // The same here, one output less: 132632 and 77713 MB/s against 113206 and 72660.
    (shape(10, 2), knob(2, false)),
];

/// The setting of the two knobs that the kernel pair of a shape of the two NEON targets runs beyond the
/// setting `grid_knob` gives a shape of the grid. The two targets lower the same pairs, so both name this
/// one table.
static SMALL_KNOBS_NEON: &[(Shape, Knob)] = &[
    // The rows of 2x2 and of 3x2 run the setting that reads its coefficients inside the block loop.
    // That setting is the second of the two the table pins for each of the two shapes.
    (shape(2, 2), knob(2, false)),
    (shape(3, 2), knob(2, false)),
    // The row of 4x4 runs the setting of two data vectors per pass. The search of the shape ranks the
    // single vector setting ahead of it.
    (shape(4, 4), knob(2, true)),
];

/// The scheduling models the kernel table pins for a shape of the AVX2 target. A row is pinned to the
/// model whose build gives the most MB/s at the shard size of the block layout of the shape. That build
/// gives at least 2 percent more there than the code it is compared with, and no more than 1 percent
/// less at 4096 and at 1048576 bytes. The comment of each row names that code.
static MODELS_AVX2: &[(Shape, &Model)] = &[
    // The kernel pair of 8x4 is the one the encode of a server with 8 data drives runs. The Zen 4 build
    // gave 5.7 percent more MB/s than the Haswell build at the encode of 8x4. The measurement ran on
    // core 2 of an Intel Core i9-11900K. The Zen 4 build gave 3.5 percent more at reconstructdata of
    // 8x4.
    (shape(8, 4), &ZNVER4),
    // The Zen 4 build gave 5.1, 4.3 and 7.3 percent more MB/s than the two grouped calls of the grid.
    // The measurement ran at 87382, 4096 and 1048576 bytes. The Haswell build of the target gave 4.0,
    // 3.1 and 3.5 percent at the same sizes.
    (shape(12, 1), &ZNVER4),
    // The Zen 4 build gave 10.3, 6.2 and 9.4 percent more MB/s than the two grouped calls of the grid.
    // The measurement ran at 87382, 4096 and 1048576 bytes. The Haswell build of the target gave 6.2,
    // 3.8 and 6.8 percent at the same sizes.
    (shape(12, 2), &ZNVER4),
    // The rows below are the shapes beside the two sets a storage server encodes, whose settings
    // [`KNOBS_AVX2`] pins. The search of the block timed the two models of the architecture on core 2 of
    // an Intel Core i9-11900K. The timing ran at the shard a block of 1 MiB gives the shape and at 4096
    // bytes. The Zen 4 build of the setting of 10x2 measured ahead at that shard, and the Sapphire
    // Rapids build of every other setting below measured ahead at its own.
    (shape(10, 2), &ZNVER4),
    (shape(10, 3), &SPR),
    (shape(11, 3), &SPR),
    (shape(6, 4), &SPR),
    (shape(6, 6), &SPR),
    (shape(10, 6), &SPR),
    (shape(8, 7), &SPR),
    (shape(9, 7), &SPR),
    (shape(8, 8), &SPR),
];

/// The scheduling models the kernel table pins for a shape of the GFNI 256-bit target. The rule is that
/// of [`MODELS_AVX2`]. The target itself lowers on `alderlake`, so a shape whose row names that model
/// needs no entry here: its kernel is the kernel of the target. The search of the block timed the two
/// models of the architecture on core 2 of an Intel Core i9-11900K. The timing ran at the shard a block
/// of 1 MiB gives the shape and at 4096 bytes, and it kept the build that measured most MB/s at the
/// shard.
static MODELS_GFNI256: &[(Shape, &Model)] = &[
    // The rebuild of two shards of a set of eight, on four data vectors per input. The Zen 4 build of
    // that setting measured ahead of the Alder Lake build at the 131072-byte shard. That shard is where
    // the row is pinned.
    (shape(8, 2), &ZNVER4),
    // The row of 8x4 is the encode of a set of eight data drives with four parity shards. The row runs
    // the setting of two data vectors that reads its coefficients inside the block loop. The two models
    // of the architecture order the same instructions differently, so the search timed both builds. The
    // Sapphire Rapids build of that setting measured most MB/s at the 131072-byte shard and at 4096
    // bytes. The kernel pair of the shape runs the same two vectors with the coefficients read before
    // the block loop. The Zen 4 build of the pair setting measured ahead of the Alder Lake build at the
    // encode of the shape.
    (shape(8, 4), &SPR),
    // The rebuild of four shards of a set of nine: the Sapphire Rapids build of the row setting measured
    // ahead at the 116509-byte shard.
    (shape(9, 4), &SPR),
    // The encode of ten data drives with four parity shards. The rebuild of four shards of a set of
    // eleven reads the same coefficients over one input more. The Sapphire Rapids build of the row
    // setting measured ahead at the 104858-byte and the 95326-byte shard.
    (shape(10, 4), &SPR),
    (shape(11, 4), &SPR),
    // The two rows are the rebuild of six shards of a set of eight and the rebuild of six shards of a
    // set of ten. The Zen 4 build of the row setting of these shapes measured ahead at the
    // 131072-byte shard and at the 104858-byte shard.
    (shape(8, 6), &ZNVER4),
    (shape(10, 6), &ZNVER4),
    // The row is the square that the rebuild of a server of eight data shards and four parity shards
    // runs when the eight data shards are the lost ones. The Zen 4 build of the row setting measured
    // ahead at the 131072-byte shard.
    (shape(8, 8), &ZNVER4),
];

/// The rows of the NEON target that `opt` and `llc` order for another core than the Cortex-X925
/// that the target names. The setting of a row is untouched by this: only the scheduling model of
/// its machine code is. A row is pinned only when its model gave at least 2 percent more MB/s than
/// the row on core 8 (the Cortex-X925) at 4096 bytes and at 87360 bytes. The model must also give no
/// more than 2 percent less than the row on core 2 (the Cortex-A725) at either size. The MB/s are the
/// medians of five runs of `BenchmarkGF256Search` of the row setting of the shape under each of the
/// four arm64 scheduling models, on the GB10.
static MODELS_NEON: &[(Shape, &Model)] = &[
    // The Cortex-A725 schedule gave 6.3 percent and 9.3 percent more MB/s than the schedule of the
    // target at 4096 and at 87360 bytes on core 8. The MB/s were 45809 and 45013 against 43091 and
    // 41199. The same schedule gave 0.0 percent and 1.3 percent more on core 2. The two other models
    // came within 1.1 percent of the rule at 4096 bytes and no closer.
    (shape(8, 2), &CORTEX_A725),
    // The same here, one step narrower. The schedule gave 2.3 percent and 3.9 percent more MB/s on core
    // 8, where the MB/s were 38170 and 34629 against 37306 and 33323. The schedule gave 0.3 percent and
    // 2.6 percent more on core 2, so core 2 never lost the 2 percent that the rule allows. No other
    // model of this shape reached 2 percent on core 8 at both sizes.
    (shape(12, 2), &CORTEX_A725),
];

/// The kernels of the kernel table of the AVX-512 GFNI target that have a masked kernel of the bytes a
/// call leaves.
static TAIL_ROWS_GFNI512: &[(Shape, Knob)] = &[
    (shape(4, 4), knob(1, true)),
    (shape(11, 4), knob(2, false)),
    (shape(12, 4), knob(2, false)),
];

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
    fn tail_kernel(k: &Kernel, model: Option<&'static Model>) -> Kernel {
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
pub(crate) const MASKED_LEFT_TEXT: &str =
    "The kernel loads and stores every data vector through a mask built from n. The kernel reads and \
     writes no byte below start and no byte at or above start+n.";

/// Says where the block loop of the kernel reads the coefficients of the shape, in sentences of their own.
fn coef_text(k: &Kernel) -> String {
    let count = k.inputs * k.outputs;
    match k.hoist {
        Hoist::All => format!(
            "The kernel reads the {count} coefficients of the shape before the block loop."
        ),
        Hoist::None => format!(
            "The kernel reads the {count} coefficients of the shape inside the block loop."
        ),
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

/// The kernels of the table in the order they are written. The order is by target, then by shape, then
/// by the knobs. The overwrite forms of a target come before its add forms, and each overwrite kernel is
/// followed by the masked kernel of its own shape when the table has one. The measured shapes of a form
/// come first, so that a change to the grid only appends kernels to the generated files. A target that
/// names no kernel pair table holds no kernel of the grid. The dispatch of the Go package reaches such a
/// target only through a row of its own shape. A shape with no row groups on the pairs of the target
/// behind it.
pub(crate) fn table_kernels() -> Vec<Kernel> {
    let mut ks = Vec::new();
    for t in KERNEL_TARGETS {
        form_kernels(t, t.shapes, false, false, &mut ks);
        form_kernels(t, t.add_shapes, true, false, &mut ks);
        if t.holds_pairs() {
            form_kernels(t, &grid_shapes(), false, true, &mut ks);
            form_kernels(t, &grid_shapes(), true, true, &mut ks);
        }
    }
    ks
}

/// Appends the kernels of one form of the shapes of a target. `add` tells whether the kernels binary XOR
/// their result into their outputs. `grid` tells whether the shapes are those of the grid, whose pair
/// runs the settings that `grid_knobs` names. Each overwrite kernel is followed by its masked kernel
/// when `Target::has_tail_row` names it. The table leaves out a kernel whose name it already holds. That
/// is how the pair of a shape of the grid shares the kernel of the row of that shape. The pair and the
/// row name one kernel when the pair runs the setting of the row. The pair has kernels of its own where
/// its setting is narrower than the row.
fn form_kernels(t: &'static Target, shapes: &[Shape], add: bool, grid: bool, ks: &mut Vec<Kernel>) {
    for sh in shapes.iter().copied() {
        let model = t.pinned_model(sh);
        let knobs = if grid {
            grid_knobs(t, sh)
        } else {
            knobs_of(t, sh, add)
        };
        for (at, kn) in knobs.into_iter().enumerate() {
            let mut k = Kernel::new_form(
                t,
                sh.inputs,
                sh.outputs,
                kn.vectors,
                kn.hoist,
                model.map_or("", |m| m.short),
                add,
            );
            k.mcpu = model.map(|m| m.mcpu);
            if ks.iter().any(|held| held.name == k.name) {
                continue;
            }
            ks.push(k);
            // The masked kernel of a pair of the grid belongs to the narrow kernel of that pair. The
            // narrow kernel is the first of the pair. A call that runs the wide kernel is always
            // followed by one that runs the narrow kernel over the bytes the wide kernel leaves.
            if !add && t.has_tail_row(sh, kn) && (!grid || at == 0) {
                let last = ks.last().expect("the kernel just pushed");
                ks.push(Kernel::tail_kernel(last, model));
            }
        }
    }
}

/// The settings of the two knobs the generator writes for one shape of one form. The add form of a
/// shape takes the settings pinned for it as an add shape. The read of an output costs a vector register
/// beside the ones of the overwrite kernel, so the search measured the add pair on its own. Any other
/// shape takes the settings pinned for its overwrite form. Where a shape has a row of a measured shape
/// and none are pinned, the table takes every setting `search_knobs` allows for the shape. The add form
/// therefore covers the settings of its overwrite form. That is what gives the kernel of every row the
/// XOR partner of the same setting. A shape of the grid takes the one setting of `grid_knob`, because no
/// row names a shape of the grid.
fn knobs_of(t: &Target, sh: Shape, add: bool) -> Vec<Knob> {
    if add {
        if let Some(pinned) = t.pinned_add_knobs(sh) {
            return pinned.to_vec();
        }
    }
    if let Some(pinned) = t.pinned_knobs(sh) {
        return pinned.to_vec();
    }
    if t.shapes.contains(&sh) {
        return search_knobs(t, sh.inputs, sh.outputs);
    }
    vec![grid_knob(t, sh)]
}

/// The setting of the two knobs that the narrow kernel pair of a shape of the grid runs for both of its
/// forms. That setting is `wide_grid_knob` with its block loop no wider than `GRID_BLOCK`. The dispatch
/// of the Go package names the narrow pair of a shape of the grid by this setting. A coding of a count
/// that is no multiple of the wide pass runs the narrow pair alone.
fn grid_knob(t: &Target, sh: Shape) -> Knob {
    narrow_grid_knob(t, wide_grid_knob(t, sh))
}

/// The settings of the two knobs that the two kernel pairs of a shape of the grid run. The first is the
/// setting of `grid_knob`, and every call of a pair runs it. Behind it stands the setting of
/// `wide_grid_knob` where that setting is wider and `Target::wide_pairs` keeps it. A shape whose pair
/// has no wide kernel gives one setting.
fn grid_knobs(t: &Target, sh: Shape) -> Vec<Knob> {
    std::iter::once(grid_knob(t, sh))
        .chain(wide_knob(t, sh))
        .collect()
}

/// The setting of `wide_grid_knob` where the pair of a shape of the grid keeps a wide build of it. The
/// setting covers more than `GRID_BLOCK` bytes per pass, and `Target::wide_pairs` keeps it. `None` is a
/// pair without a wide kernel.
fn wide_knob(t: &Target, sh: Shape) -> Option<Knob> {
    let wide = wide_grid_knob(t, sh);
    (t.wide_pairs && wide != narrow_grid_knob(t, wide)).then_some(wide)
}

/// The setting of the two knobs that the wide kernel pair of a shape of the grid runs. The table pins
/// that setting for the pair of the shape. Where none is pinned for the pair, the setting is the first of
/// those that `Target::pinned_knobs` names for the shape. Where none is pinned at all, the setting is the
/// first of those that `search_knobs` allows for the shape. That is the narrowest iteration that keeps
/// the coefficients of the shape in the vector registers of the target. Where the setting covers more
/// than `GRID_BLOCK` bytes per pass and `Target::wide_pairs` keeps a wide build, the pair names the
/// kernels of this setting beside its narrow kernels. A coding runs the wide pair first.
fn wide_grid_knob(t: &Target, sh: Shape) -> Knob {
    match t.small_knobs.iter().find(|(s, _)| *s == sh) {
        Some(&(_, kn)) => kn,
        None => ranked_grid_knob(t, sh),
    }
}

/// The setting `kn` with its block loop no wider than `GRID_BLOCK`. Upstream gives a kernel of the grid
/// the bytes of one piece of work. A kernel that covers more per pass leaves the last piece to the byte
/// loop upstream runs beside the exported kernels. A setting above the count narrows to the widest count
/// of data vectors that stays within it, where the coefficients keep the place they are read in.
fn narrow_grid_knob(t: &Target, kn: Knob) -> Knob {
    let widest = GRID_BLOCK / t.width;
    if kn.vectors <= widest {
        kn
    } else {
        knob_h(widest, kn.hoist)
    }
}

/// The setting `grid_knob` arrives at before the pair settings of the target have their say. That is the
/// first of the settings `Target::pinned_knobs` names for the shape. Where the table pins none, the
/// setting is the best of those `search_knobs` allows for the shape.
fn ranked_grid_knob(t: &Target, sh: Shape) -> Knob {
    if let Some(pinned) = t.pinned_knobs(sh) {
        return pinned[0];
    }
    *search_knobs(t, sh.inputs, sh.outputs)
        .first()
        .expect("search_knobs allows a setting for every shape")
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
    let (over, add) = small_pair(t, sh);
    let (wide, wide_add, wide_bytes) = match wide_pair(t, sh) {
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

/// The kernel pair of one shape of the grid. One kernel writes the outputs of the shape. The other kernel
/// has the same shape, the same setting and the same block. That kernel reads each of its outputs and
/// binary XORs what it computes into the bytes that stood there. `form_kernels` builds both kernels the
/// way it builds the kernels of the target, with the setting of `grid_knob` and the scheduling model of
/// the row of the shape.
pub(crate) fn small_pair(t: &'static Target, sh: Shape) -> (Kernel, Kernel) {
    pair_with(t, sh, grid_knob(t, sh))
}

/// The wide kernel pair of one shape of the grid: the two kernels of the setting of `wide_knob`. `None`
/// is a pair without a wide kernel. A call runs the wide pair over the largest multiple of its
/// pass and the narrow pair over what that leaves.
pub(crate) fn wide_pair(t: &'static Target, sh: Shape) -> Option<(Kernel, Kernel)> {
    wide_knob(t, sh).map(|kn| pair_with(t, sh, kn))
}

/// The two kernels of one shape of the grid at one setting. The function builds them as `form_kernels`
/// builds the kernels of the target. Each kernel takes the scheduling model of the row of the shape.
fn pair_with(t: &'static Target, sh: Shape, kn: Knob) -> (Kernel, Kernel) {
    let model = t.pinned_model(sh).map_or("", |m| m.short);
    (
        Kernel::new_form(t, sh.inputs, sh.outputs, kn.vectors, kn.hoist, model, false),
        Kernel::new_form(t, sh.inputs, sh.outputs, kn.vectors, kn.hoist, model, true),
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

    /// The settings of the two knobs that the table pins for the overwrite form of `sh`, or `None` where
    /// the table of the target names no row of the shape. A shape that `shapes` holds and this table does
    /// not name keeps what `search_knobs` returns.
    pub(crate) fn pinned_knobs(&self, sh: Shape) -> Option<&'static [Knob]> {
        self.knobs.iter().find(|(s, _)| *s == sh).map(|(_, k)| *k)
    }

    /// The settings of the two knobs that the table pins for the add form of `sh`, the way
    /// `pinned_knobs` pins those of the overwrite form.
    pub(crate) fn pinned_add_knobs(&self, sh: Shape) -> Option<&'static [Knob]> {
        self.add_knobs
            .iter()
            .find(|(s, _)| *s == sh)
            .map(|(_, k)| *k)
    }

    /// The scheduling model that the table row of `sh` is lowered for, where that row is ordered for
    /// another core than the one of the target. `Some` replaces the model of the target for every
    /// kernel of the shape. The name of such a kernel carries the short name of the model beside the
    /// knobs, the way a variant of the search carries the name of its model. `None` is the model of the
    /// target, whose kernels name no model. A pin therefore covers both forms of the row: the kernel
    /// that writes its outputs and the kernel that XORs its result into its outputs.
    pub(crate) fn pinned_model(&self, sh: Shape) -> Option<&'static Model> {
        self.models
            .iter()
            .find(|(s, _)| *s == sh)
            .map(|(_, model)| *model)
    }

    /// Reports whether the kernel of `sh` with the setting `kn` has a masked kernel of the bytes a call
    /// leaves beside it. The table of the target names those masked kernels in `tail_rows`.
    pub(crate) fn has_tail_row(&self, sh: Shape, kn: Knob) -> bool {
        self.tail_rows.contains(&(sh, kn))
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
            ["u1h", "u1p", "u1l", "u2h", "u2p", "u2l", "u4h", "u4p", "u4l"],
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
        assert!(deepest >= 0, "a kernel of {depth} bytes reaches {} bytes below the bottom of the frame: the glue calls it with {spare} bytes of spare", -deepest);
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
        assert!(add < and && and < call && call < back, "the glue must move the pointer up, align it, call and put the pointer back, in that order:\n{body}");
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

    /// Checks that the table of kernels holds one kernel per row of the dispatch tables of both
    /// architectures, with the knobs each row runs. The check also covers that every kernel of a
    /// target is of the architecture that the files of the target name.
    #[test]
    fn table_kernels_covers_every_pinned_shape() {
        let ks = table_kernels();
        assert!(holds(&ks, "mulGFNI_4x4_64_mlir_u1h"));
        assert!(holds(&ks, "mulGFNI_4x4_64_tail_h"));
        assert!(holds(&ks, "mulGFNI256_9x1_32_mlir_u4h"));
        assert!(holds(&ks, "mulAvx2_1x10_mlir_u1l"));
        assert!(holds(&ks, "mulNeon_4x4_mlir_u1h"));
        assert!(holds(&ks, "mulNeon_12x3_mlir_u1l_xor"));
        assert!(holds(&ks, "mulNeonNoSHA3_1x8_mlir_u4h"));
        for t in KERNEL_TARGETS {
            let arch = t.goarch;
            assert!(
                ks.iter()
                    .filter(|k| std::ptr::eq(k.target, *t))
                    .all(|k| k.target.goarch == arch),
                "a kernel of {} names no architecture of its target",
                t.name
            );
        }
        // The kernels of the table of the AVX-512 target with no GFNI are the two forms of the shapes
        // of its table. The table pins one setting for the row of each shape, and the two forms run
        // that setting. The target names no kernel pair table, so it holds no kernel of the grid beside
        // them.
        for sh in shapes_avx512bw() {
            let kn = AVX512BW
                .pinned_knobs(*sh)
                .expect("every shape of the avx512bw table pins the setting of its row")[0];
            // The name of the kernel of a pinned setting carries the short name of the scheduling model
            // that the table pins for the shape. That model is the one the search measured fastest at
            // the shape.
            let model = AVX512BW.pinned_model(*sh);
            let over = format!(
                "mulAvx512BW_{}x{}_mlir_{}{}",
                sh.inputs,
                sh.outputs,
                kn.impl_(),
                model.map_or(String::new(), |m| format!("_{}", m.short)),
            );
            assert!(
                holds(&ks, &over),
                "the avx512bw table pins {} for {sh:?}, which the lowering writes no kernel of",
                over
            );
            assert!(
                holds(&ks, &format!("{over}_xor")),
                "the row {} of the avx512bw table names no kernel that XORs into its outputs",
                over
            );
        }
        assert!(
            ks.iter()
                .filter(|k| std::ptr::eq(k.target, &AVX512BW))
                .all(|k| shapes_avx512bw().contains(&shape(k.inputs, k.outputs))),
            "the avx512bw target holds a kernel of no shape of its table, which is the grid the \
             target names no pairs of"
        );
    }

    /// Checks the kernel pair table of every target that names one. The table names the Go table that
    /// the lowering writes. The grid holds 1 to `GRID` inputs and 1 to `GRID` outputs. The table holds
    /// one row per shape of that grid, in the order of the outputs and then of the inputs. For every
    /// shape the table names the two kernels of a pair that the lowering writes for the target. Both
    /// kernels of a pair are of one setting and of one model. The test leaves out a target that names
    /// no kernel pair table, because such a target holds no kernel of the grid either.
    #[test]
    fn the_kernel_pair_tables_hold_the_grid() {
        let ks = table_kernels();
        for t in KERNEL_TARGETS.iter().filter(|t| t.holds_pairs()) {
            let text = small_table(t);
            assert!(
                text.starts_with(&format!("// {} ", t.small)),
                "the comment of the table of {} starts with no name of it",
                t.name
            );
            let rows: Vec<&str> = text.lines().filter(|l| l.starts_with("\t{")).collect();
            assert_eq!(
                rows.len(),
                (GRID * GRID) as usize,
                "{} names no pair for every shape of the grid",
                t.name
            );
            assert_eq!(
                text.lines()
                    .filter(|l| l.starts_with("\t// The shapes of "))
                    .count(),
                GRID as usize,
                "{} groups its pairs by the count of outputs",
                t.name
            );
            for outputs in 1..=GRID {
                for inputs in 1..=GRID {
                    let sh = shape(inputs, outputs);
                    let (over, add) = small_pair(t, sh);
                    assert!(
                        std::ptr::eq(over.target, *t) && std::ptr::eq(add.target, *t),
                        "the pair of {}x{} of {} is no kernel of that target",
                        inputs,
                        outputs,
                        t.name
                    );
                    let kn = grid_knob(t, sh);
                    assert_eq!(
                        (over.vectors, over.hoist, over.add),
                        (kn.vectors, kn.hoist, false),
                        "the pair of {}x{} of {} runs no other setting than the grid setting {}",
                        inputs,
                        outputs,
                        t.name,
                        kn.impl_()
                    );
                    assert!(add.add, "the add kernel of the pair is no add kernel");
                    assert_eq!(over.bytes(), add.bytes());
                    assert_eq!(add.name, format!("{}_xor", over.name));
                    assert!(
                        holds(&ks, &over.name),
                        "the pair of {}x{} of {} names {}, which the lowering writes no kernel of",
                        inputs,
                        outputs,
                        t.name,
                        over.name
                    );
                    assert!(
                        holds(&ks, &add.name),
                        "the pair of {}x{} of {} names {}, which the lowering writes no kernel of",
                        inputs,
                        outputs,
                        t.name,
                        add.name
                    );
                }
            }
        }
    }

    /// Checks the two kernel pairs of every shape of every table that holds pairs. The narrow pair of a
    /// shape codes at most `GRID_BLOCK` bytes in one pass. Upstream codes one piece of its work in a
    /// call and hands the bytes that a kernel leaves to the byte loop of that kernel. In a table that
    /// keeps wide builds, a shape whose setting covers more than that count names the two kernels of
    /// that setting as its wide pair. A shape whose setting stays within the count names no wide pair,
    /// and a table that keeps no wide builds names none either. The pass of the wide pair is a whole
    /// count of the pass of the narrow pair. The bytes that one wide call leaves are therefore a
    /// multiple of the narrow pass, and that remainder is 0 or `GRID_BLOCK` bytes.
    #[test]
    fn a_pair_above_the_block_names_its_wide_kernels() {
        let ks = table_kernels();
        let mut wide_pairs = 0;
        for t in KERNEL_TARGETS.iter().filter(|t| t.holds_pairs()) {
            for outputs in 1..=GRID {
                for inputs in 1..=GRID {
                    let sh = shape(inputs, outputs);
                    let (over, add) = small_pair(t, sh);
                    assert_eq!(
                        over.bytes(),
                        add.bytes(),
                        "the two kernels of the pair of {}x{} of {} cover another count per pass",
                        inputs,
                        outputs,
                        t.name
                    );
                    assert!(
                        over.bytes() <= GRID_BLOCK,
                        "the narrow pair of {}x{} of {} covers {} bytes per pass, above the {} that \
                         upstream codes in one piece of its work",
                        inputs,
                        outputs,
                        t.name,
                        over.bytes(),
                        GRID_BLOCK
                    );
                    match wide_pair(t, sh) {
                        Some((wide, wide_add)) => {
                            wide_pairs += 1;
                            assert!(
                                t.wide_pairs,
                                "the pair of {}x{} of {} names a wide kernel in a table that keeps none",
                                inputs,
                                outputs,
                                t.name
                            );
                            assert!(
                                wide.bytes() > GRID_BLOCK,
                                "the pair of {}x{} of {} names a wide kernel of {} bytes per pass, which \
                                 its narrow kernel already covers",
                                inputs,
                                outputs,
                                t.name,
                                wide.bytes()
                            );
                            assert_eq!(
                                (wide.vectors, wide.hoist),
                                (
                                    wide_grid_knob(t, sh).vectors,
                                    wide_grid_knob(t, sh).hoist
                                ),
                                "the wide pair of {}x{} of {} runs no other setting than that of the row",
                                inputs,
                                outputs,
                                t.name
                            );
                            assert_eq!(
                                wide_add.name,
                                format!("{}_xor", wide.name),
                                "the wide add kernel of {}x{} of {} is no build of the wide kernel",
                                inputs,
                                outputs,
                                t.name
                            );
                            assert_eq!(
                                wide.bytes() % over.bytes(),
                                0,
                                "the pass of the wide pair of {}x{} of {} is no whole count of the pass \
                                 of its narrow pair",
                                inputs,
                                outputs,
                                t.name
                            );
                            for (held, form) in [
                                (wide.name.as_str(), "overwrite kernel"),
                                (wide_add.name.as_str(), "add kernel"),
                            ] {
                                assert!(
                                    holds(&ks, held),
                                    "the lowering writes no {} of the wide pair of {}x{} of {}",
                                    form,
                                    inputs,
                                    outputs,
                                    t.name
                                );
                            }
                        }
                        None => assert!(
                            !t.wide_pairs || wide_grid_knob(t, sh) == grid_knob(t, sh),
                            "{}x{} of {} names no wide pair, so the setting of its row covers no more \
                             bytes per pass than the block of upstream",
                            inputs,
                            outputs,
                            t.name
                        ),
                    }
                }
            }
        }
        assert!(
            wide_pairs > 0,
            "no pair of any table runs a setting above the block of upstream, so this test guards nothing"
        );
    }

    /// Checks the pair of a shape whose row pins a setting, and the scheduling model too where the
    /// target pins one. The row of the table names the kernel of that setting and of that model. The
    /// pair narrows that setting to `GRID_BLOCK` bytes where the setting covers more than that. The
    /// partner of that kernel is the `_xor` build of the same kernel. The table below holds one shape
    /// of every target.
    #[test]
    fn the_pair_of_a_pinned_shape_names_the_kernel_of_its_setting_and_model() {
        /// One shape of a target, with the setting of the two knobs and the scheduling model that its
        /// row pins. The struct also holds the name of the kernel and the bytes of one iteration that
        /// the narrow pair takes from that setting. `wide` is the text of the last three fields of the
        /// row, which name the pass of the wide pair and its two kernels.
        struct Pinned {
            t: &'static Target,
            sh: Shape,
            kn: Knob,
            /// The `mcpu` and the short name of the model of the row, or `None` for the model of the
            /// target, which no kernel name carries.
            model: Option<(&'static str, &'static str)>,
            name: &'static str,
            bytes: i32,
            wide: &'static str,
        }
        let cases = [
            // The encode of eight data shards with four parity shards, on the widest target. The row
            // covers 128 bytes in one pass, so the pair keeps one of the two vectors of its row. The
            // table keeps no wide build.
            Pinned {
                t: &GFNI512,
                sh: shape(8, 4),
                kn: knob(2, true),
                model: None,
                name: "mulGFNI_8x4_64_mlir_u1h",
                bytes: 64,
                wide: "0, nil, nil",
            },
            // The row is the rebuild of one shard of a server of nine data shards. The row sits on the
            // target of the 256-bit registers. The row runs the widest iteration the target allows and
            // covers 128 bytes, so the pair takes half of that.
            Pinned {
                t: &GFNI256,
                sh: shape(9, 1),
                kn: knob(4, true),
                model: None,
                name: "mulGFNI256_9x1_32_mlir_u2h",
                bytes: 64,
                wide: "0, nil, nil",
            },
            // The rebuild of one shard of a server of ten data shards, on the target that reads its
            // coefficients from a pair of nibble tables. Its row covers 128 bytes in one pass, so the
            // narrow pair takes half of it and the wide pair names the row.
            Pinned {
                t: &AVX2,
                sh: shape(10, 1),
                kn: knob(4, false),
                model: None,
                name: "mulAvx2_10x1_mlir_u2l",
                bytes: 64,
                wide: "128, mulAvx2_10x1_mlir_u4l, mulAvx2_10x1_mlir_u4l_xor",
            },
            // The encode of five data shards with two parity shards, on the target that reads its
            // coefficients from a pair of nibble tables. The setting of its row covers 32 bytes, so the
            // pair names no wide kernel.
            Pinned {
                t: &AVX2,
                sh: shape(5, 2),
                kn: knob(1, false),
                model: None,
                name: "mulAvx2_5x2_mlir_u1l",
                bytes: 32,
                wide: "0, nil, nil",
            },
            // The encode of eight data shards with two parity shards, whose row is ordered for the
            // Cortex-A725 rather than for the Cortex-X925 of the target.
            Pinned {
                t: &NEON,
                sh: shape(8, 2),
                kn: knob(1, true),
                model: Some(("cortex-a725", "a725")),
                name: "mulNeon_8x2_mlir_u1h_a725",
                bytes: 16,
                wide: "0, nil, nil",
            },
            // The same shape on the core that has no ternary XOR of SHA3, where no row pins a model and
            // the kernel of the pair carries nothing for one.
            Pinned {
                t: &NEON_NOSHA3,
                sh: shape(8, 2),
                kn: knob(1, true),
                model: None,
                name: "mulNeonNoSHA3_8x2_mlir_u1h",
                bytes: 16,
                wide: "0, nil, nil",
            },
        ];
        let ks = table_kernels();
        for c in cases {
            assert_eq!(
                grid_knob(c.t, c.sh),
                narrow_grid_knob(c.t, c.kn),
                "the pair of {}x{} of {} runs no other setting than that of its row, narrowed to the \
                 block of upstream",
                c.sh.inputs,
                c.sh.outputs,
                c.t.name
            );
            assert_eq!(
                c.t.pinned_model(c.sh).map(|m| (m.mcpu, m.short)),
                c.model,
                "the row of {}x{} of {} pins no other model",
                c.sh.inputs,
                c.sh.outputs,
                c.t.name
            );
            let (over, add) = small_pair(c.t, c.sh);
            assert_eq!(
                over.name, c.name,
                "the pair of {}x{} of {}",
                c.sh.inputs, c.sh.outputs, c.t.name
            );
            assert_eq!(over.bytes(), c.bytes, "{} of the pair", over.name);
            assert_eq!(
                small_row(c.t, c.sh),
                format!(
                    "\t{{{}, {}, {}, {}, {}, {}}},\n",
                    c.sh.inputs, c.sh.outputs, c.bytes, c.name, add.name, c.wide
                ),
                "the row of the pair of {}x{} of {}",
                c.sh.inputs,
                c.sh.outputs,
                c.t.name
            );
            for (held, form) in [
                (over.name.as_str(), "overwrite kernel"),
                (add.name.as_str(), "add kernel"),
            ] {
                assert!(
                    holds(&ks, held),
                    "the lowering writes no {} of the pair",
                    form
                );
            }
            match wide_pair(c.t, c.sh) {
                Some((wide, wide_add)) => {
                    assert_eq!(
                        (wide.vectors, wide.hoist, wide.add),
                        (c.kn.vectors, c.kn.hoist, false),
                        "the wide pair of {}x{} of {} runs no other setting than that of its row",
                        c.sh.inputs,
                        c.sh.outputs,
                        c.t.name
                    );
                    for (held, form) in [
                        (wide.name.as_str(), "overwrite kernel"),
                        (wide_add.name.as_str(), "add kernel"),
                    ] {
                        assert!(
                            holds(&ks, held),
                            "the lowering writes no {} of the wide pair of {}x{}",
                            form,
                            c.sh.inputs,
                            c.sh.outputs
                        );
                    }
                }
                None => assert!(
                    !c.t.wide_pairs || c.kn == grid_knob(c.t, c.sh),
                    "{}x{} of {} names no wide pair, so its row runs the setting of the narrow pair",
                    c.sh.inputs,
                    c.sh.outputs,
                    c.t.name
                ),
            }
        }
    }

    /// Checks the pair settings that the targets pin. Each setting belongs to a shape whose kernel the
    /// table measures at a setting that the pair does not take on its own. The lowering writes both
    /// forms of the shape at that setting. Either a row of the target runs that setting, or the pass of
    /// the grid writes the setting of the pair.
    #[test]
    fn every_pinned_pair_setting_names_a_kernel_of_its_shape() {
        let ks = table_kernels();
        for t in KERNEL_TARGETS {
            for (sh, kn) in t.small_knobs {
                assert!(
                    t.shapes.contains(sh) || grid_shapes().contains(sh),
                    "{} pins the pair of {}x{}, which is neither a shape of the grid nor a shape whose \
                     row the target measures",
                    t.name,
                    sh.inputs,
                    sh.outputs
                );
                assert_ne!(
                    ranked_grid_knob(t, *sh),
                    *kn,
                    "{} pins the pair of {}x{} at the setting that names the pair anyway",
                    t.name,
                    sh.inputs,
                    sh.outputs
                );
                assert_eq!(
                    grid_knob(t, *sh),
                    *kn,
                    "the pair of {}x{} of {} runs no other setting than the one pinned for it",
                    sh.inputs,
                    sh.outputs,
                    t.name
                );
                let (over, add) = pair_with(t, *sh, *kn);
                for (k, form) in [(over, "overwrite form"), (add, "add form")] {
                    assert!(
                        holds(&ks, &k.name),
                        "the lowering writes no {form} of {}x{} of {} at {}",
                        sh.inputs,
                        sh.outputs,
                        t.name,
                        kn.impl_()
                    );
                }
            }
        }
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

    /// Checks the tables that the two NEON targets share. They lower the same shapes with the same
    /// pinned knobs, so both point at the one statics of each table. The two targets differ in the SHA3
    /// feature, in the gate of the CPU features and in the scheduling models that their rows pin.
    #[test]
    fn the_two_neon_targets_share_their_tables() {
        assert!(std::ptr::eq(NEON.shapes, NEON_NOSHA3.shapes));
        assert!(std::ptr::eq(NEON.add_shapes, NEON_NOSHA3.add_shapes));
        assert!(std::ptr::eq(NEON.knobs, NEON_NOSHA3.knobs));
        assert!(std::ptr::eq(NEON.add_knobs, NEON_NOSHA3.add_knobs));
        assert!(std::ptr::eq(NEON.small_knobs, NEON_NOSHA3.small_knobs));
        assert!(!NEON.models.is_empty() && NEON_NOSHA3.models.is_empty());
        assert_ne!(NEON.ready, NEON_NOSHA3.ready);
    }

    /// Checks the tail rows of the targets. Only a target whose file holds the masked hooks names any
    /// tail row. Every row names a setting of a shape that the table emits a kernel of. The masked
    /// kernel of the row therefore stands beside a kernel of the same shape and setting.
    #[test]
    fn every_tail_row_names_a_kernel_that_the_table_emits() {
        let ks = table_kernels();
        for t in KERNEL_TARGETS {
            if !t.tail_rows.is_empty() {
                assert!(
                    t.can_tail,
                    "{} names tail rows although its file holds no masked hook",
                    t.name
                );
            }
            for (sh, kn) in t.tail_rows {
                assert!(
                    knobs_of(t, *sh, false).contains(kn),
                    "{} names the tail of {}x{} at {}, which the table emits no kernel of",
                    t.name,
                    sh.inputs,
                    sh.outputs,
                    kn.impl_()
                );
            }
            let masked = ks
                .iter()
                .filter(|k| std::ptr::eq(k.target, *t) && k.masked)
                .count();
            assert_eq!(
                masked,
                t.tail_rows.len(),
                "{} writes as many masked kernels as it names tail rows",
                t.name
            );
        }
    }

    /// Checks the pinned scheduling model of a shape. The lowering lowers the kernels of that shape
    /// under the model that `Target::pinned_model` names. The name of such a kernel carries that model
    /// beside the knobs of its setting. The name puts the model in front of the `_xor` of its form,
    /// and behind the setting of a masked kernel. Every other kernel of the table names no model, and
    /// the lowering lowers that kernel for the model of its target. The short name of a pinned model
    /// is the one that the search of the kernels gives the same CPU.
    #[test]
    fn a_pinned_shape_is_lowered_under_its_model() {
        let ks = table_kernels();
        for t in KERNEL_TARGETS {
            for sh in t.shapes {
                let Some(model) = t.pinned_model(*sh) else {
                    continue;
                };
                assert_ne!(
                    model.mcpu, t.mcpu,
                    "the row of {}x{} pins the model of its own target",
                    sh.inputs, sh.outputs
                );
                assert!(
                    crate::search::search_models(t.goarch)
                        .iter()
                        .any(|m| m.mcpu == model.mcpu && m.short == model.short),
                    "the row of {}x{} pins {}, which the search of {} names no model",
                    sh.inputs,
                    sh.outputs,
                    model.mcpu,
                    t.goarch
                );
            }
        }
        for k in &ks {
            let model = k.target.pinned_model(shape(k.inputs, k.outputs));
            // The short name of the model stands beside the knobs of the setting. The H knob alone names
            // the setting of a masked kernel, and another kernel carries the two knobs of its setting
            // beside the form of its name.
            let named = model.map_or(String::new(), |m| format!("_{}", m.short));
            let tail = if k.masked {
                format!("{}{named}", k.tail_impl())
            } else {
                let (knobs, add) = (
                    knob_h(k.vectors, k.hoist).impl_(),
                    if k.add { "_xor" } else { "" },
                );
                format!("mlir_{knobs}{named}{add}")
            };
            let want = Kernel::kernel_name(k.target, k.inputs, k.outputs, &tail);
            assert_eq!(
                k.name, want,
                "the name of a kernel of its setting and model"
            );
            assert_eq!(
                k.mcpu,
                model.map(|m| m.mcpu),
                "{} is lowered for no other scheduling model than the one of its row",
                k.name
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
