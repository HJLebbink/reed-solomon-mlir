//! The module holds the Leopard family: the two-way butterfly and the multiply by one field constant
//! that the radix-4 FFT of a Leopard codec runs. The lower command writes these kernels from the MLIR
//! body `leo-body.mlir`, with the steps every other kernel of this tool shares.
//!
//! A Leopard codec over GF(2^16) holds a shard split rather than interleaved. In a block of 64 bytes,
//! the bytes at 0 to 31 are the low bytes of 32 elements. The bytes at 32 to 63 are the high bytes of
//! those same elements. One data vector therefore holds one half of the bytes of a block. The multiply
//! of one element reads the four nibbles of both of its bytes. The multiply of the family therefore
//! takes the pair of vectors and gives the pair of products back. The constant of a call is one field
//! element that the caller names before the call. The kernel therefore reads the table set of that one
//! element and no array of the tables of all elements. A codec over GF(2^8) holds one byte per element
//! and no split, so its forms of the body read the two data vectors that stand next to each other. The
//! nibble targets of that field multiply both vectors by the two nibble tables of one constant, and the
//! GFNI targets apply one 8x8 bit matrix to both.
//!
//! Fourteen forms share the body. The X knob of the body picks the butterfly of the forward FFT,
//! the butterfly of the inverse one, or the multiply of a constant with a second shard. The A knob
//! picks whether that multiply writes the product above the bytes the first shard x held or in
//! place of them. The eight butterflies of four buffers carry the pair of layers of one group of a
//! transform. The lower command writes these kernels with the steps of the other kernels. The
//! command writes the kernels of the two GFNI targets into `galois_leo_amd64.s` and the Go file
//! beside that assembly. The command writes the kernels of the two NEON targets into
//! `galois_leo_arm64.s` and the Go file beside that assembly.

use crate::kernels::{Kernel, KernelFamily, Target, AVX2, GFNI256, GFNI512, NEON, NEON_NOSHA3};
use crate::lower::{replace_after, replace_name};

/// The start of the names of the generated files of the Leopard family, one pair per architecture.
pub(crate) const LEO_STEM: &str = "galois_leo";

/// The body the Leopard kernels share, beside the file of the target. The hooks name the vector types
/// of the body, so the lower command reads them after it.
pub(crate) const LEO_BODY_FILE: &str = "leo-body.mlir";

/// The reads and the writes of the sides of the blocks of a shard, which every family shares.
const LEO_SHARD_HOOKS: &str = "leo-shard.mlir";

/// The hooks of each target: the entry of the table set of one constant, and of the GFNI targets the
/// affine transform. The two NEON targets share one file.
const LEO_GFNI_HOOKS: &str = "leo-gfni.mlir";
const LEO_NEON_HOOKS: &str = "leo-neon.mlir";
const LEO_AVX2_HOOKS: &str = "leo-avx2.mlir";

/// The multiply of the pair of vectors of each field. The GFNI targets multiply with the affine
/// transform and hold the multiply of each field in a file of their own. The AVX2 and the NEON
/// targets multiply with nibble tables and share the multiply of each field.
const LEO_GFNI16_HOOKS: &str = "leo-gfni16.mlir";
const LEO_GFNI8_HOOKS: &str = "leo-gfni8.mlir";
const LEO_NIBBLE16_HOOKS: &str = "leo-nibble16.mlir";
const LEO_NIBBLE8_HOOKS: &str = "leo-nibble8.mlir";

/// Starts the comment that names a line of the Leopard body or of its hooks the lower command
/// rewrites.
pub(crate) const LEO_MARKER: &str = "// leo:";

/// The type of the constant argument of a Leopard kernel of a target that multiplies with a nibble
/// table. The argument points at the eight 16-byte nibble tables of one GF(2^16) constant, or at the
/// two of one GF(2^8) constant. The package fills those tables for that multiply.
const LEO_TABLE_TYPE_NIBBLES: &str = "*[8 * 16]byte";
const LEO_TABLE_TYPE8: &str = "*[2 * 16]byte";

/// The type of the constant argument of every kernel of the family of an x86 target. The argument is
/// the block of 64-bit words that holds the matrices or the nibble tables of one field constant. The
/// package installs the kernels of one architecture into one list of sets, and one set names one
/// signature for its four kernels. One type therefore serves every target of the architecture. The
/// affine transform reads the words of the block, and a nibble shuffle reads the same words as the
/// bytes of its tables. The kernels of the matrix codec of this architecture take their coefficients
/// the same way.
const LEO_TABLE_TYPE_AMD64: &str = "[]uint64";

/// Says what the bytes of the constant argument of a kernel of each kind of multiply hold. The comment
/// of a kernel fills `{arg}` in with the name of that argument, or with a phrase naming one block of
/// that argument for the butterfly of four buffers. The x86 form of the text names the width of the
/// block, because the type of the argument names no width of its own.
const LEO_NIBBLES_TEXT16: &str =
    "{arg} holds the eight 16-byte nibble tables of one field constant. The four tables at the head \
    of the block write the low byte of a product, and the four tables above those write the high byte \
    of the product. The eight tables stand in the order of the four nibbles of the element.";
const LEO_NIBBLES_TEXT16_WORDS: &str =
    "{arg} holds the sixteen 64-bit words that hold the eight 16-byte nibble tables of one field \
    constant. The four tables at the head of the block write the low byte of a product, and the four \
    tables above those write the high byte of the product. The eight tables stand in the order of the \
    four nibbles of the element.";
const LEO_TABLE_TEXT8: &str =
    "{arg} holds the two 16-byte nibble tables of one field constant. The low-nibble table stands at \
    the head of the block, and the high-nibble table stands 16 bytes into the block.";
const LEO_TABLE_TEXT8_WORDS: &str =
    "{arg} holds the four 64-bit words that hold the two 16-byte nibble tables of one field constant. \
    The low-nibble table stands at the head of the block, and the high-nibble table stands 16 bytes \
    into the block.";
const LEO_TABLE_TEXT16_WORDS: &str =
    "{arg} holds the four 64-bit words that hold the four 8x8 bit matrices of one field constant. \
    gf2p811dMulMatrices16 fills the four words: A and B write the low byte of a product, and C and D \
    write the high byte of the product.";
const LEO_TABLE_TEXT8_AFFINE: &str =
    "{arg} holds the one 8x8 bit matrix of the multiply by one field constant. That matrix is the one \
    word of the block, and the multiply row of the constant gives it to the affine transform.";

/// The three field constants of a group of the four-buffer butterfly, in the order the block of consts
/// holds them. `leo-body.mlir` names the pair of buffers each constant multiplies.
const LEO4_CONST_TEXT: [&str; 3] = [
    "the constant of the first pair",
    "the constant of both pairs",
    "the constant of the second pair",
];

/// The bytes of one data vector of the NEON targets, which the two targets of the Leopard family
/// written for them read a shard through.
const LEO_NEON_VECTOR: i32 = 16;

/// The bytes of one side of a block of a shard of a GF(2^16) Leopard codec. One side holds the low
/// bytes of the 32 elements of the block. The split layout of such a shard fixes that count of bytes,
/// and no target decides it. A block of such a shard is twice one side. The hooks of the family put a
/// data vector of the target together of as many of those sides as the vector is wide. A shard of a
/// GF(2^8) codec holds one byte per element, and the two sides of such a shard stand one data vector
/// apart.
const LEO_HALF_BLOCK: i32 = 32;

/// The Go arguments every kernel of the Leopard family takes. The list is in the order of the
/// registers of the target and names the offset in the argument frame where the compiler left each
/// argument. A slice takes three words of that frame: the pointer, the length and the capacity. The
/// pointer of the shard that follows one shard therefore stands 24 bytes above the pointer of the
/// first shard. The byte count of a call is the length of x, and the glue reads that length from the
/// word beside the pointer of x. The butterfly writes both of its shards, so the caller gives two
/// shards and no start offset.
const LEO_ARGS: &[(&str, i32)] = &[("x_base", 0), ("y_base", 24), ("table", 48), ("x_len", 8)];

/// The parameters of the Rust declaration of the same kernels, in the same order of the registers.
const LEO_RUST: &str = "x: *mut u8, y: *mut u8, constant: *const u64, bytes: usize";

/// The Go arguments of a kernel of the four-buffer butterfly, in the order of the registers of the
/// target. The four buffers of a group reach the kernel as the slice headers of one Go `[][]byte`,
/// and `@slice` of `common.mlir` reads those headers. The kernels of the matrix family take their
/// lists of shards the same way. The three constants of the group reach the kernel as one block that
/// holds the block of each constant end to end. Reading the buffers out of slice headers keeps the
/// count of arguments inside the five registers the calling convention of either target hands over.
/// Four buffer pointers, the constants and the length would be six arguments.
const LEO4_ARGS: &[(&str, i32)] = &[("shards_base", 0), ("consts", 32), ("n", 24)];

/// The parameters of the Rust declaration of the same kernels. One entry of the list is as wide as a
/// slice header of Go and starts with the pointer of its buffer, the one word the kernel reads.
const LEO4_RUST: &str = "buffers: *const [*mut u8; 3], constants: *const u64, bytes: usize";

/// The type of the constant argument of a kernel of the four-buffer butterfly: the blocks of the
/// three field constants of a group laid end to end. The count of words is the widest block of one
/// constant that the architecture hands its kernels of the field. Every set of the architecture
/// therefore fits the same declaration. Of the 16-bit field, the affine transform reads the four
/// words of a constant. The byte shuffle of that field reads the sixteen words that hold the eight
/// nibble tables of that constant. Of the 8-bit field, the affine transform reads the one word of a
/// constant. The byte shuffle of that field reads the four words that hold the two nibble tables of
/// that constant. The block is an array and not a slice. The caller fills one block on its own stack
/// before the call, and the kernel reads that block by pointer.
const LEO4_TABLE_TYPE_AMD64: &str = "[3 * 16]uint64";
const LEO4_TABLE_TYPE_ARM64: &str = "[3 * 8 * 16]byte";
const LEO4_TABLE_TYPE8_AMD64: &str = "[3 * 4]uint64";
const LEO4_TABLE_TYPE8_ARM64: &str = "[3 * 2 * 16]byte";

/// One form of the Leopard family. The form names the part of a kernel name that names it, and the two
/// knobs that pick the form in the body. The form names the field of the codec whose elements the
/// form folds. The form names the constant of a four-buffer group that the form leaves out, and the
/// sentences of the comment that say what the form writes.
pub(crate) struct LeoForm {
    pub name: &'static str,
    pub x: i32,
    pub a: i32,
    pub bits: i32,
    /// The mask knobs of the four-buffer butterfly, one bit per constant of a group. Bit 0 is the
    /// constant of the first pair, which the transform multiplies at the stride of d. Bit 1 is the
    /// constant of both pairs at the stride of twice d, and bit 2 is the constant of the second pair
    /// at the stride of d. A set bit means the kernel leaves the multiply of that constant out. A
    /// skew entry of the zero element asks for such a kernel, because the product of the zero element
    /// adds nothing. The two-buffer butterflies multiply with the one constant they have, so they
    /// carry no mask.
    pub mask: i32,
    /// Whether the form is one of the butterflies of four buffers. Those butterflies carry the two
    /// layers of one group of the transform through one pass over four buffers.
    pub four: bool,
    pub writes_x: &'static str,
    pub writes_y: &'static str,
}

impl LeoForm {
    /// The parameters the Rust crate declares a kernel of the form with.
    pub(crate) fn rust(&self) -> &'static str {
        if self.four {
            LEO4_RUST
        } else {
            LEO_RUST
        }
    }
}

/// The forms of the family, in the order of the avo kernels they match. The X knob of the body picks
/// the butterfly and the A knob picks whether the product goes above the bytes x already holds. The
/// forms of the two fields differ in the width of an element and in what one iteration of the kernel
/// covers of a shard, and no other knob. The butterflies of four buffers are written for both fields.
/// The transform of each field runs its layers in pairs over four buffers, and one pass of a kernel
/// over those four buffers takes the pair.
static LEO_FORMS: &[&LeoForm] = &[
    &LeoForm {
        name: "fftDIT2",
        x: 0,
        a: 1,
        bits: 16,
        mask: 0,
        four: false,
        writes_x: "x takes the product of y with the constant above the bytes x held",
        writes_y: "y takes the new x above the bytes y held",
    },
    &LeoForm {
        name: "ifftDIT2",
        x: 1,
        a: 1,
        bits: 16,
        mask: 0,
        four: false,
        writes_x: "x takes the product of x XOR y with the constant above the bytes x held",
        writes_y: "y takes x XOR y of the bytes the pair held",
    },
    &LeoForm {
        name: "mulgf16Xor",
        x: 2,
        a: 1,
        bits: 16,
        mask: 0,
        four: false,
        writes_x: "x takes the product of y with the constant above the bytes x held",
        writes_y: "y is left as the caller filled it",
    },
    &LeoForm {
        name: "mulgf16",
        x: 2,
        a: 0,
        bits: 16,
        mask: 0,
        four: false,
        writes_x: "x takes the product of y with the constant in place of the bytes x held",
        writes_y: "y is left as the caller filled it",
    },
    &LeoForm {
        name: "fftDIT28",
        x: 0,
        a: 1,
        bits: 8,
        mask: 0,
        four: false,
        writes_x: "x takes the product of y with the constant above the bytes x held",
        writes_y: "y takes the new x above the bytes y held",
    },
    &LeoForm {
        name: "ifftDIT28",
        x: 1,
        a: 1,
        bits: 8,
        mask: 0,
        four: false,
        writes_x: "x takes the product of x XOR y with the constant above the bytes x held",
        writes_y: "y takes x XOR y of the bytes the pair held",
    },
    &LeoForm {
        name: "ifftDIT4",
        x: 1,
        a: 1,
        bits: 16,
        mask: 0,
        four: true,
        writes_x: "The four buffers take the two layers of one group of the inverse transform",
        writes_y: "Each buffer is read once and written once",
    },
    &LeoForm {
        name: "ifftDIT4No12",
        x: 1,
        a: 1,
        bits: 16,
        mask: 3,
        four: true,
        writes_x: "The four buffers take the two layers of one group of the inverse transform",
        writes_y: "Each buffer is read once and written once",
    },
    &LeoForm {
        name: "fftDIT4",
        x: 0,
        a: 1,
        bits: 16,
        mask: 0,
        four: true,
        writes_x: "The four buffers take the two layers of one group of the forward transform",
        writes_y: "Each buffer is read once and written once",
    },
    &LeoForm {
        name: "fftDIT4No12",
        x: 0,
        a: 1,
        bits: 16,
        mask: 3,
        four: true,
        writes_x: "The four buffers take the two layers of one group of the forward transform",
        writes_y: "Each buffer is read once and written once",
    },
    &LeoForm {
        name: "ifftDIT48",
        x: 1,
        a: 1,
        bits: 8,
        mask: 0,
        four: true,
        writes_x: "The four buffers take the two layers of one group of the inverse transform",
        writes_y: "Each buffer is read once and written once",
    },
    &LeoForm {
        name: "ifftDIT48No12",
        x: 1,
        a: 1,
        bits: 8,
        mask: 3,
        four: true,
        writes_x: "The four buffers take the two layers of one group of the inverse transform",
        writes_y: "Each buffer is read once and written once",
    },
    &LeoForm {
        name: "fftDIT48",
        x: 0,
        a: 1,
        bits: 8,
        mask: 0,
        four: true,
        writes_x: "The four buffers take the two layers of one group of the forward transform",
        writes_y: "Each buffer is read once and written once",
    },
    &LeoForm {
        name: "fftDIT48No12",
        x: 0,
        a: 1,
        bits: 8,
        mask: 3,
        four: true,
        writes_x: "The four buffers take the two layers of one group of the forward transform",
        writes_y: "Each buffer is read once and written once",
    },
];

/// One target of the Leopard family. The family names the target and the hook files the body names
/// beside those of the target. The family names the table vectors one constant holds on that target
/// and the blocks of a shard one iteration of the family's kernels covers. The family names the words
/// that the kernel names and the kernel comments use, and the shape of the shard the hooks read.
pub(crate) struct LeoFamily {
    pub t: &'static Target,
    pub hooks: &'static [&'static str],
    pub coef_t: i32,
    pub blocks: i32,
    pub prefix: &'static str,
    pub phrase: &'static str,

    /// The width of an element of the field the family serves. `table_text` and `layout` say what the
    /// comment of its kernels names from it.
    pub bits: i32,
    /// The sentences that say what the bytes of the constant argument of the kernels of the family
    /// hold. `{arg}` names that argument, and the comment of a kernel fills the name in.
    pub table_text: &'static str,
    /// The bytes of one side of a block of a shard, as one load reads that side. `gap` holds the bytes
    /// between the two sides of a block. `span` holds the count of the sides of the blocks that one
    /// data vector of the family is put together of.
    pub half: i32,
    pub gap: i32,
    pub span: i32,
    /// The bytes one step of the U loop of the body advances in a shard. The steps of the loop, the
    /// two sides of a block and the sides of one data vector must tile a shard and overlap nowhere,
    /// which `families_of_the_family_tile_their_shard` checks.
    pub stride: i32,
}

impl LeoFamily {
    /// The name of the field of the codec the family serves, as its comment writes it.
    fn field(&self) -> &'static str {
        if self.bits == 8 {
            "GF(2^8)"
        } else {
            "GF(2^16)"
        }
    }

    /// The type of the constant argument of the kernels of the family. Every family of an x86 target
    /// takes the slice of 64-bit words of [`LEO_TABLE_TYPE_AMD64`], and a NEON family takes a pointer
    /// to the nibble tables of its field.
    pub(crate) fn table(&self) -> &'static str {
        match (self.bits, self.t.arm()) {
            (_, false) => LEO_TABLE_TYPE_AMD64,
            (8, true) => LEO_TABLE_TYPE8,
            (_, true) => LEO_TABLE_TYPE_NIBBLES,
        }
    }

    /// The bytes of the argument frame that the constant argument of the kernels of the family takes:
    /// the slice of an x86 family and the pointer of a NEON one.
    pub(crate) fn table_frame(&self) -> i32 {
        if self.t.arm() {
            LEO_ARG_POINTER
        } else {
            LEO_ARG_SLICE
        }
    }

    /// The count of 64-bit words one field constant takes inside the block the four-buffer butterfly
    /// reads. A constant takes one word per table vector where the affine transform reads a matrix. A
    /// constant takes the two words of a 16-byte nibble table per table vector where the byte shuffle
    /// reads a table.
    fn cwords(&self) -> i32 {
        if self.t.lanes != 0 {
            self.coef_t
        } else {
            2 * self.coef_t
        }
    }

    /// The type of the constant argument of the four-buffer butterfly of the family. The argument is
    /// three blocks of [`Self::cwords`] words laid end to end, wide enough for the widest read of the
    /// sets of this architecture and field. Both fields of an architecture take the block of their own
    /// widest multiply. The two GFNI sets and the set of the byte shuffle of one field therefore name
    /// one type.
    fn table4(&self) -> &'static str {
        match (self.bits, self.t.arm()) {
            (8, true) => LEO4_TABLE_TYPE8_ARM64,
            (8, false) => LEO4_TABLE_TYPE8_AMD64,
            (_, true) => LEO4_TABLE_TYPE_ARM64,
            (_, false) => LEO4_TABLE_TYPE_AMD64,
        }
    }

    /// Says what one data vector of the family holds, in the comment of its kernels: its bytes, and
    /// for GF(2^16) which bytes of the blocks of a shard those are. A shard of GF(2^8) holds one byte
    /// per element, so its vector is a run of elements and the count of bytes says all of it.
    fn vector(&self) -> String {
        let bytes = self.half * self.span;
        if self.bits == 8 {
            return format!("{bytes} bytes");
        }
        let blocks = match self.span {
            1 => "one block".to_string(),
            2 => "two blocks".to_string(),
            other => format!("{other} blocks"),
        };
        let part = if self.half == LEO_HALF_BLOCK {
            "the low or the high bytes"
        } else {
            "half of the low or of the high bytes"
        };
        format!("{bytes} bytes: {part} of {blocks}")
    }

    /// Says how a shard of the codec of the family holds its elements, in the comment of its kernels.
    fn layout(&self) -> &'static str {
        if self.bits == 8 {
            return "A shard holds one byte per element. A data vector of the kernel is a run of \
                elements.";
        }
        "A shard holds its elements split. The first 32 bytes of a block are the low bytes of the 32 \
        elements of that block. The 32 bytes above those are the high bytes of the same elements. The \
        multiply of one element therefore reads the nibbles of both bytes of that element."
    }
}

/// The targets the Leopard kernels are written for. Both GFNI targets reach the constant the same way.
/// One entry of the table set holds one 64-bit 8x8 bit matrix. The kernel broadcasts that matrix into
/// the 64-bit lanes of a data vector and applies it with one affine transform. The two fields
/// therefore share the table entry and the transform of `leo-gfni.mlir`. Each field holds its multiply
/// of the pair of vectors in a file of its own. The AVX2 and the NEON targets reach the constant
/// through nibble tables. Each of those two targets holds its table entry in a file of its own, and the
/// two share the multiply of each field. The blocks of an iteration are the setting of the U knob that
/// measured fastest of the settings the search allows. A later job times that setting on the machines
/// of the target.
pub(crate) static LEO_FAMILIES: &[&LeoFamily] = &[
    &LeoFamily {
        t: &GFNI256,
        hooks: LEO_GFNI16_HOOKS_LIST,
        coef_t: 4,
        blocks: 1,
        prefix: "leoGFNI256",
        phrase: "with the GFNI affine transform of a 256-bit register",
        bits: 16,
        table_text: LEO_TABLE_TEXT16_WORDS,
        // A data vector of this target is one whole side of one block of a shard. One step of the U
        // loop is therefore one block, and the two sides of that block stand half a block apart.
        half: LEO_HALF_BLOCK,
        gap: LEO_HALF_BLOCK,
        span: 1,
        stride: 2 * LEO_HALF_BLOCK,
    },
    &LeoFamily {
        t: &GFNI512,
        hooks: LEO_GFNI16_HOOKS_LIST,
        coef_t: 4,
        blocks: 1,
        prefix: "leoGFNI",
        phrase: "with the AVX-512 GFNI affine transform",
        bits: 16,
        table_text: LEO_TABLE_TEXT16_WORDS,
        // A data vector of this target is twice one side of a block. The hooks put the vector together
        // of the same side of two blocks: entry s of the vector is the side of block s.
        half: LEO_HALF_BLOCK,
        gap: LEO_HALF_BLOCK,
        span: 2,
        stride: 4 * LEO_HALF_BLOCK,
    },
    &leo_neon16(&NEON, "leoNeon"),
    &leo_neon16(&NEON_NOSHA3, "leoNeonNoSHA3"),
    &leo_neon8(&NEON, "leoNeon"),
    &leo_neon8(&NEON_NOSHA3, "leoNeonNoSHA3"),
    &leo_avx2_16(&AVX2, "leoAvx2"),
    &leo_gfni8(&GFNI256, "leoGFNI256"),
    &leo_gfni8(&GFNI512, "leoGFNI"),
    &leo_avx2_8(&AVX2, "leoAvx2"),
];

/// The hook files of each family: the reads and the writes of `leo-shard.mlir`, the hooks of the
/// target, and the multiply of the field, in that order. The hooks of the AVX2 and the NEON targets
/// define the type the shared multiply of GF(2^16) names, so they come before it.
const LEO_NEON16_HOOKS_LIST: &[&str] = &[LEO_SHARD_HOOKS, LEO_NEON_HOOKS, LEO_NIBBLE16_HOOKS];
const LEO_NEON8_HOOKS_LIST: &[&str] = &[LEO_SHARD_HOOKS, LEO_NEON_HOOKS, LEO_NIBBLE8_HOOKS];
const LEO_AVX216_HOOKS_LIST: &[&str] = &[LEO_SHARD_HOOKS, LEO_AVX2_HOOKS, LEO_NIBBLE16_HOOKS];
const LEO_AVX28_HOOKS_LIST: &[&str] = &[LEO_SHARD_HOOKS, LEO_AVX2_HOOKS, LEO_NIBBLE8_HOOKS];
const LEO_GFNI16_HOOKS_LIST: &[&str] = &[LEO_SHARD_HOOKS, LEO_GFNI_HOOKS, LEO_GFNI16_HOOKS];
const LEO_GFNI8_HOOKS_LIST: &[&str] = &[LEO_SHARD_HOOKS, LEO_GFNI_HOOKS, LEO_GFNI8_HOOKS];

/// The bytes of the argument frame that the constant argument of a kernel takes. The argument takes one
/// word where the argument is a pointer to the block, and three words where the argument is the slice
/// of that block.
const LEO_ARG_POINTER: i32 = 8;
const LEO_ARG_SLICE: i32 = 3 * 8;

/// The Leopard family of the GF(2^16) kernels of a NEON target, named with `prefix`. A data vector of
/// the target is half a side of a block. One step of the U loop therefore reads 16 bytes of each side,
/// and two steps take one block of a shard. Both NEON targets write the same kernels and differ only in
/// the instructions their cores give them. The prefixes of the two families tell that difference apart.
const fn leo_neon16(t: &'static Target, prefix: &'static str) -> LeoFamily {
    LeoFamily {
        t,
        hooks: LEO_NEON16_HOOKS_LIST,
        coef_t: 8,
        blocks: 2,
        prefix,
        phrase: "with the NEON table lookups of both nibbles of every byte of a product",
        bits: 16,
        table_text: LEO_NIBBLES_TEXT16,
        half: LEO_NEON_VECTOR,
        gap: LEO_HALF_BLOCK,
        span: 1,
        stride: LEO_NEON_VECTOR,
    }
}

/// The Leopard family of the GF(2^8) kernels of a NEON target, named with `prefix`. The bytes of a
/// shard stand in one run, so the two sides one step of the U loop reads are the two halves of the
/// bytes of that step.
const fn leo_neon8(t: &'static Target, prefix: &'static str) -> LeoFamily {
    LeoFamily {
        t,
        hooks: LEO_NEON8_HOOKS_LIST,
        coef_t: 2,
        blocks: 2,
        prefix,
        phrase: "with the NEON table lookups of both nibbles",
        bits: 8,
        table_text: LEO_TABLE_TEXT8,
        half: LEO_NEON_VECTOR,
        gap: LEO_NEON_VECTOR,
        span: 1,
        stride: 2 * LEO_NEON_VECTOR,
    }
}

/// The Leopard family of the GF(2^16) kernels of a target that multiplies with the byte shuffle, named
/// with `prefix`. A data vector of such a target is one whole side of one block of a shard, as it is of
/// the narrow GFNI target. One step of the U loop is therefore one block of 64 bytes. The eight nibble
/// tables of the constant reach the shuffle spread over the halves of a data vector.
const fn leo_avx2_16(t: &'static Target, prefix: &'static str) -> LeoFamily {
    LeoFamily {
        t,
        hooks: LEO_AVX216_HOOKS_LIST,
        coef_t: 8,
        blocks: 1,
        prefix,
        phrase: "with the vpshufb lookups of both nibbles of every byte of a product",
        bits: 16,
        table_text: LEO_NIBBLES_TEXT16_WORDS,
        half: LEO_HALF_BLOCK,
        gap: LEO_HALF_BLOCK,
        span: 1,
        stride: 2 * LEO_HALF_BLOCK,
    }
}

/// The Leopard family of the GF(2^8) kernels of a GFNI target, named with `prefix`. A shard of the
/// codec holds one byte per element. The two data vectors that one step of the U loop reads are
/// therefore the two halves of the bytes of that step. Each of those two vectors is a whole data vector
/// of the target, read by one load.
const fn leo_gfni8(t: &'static Target, prefix: &'static str) -> LeoFamily {
    LeoFamily {
        t,
        hooks: LEO_GFNI8_HOOKS_LIST,
        coef_t: 1,
        blocks: 1,
        prefix,
        phrase: "with the affine transform of one 8x8 bit matrix",
        bits: 8,
        table_text: LEO_TABLE_TEXT8_AFFINE,
        half: t.width,
        gap: t.width,
        span: 1,
        stride: 2 * t.width,
    }
}

/// The Leopard family of the GF(2^8) kernels of a target that multiplies with the byte shuffle, named
/// with `prefix`. The bytes of a shard stand in one run, as they do of the NEON family of the field.
/// The two halves of one step of the U loop are each one data vector of the target.
const fn leo_avx2_8(t: &'static Target, prefix: &'static str) -> LeoFamily {
    LeoFamily {
        t,
        hooks: LEO_AVX28_HOOKS_LIST,
        coef_t: 2,
        blocks: 1,
        prefix,
        phrase: "with the vpshufb lookups of both nibbles",
        bits: 8,
        table_text: LEO_TABLE_TEXT8_WORDS,
        half: t.width,
        gap: t.width,
        span: 1,
        stride: 2 * t.width,
    }
}

/// The Leopard family and the form of one kernel of the family.
pub(crate) struct LeoKernel {
    pub fam: &'static LeoFamily,
    pub form: &'static LeoForm,
}

/// The forms a family writes: those of its field that a kernel set of the package runs. On GF(2^16) only
/// the AVX-512 set runs the butterflies of four buffers.
pub(crate) fn leo_forms_of(f: &LeoFamily) -> Vec<&'static LeoForm> {
    LEO_FORMS
        .iter()
        .filter(|form| form.bits == f.bits && (!form.four || f.bits == 8 || f.span == 2))
        .copied()
        .collect()
}

/// The kernel of the family `f` and the form `form`. The kernel holds the body, the hooks and the
/// arguments of the family. The blocks the family covers set the bytes of one iteration. The butterfly
/// of four buffers takes its arguments and its declaration of its own. That butterfly is handed the
/// four buffers as a block of slice headers and the three constants of its group as one block.
pub(crate) fn leo_kernel(f: &'static LeoFamily, form: &'static LeoForm) -> Kernel {
    let blocks = f.blocks;
    let mut k = Kernel::blank(
        f.t,
        0,
        0,
        blocks,
        false,
        format!("{}_{}_{}_u{}", f.prefix, form.name, f.t.width, blocks),
    );
    k.family = KernelFamily::Leo(LeoKernel { fam: f, form });
    k.args = Some(if form.four { LEO4_ARGS } else { LEO_ARGS });
    let doc = if form.four {
        leo_doc_text4(&k)
    } else {
        leo_doc_text(&k)
    };
    k.declare_leo(doc);
    if form.four {
        k.sig = format!("{}(shards [][]byte, n int, consts *{})", k.name, f.table4());
    }
    k
}

/// The comment of the Go declaration of the glue of a four-buffer butterfly `k` as one paragraph.
fn leo_doc_text4(k: &Kernel) -> String {
    let leo = k.leo().expect("a Leopard kernel names its family");
    let f = leo.fam;
    let mask = match leo.form.mask {
        0 => "The kernel multiplies with all three constants of the group.".to_string(),
        mask => {
            let skipped = (0..3)
                .filter(|slot| mask & (1 << slot) != 0)
                .map(|slot| LEO4_CONST_TEXT[slot])
                .collect::<Vec<&str>>()
                .join(" and ");
            format!(
                "The kernel leaves the multiply of {skipped} out. A skew entry of the zero element \
                 needs no multiply with such a constant, because the product of the zero element adds \
                 nothing."
            )
        }
    };
    format!(
        "{} does the 4-way butterfly of the {} FFT of a {} Leopard codec. The kernel takes the four \
         buffers of one group of a transform. The kernel does {} bytes of each buffer at a time {}. \
         {} One data vector of a kernel holds {}. consts holds the blocks of the three field constants \
         of one group laid end to end. The block of {} stands at the head of consts. The block of {} \
         stands above that block. The block of {} stands above the other two blocks. Each block is as \
         wide as the constant argument of a two-buffer kernel of the family. {} {}. {}. A kernel writes \
         whole blocks of {} bytes, so the bytes a call leaves below one block, from n>>{}<<{} on, are \
         left as they were. {}",
        k.name,
        if leo.form.x == 1 { "inverse" } else { "forward" },
        f.field(),
        k.bytes(),
        f.phrase,
        f.layout(),
        f.vector(),
        LEO4_CONST_TEXT[0],
        LEO4_CONST_TEXT[1],
        LEO4_CONST_TEXT[2],
        f.table_text.replace("{arg}", "A block of consts"),
        leo.form.writes_x,
        leo.form.writes_y,
        k.bytes(),
        k.shift(),
        k.shift(),
        mask,
    )
}

/// The comment of the Go declaration of the glue of `k` as one paragraph. One text covers every kernel
/// of the family. The form, the bytes of an iteration, the width of the target and the layout of a
/// shard all come from the family and the form.
fn leo_doc_text(k: &Kernel) -> String {
    let leo = k.leo().expect("a Leopard kernel names its family");
    let f = leo.fam;
    format!(
        "{} takes two shards of a {} Leopard codec. The kernel does {}. The kernel does {} bytes at a \
         time {}. {} One data vector of a kernel holds {}. {} {}. {}. A kernel writes whole blocks of \
         {} bytes, so the bytes a call leaves below one block, from n>>{}<<{} on, are left as they \
         were.",
        k.name,
        f.field(),
        leo_form_text(leo.form),
        k.bytes(),
        f.phrase,
        f.layout(),
        f.vector(),
        f.table_text.replace("{arg}", "The argument table"),
        leo.form.writes_x,
        leo.form.writes_y,
        k.bytes(),
        k.shift(),
        k.shift(),
    )
}

/// Names what the form `f` computes, in the second sentence of the comment of its kernels. The two
/// sentences that say what x and y take tell the two multiply forms apart.
fn leo_form_text(f: &LeoForm) -> &'static str {
    match f.x {
        0 => "the 2-way butterfly of the forward FFT of the pair of shards",
        1 => "the 2-way butterfly of the inverse FFT of the pair of shards",
        _ => "the multiply of one shard by one field constant",
    }
}

/// Returns the code of a marked line of the Leopard body or of its hooks, as `k` wants it. The line
/// keeps its own text, and only the number or the name that the marker stands for goes in. The body and
/// the hooks therefore stay the one place their loops and their types are written.
pub(crate) fn leo_marked(k: &Kernel, code: &str, mark: &str) -> Result<String, String> {
    let leo = k
        .leo()
        .ok_or_else(|| format!("{}: no Leopard family", k.name))?;
    let f = leo.fam;
    let constant = |value: i32| replace_after(code, "arith.constant ", value);
    match mark {
        "name" | "name4" => {
            // The body holds the butterfly of two buffers and the butterfly of four. The kernel is
            // one of them, and the other keeps a name no caller reaches and the privacy that lets
            // the lowering drop it before it reaches the machine code.
            if (mark == "name4") == leo.form.four {
                replace_name(code, &k.name)
            } else {
                let other = if mark == "name4" { "4" } else { "2" };
                replace_name(code, &format!("{}_no_kernel_{}", k.name, other))
                    .map(|text| text.replacen("func.func @", "func.func private @", 1))
            }
        }
        "vec" => Ok(format!("!vec = vector<{} x i8>", f.t.width)),
        "coef" => Ok(format!("!coef = vector<{} x {} x i8>", f.coef_t, f.t.width)),
        "lanes" => replace_after(code, "vector<", f.t.lanes),
        "affine" => replace_after(code, "vgf2p8affineqb.", f.t.width * 8),
        "hvec" => Ok(format!("!hvec = vector<{} x i8>", f.half)),
        "htab" => Ok(format!("!htab = vector<{} x {} x i8>", f.span, f.half)),
        "tab" => Ok(format!(
            "!tab = vector<{} x 16 x i8>",
            std::cmp::max(1, f.t.width / 16)
        )),
        "span" => replace_after(code, " to ", f.span),
        "hW" => constant(f.gap),
        "cB" => constant(f.stride),
        "cG" => constant(k.bytes()),
        "cC2" => constant(f.cwords()),
        "cC3" => constant(2 * f.cwords()),
        "m1" => constant(leo.form.mask & 1),
        "m2" => constant((leo.form.mask >> 1) & 1),
        "m3" => constant((leo.form.mask >> 2) & 1),
        "cX" => constant(leo.form.x),
        "cA" => constant(leo.form.a),
        "forT" => replace_after(code, " to ", f.coef_t),
        "forU" => replace_after(code, " to ", k.vectors),
        "blocks" => Ok(code.to_string()),
        _ => Err(format!(
            "{}: the marker leo:{mark:?} names no knob of the Leopard family",
            k.name
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{arg_size, glue};
    use crate::lower::{substitute, tool_dir, Lowering};
    use std::collections::BTreeMap;
    use std::path::Path;

    /// The MLIR sources of the family: the body every kernel of it shares and the hooks of its
    /// families, each named once.
    fn leo_sources() -> Vec<&'static str> {
        let mut out = vec![LEO_BODY_FILE];
        for f in LEO_FAMILIES {
            for name in f.hooks {
                if !out.contains(name) {
                    out.push(name);
                }
            }
        }
        out
    }

    /// Checks the name, the declaration and the bytes of an iteration of every kernel the family
    /// writes, one per form of every family. The butterfly of four buffers declares the four buffers
    /// as a block of slice headers and the three constants as one block of its own. That declaration
    /// keeps the count of arguments inside the registers of the calling convention.
    #[test]
    fn kernel_names_name_the_family_the_form_and_the_blocks() {
        let mut names: Vec<String> = Vec::new();
        for f in LEO_FAMILIES {
            for form in leo_forms_of(f) {
                let k = leo_kernel(f, form);
                names.push(k.name.clone());
                let want = format!("{}_{}_{}_u{}", f.prefix, form.name, f.t.width, f.blocks);
                assert_eq!(k.name, want);
                if form.four {
                    assert_eq!(
                        k.sig,
                        format!("{}(shards [][]byte, n int, consts *{})", want, f.table4())
                    );
                    assert_eq!(k.args, Some(LEO4_ARGS), "{}", k.name);
                } else {
                    assert_eq!(
                        k.sig,
                        format!("{}(x []byte, y []byte, table {})", want, f.table())
                    );
                    assert_eq!(k.args, Some(LEO_ARGS), "{}", k.name);
                }
                assert_eq!(k.bytes(), f.blocks * 2 * f.t.width, "{}", k.name);
                assert_eq!(
                    k.bytes(),
                    f.blocks * 2 * f.span * f.half,
                    "{}: the bytes of an iteration are not those of the sides the hooks read",
                    k.name
                );
                assert_eq!(1i32 << k.shift(), k.bytes(), "{}", k.name);
            }
        }
        let want: usize = LEO_FAMILIES.iter().map(|f| leo_forms_of(f).len()).sum();
        assert_eq!(
            names.len(),
            want,
            "want one kernel per form of every family"
        );
    }

    /// Checks the block the butterfly of four buffers reads against the words one constant of the
    /// family takes. The array of the declaration holds three of those blocks. Every family of one
    /// architecture and field names the same array, because one set of that architecture names one
    /// signature for the kernels it installs. The widest read of the field decides the width, so the
    /// byte count of the array is three times the widest block of one constant of that field.
    #[test]
    fn four_buffer_table_holds_three_constants_of_the_family() {
        for arch in ["amd64", "arm64"] {
            for bits in [8, 16] {
                let fams: Vec<&LeoFamily> = LEO_FAMILIES
                    .iter()
                    .filter(|f| f.t.goarch == arch && f.bits == bits)
                    .copied()
                    .collect();
                let Some(first) = fams.first() else {
                    continue;
                };
                let mut widest = 0;
                for f in &fams {
                    assert_eq!(
                        f.table4(),
                        first.table4(),
                        "{}: the field of one architecture names two types of block",
                        f.prefix
                    );
                    widest = std::cmp::max(widest, f.cwords());
                }
                let factors: Vec<i32> = first
                    .table4()
                    .trim_start_matches('[')
                    .split(']')
                    .next()
                    .expect("the block type names its size in brackets")
                    .split('*')
                    .map(|part| {
                        part.chars()
                            .filter(|c| c.is_ascii_digit())
                            .collect::<String>()
                            .parse()
                            .expect("a factor of the block type is a number")
                    })
                    .collect();
                let bytes: i32 =
                    factors.iter().product::<i32>() * if first.t.arm() { 1 } else { 8 };
                assert_eq!(
                    bytes,
                    3 * widest * 8,
                    "{}: the block of the four-buffer butterfly holds {} bytes, not three constants of {} words",
                    first.prefix,
                    bytes,
                    widest
                );
            }
        }
    }

    /// Checks how one iteration of every family lays out its bytes. The steps of the U loop and the
    /// sides of the blocks they read must cover the bytes of the iteration. Each of those bytes must be
    /// covered once and never twice. A family whose knobs do not tile its shard would leave bytes of a
    /// shard untouched and write others from two places at once.
    #[test]
    fn families_of_the_family_tile_their_shard() {
        for f in LEO_FAMILIES {
            let k = leo_kernel(f, leo_forms_of(f).first().expect("a family has a form"));
            let done = tile(f);
            assert_eq!(
                done.len(),
                k.bytes() as usize,
                "{}: the {} sides of the steps of the U loop cover {} of the {} bytes of an \
                 iteration",
                f.prefix,
                f.blocks * 2 * f.span,
                done.len(),
                k.bytes()
            );
            for (at, n) in &done {
                assert_eq!(
                    *n, 1,
                    "{}: byte {at} of an iteration is read by {n} sides",
                    f.prefix
                );
            }
        }
    }

    /// Counts, for every byte of one iteration of the family, how many of its sides read it.
    fn tile(f: &LeoFamily) -> BTreeMap<i32, i32> {
        let mut done: BTreeMap<i32, i32> = BTreeMap::new();
        for u in 0..f.blocks {
            for side in 0..2 {
                for s in 0..f.span {
                    let at = u * f.stride + side * f.gap + s * 2 * f.gap;
                    for i in 0..f.half {
                        *done.entry(at + i).or_insert(0) += 1;
                    }
                }
            }
        }
        done
    }

    /// Checks the forms the family writes. The two butterflies of a field differ in whether the
    /// multiply takes the y that was read or the sum of the pair. The two multiply forms write no
    /// second shard. The two butterflies of four buffers carry the pair of layers of one group of a
    /// transform and differ in the same way. One of them is named No12 and leaves two of the three
    /// multiplies out. The transforms of the package reach no other variant, so the family writes no
    /// other mask.
    #[test]
    fn forms_of_the_family_match_the_package() {
        let want: [(&str, (i32, i32), i32); 14] = [
            ("fftDIT2", (0, 1), 0),
            ("ifftDIT2", (1, 1), 0),
            ("mulgf16Xor", (2, 1), 0),
            ("mulgf16", (2, 0), 0),
            ("fftDIT28", (0, 1), 0),
            ("ifftDIT28", (1, 1), 0),
            ("ifftDIT4", (1, 1), 0),
            ("ifftDIT4No12", (1, 1), 3),
            ("fftDIT4", (0, 1), 0),
            ("fftDIT4No12", (0, 1), 3),
            ("ifftDIT48", (1, 1), 0),
            ("ifftDIT48No12", (1, 1), 3),
            ("fftDIT48", (0, 1), 0),
            ("fftDIT48No12", (0, 1), 3),
        ];
        assert_eq!(LEO_FORMS.len(), want.len());
        for (form, (name, knobs, mask)) in LEO_FORMS.iter().zip(want) {
            assert_eq!(form.name, name);
            assert_eq!((form.x, form.a), knobs, "{}", form.name);
            assert_eq!(form.mask, mask, "{}", form.name);
            assert_eq!(form.four, name.contains("DIT4"), "{}", form.name);
            assert!(!form.writes_x.is_empty(), "{}", form.name);
            assert!(!form.writes_y.is_empty(), "{}", form.name);
            assert!(form.bits == 8 || form.bits == 16, "{}", form.name);
            assert!(
                form.four || form.mask == 0,
                "{}: only the butterfly of four buffers leaves a multiply out",
                form.name
            );
        }
        for f in LEO_FAMILIES {
            assert!(
                !leo_forms_of(f).is_empty(),
                "{}: the family of the field of {}-bit elements writes no form",
                f.prefix,
                f.bits
            );
            // A butterfly of four buffers has two directions, each with and without two of its multiplies.
            let masks: Vec<i32> = leo_forms_of(f)
                .iter()
                .filter(|form| form.four)
                .map(|form| form.mask)
                .collect();
            assert!(
                masks.is_empty() || masks == [0, 3, 0, 3],
                "{}: {masks:?}",
                f.prefix
            );
        }
    }

    /// Checks that the glue of a Leopard kernel loads the two shard pointers, the table and the length
    /// of x, and nothing more. The declaration of the kernel offers exactly those arguments. The
    /// offsets are the ones the compiler gives the declaration
    ///
    /// name(x []byte, y []byte, table []uint64)
    ///
    /// in the frame of an assembly function. In that frame a slice is the three words pointer, length
    /// and capacity. The length of x stands in the word above the pointer of x, and the table stands
    /// above the two slices.
    #[test]
    fn glue_loads_the_two_shards_the_table_and_the_length() {
        for f in [LEO_FAMILIES[0], LEO_FAMILIES[2]] {
            let k = leo_kernel(f, leo_forms_of(f).first().expect("a family has a form"));
            let body = glue(f.t, &k, 0);
            for want in [
                "x_base+0(FP)",
                "y_base+24(FP)",
                "table+48(FP)",
                "x_len+8(FP)",
                &format!("CALL\t·{}Kernel(SB)\n", k.name),
            ] {
                assert!(
                    body.contains(want),
                    "the glue of {} holds no {want}:\n{body}",
                    k.name
                );
            }
            // Three words of slice, twice, and the bytes of the constant argument.
            assert_eq!(arg_size(&k), 3 * 8 + 3 * 8 + f.table_frame(), "{}", k.name);
        }
    }

    /// Covers every marked line of the body and of the hooks of every kernel of the family. A knob
    /// that the family does not carry shows up here as an error of the lowering.
    #[test]
    fn markers_of_the_body_and_the_hooks_name_a_knob() {
        let dir = mlir_dir();
        let mut marked = 0;
        for name in leo_sources() {
            let text = read(&dir.join(name));
            for line in crate::tools::split_lines(&text) {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                if line.contains(LEO_MARKER) {
                    marked += 1;
                }
            }
        }
        assert!(marked > 0, "no source of the family holds a marker");
        for f in LEO_FAMILIES {
            for form in leo_forms_of(f) {
                let k = leo_kernel(f, form);
                for name in std::iter::once(LEO_BODY_FILE).chain(f.hooks.iter().copied()) {
                    let text = read(&dir.join(name));
                    let got = substitute(&k.name, &k, &text)
                        .unwrap_or_else(|e| panic!("{}: {name}: {e}", k.name));
                    if got.contains(&format!("{LEO_MARKER}name")) {
                        assert!(
                            got.contains(&format!("func.func @{}", k.name)),
                            "{}: {name}: the name marker left no function of that name",
                            k.name
                        );
                    }
                }
            }
        }
    }

    /// The X and A knobs of the body pick the form. The U knob counts the blocks of one iteration. The
    /// markers of the hooks name the layout of the field and the multiply of the target.
    #[test]
    fn leo_marked_writes_the_knobs_of_the_form() {
        let f = LEO_FAMILIES[1];
        let k = leo_kernel(f, LEO_FORMS[2]);
        assert_eq!(
            leo_marked(&k, "  %cX = arith.constant 0 : index", "cX").unwrap(),
            "  %cX = arith.constant 2 : index"
        );
        assert_eq!(
            leo_marked(&k, "  %cA = arith.constant 0 : index", "cA").unwrap(),
            "  %cA = arith.constant 1 : index"
        );
        assert_eq!(
            leo_marked(&k, "  affine.for %u = 0 to 0 {", "forU").unwrap(),
            "  affine.for %u = 0 to 1 {"
        );
        assert_eq!(
            leo_marked(&k, "!leolan = vector<4 x i64>", "lanes").unwrap(),
            "!leolan = vector<8 x i64>"
        );
        assert_eq!(
            leo_marked(
                &k,
                "  %r = llvm.call_intrinsic \"llvm.x86.vgf2p8affineqb.256\"(%d, %m, %zero)",
                "affine"
            )
            .unwrap(),
            "  %r = llvm.call_intrinsic \"llvm.x86.vgf2p8affineqb.512\"(%d, %m, %zero)"
        );
        assert_eq!(
            leo_marked(&k, "!htab = vector<1 x 16 x i8>", "htab").unwrap(),
            "!htab = vector<2 x 32 x i8>"
        );
        assert_eq!(
            leo_marked(&k, "!coef = vector<1 x 16 x i8>", "coef").unwrap(),
            "!coef = vector<4 x 64 x i8>"
        );
    }

    /// The marker of a knob the family does not have fails the run instead of lowering a kernel with
    /// the line of the body still in it.
    #[test]
    fn leo_marked_fails_an_unknown_marker() {
        let k = leo_kernel(LEO_FAMILIES[0], LEO_FORMS[0]);
        let err = leo_marked(&k, "  %x = arith.constant 0 : index", "cZ")
            .expect_err("an unknown marker passed");
        assert!(err.contains("names no knob"), "{err}");
    }

    /// The comment of a kernel names its field, the multiply of its target, what one iteration covers
    /// and the bytes a call leaves below one block.
    #[test]
    fn doc_names_the_field_the_form_and_the_bytes_of_an_iteration() {
        let f = LEO_FAMILIES[0];
        let k = leo_kernel(f, LEO_FORMS[0]);
        let text = k.doc.join(" ");
        assert!(text.contains("GF(2^16) Leopard codec"), "{text}");
        assert!(text.contains("64 bytes at a time"), "{text}");
        assert!(text.contains("from n>>6<<6 on"), "{text}");
        assert!(
            text.contains("the 2-way butterfly of the forward FFT"),
            "{text}"
        );
        assert!(text.contains("gf2p811dMulMatrices16"), "{text}");
        let k = leo_kernel(LEO_FAMILIES[4], LEO_FORMS[4]);
        let text = k.doc.join(" ");
        assert!(text.contains("GF(2^8) Leopard codec"), "{text}");
        assert!(
            text.contains("A shard holds one byte per element"),
            "{text}"
        );
    }

    /// Checks the MLIR of one kernel of each family for the constants the generator wrote into the
    /// marked lines. A knob that the family carries wrongly shows up in the body here.
    #[test]
    fn kernel_text_holds_the_constants_of_the_family() {
        for f in LEO_FAMILIES {
            let k = leo_kernel(f, leo_forms_of(f).first().expect("a family has a form"));
            let text =
                Lowering::kernel_text_of(&k).expect("the sources of the family are readable");
            let s = String::from_utf8_lossy(&text);
            let mut wants = vec![
                format!("!vec = vector<{} x i8> {LEO_MARKER}vec", f.t.width),
                format!(
                    "!coef = vector<{} x {} x i8> {LEO_MARKER}coef",
                    f.coef_t, f.t.width
                ),
                format!("arith.constant {} : index {LEO_MARKER}cG", k.bytes()),
                format!("arith.constant {} : index {LEO_MARKER}cB", f.stride),
                format!("!hvec = vector<{} x i8> {LEO_MARKER}hvec", f.half),
                format!(
                    "!htab = vector<{} x {} x i8> {LEO_MARKER}htab",
                    f.span, f.half
                ),
                format!("arith.constant {} : index {LEO_MARKER}hW", f.gap),
                format!("0 to {}", f.span),
                format!("func.func @{}", k.name),
                "func.func private @loadv".to_string(),
                "func.func private @storev".to_string(),
                "func.func private @shardload".to_string(),
                "func.func private @shardstore".to_string(),
                "func.func private @coefset".to_string(),
                "func.func private @mulpair".to_string(),
            ];
            if f.t.lanes != 0 {
                wants.push(format!(
                    "!leolan = vector<{} x i64> {LEO_MARKER}lanes",
                    f.t.lanes
                ));
                wants.push(format!("vgf2p8affineqb.{}", f.t.width * 8));
            } else if f.t.arm() {
                wants.push("llvm.aarch64.neon.tbl1.v16i8".to_string());
            } else {
                wants.push("llvm.x86.avx2.pshuf.b".to_string());
                wants.push(format!(
                    "!tab = vector<{} x 16 x i8> {LEO_MARKER}tab",
                    f.t.width / 16
                ));
            }
            for want in wants {
                assert!(
                    s.contains(&want),
                    "{}: the kernel text holds no {want:?}",
                    k.name
                );
            }
        }
    }

    /// Reads one MLIR source of the family.
    fn read(path: &Path) -> String {
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    /// The directory of the MLIR sources of the repository.
    fn mlir_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(tool_dir("mlir").expect("the MLIR sources"))
    }
}
