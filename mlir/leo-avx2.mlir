// The AVX2 hooks of the Leopard body, shared by both of its fields on this target.
//
// The lower command builds a kernel from six files. The order is common.mlir, the file of the
// target, the body, leo-shard.mlir, this file, and the multiply of the field. @loadv and @storev of
// the block loop therefore come from the file of the target. leo-shard.mlir holds the reads and the
// writes of the sides of the blocks of a shard. This file adds the entry of the table set of one
// constant and the type of the pair of tables @mul of the target file reads. The multiply of the
// pair of vectors one group of elements forms is the one hook the two fields do not share, so
// leo-nibble16.mlir and leo-nibble8.mlir each hold one. The NEON targets share those two files. The
// hooks name the vector types that the body defines, so the lower command reads the hooks after the
// body.
//
// A target with no affine transform multiplies by the nibble tables of the multiply, and vpshufb
// reads those tables. One table holds the product of every value of one nibble and is 16 bytes
// wide. vpshufb reads a data vector two halves at a time, each half with the 16 bytes of its own
// table that stand at the same half of its table vector. The entry of a table set is therefore the
// table of one nibble copied into every half of a data vector. @coefset below hands out that copy.
//
// The lower command writes the type of one nibble table spread over the halves of one data vector
// into the line marked tab below.

// pair is the coefficient of @mul of the target file. The pair holds the two nibble tables of one
// byte, and each table is copied into both halves of a data vector.
!pair = vector<2 x 32 x i8>

// tab is one 16-byte nibble table copied into both halves of a data vector. That copy is the
// operand of one vpshufb of this target. The count of copies is the count of halves of a data
// vector, and the lower command writes the count, beside the width of one half, into the line
// below.
!tab = vector<2 x 16 x i8> // leo:tab

// coefset returns entry %k of the table set of the constant at %a. The entry is the 16-byte nibble
// table at the bytes 16k of that set, copied into both halves of a data vector. One vpshufb then
// reaches a whole data vector. Only the 16 bytes of the table are read. The copy puts the same
// table in front of each of the two halves the shuffle works on. The load is an invariant one,
// because the kernel reads the tables and writes only the shards. The tables therefore stay in
// registers through the block loop.
func.func private @coefset(%a: !p, %k: index) -> !vec {
  %c16 = arith.constant 16 : index
  %o = arith.muli %k, %c16 : index
  %q = func.call @at(%a, %o) : (!p, index) -> !p
  %n = ptr.load %q invariant alignment = 1 : !p -> vector<16 x i8>
  %t = vector.broadcast %n : vector<16 x i8> to !tab
  %v = vector.shape_cast %t : !tab to !vec
  return %v : !vec
}
