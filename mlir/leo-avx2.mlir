// The AVX2 hooks of the Leopard body, shared by both of its fields on this target.
//
// The lower command builds a kernel from common.mlir, the file of its target, the body,
// leo-shard.mlir, this file and the multiply of its field, in that order. @loadv and @storev of the
// block loop therefore come from the file of the target, and leo-shard.mlir holds the reads and the
// writes of the sides of the blocks of a shard. This file adds the entry of the table set of one
// constant and the type of the pair of tables @mul of the target file reads. The multiply of the
// pair of vectors one group of elements forms is the one hook the two fields do not share, so
// leo-nibble16.mlir and leo-nibble8.mlir each hold one, which the NEON targets share. The hooks name
// the vector types the body defines, which is why they are read after it.
//
// A target with no affine transform multiplies by the nibble tables of the multiply, which
// vpshufb reads. One table holds the product of every value of one nibble and is 16 bytes wide, and
// vpshufb reads a data vector two halves at a time, each half with the 16 bytes of its own table
// that stand at the same half of its table vector. The entry of a table set is therefore the table
// of one nibble copied into every half of a data vector, which is what @coefset below hands out.
//
// The lower command writes the type of one nibble table spread over the halves of one data vector
// into the line marked tab below.

// pair is the coefficient of @mul of the target file: the two nibble tables of one byte, each of
// them copied into both halves of a data vector.
!pair = vector<2 x 32 x i8>

// tab is one 16-byte nibble table copied into both halves of a data vector, which is the operand of
// one vpshufb of this target. The count of copies is the count of halves of a data vector, and the
// lower command writes it, beside the width of one half, into the line below.
!tab = vector<2 x 16 x i8> // leo:tab

// coefset returns entry %k of the table set of the constant at %a: the 16-byte nibble table at the
// bytes 16k of that set, copied into both halves of a data vector so that one vpshufb reaches a
// whole data vector with it. Only the 16 bytes of the table are read, and the copy is what puts the
// same table in front of each of the two halves the shuffle works on. The load is an invariant one,
// because the kernel reads the tables and writes only the shards, so they stay in registers through
// the block loop.
func.func private @coefset(%a: !p, %k: index) -> !vec {
  %c16 = arith.constant 16 : index
  %o = arith.muli %k, %c16 : index
  %q = func.call @at(%a, %o) : (!p, index) -> !p
  %n = ptr.load %q invariant alignment = 1 : !p -> vector<16 x i8>
  %t = vector.broadcast %n : vector<16 x i8> to !tab
  %v = vector.shape_cast %t : !tab to !vec
  return %v : !vec
}
