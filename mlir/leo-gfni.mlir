// The GFNI hooks of the Leopard body, shared by both of the GFNI targets and both of their fields.
//
// The lower command builds a kernel from six files. The order is common.mlir, the file of the
// target, the body, leo-shard.mlir, this file, and the multiply of the field. @loadv and @storev of
// the block loop therefore come from the file of the target. leo-shard.mlir holds the reads and the
// writes of the sides of the blocks of a shard. This file adds the entry of the table set of one
// constant and the affine transform. The multiply of the pair of vectors one group of elements
// forms is the one hook the two fields do not share, so leo-gfni16.mlir and leo-gfni8.mlir each
// hold one. The hooks name the vector types that the body defines, so the lower command reads the
// hooks after the body.
//
// A multiply over GF(2^16) by a fixed constant is linear over the bits of the element. The multiply
// is therefore an 8x8 bit matrix applied to the byte of a field element. The split layout of a
// shard puts the low bytes of the elements in one vector and their high bytes in another. The low
// byte of a product depends on both bytes of an element, so one constant is four matrices. A
// applies to the low byte and writes the low byte of the product. B applies to the high byte and
// writes the low byte. C applies to the low byte and writes the high byte, and D applies to the
// high byte and writes the high byte. The caller hands those four matrices to the kernel as the
// [4]uint64 of the constant, and the loop of the kernel holds the four vgf2p8affineqb of those
// matrices.
//
// The matrices are of the general form because the field is GF(2^16). The reduction polynomial of
// that field is 0x1002D. vgf2p8mulb multiplies in GF(2^8) modulo 0x11B, so these kernels never
// reach it.
//
// The lower command writes two values into the lines marked below: the count of 64-bit lanes of one
// data vector, and the register width of the affine transform.
//
// lanes the type that holds one 8x8 bit matrix in each lane of a data vector. affine the affine
// transform of the registers of the target.

// leolan holds one 8x8 bit matrix in each of the 64-bit lanes one data vector of the target holds.
// That is the form in which the affine transform reads its matrix operand.
!leolan = vector<4 x i64> // leo:lanes

// coefset returns entry %k of the table set of the constant at %a. The entry is the k-th 8x8 bit
// matrix of the split multiply, spread over the lanes of a data vector. One affine transform then
// reaches a whole data vector. The load is an invariant one, because the kernel reads the matrices
// and writes only the shards. The four matrices therefore stay in registers through the block loop.
func.func private @coefset(%a: !p, %k: index) -> !vec {
  %q = func.call @at8(%a, %k) : (!p, index) -> !p
  %x = ptr.load %q invariant alignment = 8 : !p -> i64
  %v = vector.broadcast %x : i64 to !leolan
  %r = vector.bitcast %v : !leolan to !vec
  return %r : !vec
}

// affine applies the 8x8 bit matrix m to every byte of d. Every byte of d then holds the product
// with the constant that m stands for.
func.func private @affine(%d: !vec, %m: !vec) -> !vec {
  %zero = llvm.mlir.constant(0 : i8) : i8
  %r = llvm.call_intrinsic "llvm.x86.vgf2p8affineqb.256"(%d, %m, %zero) : (!vec, !vec, i8) -> !vec // leo:affine
  return %r : !vec
}
