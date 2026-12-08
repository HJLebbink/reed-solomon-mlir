// The GFNI hooks of the Leopard body, shared by both of the GFNI targets and both of their fields.
//
// The lower command builds a kernel from common.mlir, the file of its target, the body,
// leo-shard.mlir, this file and the multiply of its field, in that order. @loadv and @storev of the
// block loop therefore come from the file of the target, and leo-shard.mlir holds the reads and the
// writes of the sides of the blocks of a shard. This file adds the entry of the table set of one
// constant and the affine transform. The multiply of the pair of vectors one group of elements forms
// is the one hook the two fields do not share, so leo-gfni16.mlir and leo-gfni8.mlir each hold one.
// The hooks name the vector types the body defines, which is why they are read after it.
//
// A multiply over GF(2^16) by a fixed constant is linear over the bits of the element, so it is an
// 8x8 bit matrix applied to the byte of a field element. The split layout of a shard puts the low
// bytes of the elements in one vector and their high bytes in another, and the low byte of a product
// depends on both, so one constant is four matrices: A applies to the low byte and writes the low
// byte of the product, B applies to the high byte and writes the low byte, C the low byte into the
// high byte, D the high byte into the high byte. That is the [4]uint64 the caller hands the kernel,
// and the four vgf2p8affineqb of its loop.
//
// The matrices are of the general form because the field is GF(2^16), whose reduction polynomial
// is 0x1002D. vgf2p8mulb multiplies in GF(2^8) modulo 0x11B, so these kernels never reach it.
//
// The lower command writes the count of 64-bit lanes of one data vector and the register width of
// the affine transform into the lines marked below:
//
//   lanes    the type that holds one 8x8 bit matrix in each lane of a data vector
//   affine   the affine transform of the registers of the target

// leolan holds one 8x8 bit matrix in each of the 64-bit lanes one data vector of the target holds,
// which is the form the affine transform reads its matrix operand in.
!leolan = vector<4 x i64> // leo:lanes

// coefset returns entry %k of the table set of the constant at %a: the k-th 8x8 bit matrix of the
// split multiply, spread over the lanes of a data vector so that one affine transform reaches a
// whole data vector. The load is an invariant one, because the kernel reads the matrices and writes
// only the shards, so the four of them stay in registers through the block loop.
func.func private @coefset(%a: !p, %k: index) -> !vec {
  %q = func.call @at8(%a, %k) : (!p, index) -> !p
  %x = ptr.load %q invariant alignment = 8 : !p -> i64
  %v = vector.broadcast %x : i64 to !leolan
  %r = vector.bitcast %v : !leolan to !vec
  return %r : !vec
}

// affine applies the 8x8 bit matrix m to every byte of d, which is the multiply by the constant m
// stands for.
func.func private @affine(%d: !vec, %m: !vec) -> !vec {
  %zero = llvm.mlir.constant(0 : i8) : i8
  %r = llvm.call_intrinsic "llvm.x86.vgf2p8affineqb.256"(%d, %m, %zero) : (!vec, !vec, i8) -> !vec // leo:affine
  return %r : !vec
}
