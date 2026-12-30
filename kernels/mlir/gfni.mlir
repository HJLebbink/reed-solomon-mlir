// The multiply of the targets with GFNI. A coefficient is an 8x8 bit matrix, and one affine transform multiplies
// every byte of a data vector by it. #affine names the transform of the register width of the target.

// coef returns the matrix of coefficient w in every 64-bit word of a vector. The matrix of input j and output i
// is word j*O+i of a, as gf256Argument fills the array.
//
// The load is not invariant. As far as LLVM knows, a store to an output may change the word, so a load inside
// the block loop stays inside the loop.
func.func private @coef(%a: !p, %w: index) -> !vec {
  %q = func.call @at8(%a, %w) : (!p, index) -> !p
  %x = ptr.load %q alignment = 8 : !p -> i64
  %v = vector.broadcast %x : i64 to !words
  %r = vector.bitcast %v : !words to !vec
  return %r : !vec
}

// mul multiplies every byte of d by the coefficient whose bit matrix m holds.
func.func private @mul(%d: !vec, %m: !vec) -> !vec {
  %zero = llvm.mlir.constant(0 : i8) : i8
  %r = llvm.call_intrinsic #affine(%d, %m, %zero) : (!vec, !vec, i8) -> !vec
  return %r : !vec
}
