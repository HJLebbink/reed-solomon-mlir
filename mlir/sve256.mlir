// The 256-bit SVE target of the kernel body. A data vector holds 32 bytes, and one coefficient is
// the pair of its 32-byte nibble table vectors. The CPUs of this target have SVE registers of exactly
// 256 bits, as the Neoverse V1 of AWS Graviton 3 has.
//
// The body of body.mlir names the hooks of a target: @loadv, @storev, @coef and @mul. It also names
// the type of one data vector and the type of one coefficient. For this target, one data vector is
// vector<32xi8> and one coefficient is the pair of table vectors, vector<2 x 32 x i8>. The target has
// no @mul2, because the dispatch table of this target runs the coefficient-bit kernels of NEON.
//
// The vectors have a fixed length. The flags of llc say that an SVE register holds 256 bits, and llc
// then keeps a vector of 32 bytes in one of those registers. A kernel of this target is wrong on a
// CPU whose registers have another length. The gate of the dispatch table asks for this length.
//
// genCodeGenMatrix writes the tables of one coefficient as a block of 64 bytes at the vector length
// of 32. The block holds the low-nibble table twice and then the high-nibble table twice. Each copy
// is 16 bytes. The tbl of SVE looks an index up in the whole register, and a nibble is below 16.
// Every lookup therefore reads the first copy of its table, and the second copy fills the register.

// loadv returns the 32 bytes of the data vector at p + o.
func.func private @loadv(%p: !p, %o: index) -> vector<32xi8> {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %v = ptr.load %q alignment = 1 : !p -> vector<32xi8>
  return %v : vector<32xi8>
}

// storev writes the 32 bytes of the data vector v at p + o.
func.func private @storev(%p: !p, %o: index, %v: vector<32xi8>) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  ptr.store %v, %q alignment = 1 : vector<32xi8>, !p
  return
}

// coef returns the two 32-byte nibble table vectors of coefficient w as one pair. The low-nibble
// table stands at the head of the block of the coefficient, and the high-nibble table stands 32
// bytes into that block.
//
// The loads of the tables are plain ones and not invariant ones. As far as LLVM knows, the bytes
// the kernel writes to the outputs may alias the matrix. A table read inside the block loop stays
// in the loop instead of being hoisted to its preheader.
func.func private @coef(%a: !p, %w: index) -> vector<2 x 32 x i8> {
  %c64 = arith.constant 64 : index
  %c32 = arith.constant 32 : index
  %o0 = arith.muli %w, %c64 : index
  %o1 = arith.addi %o0, %c32 : index
  %q0 = func.call @at(%a, %o0) : (!p, index) -> !p
  %q1 = func.call @at(%a, %o1) : (!p, index) -> !p
  %lo = ptr.load %q0 alignment = 1 : !p -> vector<32xi8>
  %hi = ptr.load %q1 alignment = 1 : !p -> vector<32xi8>
  %none = arith.constant dense<0> : vector<2 x 32 x i8>
  %t0 = vector.insert %lo, %none [0] : vector<32xi8> into vector<2 x 32 x i8>
  %t1 = vector.insert %hi, %t0 [1] : vector<32xi8> into vector<2 x 32 x i8>
  return %t1 : vector<2 x 32 x i8>
}

// tbl looks every byte of the index x up in the table t. The intrinsic takes scalable vectors, so the
// fixed vectors go into scalable ones and the result comes back out. Both moves are free, because the
// two types fill the same register at 256 bits.
func.func private @tbl(%t: vector<32xi8>, %x: vector<32xi8>) -> vector<32xi8> {
  %none = arith.constant dense<0> : vector<[16]xi8>
  %st = vector.scalable.insert %t, %none[0] : vector<32xi8> into vector<[16]xi8>
  %sx = vector.scalable.insert %x, %none[0] : vector<32xi8> into vector<[16]xi8>
  %sr = llvm.call_intrinsic "llvm.aarch64.sve.tbl.nxv16i8"(%st, %sx)
     : (vector<[16]xi8>, vector<[16]xi8>) -> vector<[16]xi8>
  %r = vector.scalable.extract %sr[0] : vector<32xi8> from vector<[16]xi8>
  return %r : vector<32xi8>
}

// mul looks both nibbles of every byte of d up in the tables of the coefficient c and joins the two
// results with an XOR. A shift right by four brings the high nibble to its table, and that shift
// clears the top bits by itself. A mask of 0x0F brings the low nibble to its table. The split of d is
// the same for every output of the input, so the common subexpressions of the split hold across the
// outputs of one kernel.
func.func private @mul(%d: vector<32xi8>, %c: vector<2 x 32 x i8>) -> vector<32xi8> {
  %lo = vector.extract %c[0] : vector<32xi8> from vector<2 x 32 x i8>
  %hi = vector.extract %c[1] : vector<32xi8> from vector<2 x 32 x i8>
  %c4 = arith.constant dense<4> : vector<32 x i8>
  %c15 = arith.constant dense<15> : vector<32 x i8>
  %high = arith.shrui %d, %c4 : vector<32 x i8>
  %low = arith.andi %d, %c15 : vector<32 x i8>
  %tl = func.call @tbl(%lo, %low) : (vector<32xi8>, vector<32xi8>) -> vector<32xi8>
  %th = func.call @tbl(%hi, %high) : (vector<32xi8>, vector<32xi8>) -> vector<32xi8>
  %r = arith.xori %tl, %th : vector<32xi8>
  return %r : vector<32xi8>
}
