// The AVX-512BW target of the kernel body: a data vector holds 64 bytes, one coefficient is the
// pair of its 64-byte nibble table vectors, and the only multiply the coefficient-bit family needs
// on this target is that by 2, which is arithmetic and needs no table. The target is written for
// the servers that have AVX-512F, BW and VL and no GFNI, where the affine transform of the GFNI
// target is no instruction.
//
// The body of body.mlir names the hooks of a target, @loadv, @storev, @coef and @mul, the type of
// one data vector, which for this target is vector<64xi8>, and the type of one coefficient, which
// is the pair of table vectors, vector<2 x 64 x i8>. The coefficient-bit kernels name @mul2, which
// needs no table: they only ever multiply by 2. The masked access of the bytes a call leaves below
// its last whole iteration is @loadvm, @storevm and @maskv, and @tailblocks counts the data vectors
// such a call needs. AVX-512BW has the masked byte load and store of the GFNI target, so a masked
// access of this target costs one vmovdqu8 with a mask register, as it does there.
//
// genCodeGenMatrix writes the tables of one coefficient as a block of 128 bytes, because the vector
// length of this target is 64: the low-nibble table four times and then the high-nibble table four
// times, each copy 16 bytes. vpshufb shuffles the four 128-bit halves of a vector on their own,
// each with the 16 bytes of the table that stand at the same half of its table vector, so the four
// copies of a table are the one operand a multiply of a data vector needs. A lookup of the low
// nibble therefore reads the 64 bytes at the head of the block and one of the high nibble the 64
// bytes 64 into it. The block of input j and output i is the one of index j*O+i, as
// genCodeGenMatrix fills it.

// loadv returns the 64 bytes of the data vector at p + o.
func.func private @loadv(%p: !p, %o: index) -> vector<64xi8> {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %v = ptr.load %q alignment = 1 : !p -> vector<64xi8>
  return %v : vector<64xi8>
}

// storev writes the 64 bytes of the data vector v at p + o.
func.func private @storev(%p: !p, %o: index, %v: vector<64xi8>) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  ptr.store %v, %q alignment = 1 : vector<64xi8>, !p
  return
}

// coef returns the two 64-byte nibble table vectors of coefficient w as one pair: the low-nibble
// table at the head of its block and the high-nibble table 64 bytes into it. The block of input j
// and output i is the one of index j*O+i, which is 128 bytes of the matrix at 128*(j*O+i).
//
// The loads of the tables are plain ones and not invariant ones: the bytes the kernel writes to the
// outputs may alias the matrix as far as LLVM knows, so a table read inside the block loop stays in
// the loop instead of being hoisted to its preheader.
func.func private @coef(%a: !p, %w: index) -> vector<2 x 64 x i8> {
  %c128 = arith.constant 128 : index
  %c64 = arith.constant 64 : index
  %o0 = arith.muli %w, %c128 : index
  %o1 = arith.addi %o0, %c64 : index
  %q0 = func.call @at(%a, %o0) : (!p, index) -> !p
  %q1 = func.call @at(%a, %o1) : (!p, index) -> !p
  %lo = ptr.load %q0 alignment = 1 : !p -> vector<64xi8>
  %hi = ptr.load %q1 alignment = 1 : !p -> vector<64xi8>
  %none = arith.constant dense<0> : vector<2 x 64 x i8>
  %t0 = vector.insert %lo, %none [0] : vector<64xi8> into vector<2 x 64 x i8>
  %t1 = vector.insert %hi, %t0 [1] : vector<64xi8> into vector<2 x 64 x i8>
  return %t1 : vector<2 x 64 x i8>
}

// maskv returns the mask of the bytes of a data vector that a call of n bytes reaches from the
// offset o: the bytes below n - o, none of them set when n - o reaches nothing and all of them set
// when it reaches the whole vector. One bit of a 64-bit word stands for one byte of the vector,
// which is the form a masked access of a data vector of this target takes; the word comes from the
// count by a shift and no vector constant, so the kernel reads no vector constant for the mask.
func.func private @maskv(%n: index, %o: index) -> vector<64xi1> {
  %c0 = arith.constant 0 : index
  %c63 = arith.constant 63 : index
  %c64 = arith.constant 64 : index
  %r = arith.subi %n, %o : index
  %over = arith.cmpi sge, %r, %c64 : index
  %under = arith.cmpi slt, %r, %c0 : index
  %hi = arith.select %over, %c63, %r : index
  %cnt = arith.select %under, %c0, %hi : index
  %shift = arith.index_cast %cnt : index to i64
  %one = arith.constant 1 : i64
  %low = arith.shli %one, %shift : i64
  %bits = arith.subi %low, %one : i64
  %all = arith.constant -1 : i64
  %full = arith.select %over, %all, %bits : i64
  %m = llvm.bitcast %full : i64 to vector<64xi1>
  return %m : vector<64xi1>
}

// loadvm returns the data vector at p + o of the call of n bytes, whose first n - o bytes are the
// bytes of the vector that belong to the call. The load is masked by those bytes: no byte at or
// above the end of the call is read, and every byte the mask leaves off reads as zero.
func.func private @loadvm(%p: !p, %o: index, %n: index) -> vector<64xi8> {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %m = func.call @maskv(%n, %o) : (index, index) -> vector<64xi1>
  %z = arith.constant dense<0> : vector<64xi8>
  %v = llvm.call_intrinsic "llvm.masked.load"(%q, %m, %z)
     : (!p, vector<64xi1>, vector<64xi8>) -> vector<64xi8>
  return %v : vector<64xi8>
}

// storevm writes to p + o the bytes of the data vector v of which the first n - o belong to the
// call of n bytes, and leaves every other byte of memory as it was, so no byte at or above the end
// of the call is written.
func.func private @storevm(%p: !p, %o: index, %v: vector<64xi8>, %n: index) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %m = func.call @maskv(%n, %o) : (index, index) -> vector<64xi1>
  llvm.call_intrinsic "llvm.masked.store"(%v, %q, %m)
     : (vector<64xi8>, !p, vector<64xi1>) -> ()
  return
}

// tailblocks returns the data vectors a call of n bytes needs when each of them holds w bytes and
// the last of them holds only the bytes the call leaves. With n at zero it returns zero, so a call
// of no bytes runs no iteration.
func.func private @tailblocks(%n: index, %w: index) -> index {
  %c1 = arith.constant 1 : index
  %last = arith.subi %w, %c1 : index
  %up = arith.addi %n, %last : index
  %b = arith.divui %up, %w : index
  return %b : index
}

// mul looks both nibbles of every byte of d up in the tables of the coefficient c and joins the two
// results with an XOR. The high nibble reaches its table by a shift right by four, which clears the
// top bits of the byte by itself, and the low nibble by a mask of 0x0F. Each lookup is one vpshufb
// of the 16 bytes of its table in each of the four 128-bit halves of the vector, and the split of d
// is the same for every output of the input, so the common subexpressions of it hold across the
// outputs of one kernel.
//
// The index of a vpshufb must hold a clear bit 7 in every byte, because that bit tells the
// instruction to write a zero byte instead of a table entry. The mask of 0x0F gives the low nibble
// that, and a logical shift right leaves the four top bits of the high nibble zero already.
//
// vpshufb reads the bytes of its first operand and takes the indexes of its second, the way the two
// operand form of the instruction overwrites the register that holds the table. The tables of the
// coefficient are therefore the first operand of each lookup and the nibbles of d the second, which
// is the order the kernels of the code generation of the package and the avo kernels of the same
// multiply hand the instruction.
func.func private @mul(%d: vector<64xi8>, %c: vector<2 x 64 x i8>) -> vector<64xi8> {
  %lo = vector.extract %c[0] : vector<64xi8> from vector<2 x 64 x i8>
  %hi = vector.extract %c[1] : vector<64xi8> from vector<2 x 64 x i8>
  %c4 = arith.constant dense<4> : vector<64 x i8>
  %c15 = arith.constant dense<15> : vector<64 x i8>
  %high = arith.shrui %d, %c4 : vector<64 x i8>
  %low = arith.andi %d, %c15 : vector<64 x i8>
  %tl = llvm.call_intrinsic "llvm.x86.avx512.pshuf.b.512"(%lo, %low)
     : (vector<64xi8>, vector<64xi8>) -> vector<64xi8>
  %th = llvm.call_intrinsic "llvm.x86.avx512.pshuf.b.512"(%hi, %high)
     : (vector<64xi8>, vector<64xi8>) -> vector<64xi8>
  %r = arith.xori %tl, %th : vector<64xi8>
  return %r : vector<64xi8>
}

// mul2 returns twice every byte of d in GF(2^8) with the reduction polynomial
// x^8 + x^4 + x^3 + x^2 + 1 = 0x11D of the package, which is the byte the top bit of a doubling
// carries out of it. Doubling a byte is its add to itself, which drops that top bit with the rest
// of the ninth, and the reduction is there for exactly the bytes that had it: the arithmetic shift
// right by seven turns the top bit of every byte into a byte of 0xFF, and the mask of 0x1D keeps
// the reduction polynomial in the bytes that are set. llc reads that pair as the sign bits of the
// bytes, so the four operations become a vpaddb of the vector with itself, a vpmovb2m of those
// bits into a mask register, a vpxorq with the 0x1d and a move of it under the mask, which is the
// whole multiply. The last XOR is the XOR of Horner's rule that folds the step into the level
// above it, which the target of the GFNI family folds into its affine transform instead.
func.func private @mul2(%d: vector<64xi8>) -> vector<64xi8> {
  %c7 = arith.constant dense<7> : vector<64 x i8>
  %c29 = arith.constant dense<29> : vector<64 x i8>
  %top = arith.shrsi %d, %c7 : vector<64 x i8>
  %red = arith.andi %top, %c29 : vector<64 x i8>
  %dbl = arith.addi %d, %d : vector<64 x i8>
  %r = arith.xori %dbl, %red : vector<64xi8>
  return %r : vector<64xi8>
}
