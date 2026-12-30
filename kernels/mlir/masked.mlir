// The access of a masked kernel, on the registers of 64 bytes of AVX-512. A masked kernel codes the bytes that
// a call leaves below one whole pass. It reads and writes no byte outside the n bytes of the call.
// access.mlir defines the same three functions for a kernel that runs whole passes.

// blocks returns the count of passes of b bytes that cover the n bytes of a call. The last pass may be partial.
func.func private @blocks(%n: index, %b: index) -> index {
  %c1 = arith.constant 1 : index
  %last = arith.subi %b, %c1 : index
  %up = arith.addi %n, %last : index
  %r = arith.divui %up, %b : index
  return %r : index
}

// mask returns one bit per byte of the data vector at offset o. A bit is set when its byte lies below n.
//
// A shift of a word builds the mask, so the kernel reads no constant from memory. A shift by 64 is undefined,
// so a whole vector takes the word of all ones.
func.func private @mask(%n: index, %o: index) -> vector<64xi1> {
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

// load returns the data vector at p + o. A byte at or above n is not read, and it is zero in the result.
func.func private @load(%p: !p, %o: index, %n: index) -> !vec {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %m = func.call @mask(%n, %o) : (index, index) -> vector<64xi1>
  %z = arith.constant dense<0> : !vec
  %v = llvm.call_intrinsic "llvm.masked.load"(%q, %m, %z) : (!p, vector<64xi1>, !vec) -> !vec
  return %v : !vec
}

// store writes the bytes of the data vector v at p + o that lie below n.
func.func private @store(%p: !p, %o: index, %v: !vec, %n: index) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %m = func.call @mask(%n, %o) : (index, index) -> vector<64xi1>
  llvm.call_intrinsic "llvm.masked.store"(%v, %q, %m) : (!vec, !p, vector<64xi1>) -> ()
  return
}
