// The access of a kernel that runs whole passes. It reads and writes whole data vectors and leaves the bytes
// after the last whole pass alone. masked.mlir defines the same three functions for a masked kernel.

// blocks returns the count of whole passes of b bytes in the n bytes of a call.
func.func private @blocks(%n: index, %b: index) -> index {
  %r = arith.divui %n, %b : index
  return %r : index
}

// load returns the data vector at p + o. Only a masked access reads the byte count n.
func.func private @load(%p: !p, %o: index, %n: index) -> !vec {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  %v = ptr.load %q alignment = 1 : !p -> !vec
  return %v : !vec
}

// store writes the data vector v at p + o. Only a masked access reads the byte count n.
func.func private @store(%p: !p, %o: index, %v: !vec, %n: index) {
  %q = func.call @at(%p, %o) : (!p, index) -> !p
  ptr.store %v, %q alignment = 1 : !vec, !p
  return
}
