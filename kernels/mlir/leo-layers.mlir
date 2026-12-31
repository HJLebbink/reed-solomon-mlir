// The Leopard kernels that run one or two layers of a transform.
//
// dst and src are arrays of Go slice headers. A group is #G buffers that stand stride apart, and group i starts at the
// buffer i, for every i below stride. The kernel reads a group from src and writes it to dst, so two layers read and write
// each buffer once instead of twice. The two arrays may be the same.
//
// @step comes from the file of the form and codes one unit of every buffer of a group. consts holds the constants that it
// reads. n is a multiple of 64.
func.func @kernel(%dst: !p, %src: !p, %stride: index, %n: index, %consts: !p) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cPass = arith.constant #pass
  %none = arith.constant dense<0> : !group
  scf.for %i = %c0 to %stride step %c1 {
    scf.for %o = %c0 to %n step %cPass {
      %in = affine.for %k = 0 to #G() iter_args(%at = %none) -> !group {
        %q = func.call @buffer(%src, %i, %k, %stride) : (!p, index, index, index) -> !p
        %u = func.call @load(%q, %o) : (!p, index) -> !unit
        %r = vector.insert %u, %at [%k] : !unit into !group
        affine.yield %r : !group
      }
      %out = func.call @step(%in, %consts) : (!group, !p) -> !group
      affine.for %k = 0 to #G() {
        %p = func.call @buffer(%dst, %i, %k, %stride) : (!p, index, index, index) -> !p
        %u = vector.extract %out[%k] : !unit from !group
        func.call @store(%p, %o, %u) : (!p, index, !unit) -> ()
      }
    }
  }
  func.return
}

// buffer returns the address of buffer k of group i.
func.func private @buffer(%list: !p, %i: index, %k: index, %stride: index) -> !p {
  %d = arith.muli %k, %stride : index
  %j = arith.addi %i, %d : index
  %p = func.call @slice(%list, %j) : (!p, index) -> !p
  return %p : !p
}
