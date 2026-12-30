// The kernel that XORs a buffer into another one.
func.func @kernel(%dst: !p, %src: !p, %n: index) {
  func.call @xor(%dst, %dst, %src, %n) : (!p, !p, !p, index) -> ()
  func.return
}
