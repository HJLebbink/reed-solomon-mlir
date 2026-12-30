// The kernel that writes the XOR of two buffers into a third one.
func.func @kernel(%dst: !p, %left: !p, %right: !p, %n: index) {
  func.call @xor(%dst, %left, %right, %n) : (!p, !p, !p, index) -> ()
  func.return
}
