import KernelProofs.Claims

/-!
A caller can keep the rules of `Claim.Ready`. A statement about calls that cannot exist would say nothing, so the check
of a kernel also shows a call that keeps them. `Claim.keeps_sound` turns that check into the rules themselves.
-/

namespace Kernels.Claim

instance (c : Claim) (call : Call) (a : Word) : Decidable (c.InFrame call a) := inferInstanceAs (Decidable (_ < _))
instance (c : Claim) (call : Call) (o : Nat) (a : Word) : Decidable (c.InOutput call o a) := inferInstanceAs (Decidable (_ < _))
instance (c : Claim) (call : Call) (a : Word) : Decidable (c.Kept call a) := inferInstanceAs (Decidable (_ ∧ _))
instance (c : Claim) (call : Call) (rights : Rights) (a : Word) : Decidable (c.ReadOnly call rights a) := inferInstanceAs (Decidable (_ ∧ _))

/-- Whether the factors stand where the rules want them. -/
def keepsFactors (c : Claim) (call : Call) (rights : Rights) : Bool :=
  match c.fixed, c.tables with
  | some factors, _ => decide (∀ r, r < c.inputs → ∀ o, o < c.outputs → call.factor (r * c.outputs + o) = matrixOf (factors.getD (o * c.inputs + r) 0))
  | none, none => decide (∀ f, f < c.inputs * c.outputs → ∀ k, k < 8 →
      call.state.memory (call.state.general 7 + BitVec.ofNat 64 (8 * f) + BitVec.ofNat 64 k) = byteOf (call.factor f) k
        ∧ c.ReadOnly call rights (call.state.general 7 + BitVec.ofNat 64 (8 * f) + BitVec.ofNat 64 k))
  | none, some size => decide (∀ f, f < c.inputs * c.outputs → ∀ high : Bool, ∀ k, k < size →
      call.state.memory (call.state.general 7 + BitVec.ofNat 64 (2 * size * f + if high then size else 0) + BitVec.ofNat 64 k) = tableByte (call.factor f) high (k % 16)
        ∧ c.ReadOnly call rights (call.state.general 7 + BitVec.ofNat 64 (2 * size * f + if high then size else 0) + BitVec.ofNat 64 k))

/-- Whether one call keeps every rule. -/
def keeps (c : Claim) (call : Call) (rights : Rights) : Bool :=
  decide (∀ r, r < c.inputs → ∀ k, k < 8 →
    call.state.memory (call.state.general 6 + BitVec.ofNat 64 (24 * r) + BitVec.ofNat 64 k) = byteOf (call.buffer r) k
      ∧ c.ReadOnly call rights (call.state.general 6 + BitVec.ofNat 64 (24 * r) + BitVec.ofNat 64 k)) &&
  decide (∀ o, o < c.outputs → ∀ k, k < 8 →
    call.state.memory (call.state.general 2 + BitVec.ofNat 64 (24 * o) + BitVec.ofNat 64 k) = byteOf (call.buffer (c.inputs + o)) k
      ∧ c.ReadOnly call rights (call.state.general 2 + BitVec.ofNat 64 (24 * o) + BitVec.ofNat 64 k)) &&
  c.keepsFactors call rights &&
  decide (∀ r, r < c.inputs → ∀ q, q < call.count → c.ReadOnly call rights (call.place r q)) &&
  decide (∀ o, o < c.outputs → ∀ q, q < call.count →
    rights.read (call.place (c.inputs + o) q) = true ∧ rights.write (call.place (c.inputs + o) q) = true
      ∧ ¬ c.InFrame call (call.place (c.inputs + o) q) ∧ ∀ p, p < c.outputs → p ≠ o → ¬ c.InOutput call p (call.place (c.inputs + o) q)) &&
  decide (∀ k, k < c.frame → rights.read (c.low call + BitVec.ofNat 64 k) = true ∧ rights.write (c.low call + BitVec.ofNat 64 k) = true) &&
  decide (∀ k, k < 8 → c.ReadOnly call rights (call.state.general stackPointer + BitVec.ofNat 64 k))

theorem keeps_sound {c : Claim} {call : Call} {rights : Rights} (h : c.keeps call rights = true) : c.Ready call rights := by
  simp only [keeps, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨inputHeaders, outputHeaders⟩, factors⟩, inputs⟩, outputs⟩, stack⟩, back⟩ := h
  refine ⟨inputHeaders, outputHeaders, fun fixed tables => ?_, fun fixed size tables => ?_, fun own fixed => ?_, inputs, outputs, stack, back⟩
  · simpa only [keepsFactors, fixed, tables, decide_eq_true_eq] using factors
  · simpa only [keepsFactors, fixed, tables, decide_eq_true_eq] using factors
  · simpa only [keepsFactors, fixed, decide_eq_true_eq] using factors

end Kernels.Claim

namespace Kernels.Glue

/-! ### The stack in Go

A Go function calls a kernel through glue. The glue gets a frame of `frame` bytes from its stack pointer `sp` on. It
moves the pointer up by `spare`, down to a multiple of 16, and calls the kernel, which pushes 8 bytes. -/

/-- The stack pointer at the first instruction of the kernel. -/
def entry (sp spare : Nat) : Nat := (sp + spare) / 16 * 16 - 8

/-- Whether a kernel with `depth` bytes of stack fits. A kernel without a stack needs only the room for the return
address, which Go keeps free below every frame. -/
def fits (depth spare frame : Nat) : Bool := (depth = 0 && spare = 0) || (depth + 23 ≤ spare && spare ≤ frame)

/-- The stack of the kernel and the return address lie inside the frame of the glue. -/
theorem fits_sound {depth spare frame : Nat} (h : fits depth spare frame = true) (used : 0 < depth) (sp : Nat) :
    sp + depth ≤ entry sp spare ∧ entry sp spare + 8 ≤ sp + frame := by
  simp only [fits, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
  unfold entry
  omega

end Kernels.Glue
