import KernelProofs.Check

/-!
The real machine and the symbolic machine side by side: `Holds` says that a symbolic state describes a real
one in pass `i`. The page proves that reads and writes keep the two together.
-/

namespace Kernels

/-- What the flags of a real state tell. -/
def Flag.Tells (names : Nat → Word) (s : State) : Flag → Prop
  | .result e => s.zero = some (e.eval names == 0)
  | .compared a b => s.zero = some (a.eval names - b.eval names == 0) ∧ s.below = some (decide (a.eval names < b.eval names))
  | .countByte mask => s.zero = some (byteOf (names 8) 0 &&& mask == 0) ∧ s.sign = some ((byteOf (names 8) 0 &&& mask).getLsbD 7)

/-- A symbolic state describes a real state in pass `i` of a call. -/
structure Holds (c : Claim) (call : Call) (i : Nat) (S : Symbolic) (s : State) : Prop where
  within : i * c.pass ≤ call.count
  general : ∀ r e, S.register r = some e → s.general r = e.eval (c.names call i)
  vector : ∀ r v, S.vectorRegister r = some v → ∀ k, k < c.width → s.vector r k = v.lane (c.meaning call i) k
  flag : ∀ f, S.flag = some f → f.Tells (c.names call i) s
  words : ∀ w, w ∈ S.words → w.1 + 8 ≤ c.frame ∧
    wordOf (fun k => s.memory (c.low call + BitVec.ofNat 64 w.1 + BitVec.ofNat 64 k)) = w.2.eval (c.names call i)
  vectors : ∀ w, w ∈ S.vectors → w.1 + c.width ≤ c.frame ∧
    ∀ k, k < c.width → s.memory (c.low call + BitVec.ofNat 64 w.1 + BitVec.ofNat 64 k) = w.2.lane (c.meaning call i) k
  /-- Outside the stack and the outputs, the memory is the memory at the first instruction. -/
  kept : ∀ a, c.Kept call a → s.memory a = call.state.memory a
  /-- The passes before this one are done. -/
  done : ∀ o, o < c.outputs → ∀ q, q < i * c.pass → s.memory (call.place (c.inputs + o) q) = c.answer call o q
  /-- What this pass did not write yet is as it was. -/
  rest : ∀ o, o < c.outputs → ∀ q, i * c.pass ≤ q → q < call.count →
    (∀ w, w ∈ S.writes → ¬ (w.1 = o ∧ i * c.pass + w.2.1 ≤ q ∧ q < i * c.pass + w.2.1 + c.width)) →
    s.memory (call.place (c.inputs + o) q) = call.state.memory (call.place (c.inputs + o) q)
  written : ∀ w, w ∈ S.writes → w.1 < c.outputs ∧ i * c.pass + w.2.1 + c.width ≤ call.count ∧
    ∀ k, k < c.width → s.memory (call.place (c.inputs + w.1) (i * c.pass + w.2.1 + k)) = w.2.2.lane (c.meaning call i) k

/-! ### Distances -/

theorem count_lt (call : Call) : call.count < 2 ^ 64 := (call.state.general 8).isLt

theorem shift_sub (a x y : Word) : a + x - (a + y) = x - y := by
  simp only [BitVec.sub_eq_add_neg, BitVec.neg_add]
  calc a + x + (-a + -y) = (a + -a) + (x + -y) := by ac_rfl
    _ = x + -y := by rw [← BitVec.sub_eq_add_neg, BitVec.sub_self, BitVec.zero_add]

/-- A place less than `n` bytes behind another place of one buffer. -/
theorem near (a : Word) {p q n : Nat} (hq : q < 2 ^ 64) (hp : p + n ≤ 2 ^ 64)
    (h : (a + BitVec.ofNat 64 q - (a + BitVec.ofNat 64 p)).toNat < n) : p ≤ q ∧ q < p + n := by
  rw [shift_sub, BitVec.toNat_sub, BitVec.toNat_ofNat, BitVec.toNat_ofNat] at h
  omega

/-- A byte less than `n` bytes behind a place lies in the larger row of bytes around both. -/
theorem inside (a x : Word) {p n size : Nat} (h : p + n ≤ size) (hb : (a - (x + BitVec.ofNat 64 p)).toNat < n) :
    (a - x).toNat < size := by
  have : a - x = (a - (x + BitVec.ofNat 64 p)) + BitVec.ofNat 64 p := by
    simp only [BitVec.sub_eq_add_neg, BitVec.neg_add]
    calc a + -x = a + -x + (BitVec.ofNat 64 p + -BitVec.ofNat 64 p) := by rw [← BitVec.sub_eq_add_neg (BitVec.ofNat 64 p), BitVec.sub_self, BitVec.add_zero]
      _ = _ := by ac_rfl
  rw [this, BitVec.toNat_add, BitVec.toNat_ofNat]
  omega

theorem ofNat_step (a : Word) (p k : Nat) : a + BitVec.ofNat 64 p + BitVec.ofNat 64 k = a + BitVec.ofNat 64 (p + k) := by
  rw [BitVec.ofNat_add, BitVec.add_assoc]

theorem place_step (call : Call) (r p k : Nat) : call.place r p + BitVec.ofNat 64 k = call.place r (p + k) := ofNat_step _ _ _

theorem in_output (c : Claim) (call : Call) (o : Nat) {q : Nat} (h : q < call.count) : c.InOutput call o (call.place (c.inputs + o) q) := by
  have hq := count_lt call
  rw [Claim.InOutput, Call.place, Call.place, shift_sub]
  simp only [BitVec.toNat_sub, BitVec.toNat_ofNat]
  omega

theorem in_output_of (c : Claim) (call : Call) (o : Nat) (a : Word) {q n : Nat} (h : q + n ≤ call.count)
    (hb : (a - call.place (c.inputs + o) q).toNat < n) : c.InOutput call o a := by
  have hq := count_lt call
  have : call.place (c.inputs + o) q = call.place (c.inputs + o) 0 + BitVec.ofNat 64 q := by rw [place_step, Nat.zero_add]
  rw [this] at hb
  exact inside a _ h hb

theorem in_frame_of (c : Claim) (call : Call) (a : Word) {p n : Nat} (h : p + n ≤ c.frame) (hb : (a - (c.low call + BitVec.ofNat 64 p)).toNat < n) : c.InFrame call a := inside a _ h hb

/-! ### The names -/

section
variable (c : Claim) (call : Call) (i : Nat)

theorem names_register {r : Nat} (h : r < 16) : c.names call i r = call.state.general r := by simp [Claim.names, h]
theorem names_passes : c.names call i passes = BitVec.ofNat 64 (call.count / c.pass) := by simp [Claim.names, passes]
theorem names_current : c.names call i current = BitVec.ofNat 64 i := by simp [Claim.names, passes, current]
theorem names_low : c.names call i passesLow = BitVec.ofNat 64 (call.count / c.pass % 2 ^ 32) := by simp [Claim.names, passes, current, passesLow]

theorem names_other {n : Nat} (h : 18 < n) : c.names call i n =
    if n < 30 then BitVec.ofNat 64 (call.count / c.pass / 2 ^ (n - 20) * 2 ^ (n - 20))
    else if n < 40 then BitVec.ofNat 64 (call.count / c.pass % 2 ^ (n - 30)) else call.buffer (n - 40) := by
  have h1 : ¬ n < 16 := by omega
  have h2 : n ≠ passes := by unfold passes; omega
  have h3 : n ≠ current := by unfold current; omega
  have h4 : n ≠ passesLow := by unfold passesLow; omega
  simp only [Claim.names, h1, h2, h3, h4, ite_false]

theorem names_long {k : Nat} (h : k < 10) : c.names call i (long k) = BitVec.ofNat 64 (call.count / c.pass / 2 ^ k * 2 ^ k) := by
  rw [names_other c call i (by unfold long; omega)]
  simp only [show long k < 30 by unfold long; omega, ite_true, show long k - 20 = k by unfold long; omega]

theorem names_left {k : Nat} (h : k < 10) : c.names call i (left k) = BitVec.ofNat 64 (call.count / c.pass % 2 ^ k) := by
  rw [names_other c call i (by unfold left; omega)]
  simp only [show ¬ left k < 30 by unfold left; omega, show left k < 40 by unfold left; omega, ite_true, ite_false, show left k - 30 = k by unfold left; omega]

theorem names_buffer (r : Nat) : c.names call i (bufferName r) = call.buffer r := by
  rw [names_other c call i (by unfold bufferName; omega)]
  simp only [show ¬ bufferName r < 30 by unfold bufferName; omega, show ¬ bufferName r < 40 by unfold bufferName; omega, ite_false,
    show bufferName r - 40 = r by unfold bufferName; omega]

theorem address_frame (p : Nat) : (c.addressOf (.frame p)).eval (c.names call i) = c.low call + BitVec.ofNat 64 p := by
  simp only [Claim.addressOf, Linear.eval, Linear.value, names_register c call i (show stackPointer < 16 by decide), Claim.low]
  rw [BitVec.sub_eq_add_neg, BitVec.sub_eq_add_neg]
  simp only [BitVec.one_mul, BitVec.add_zero, BitVec.ofNat_eq_ofNat]
  ac_rfl

theorem address_input {r : Nat} (h : r < c.inputs) : (c.addressOf (.header r)).eval (c.names call i) = call.state.general 6 + BitVec.ofNat 64 (24 * r) := by
  simp only [Claim.addressOf, h, ite_true, Linear.eval, Linear.value, names_register c call i (show 6 < 16 by decide)]
  simp only [BitVec.one_mul, BitVec.add_zero, BitVec.ofNat_eq_ofNat]
  ac_rfl

theorem address_output {r : Nat} (h : ¬ r < c.inputs) :
    (c.addressOf (.header r)).eval (c.names call i) = call.state.general 2 + BitVec.ofNat 64 (24 * (r - c.inputs)) := by
  simp only [Claim.addressOf, h, ite_false, Linear.eval, Linear.value, names_register c call i (show 2 < 16 by decide)]
  simp only [BitVec.one_mul, BitVec.add_zero, BitVec.ofNat_eq_ofNat]
  ac_rfl

theorem address_factor (d : Nat) : (c.addressOf (.factor d)).eval (c.names call i) = call.state.general 7 + BitVec.ofNat 64 d := by
  simp only [Claim.addressOf, Linear.eval, Linear.value, names_register c call i (show 7 < 16 by decide)]
  simp only [BitVec.one_mul, BitVec.add_zero, BitVec.ofNat_eq_ofNat]
  ac_rfl

theorem address_data (r d : Nat) : (c.addressOf (.data r d)).eval (c.names call i) = call.place r (i * c.pass + d) := by
  simp only [Claim.addressOf, Linear.eval, Linear.value, names_register c call i (show 1 < 16 by decide), names_current, names_buffer,
    Call.place, Call.start, BitVec.ofNat_add, BitVec.ofNat_mul]
  simp only [BitVec.one_mul, BitVec.add_zero, BitVec.ofNat_eq_ofNat]
  ac_rfl

/-- Byte `lane` of the data that a name stands for. -/
theorem data_name {r d : Nat} (h : d < 65536) (k : Nat) :
    (c.meaning call i).data (dataName r d) k = call.state.memory (call.place r (i * c.pass + d + k)) := by
  have h1 : (65536 * r + d) / 65536 = r := by omega
  have h2 : (65536 * r + d) % 65536 = d := by omega
  simp only [Claim.meaning, dataName, h1, h2]

end

/-! ### Facts about the symbolic state -/

theorem register_set (S : Symbolic) (t r : Nat) (v : Option Linear) :
    (S.setGeneral t v).register r = if t = r ∧ r < S.general.size then v else S.register r := by
  simp only [Symbolic.register, Symbolic.setGeneral, Array.getElem?_setIfInBounds]
  by_cases h : t = r
  · subst h
    by_cases h' : t < S.general.size
    · simp [h']
    · simp [h']
  · simp [h]

theorem vectorRegister_set (S : Symbolic) (t r : Nat) (v : Option Value) :
    (S.setVector t v).vectorRegister r = if t = r ∧ r < S.vector.size then v else S.vectorRegister r := by
  simp only [Symbolic.vectorRegister, Symbolic.setVector, Array.getElem?_setIfInBounds]
  by_cases h : t = r
  · subst h
    by_cases h' : t < S.vector.size
    · simp [h']
    · simp [h']
  · simp [h]

variable {c : Claim} {call : Call} {rights : Rights} {i : Nat} {S : Symbolic} {s : State}

/-- A new number in a general register. -/
theorem Holds.setGeneral (h : Holds c call i S s) {t : Nat} {v : Option Linear} {value : Word}
    (hv : ∀ e, v = some e → value = e.eval (c.names call i)) : Holds c call i (S.setGeneral t v) { s with general := set s.general t value } := by
  refine ⟨h.within, fun r e he => ?_, h.vector, h.flag, h.words, h.vectors, h.kept, h.done, h.rest, h.written⟩
  rw [register_set] at he
  simp only [set]
  split at he
  · rename_i ht; rw [ite_eq_left ht.1.symm]; exact hv e he
  · rename_i ht
    by_cases same : r = t
    · subst same
      have : ¬ r < S.general.size := fun hr => ht ⟨rfl, hr⟩
      simp [Symbolic.register, Array.getElem?_eq_none (Nat.le_of_not_lt this)] at he
    · rw [ite_eq_right same]; exact h.general r e he

/-- New flags. -/
theorem Holds.setFlags (h : Holds c call i S s) {f : Flag} {zero below sign : Option Bool}
    (hf : f.Tells (c.names call i) { s with zero, below, sign }) :
    Holds c call i { S with flag := some f } { s with zero, below, sign } :=
  ⟨h.within, h.general, h.vector, (fun _ he => by cases he; exact hf), h.words, h.vectors, h.kept, h.done, h.rest, h.written⟩

theorem Holds.result (h : Holds c call i S s) {e : Linear} {value : Word} (hv : value = e.eval (c.names call i)) :
    Holds c call i { S with flag := some (.result e) } (s.result value) := h.setFlags (by rw [hv]; rfl)

theorem Holds.dropFlag (h : Holds c call i S s) : Holds c call i { S with flag := none } s :=
  ⟨h.within, h.general, h.vector, (fun _ he => by cases he), h.words, h.vectors, h.kept, h.done, h.rest, h.written⟩

theorem Holds.answer (h : Holds c call i S s) {t : Nat} {e : Linear} {value : Word} (hv : value = e.eval (c.names call i)) :
    Holds c call i (S.answer t e) (s.answer t value) :=
  Holds.result (h.setGeneral (t := t) (v := some e) fun _ he => by cases he; exact hv) hv

theorem Holds.setVector (h : Holds c call i S s) {t : Nat} {v : Value} {lanes : Nat → Byte}
    (hv : ∀ k, k < c.width → lanes k = v.lane (c.meaning call i) k) :
    Holds c call i (S.setVector t (some v)) { s with vector := set s.vector t lanes } := by
  refine ⟨h.within, h.general, fun r e he k hk => ?_, h.flag, h.words, h.vectors, h.kept, h.done, h.rest, h.written⟩
  rw [vectorRegister_set] at he
  simp only [set]
  split at he
  · rename_i ht; rw [ite_eq_left ht.1.symm]; cases he; exact hv k hk
  · rename_i ht
    by_cases same : r = t
    · subst same
      have : ¬ r < S.vector.size := fun hr => ht ⟨rfl, hr⟩
      simp [Symbolic.vectorRegister, Array.getElem?_eq_none (Nat.le_of_not_lt this)] at he
    · rw [ite_eq_right same]; exact h.vector r e he k hk

/-! ### Reads -/

theorem load_eq {a : Word} {count : Nat} (h : ∀ k, k < count → rights.read (a + BitVec.ofNat 64 k) = true) :
    s.load rights a count = some fun k => s.memory (a + BitVec.ofNat 64 k) := ite_eq_left h

theorem store_eq {a : Word} {count : Nat} {bytes : Nat → Byte} (h : ∀ k, k < count → rights.write (a + BitVec.ofNat 64 k) = true) :
    s.store rights a count bytes = some { s with memory := put s.memory a count bytes } := ite_eq_left h

theorem mem_of_lookup {l : List (Nat × α)} {p : Nat} {v : α} (h : l.lookup p = some v) : (p, v) ∈ l := by
  induction l with
  | nil => cases h
  | cons w l ih =>
    obtain ⟨q, x⟩ := w
    rw [List.lookup_cons] at h
    split at h
    · rename_i e; cases h; rw [eq_of_beq e]; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (ih h)

theorem address_eval (h : Holds c call i S s) {a : Address} {e : Linear} (he : S.address a = some e) : a.at s.general = e.eval (c.names call i) := by
  simp only [Symbolic.address, Option.bind_eq_some_iff, Option.map_eq_some_iff] at he
  obtain ⟨b, hb, x, hx, rfl⟩ := he
  rw [Linear.eval_add, Linear.eval_add, Linear.eval_number, Address.at]
  congr 2
  · revert hb; cases a.base with
    | none => intro hb; cases hb; simp
    | some r => exact fun hb => h.general r b hb
  · revert hx; cases a.index with
    | none => intro hx; cases hx; simp
    | some p =>
      intro hx
      simp only [Symbolic.index, Option.map_eq_some_iff] at hx
      obtain ⟨e, he, rfl⟩ := hx
      rw [Linear.eval_addTimes, Linear.eval_number, ← h.general _ e he]
      simp

theorem spot_eq {e : Linear} {spot : Spot} (h : c.spot e = some spot) : c.addressOf spot = e := by
  simp only [Claim.spot, Option.filter_eq_some_iff, decide_eq_true_eq] at h
  exact h.2

theorem find_eval (h : Holds c call i S s) {mode : Mode} (strict : mode.loose = false) {a : Address} {spot : Spot}
    (hf : c.find mode S a = some spot) : a.at s.general = (c.addressOf spot).eval (c.names call i) := by
  simp only [Claim.find, strict, Option.bind_eq_bind, Option.bind_eq_some_iff, Bool.false_eq_true, ite_false] at hf
  obtain ⟨e, he, hs⟩ := hf
  rw [address_eval h he, spot_eq hs]

theorem readWord_sound (ready : c.Ready call rights) (h : Holds c call i S s) {spot : Spot} {e : Linear} (hr : c.readWord S spot = some e) :
    (s.load rights ((c.addressOf spot).eval (c.names call i)) 8).map wordOf = some (e.eval (c.names call i)) := by
  cases spot with
  | frame p =>
    have := h.words _ (mem_of_lookup hr)
    rw [address_frame, load_eq fun k hk => by rw [ofNat_step]; exact (ready.stack _ (by have := this.1; simp only at this; omega)).1]
    simp only [Option.map_some, this.2]
  | header r =>
    simp only [Claim.readWord] at hr
    split at hr
    · rename_i hr'
      cases hr
      rw [Linear.eval_name, names_buffer]
      by_cases hi : r < c.inputs
      · rw [address_input c call i hi, load_eq fun k hk => (ready.inputHeaders r hi k hk).2.1, Option.map_some]
        rw [wordOf_congr (g := byteOf (call.buffer r)) fun k hk => ?_, wordOf_byteOf]
        rw [h.kept _ (ready.inputHeaders r hi k hk).2.2]
        exact (ready.inputHeaders r hi k hk).1
      · have ho : r - c.inputs < c.outputs := by omega
        have hb : c.inputs + (r - c.inputs) = r := by omega
        rw [address_output c call i hi, load_eq fun k hk => (ready.outputHeaders _ ho k hk).2.1, Option.map_some]
        rw [wordOf_congr (g := byteOf (call.buffer r)) fun k hk => ?_, wordOf_byteOf]
        have := (ready.outputHeaders _ ho k hk).1
        rw [hb] at this
        rw [h.kept _ (ready.outputHeaders _ ho k hk).2.2, this]
    · cases hr
  | factor => cases hr
  | data => cases hr

theorem source_sound (ready : c.Ready call rights) (h : Holds c call i S s) {mode : Mode} (strict : mode.loose = false)
    {source : Source} {e : Linear} (hs : c.source mode S source = some e) : source.read rights s = some (e.eval (c.names call i)) := by
  cases source with
  | register r => simp only [Source.read, h.general r e hs]
  | number v => cases hs; simp [Source.read]
  | memory a =>
    simp only [Claim.source, Option.bind_eq_some_iff] at hs
    obtain ⟨spot, hf, hr⟩ := hs
    rw [Source.read, find_eval h strict hf, readWord_sound ready h hr]

/-- The sizes of a claim, as facts. -/
theorem sizes (h : c.sized = true) : (c.width = 32 ∨ c.width = 64) ∧ 0 < c.pass ∧ c.pass ≤ 4096 ∧ c.pass % c.width = 0 ∧ c.frame ≤ 65536
    ∧ c.inputs + c.outputs ≤ 256 := by
  simpa [Claim.sized, and_assoc] using h

theorem room_inside {room : Nat} (hi : i + room ≤ call.count / c.pass) {d n : Nat} (h : d + n ≤ room * c.pass) : i * c.pass + d + n ≤ call.count := by
  have h1 : (i + room) * c.pass ≤ call.count / c.pass * c.pass := Nat.mul_le_mul_right _ hi
  have h2 := Nat.div_mul_le_self call.count c.pass
  rw [Nat.add_mul] at h1
  omega

theorem fresh_spec {o d : Nat} (h : S.fresh c o d = true) {w : Nat × Nat × Value} (hw : w ∈ S.writes) (same : w.1 = o) :
    w.2.1 + c.width ≤ d ∨ d + c.width ≤ w.2.1 := by
  have := List.all_eq_true.mp h w hw
  simpa [Symbolic.apart, same] using this

theorem lane_identity (r d : Nat) (small : d < 65536) (k : Nat) :
    (Value.sum [(⟨[], dataName r d⟩, identity)]).lane (c.meaning call i) k = call.state.memory (call.place r (i * c.pass + d + k)) := by
  simp only [Value.lane, Meaning.sum, Meaning.term, List.foldr_nil, identity_apply, data_name c call i small, BitVec.xor_zero]

theorem readVector_sound (sized : c.sized = true) (ready : c.Ready call rights) (h : Holds c call i S s) {mode : Mode}
    (during : i + mode.room ≤ call.count / c.pass) {spot : Spot} {count : Nat} {v : Value} (hr : c.readVector mode S count spot = some v) :
    ∃ bytes, s.load rights ((c.addressOf spot).eval (c.names call i)) count = some bytes ∧
      ∀ k, k < c.width → bytes (k % count) = v.lane (c.meaning call i) k := by
  obtain ⟨hw, hp, hp', -, hf, -⟩ := sizes sized
  cases spot with
  | frame p =>
    simp only [Claim.readVector] at hr
    split at hr
    · rename_i hc; subst hc
      have := h.vectors _ (mem_of_lookup hr)
      refine ⟨_, by rw [address_frame, load_eq fun k hk => by rw [ofNat_step]; exact (ready.stack _ (by have := this.1; simp only at this; omega)).1], ?_⟩
      intro k hk
      simp only [Nat.mod_eq_of_lt hk]
      exact this.2 k hk
    · cases hr
  | header => cases hr
  | factor d =>
    simp only [Claim.readVector] at hr
    split at hr
    · cases hr
    · rename_i none_
      have none_ : c.fixed = none := by simpa using none_
      cases ht : c.tables with
      | some size =>
        simp only [ht, Option.ite_none_right_eq_some, Option.some.injEq] at hr
        obtain ⟨⟨h1, h2, h3, h4⟩, rfl⟩ := hr
        generalize d / (2 * size) = f at *
        generalize decide (size ≤ d % (2 * size)) = high at *
        have facts := fun k hk => ready.tables none_ size ht f h1 high k hk
        refine ⟨_, by rw [address_factor, h2, load_eq fun k hk => (facts k (by omega)).2.1], fun k hk => ?_⟩
        have hm : k % count < size := by
          have := Nat.mod_lt k (show 0 < count by omega)
          omega
        have h16 : k % count % 16 = k % 16 := by rcases h4 with rfl | rfl | rfl <;> omega
        rw [h.kept _ (facts _ hm).2.2, (facts _ hm).1, h16]
        rfl
      | none =>
        simp only [ht] at hr
        split at hr
        · rename_i hc
          obtain ⟨h1, h2, rfl⟩ := hc
          cases hr
          have facts := ready.matrices none_ ht _ h1
          have hd : d = 8 * (d / 8) := by omega
          refine ⟨_, by rw [address_factor, hd, load_eq fun k hk => (facts k hk).2.1], fun k hk => ?_⟩
          have hm : k % 8 < 8 := Nat.mod_lt _ (by decide)
          have := (facts _ hm).1
          rw [h.kept _ (facts _ hm).2.2, this]
          rfl
        · cases hr
  | data r d =>
    simp only [Claim.readVector] at hr
    split at hr
    · rename_i hc
      obtain ⟨rfl, hd, small, hb⟩ := hc
      cases hr
      have inside := fun k (hk : k < c.width) => room_inside (call := call) during (show d + k + 1 ≤ mode.room * c.pass by omega)
      rw [address_data]
      rcases hb with hin | ⟨hout, hfresh⟩
      · have facts := fun k hk => ready.inputs r hin (i * c.pass + d + k) (by have := inside k hk; omega)
        refine ⟨_, load_eq fun k hk => by rw [place_step]; exact (facts k hk).1, fun k hk => ?_⟩
        rw [Nat.mod_eq_of_lt hk, place_step, h.kept _ (facts k hk).2, lane_identity r d small]
      · by_cases hin : r < c.inputs
        · have facts := fun k hk => ready.inputs r hin (i * c.pass + d + k) (by have := inside k hk; omega)
          refine ⟨_, load_eq fun k hk => by rw [place_step]; exact (facts k hk).1, fun k hk => ?_⟩
          rw [Nat.mod_eq_of_lt hk, place_step, h.kept _ (facts k hk).2, lane_identity r d small]
        · have ho : r - c.inputs < c.outputs := by omega
          have hb : c.inputs + (r - c.inputs) = r := by omega
          have facts := fun k hk => ready.outputs _ ho (i * c.pass + d + k) (by have := inside k hk; omega)
          rw [hb] at facts
          refine ⟨_, load_eq fun k hk => by rw [place_step]; exact (facts k hk).1, fun k hk => ?_⟩
          have := h.rest _ ho (i * c.pass + d + k) (by omega) (by have := inside k hk; omega) fun w hw => by
            rintro ⟨h1, h2, h3⟩
            have := fresh_spec hfresh hw h1
            omega
          rw [hb] at this
          rw [Nat.mod_eq_of_lt hk, place_step, this, lane_identity r d small]
    · cases hr

end Kernels
