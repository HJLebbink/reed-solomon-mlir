import KernelProofs.Terms

/-!
What a vector register holds in a symbolic run, and what each operation makes of it.

One value describes all bytes of a register, because a kernel does the same work at every byte
position. `operate_sound` is the theorem of the page: the value that `operate` gives describes what the
processor computes.
-/

namespace Kernels

/-! ### The matrices of the fixed steps -/

/-- The matrix that keeps the bits of a mask. -/
def keep (mask : Byte) : Word := ofBits (fun k => decide (7 - k / 8 = k % 8) && mask.getLsbD (k % 8)) 64

/-- The matrix of `x + x`. -/
def double : Word := 0x0001020408102040#64
/-- The matrix of `x >>> 4`. -/
def highHalf : Word := 0x1020408000000000#64
/-- The matrix of `x <<< 4`. -/
def moveUp : Word := 0x0000000001020408#64
/-- The matrix that copies the highest bit into every bit. -/
def spread : Word := 0x8080808080808080#64

theorem double_apply : ∀ x : Byte, apply double x = x + x := by decide +kernel
theorem highHalf_apply : ∀ x : Byte, apply highHalf x = x >>> 4 := by decide +kernel
theorem moveUp_apply : ∀ x : Byte, apply moveUp x = x <<< 4 := by decide +kernel
theorem spread_apply : ∀ x : Byte, apply spread x = if x.slt 0#8 then 0xFF#8 else 0#8 := by decide +kernel

theorem keep_apply (mask x : Byte) : apply (keep mask) x = x &&& mask := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [getLsbD_apply, BitVec.getLsbD_and]
  have entry : ∀ b, b < 8 → ((keep mask).getLsbD (8 * (7 - i) + b) && x.getLsbD b) = (decide (i = b) && (x.getLsbD i && mask.getLsbD i)) := by
    intro b hb
    have h1 : 8 * (7 - i) + b < 64 := by omega
    have h2 : (8 * (7 - i) + b) / 8 = 7 - i := by omega
    have h3 : (8 * (7 - i) + b) % 8 = b := by omega
    have h4 : 7 - (7 - i) = i := by omega
    rw [keep, getLsbD_ofBits, h2, h3, h4]
    by_cases h : i = b
    · subst h; simp [h1, Bool.and_comm]
    · simp [h]
  rw [sum8_congr entry]
  have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega
  rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [sum8]

/-! ### Values -/

/-- What every byte of a vector register holds. -/
inductive Value where
  /-- An XOR of terms. -/
  | sum (s : Sum)
  /-- The register of a sum, whose lanes of 16 bits moved right by four bits. -/
  | shifted (s : Sum)
  /-- The matrix of a factor of the caller, again and again. -/
  | factor (f : Nat)
  /-- The products of a factor of the caller with 0 to 15, or with 0 to 15 times 16. -/
  | table (f : Nat) (high : Bool)
  /-- One byte, again and again. -/
  | fill (b : Byte)
  /-- Eight bytes, again and again. -/
  | word (w : Word)
  deriving DecidableEq, Repr, Inhabited

/-- Entry `k` of a table of a factor. -/
def tableByte (factor : Word) (high : Bool) (k : Nat) : Byte :=
  apply factor (if high then BitVec.ofNat 8 k <<< 4 else BitVec.ofNat 8 k)

def Value.lane (meaning : Meaning) : Value → Nat → Byte
  | .sum s, k => meaning.sum k s
  | .shifted s, k => shiftLanes 4 (fun j => meaning.sum j s) k
  | .factor f, k => byteOf (meaning.factor f) (k % 8)
  | .table f high, k => tableByte (meaning.factor f) high (k % 16)
  | .fill b, _ => b
  | .word w, k => byteOf w (k % 8)

/-- Whether a value stays the same in every pass. -/
def Value.steady : Value → Bool
  | .sum [] | .factor _ | .table .. | .fill _ | .word _ => true
  | _ => false

theorem Value.steady_lane {v : Value} (h : v.steady = true) {a b : Meaning} (factors : a.factor = b.factor) (k : Nat) :
    v.lane a k = v.lane b k := by
  cases v with
  | sum s => cases s with
    | nil => rfl
    | cons => cases h
  | shifted => cases h
  | factor => simp [Value.lane, factors]
  | table => simp [Value.lane, factors]
  | fill => rfl
  | word => rfl

/-- The value that an operation gives, where the page knows one. -/
def operate : Operation → List Value → Option Value
  | .move, [a] => some a
  | .xor, [.sum a, .sum b] => some (.sum (xorSums a b))
  | .ternary table, [.sum a, .sum b, .sum c] => if table = 0x96#8 then some (.sum (xorSums a (xorSums b c))) else none
  | .and, [.sum s, .fill b] | .and, [.fill b, .sum s] => (composeSum (keep b) s).map .sum
  | .and, [.shifted s, .fill b] | .and, [.fill b, .shifted s] =>
    if b &&& 0xF0#8 = 0#8 then ((composeSum highHalf s).bind (composeSum (keep b))).map .sum else none
  | .add, [.sum a, .sum b] => if a = b then (composeSum double a).map .sum else none
  | .greater, [.sum [], .sum s] => (composeSum spread s).map .sum
  | .shiftRight count, [.sum s] => if count = 4 then some (.shifted s) else none
  | .lookup, [.table f high, .sum s] =>
    if composeSum (keep 0x0F#8) s = some s then
      (if high then composeSum moveUp s else some s).map fun s => .sum (timesFactor f s)
    else none
  | .affine, [.sum s, .factor f] => some (.sum (timesFactor f s))
  | .affine, [.sum s, .word w] => (composeSum w s).map .sum
  | _, _ => none

/-! ### The proof -/

/-- Lists of one length whose members stand in the relation. -/
inductive Each (R : A → B → Prop) : List A → List B → Prop
  | nil : Each R [] []
  | cons : R a b → Each R as bs → Each R (a :: as) (b :: bs)

theorem Each.one {R : A → B → Prop} {a : A} {l : List B} (e : Each R [a] l) : ∃ x, l = [x] ∧ R a x := by
  cases e with | cons h e => cases e; exact ⟨_, rfl, h⟩

theorem Each.two {R : A → B → Prop} {a b : A} {l : List B} (e : Each R [a, b] l) : ∃ x y, l = [x, y] ∧ R a x ∧ R b y := by
  cases e with | cons h e => obtain ⟨y, rfl, h'⟩ := e.one; exact ⟨_, y, rfl, h, h'⟩

theorem Each.three {R : A → B → Prop} {a b c : A} {l : List B} (e : Each R [a, b, c] l) :
    ∃ x y z, l = [x, y, z] ∧ R a x ∧ R b y ∧ R c z := by
  cases e with | cons h e => obtain ⟨y, z, rfl, h'⟩ := e.two; exact ⟨_, y, z, rfl, h, h'⟩

theorem ternary_xor (a b c : Byte) :
    ofBits (fun i => (0x96#8).getLsbD (4 * (a.getLsbD i).toNat + 2 * (b.getLsbD i).toNat + (c.getLsbD i).toNat)) 8 = a ^^^ (b ^^^ c) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [getLsbD_ofBits, BitVec.getLsbD_xor, hi, decide_true, Bool.true_and]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> decide

theorem shiftLanes_congr {count : Nat} {f g : Nat → Byte} {width k : Nat} (even : width % 2 = 0) (h : ∀ j, j < width → f j = g j) (hk : k < width) :
    shiftLanes count f k = shiftLanes count g k := by
  simp only [shiftLanes, h (2 * (k / 2)) (by omega), h (2 * (k / 2) + 1) (by omega)]

theorem shiftLanes_and (f : Nat → Byte) (k : Nat) {b : Byte} (h : b &&& 0xF0#8 = 0#8) : shiftLanes 4 f k &&& b = f k >>> 4 &&& b := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_and, BitVec.getLsbD_and]
  by_cases low : i < 4
  · congr 1
    rw [shiftLanes, getLsbD_ofBits, BitVec.getLsbD_ushiftRight]
    simp only [hi, decide_true, Bool.true_and]
    by_cases odd : k % 2 = 1
    · have h1 : ¬ 8 * (k % 2) + i + 4 < 8 := by omega
      have h2 : 8 * (k % 2) + i + 4 < 16 := by omega
      have h3 : 2 * (k / 2) + 1 = k := by omega
      have h4 : 8 * (k % 2) + i + 4 - 8 = 4 + i := by omega
      simp only [h1, h2, h3, h4, ite_true, ite_false]
    · have h1 : 8 * (k % 2) + i + 4 < 8 := by omega
      have h3 : 2 * (k / 2) = k := by omega
      have h4 : 8 * (k % 2) + i + 4 = 4 + i := by omega
      simp only [h3, h4, show 4 + i < 8 by omega, ite_true]
  · have := congrArg (·.getLsbD i) h
    simp only [BitVec.getLsbD_and] at this
    have ones : (0xF0#8).getLsbD i = true := by
      have : i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega
      rcases this with rfl | rfl | rfl | rfl <;> decide
    rw [ones] at this
    simp only [Bool.and_true, BitVec.getLsbD_zero] at this
    simp [this]

theorem small_index : ∀ x : Byte, x &&& 0x0F#8 = x → x.getLsbD 7 = false ∧ x.toNat % 16 = x.toNat := by decide +kernel

variable {meaning : Meaning} {width : Nat}

theorem lookup_sound {f : Nat} {high : Bool} {s s' : Sum} (h : composeSum (keep 0x0F#8) s = some s)
    (h' : (if high then composeSum moveUp s else some s) = some s') {table index : Nat → Byte} (wide : width % 16 = 0)
    (ht : ∀ k, k < width → table k = (Value.table f high).lane meaning k) (hi : ∀ k, k < width → index k = (Value.sum s).lane meaning k)
    {k : Nat} (hk : k < width) :
    Operation.lookup.at [table, index] k = (Value.sum (timesFactor f s')).lane meaning k := by
  have own := sum_composeSum meaning k _ h
  rw [keep_apply] at own
  obtain ⟨top, small⟩ := small_index _ own.symm
  simp only [Operation.at, hi k hk, Value.lane, top]
  have inside : 16 * (k / 16) + (meaning.sum k s).toNat % 16 < width := by omega
  have rest : (16 * (k / 16) + (meaning.sum k s).toNat % 16) % 16 = (meaning.sum k s).toNat := by omega
  rw [ht _ inside, sum_timesFactor]
  simp only [Value.lane, tableByte, rest, BitVec.ofNat_toNat, BitVec.setWidth_eq, Bool.false_eq_true, ite_false]
  cases high with
  | false =>
    simp only [Bool.false_eq_true, ite_false, Option.some.injEq] at h' ⊢
    rw [h']
  | true =>
    simp only [ite_true] at h' ⊢
    rw [sum_composeSum meaning k _ h', moveUp_apply]

/-- The value of `operate` describes every byte that the processor computes. -/
theorem operate_sound (wide : width % 16 = 0) {op : Operation} {values : List Value} {v : Value} {lanes : List (Nat → Byte)}
    (h : operate op values = some v) (each : Each (fun v f => ∀ k, k < width → f k = Value.lane meaning v k) values lanes) :
    ∀ k, k < width → op.at lanes k = v.lane meaning k := by
  intro k hk
  unfold operate at h
  split at h
  · obtain ⟨_, rfl, ha⟩ := each.one; cases h; exact ha k hk
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    cases h
    simp only [Operation.at, ha k hk, hb k hk, Value.lane, sum_xorSums]
  · obtain ⟨_, _, _, rfl, ha, hb, hc⟩ := each.three
    split at h
    · rename_i ht; subst ht; cases h
      simp only [Operation.at, ha k hk, hb k hk, hc k hk, Value.lane, sum_xorSums, ternary_xor]
    · cases h
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    simp only [Option.map_eq_some_iff] at h
    obtain ⟨s', h, rfl⟩ := h
    simp only [Operation.at, ha k hk, hb k hk, Value.lane, sum_composeSum meaning k _ h, keep_apply]
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    simp only [Option.map_eq_some_iff] at h
    obtain ⟨s', h, rfl⟩ := h
    simp only [Operation.at, ha k hk, hb k hk, Value.lane, sum_composeSum meaning k _ h, keep_apply, BitVec.and_comm]
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    split at h
    · rename_i low
      simp only [Option.map_eq_some_iff, Option.bind_eq_some_iff] at h
      obtain ⟨s', ⟨s1, h1, h2⟩, rfl⟩ := h
      simp only [Operation.at, ha k hk, hb k hk, Value.lane, sum_composeSum meaning k _ h2, sum_composeSum meaning k _ h1, keep_apply,
        highHalf_apply, shiftLanes_and _ k low]
    · cases h
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    split at h
    · rename_i low
      simp only [Option.map_eq_some_iff, Option.bind_eq_some_iff] at h
      obtain ⟨s', ⟨s1, h1, h2⟩, rfl⟩ := h
      simp only [Operation.at, ha k hk, hb k hk, Value.lane, sum_composeSum meaning k _ h2, sum_composeSum meaning k _ h1, keep_apply,
        highHalf_apply]
      rw [BitVec.and_comm, shiftLanes_and _ k low]
    · cases h
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    split at h
    · rename_i same; subst same
      simp only [Option.map_eq_some_iff] at h
      obtain ⟨s', h, rfl⟩ := h
      simp only [Operation.at, ha k hk, hb k hk, Value.lane, sum_composeSum meaning k _ h, double_apply]
    · cases h
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    simp only [Option.map_eq_some_iff] at h
    obtain ⟨s', h, rfl⟩ := h
    simp only [Operation.at, ha k hk, hb k hk, Value.lane, sum_composeSum meaning k _ h, spread_apply, Meaning.sum]
  · obtain ⟨_, rfl, ha⟩ := each.one
    split at h
    · rename_i four; subst four; cases h
      simp only [Operation.at, Value.lane]
      exact shiftLanes_congr (by omega) ha hk
    · cases h
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    split at h
    · rename_i low
      simp only [Option.map_eq_some_iff] at h
      obtain ⟨s', h, rfl⟩ := h
      exact lookup_sound low h wide ha hb hk
    · cases h
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    cases h
    simp only [Operation.at, ha k hk, Value.lane, sum_timesFactor]
    rw [wordOf_congr (g := byteOf (meaning.factor _)) fun b hb' => by
      rw [hb _ (by omega), Value.lane, show (8 * (k / 8) + b) % 8 = b by omega], wordOf_byteOf]
  · obtain ⟨_, _, rfl, ha, hb⟩ := each.two
    simp only [Option.map_eq_some_iff] at h
    obtain ⟨s', h, rfl⟩ := h
    simp only [Operation.at, ha k hk, Value.lane, sum_composeSum meaning k _ h]
    rw [wordOf_congr (g := byteOf _) fun b hb' => by
      rw [hb _ (by omega), Value.lane, show (8 * (k / 8) + b) % 8 = b by omega], wordOf_byteOf]
  · cases h

end Kernels
