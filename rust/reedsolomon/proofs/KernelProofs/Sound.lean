import KernelProofs.Steps

/-!
The main theorem: a kernel that passes the check is correct for every call.
-/

namespace Kernels

variable {c : Claim} {call : Call} {rights : Rights} {i : Nat} {S T : Symbolic} {s : State} {program : Program}

/-- The count of whole passes of a call. -/
abbrev Claim.turns (c : Claim) (call : Call) : Nat := call.count / c.pass

theorem turns_lt (c : Claim) (call : Call) : c.turns call < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (count_lt call)

/-! ### Numbers in another pass -/

/-- The count of passes behind a bound. -/
def Bound.value (c : Claim) (call : Call) : Bound → Nat
  | .zero => 0
  | .passes | .whole _ => c.turns call
  | .long k => c.turns call / 2 ^ k * 2 ^ k

def Bound.Known : Bound → Prop
  | .zero | .passes => True
  | .long k | .whole k => k < 10

theorem Bound.eval_linear {b : Bound} (h : b.Known) : b.linear.eval (c.names call i) = BitVec.ofNat 64 (b.value c call) := by
  cases b with
  | zero => simp [Bound.linear, Bound.value]
  | passes => rw [Bound.linear, Linear.eval_name, names_passes]; rfl
  | long k => rw [Bound.linear, Linear.eval_name, names_long c call i h]; rfl
  | whole k =>
    rw [Bound.linear, Linear.eval_add, Linear.eval_name, Linear.eval_name, names_long c call i h, names_left c call i h, ← BitVec.ofNat_add,
      Nat.div_add_mod']
    rfl

theorem names_same {n j : Nat} (h : n ≠ current) : c.names call i n = c.names call j n := by
  simp only [Claim.names, h, ite_false]

/-- A number is what it is without the number of the pass, plus that number as often as it stands there. -/
theorem value_split (names : Nat → Word) : ∀ parts : List (Nat × Word), Linear.value names parts
    = Linear.value names (parts.filter fun p => p.1 ≠ current) + (parts.filter fun p => p.1 = current).foldr (fun p s => p.2 + s) 0 * names current
  | [] => by simp [Linear.value]
  | (n, times) :: rest => by
    simp only [Linear.value, value_split names rest]
    by_cases h : n = current
    · subst h
      simp only [List.filter_cons, decide_true, ite_true, List.foldr_cons, ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true, ite_false, BitVec.add_mul]
      ac_rfl
    · simp only [List.filter_cons, h, decide_false, Bool.false_eq_true, ite_false, ne_eq, not_false_eq_true, decide_true, ite_true, Linear.value]
      ac_rfl

theorem value_filter {j : Nat} : ∀ parts : List (Nat × Word), Linear.value (c.names call i) (parts.filter fun p => p.1 ≠ current)
    = Linear.value (c.names call j) (parts.filter fun p => p.1 ≠ current)
  | [] => rfl
  | (n, times) :: rest => by
    by_cases h : n = current
    · simp only [List.filter_cons, h, ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true, ite_false]
      exact value_filter rest
    · simp only [List.filter_cons, h, ne_eq, not_false_eq_true, decide_true, ite_true, Linear.value, names_same (j := j) h]
      exact congrArg _ (value_filter rest)

theorem eval_settle {b : Bound} (known : b.Known) (h : i = b.value c call) (e : Linear) :
    (e.settle b).eval (c.names call i) = e.eval (c.names call i) := by
  rw [Linear.settle, Linear.eval_addTimes, Bound.eval_linear known, ← h]
  simp only [Linear.eval]
  rw [value_split _ e.parts, names_current, Linear.times]
  ac_rfl

theorem eval_next (step : Nat) (e : Linear) : (e.next step).eval (c.names call i) = e.eval (c.names call (i + step)) := by
  simp only [Linear.eval, Linear.next]
  rw [value_split _ e.parts, value_split _ e.parts, value_filter (j := i + step), names_current, names_current, Linear.times, BitVec.ofNat_add, BitVec.mul_add]
  ac_rfl

/-- What `gives` says, as facts about a real state. Pass `j` is the pass of the later state. -/
theorem gives_sound {j : Nat} {same change : Linear → Linear} (given : S.gives T same change = true) (h : Holds c call i S s)
    (hsame : ∀ e, (same e).eval (c.names call i) = e.eval (c.names call i))
    (hchange : ∀ e, (change e).eval (c.names call i) = e.eval (c.names call j))
    (within : j * c.pass ≤ call.count)
    (done : ∀ o, o < c.outputs → ∀ q, q < j * c.pass → s.memory (call.place (c.inputs + o) q) = c.answer call o q)
    (rest : ∀ o, o < c.outputs → ∀ q, j * c.pass ≤ q → q < call.count →
      s.memory (call.place (c.inputs + o) q) = call.state.memory (call.place (c.inputs + o) q)) : Holds c call j T s := by
  simp only [Symbolic.gives, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at given
  obtain ⟨⟨⟨⟨⟨⟨⟨g1, size1⟩, size2⟩, g3⟩, g4⟩, g5⟩, g6⟩, g7⟩ := given
  have factors : (c.meaning call i).factor = (c.meaning call j).factor := rfl
  refine ⟨within, fun r e hr => ?_, fun r v hr k hk => ?_, (fun e he => by rw [g3] at he; cases he), fun w hw => ?_, fun w hw => ?_, h.kept,
    done, fun o ho q h1 h2 _ => rest o ho q h1 h2, (fun w hw => by rw [g4] at hw; cases hw)⟩
  · have small : r < 16 := by
      rcases Nat.lt_or_ge r 16 with h | h
      · exact h
      · simp [Symbolic.register, Array.getElem?_eq_none (show T.general.size ≤ r by omega)] at hr
    have := g1 r small
    rw [hr] at this
    simp only [decide_eq_true_eq, Option.map_eq_some_iff] at this
    obtain ⟨e', he', hs⟩ := this
    rw [h.general r e' he', ← hsame, hs, hchange]
  · have small : r < 32 := by
      rcases Nat.lt_or_ge r 32 with h | h
      · exact h
      · simp [Symbolic.vectorRegister, Array.getElem?_eq_none (show T.vector.size ≤ r by omega)] at hr
    have := g5 r small
    rw [hr] at this
    simp only [decide_eq_true_eq] at this
    rw [h.vector r v this.2 k hk]
    exact Value.steady_lane this.1 factors k
  · have := g6 w hw
    simp only [List.any_eq_true, decide_eq_true_eq] at this
    obtain ⟨w', hw', h1, h2⟩ := this
    have := h.words w' hw'
    rw [h1, ← hsame, h2, hchange] at this
    exact this
  · have := g7 w hw
    simp only [List.contains_iff_mem] at this
    have own := h.vectors w this.2
    exact ⟨own.1, fun k hk => by rw [own.2 k hk]; exact Value.steady_lane this.1 factors k⟩

/-- The same pass, seen from a state that wrote nothing in it. -/
theorem gives_now {same change : Linear → Linear} (given : S.gives T same change = true) (h : Holds c call i S s) (nothing : S.writes = [])
    (hsame : ∀ e, (same e).eval (c.names call i) = e.eval (c.names call i)) (hchange : ∀ e, (change e).eval (c.names call i) = e.eval (c.names call i)) :
    Holds c call i T s :=
  gives_sound given h hsame hchange h.within h.done fun o ho q h1 h2 => h.rest o ho q h1 h2 fun w hw => by rw [nothing] at hw; cases hw

/-! ### The answer of a turn -/

theorem expected_sound (ready : c.Ready call rights) {o d : Nat} (ho : o < c.outputs) (hd : d < 65536) (k : Nat) : ∀ n, n ≤ c.inputs →
    (c.meaning call i).sum k (c.expected o d n) = c.products call o (i * c.pass + d + k) n
      ^^^ if c.adds then call.state.memory (call.place (c.inputs + o) (i * c.pass + d + k)) else 0#8
  | 0, _ => by
    simp only [Claim.expected, Claim.products]
    cases c.adds
    · simp [Meaning.sum]
    · simp only [ite_true, Meaning.sum, Meaning.term, List.foldr_nil, identity_apply, data_name c call i hd, BitVec.xor_zero, BitVec.zero_xor]
  | r + 1, hr => by
    have term : (c.meaning call i).term k (c.term r o d) = apply (call.factor (r * c.outputs + o)) (call.state.memory (call.place r (i * c.pass + d + k))) := by
      simp only [Claim.term]
      split
      · simp only [Meaning.term, List.foldr_cons, List.foldr_nil, identity_apply, data_name c call i hd]; rfl
      · rename_i factors hf
        simp only [Meaning.term, List.foldr_nil, data_name c call i hd, ready.fixed factors hf r (by omega) o ho]
    rw [Claim.expected, sum_insertTerm, expected_sound ready ho hd k r (by omega), Claim.products]
    rw [show ((c.term r o d).1, (c.term r o d).2) = c.term r o d from rfl, term]
    ac_rfl

/-- After a turn of `step` passes, the outputs hold the answers of that many more passes, and nothing behind them changed. -/
theorem pass_done {step : Nat} (sized : c.sized = true) (ready : c.Ready call rights) (h : Holds c call i S s) (all : c.passDone step S = true) :
    (∀ o, o < c.outputs → ∀ q, q < (i + step) * c.pass → s.memory (call.place (c.inputs + o) q) = c.answer call o q) ∧
    (∀ o, o < c.outputs → ∀ q, (i + step) * c.pass ≤ q → q < call.count →
      s.memory (call.place (c.inputs + o) q) = call.state.memory (call.place (c.inputs + o) q)) := by
  obtain ⟨wide, hp, hp', hm, -, -⟩ := sizes sized
  simp only [Claim.passDone, Bool.and_eq_true, List.all_eq_true, List.any_eq_true, List.mem_range, decide_eq_true_eq] at all
  obtain ⟨⟨small, inside⟩, all⟩ := all
  rw [Nat.add_mul]
  constructor
  · intro o ho q hq
    by_cases before : q < i * c.pass
    · exact h.done o ho q before
    · have hw : 0 < c.width := by omega
      have parts : step * c.pass / c.width * c.width = step * c.pass :=
        Nat.div_mul_cancel (Nat.dvd_trans (Nat.dvd_of_mod_eq_zero hm) (Nat.dvd_mul_left _ _))
      let t := q - i * c.pass
      have ht : t < step * c.pass := by omega
      obtain ⟨w, hw', h1, h2, h3⟩ := all o ho (t / c.width) (Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, parts]; exact ht))
      have split_ : t / c.width * c.width + t % c.width = t := Nat.div_add_mod' t c.width
      have hk : t % c.width < c.width := Nat.mod_lt _ hw
      obtain ⟨-, -, h4⟩ := h.written w hw'
      have := h4 _ hk
      rw [h1, h2, h3, show i * c.pass + t / c.width * c.width + t % c.width = q by omega] at this
      rw [this, Value.lane, expected_sound ready ho (by omega) _ _ (Nat.le_refl _),
        show i * c.pass + t / c.width * c.width + t % c.width = q by omega]
      rfl
  · intro o ho q h1 h2
    exact h.rest o ho q (by omega) h2 fun w hw' => by have := inside w hw'; omega

theorem within_turns {j : Nat} (h : j ≤ c.turns call) : j * c.pass ≤ call.count := Nat.le_trans (Nat.mul_le_mul_right _ h) (Nat.div_mul_le_self _ _)

/-! ### What the jumps tell -/

theorem zero_word : (0 : Word) = BitVec.ofNat 64 0 := rfl
theorem one_word : (1 : Word) = BitVec.ofNat 64 1 := rfl

theorem ofNat_zero {n : Nat} (h : n < 2 ^ 64) : (BitVec.ofNat 64 n == (0 : Word)) = decide (n = 0) := by
  by_cases e : n = 0
  · simp [e]
  · simp only [e, decide_false, beq_eq_false_iff_ne, ne_eq]
    intro e'
    have := congrArg BitVec.toNat e'
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt h] at this
    exact e this

theorem ofNat_sub {a b : Nat} (h : b ≤ a) : BitVec.ofNat 64 a - BitVec.ofNat 64 b = BitVec.ofNat 64 (a - b) := by
  rw [show BitVec.ofNat 64 a = BitVec.ofNat 64 (a - b) + BitVec.ofNat 64 b by rw [← BitVec.ofNat_add]; congr 1; omega, BitVec.add_sub_cancel]

theorem number_zero {f : Flag} {e : Linear} (h : f.number = some e) (tells : f.Tells (c.names call i) s) :
    s.zero = some (e.eval (c.names call i) == 0) := by
  cases f with
  | result => cases h; exact tells
  | compared => cases h; rw [Linear.eval_sub]; exact tells.1
  | countByte => cases h

theorem neg_zero_iff (x : Word) : (-x == (0 : Word)) = (x == 0) := by
  rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq]
  constructor
  · intro h; rw [← BitVec.neg_neg (x := x), h]; rfl
  · intro h; rw [h]; rfl

theorem lastTurn_sound (sized : c.sized = true) {step : Nat} {stop : Bound} (known : stop.Known) (before : i + step ≤ stop.value c call)
    (le : stop.value c call ≤ c.turns call) (h : c.lastTurn step stop S.flag = true) (hs : Holds c call i S s) :
    s.zero = some (decide (i + step = stop.value c call)) := by
  obtain ⟨-, hp, -⟩ := sizes sized
  simp only [Claim.lastTurn] at h
  split at h
  · cases h
  · rename_i e hf
    simp only [Option.bind_eq_some_iff] at hf
    obtain ⟨f, hf, hn⟩ := hf
    rw [number_zero hn (hs.flag f hf)]
    congr 1
    let x := stop.value c call - i - step
    have turns : ((stop.linear.sub (.name current)).sub (.number (BitVec.ofNat 64 step))).eval (c.names call i) = BitVec.ofNat 64 x := by
      rw [Linear.eval_sub, Linear.eval_sub, Bound.eval_linear known, Linear.eval_name, names_current, Linear.eval_number, ofNat_sub (by omega), ofNat_sub (by omega)]
    have hx : decide (x = 0) = decide (i + step = stop.value c call) := by
      by_cases e : i + step = stop.value c call
      · simp only [e, decide_true, decide_eq_true_eq]; omega
      · simp only [e, decide_false, decide_eq_false_iff_not]; omega
    have hx1 : x ≤ c.turns call := by omega
    have hx2 : c.pass * x < 2 ^ 64 := by
      have h1 : c.pass * x ≤ c.pass * c.turns call := Nat.mul_le_mul_left _ hx1
      have h2 := Nat.div_mul_le_self call.count c.pass
      have h3 := count_lt call
      rw [Nat.mul_comm c.pass (c.turns call)] at h1
      exact Nat.lt_of_le_of_lt (Nat.le_trans h1 h2) h3
    have small : x < 2 ^ 64 := Nat.lt_of_le_of_lt hx1 (turns_lt c call)
    have scaled : (BitVec.ofNat 64 c.pass * BitVec.ofNat 64 x == (0 : Word)) = decide (x = 0) := by
      rw [← BitVec.ofNat_mul, ofNat_zero hx2]
      by_cases e : x = 0
      · simp [e]
      · simp only [e, decide_false, decide_eq_false_iff_not, Nat.mul_eq_zero, or_false]; omega
    simp only [List.any_eq_true, List.mem_cons, List.not_mem_nil, or_false, decide_eq_true_eq] at h
    obtain ⟨m, hm, rfl⟩ := h
    rw [Linear.eval_addTimes, turns, Linear.eval_number, plus_zero, ← hx]
    rcases hm with rfl | rfl | rfl | rfl
    · rw [show (1 : Word) * BitVec.ofNat 64 x = BitVec.ofNat 64 x from BitVec.one_mul _, ofNat_zero small]
    · rw [BitVec.neg_mul, neg_zero_iff, show (1 : Word) * BitVec.ofNat 64 x = BitVec.ofNat 64 x from BitVec.one_mul _, ofNat_zero small]
    · exact scaled
    · rw [BitVec.neg_mul, neg_zero_iff, scaled]

theorem few_sound (sized : c.sized = true) {k : Nat} (hk : k < 10) {condition : Condition} {taken : Bool} (h : c.few k S.flag condition = some taken)
    (hs : Holds c call i S s) (some_ : c.turns call ≠ 0) : condition.holds s = some (decide (c.turns call < 2 ^ k) == taken) := by
  obtain ⟨-, hp, hp', -⟩ := sizes sized
  simp only [Claim.few] at h
  split at h
  · rename_i a b v hf
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at h
    obtain ⟨⟨rfl, rfl, rfl⟩, rfl⟩ := h
    have := (hs.flag _ hf).1
    rw [Linear.eval_name, Linear.eval_number, names_passes, one_word, ofNat_sub (Nat.pos_of_ne_zero some_),
      ofNat_zero (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (turns_lt c call))] at this
    rw [Condition.holds, this, Option.map_some]
    congr 2
    rw [Bool.eq_iff_iff, decide_eq_true_eq, decide_eq_true_eq]
    generalize c.turns call = n at *
    omega
  · rename_i a b v hf
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
    have := (hs.flag _ hf).2
    rw [Linear.eval_name, Linear.eval_number, names_register c call i (by decide)] at this
    rw [Condition.holds, this, Option.map_some]
    congr 2
    have h1 : 2 ^ k ≤ 2 ^ 9 := Nat.pow_le_pow_right (by decide) (by omega)
    have h2 : 2 ^ k * c.pass ≤ 2 ^ 9 * 4096 := Nat.mul_le_mul h1 hp'
    rw [Bool.eq_iff_iff, decide_eq_true_eq, decide_eq_true_eq, BitVec.lt_def, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt h2 (by decide))]
    exact (Nat.div_lt_iff_lt_mul hp).symm
  · cases h

theorem one_bit : ∀ b : Byte, ∀ j, j < 8 → (b &&& BitVec.ofNat 8 (2 ^ j) == 0) = !b.getLsbD j := by decide +kernel
theorem all_bits : ∀ b : Byte, (b &&& 0xFF).getLsbD 7 = b.getLsbD 7 := by decide +kernel

theorem count_bit {j : Nat} (hj : j < 8) (hp : c.pass = 2 ^ j) :
    (byteOf (c.names call i 8) 0).getLsbD j = decide (c.turns call % 2 = 1) := by
  rw [byteOf, getLsbD_ofBits, names_register c call i (by decide)]
  simp only [hj, decide_true, Bool.true_and, Nat.mul_zero, Nat.zero_add]
  rw [BitVec.getLsbD, Nat.testBit_eq_decide_div_mod_eq, Claim.turns, hp]
  rfl

theorem nothingLeft_sound {k : Nat} (hk : k < 10) {condition : Condition} (h : c.nothingLeft k S.flag condition = true) (hs : Holds c call i S s) :
    condition.holds s = some (decide (c.turns call % 2 ^ k = 0)) := by
  simp only [Claim.nothingLeft] at h
  split at h
  · rename_i a b hf
    simp only [decide_eq_true_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    have := (hs.flag _ hf).1
    have small : c.turns call % 2 ^ k < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.mod_le _ _) (turns_lt c call)
    rw [Linear.eval_name, Linear.eval_number, names_left c call i hk, zero_word, ofNat_sub (Nat.zero_le _), Nat.sub_zero, ← zero_word, ofNat_zero small] at this
    rw [Condition.holds, this]
    simp
  · rename_i mask hf
    simp only [decide_eq_true_eq, List.any_eq_true, List.mem_range] at h
    obtain ⟨rfl, j, hj, hp, rfl⟩ := h
    have := (hs.flag _ hf).1
    rw [one_bit _ j hj, count_bit hj hp] at this
    rw [Condition.holds, this]
    rcases Nat.mod_two_eq_zero_or_one (c.turns call) with e | e <;> simp [e]
  · rename_i mask hf
    simp only [decide_eq_true_eq] at h
    obtain ⟨rfl, hp, rfl⟩ := h
    have := (hs.flag _ hf).2
    rw [all_bits, count_bit (j := 7) (by decide) hp] at this
    rw [Condition.holds, this]
    rcases Nat.mod_two_eq_zero_or_one (c.turns call) with e | e <;> simp [e]
  · cases h

/-- A jump that is taken or not, where the condition is known. -/
theorem jump_step {Promise : Word → State → Prop} {at_ to next : Nat} {condition : Condition} {b : Bool} (hf : program.fetch at_ = some (.jumpIf condition to, next))
    (h : condition.holds s = some b) (r : Reaches program rights Promise (if b then to else next) s) : Reaches program rights Promise at_ s :=
  .step (by simp only [Program.step, hf, Option.bind_some, Instruction.run, h, Option.map_some]) r

/-! ### The end -/

theorem returns_sound (ready : c.Ready call rights) {at_ : Nat} (h : Claim.returns program at_ S = true) (hs : Holds c call (c.turns call) S s) :
    Reaches program rights (c.Done call) at_ s := by
  simp only [Claim.returns, Bool.and_eq_true, decide_eq_true_eq, Option.map_eq_some_iff, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨instruction, next⟩, hf, h1⟩, h3⟩, top⟩, registers⟩ := h
  simp only at h1
  subst h1
  have top : s.general stackPointer = call.state.general stackPointer := by
    rw [hs.general _ _ top, Linear.eval_name, names_register c call _ (by decide)]
  have back : (s.load rights (call.state.general stackPointer) 8).map wordOf
      = some (wordOf fun k => call.state.memory (call.state.general stackPointer + BitVec.ofNat 64 k)) := by
    rw [load_eq fun k hk => (ready.back k hk).1, Option.map_some]
    exact congrArg some (wordOf_congr fun k hk => hs.kept _ (ready.back k hk).2)
  refine ⟨_, { s with general := set s.general stackPointer (call.state.general stackPointer + 8) },
    .back (by simp only [Program.step, hf, Option.bind_some, Instruction.run, top, back, Option.map_some]), rfl, rfl, fun r hr => ?_, hs.done,
    (fun o ho q h1 h2 => hs.rest o ho q h1 h2 fun w hw => by rw [h3] at hw; cases hw), hs.kept⟩
  have small : r < 16 ∧ r ≠ stackPointer := by
    simp only [Claim.keptRegisters, List.mem_cons, List.not_mem_nil, or_false] at hr
    unfold stackPointer; omega
  show set s.general stackPointer _ r = _
  rw [set, ite_eq_right small.2, hs.general _ _ (registers r hr), Linear.eval_name, names_register c call _ small.1]

theorem ends_sound (sized : c.sized = true) (ready : c.Ready call rights) {at_ : Nat} (h : c.ends program at_ S = true)
    (hs : Holds c call (c.turns call) S s) : Reaches program rights (c.Done call) at_ s := by
  simp only [Claim.ends] at h
  split at h
  · rename_i hw
    exact walk_sound sized ready rfl (Nat.le_refl _) hw hs fun t ht => returns_sound ready h ht
  · cases h

/-! ### A loop -/

theorem loop_sound (sized : c.sized = true) (ready : c.Ready call rights) {Promise : Word → State → Prop} {step after : Nat} {from_ to : Bound}
    {l : Loop} (h : c.loop program step from_ to l S = some after) (known : from_.Known) (known' : to.Known) (pos : 0 < step) {n : Nat}
    (turns : from_.value c call + step * (n + 1) = to.value c call) (le : to.value c call ≤ c.turns call)
    (hs : Holds c call (from_.value c call) S s) (goal : ∀ s, Holds c call (to.value c call) l.always s → Reaches program rights Promise after s) :
    Reaches program rights Promise l.start s := by
  simp only [Claim.loop] at h
  split at h
  · rename_i first
    simp only [Bool.and_eq_true, decide_eq_true_eq] at first
    simp only [Option.bind_eq_some_iff, Prod.exists] at h
    obtain ⟨jump, last, hw, h⟩ := h
    split at h
    · rename_i again after' hf
      simp only [Option.ite_none_right_eq_some, Option.some.injEq, Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨⟨⟨rfl, closes⟩, all⟩, given⟩, rfl⟩ := h
      -- One turn, from its start to the jump at its end.
      have turn : ∀ i, i + step ≤ to.value c call → ∀ s, Holds c call i l.always s →
          (∀ s, Holds c call (i + step) l.always s → Reaches program rights Promise (if i + step = to.value c call then after' else l.start) s) →
          Reaches program rights Promise l.start s := by
        intro i hi s hs goal
        refine walk_sound (mode := { room := step }) sized ready rfl (Nat.le_trans hi le) hw hs fun s hs => ?_
        have flag := lastTurn_sound sized known' hi le closes hs
        obtain ⟨done, rest⟩ := pass_done sized ready hs all
        have next := gives_sound given hs (fun _ => rfl) (eval_next step) (within_turns (Nat.le_trans hi le)) done rest
        refine jump_step (b := !decide (i + step = to.value c call)) hf (by rw [Condition.holds, flag, Option.map_some]; simp) ?_
        have := goal s next
        by_cases e : i + step = to.value c call <;> simpa [e] using this
      suffices all_ : ∀ left i, i + step * (left + 1) = to.value c call → ∀ s, Holds c call i l.always s → Reaches program rights Promise l.start s from
        all_ n _ turns s (gives_now first.2 hs first.1 (eval_settle known rfl) (eval_settle known rfl))
      intro left
      induction left with
      | zero =>
        intro i hi s hs
        rw [Nat.zero_add, Nat.mul_one] at hi
        refine turn i (Nat.le_of_eq hi) s hs fun s hs => ?_
        rw [ite_eq_left hi]
        exact goal s (hi ▸ hs)
      | succ left ih =>
        intro i hi s hs
        rw [Nat.mul_add, Nat.mul_one, Nat.add_comm (step * (left + 1)), ← Nat.add_assoc] at hi
        have more : 0 < step * (left + 1) := Nat.mul_pos pos (Nat.succ_pos _)
        refine turn i (by omega) s hs fun s hs => ?_
        rw [ite_eq_right (by omega)]
        exact ih (i + step) hi s hs
    · cases h
  · cases h

/-! ### The rest behind a long loop -/

theorem rest_sound (sized : c.sized = true) (ready : c.Ready call rights) {k at_ : Nat} (hk : k < 10) {rest : Rest} (h : c.rest program k at_ S rest = true)
    (some_ : c.turns call % 2 ^ k ≠ 0) (hs : Holds c call (c.turns call / 2 ^ k * 2 ^ k) S s) : Reaches program rights (c.Done call) at_ s := by
  have parts := Nat.div_add_mod' (c.turns call) (2 ^ k)
  cases rest with
  | pass =>
    simp only [Claim.rest] at h
    split at h
    · rename_i end_ last hw
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨⟨rfl, all⟩, given⟩, ret⟩ := h
      have one : c.turns call / 2 ^ 1 * 2 ^ 1 + 1 = c.turns call := by omega
      refine walk_sound (mode := { room := 1 }) sized ready rfl (Nat.le_of_eq one) hw hs fun s hs => ?_
      obtain ⟨done, rest⟩ := pass_done sized ready hs all
      have next := gives_sound given hs (fun _ => rfl) (eval_next 1) (within_turns (Nat.le_of_eq one)) done rest
      rw [one] at next
      exact returns_sound ready ret next
    · cases h
  | loop l =>
    simp only [Claim.rest] at h
    split at h
    · rename_i head first hw
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨rfl, h⟩ := h
      split at h
      · rename_i after hl
        refine walk_sound (mode := { room := 0 }) sized ready rfl (Nat.div_mul_le_self _ _) hw hs fun s hs => ?_
        exact loop_sound (n := c.turns call % 2 ^ k - 1) sized ready hl hk hk (by decide) (by simp only [Bound.value]; omega) (Nat.le_refl _) hs
          fun s hs => ends_sound sized ready h hs
      · cases h
    · cases h

/-- What follows the first jump. -/
theorem body_sound (sized : c.sized = true) (ready : c.Ready call rights) {at_ : Nat} {plan : Plan} (h : c.body program at_ S plan = true)
    (some_ : c.turns call ≠ 0) (hs : Holds c call 0 S s) : Reaches program rights (c.Done call) at_ s := by
  cases plan with
  | one l =>
    simp only [Claim.body] at h
    split at h
    · rename_i head first hw
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨rfl, h⟩ := h
      split at h
      · rename_i after hl
        refine walk_sound (mode := { room := 0 }) sized ready rfl (Nat.zero_le _) hw hs fun s hs => ?_
        exact loop_sound (n := c.turns call - 1) sized ready hl trivial trivial (by decide) (by simp only [Bound.value]; omega) (Nat.le_refl _) hs
          fun s hs => ends_sound sized ready h hs
      · cases h
    · cases h
  | long k l join rest =>
    simp only [Claim.body, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨hk0, hk⟩, h⟩ := h
    split at h
    · cases h
    rename_i branch B hw
    refine walk_sound (mode := { room := 0 }) sized ready rfl (Nat.zero_le _) hw hs fun s hs => ?_
    split at h
    · rename_i condition to next hf
      split at h
      · cases h
      rename_i taken few
      have jump := few_sound sized hk few hs some_
      simp only [Bool.and_eq_true] at h
      obtain ⟨⟨short, main⟩, hr⟩ := h
      have pos := Nat.two_pow_pos k
      refine jump_step hf jump ?_
      by_cases less : c.turns call < 2 ^ k
      · -- The kernel goes straight to the rest.
        have zero : c.turns call / 2 ^ k * 2 ^ k = 0 := by rw [Nat.div_eq_of_lt less, Nat.zero_mul]
        have place : (if (decide (c.turns call < 2 ^ k) == taken) = true then to else next) = (if taken = true then (to, next) else (next, to)).1 := by
          cases taken <;> simp [less]
        rw [place]
        split at short
        · rename_i at' J hw'
          simp only [Bool.and_eq_true, decide_eq_true_eq] at short
          obtain ⟨⟨rfl, nothing⟩, given⟩ := short
          refine walk_sound (mode := { room := 0 }) sized ready rfl (Nat.zero_le _) hw' hs.dropFlag fun s hs => ?_
          have := gives_now given hs nothing (eval_settle (b := .zero) trivial rfl) (eval_settle (b := .zero) trivial rfl)
          exact rest_sound sized ready hk hr (by rw [Nat.mod_eq_of_lt less]; exact some_) (zero ▸ this)
        · cases short
      · have place : (if (decide (c.turns call < 2 ^ k) == taken) = true then to else next) = (if taken = true then (to, next) else (next, to)).2 := by
          cases taken <;> simp [less]
        rw [place]
        split at main
        · rename_i head first hw'
          simp only [Bool.and_eq_true, decide_eq_true_eq] at main
          obtain ⟨rfl, main⟩ := main
          refine walk_sound (mode := { room := 0 }) sized ready rfl (Nat.zero_le _) hw' hs.dropFlag fun s hs => ?_
          split at main
          · rename_i after hl
            have quotient : 0 < c.turns call / 2 ^ k := Nat.div_pos (Nat.le_of_not_lt less) pos
            refine loop_sound (n := c.turns call / 2 ^ k - 1) sized ready hl trivial hk pos
              (by simp only [Bound.value]; rw [Nat.zero_add, Nat.sub_add_cancel quotient, Nat.mul_comm]) (Nat.div_mul_le_self _ _) hs fun s hs => ?_
            split at main
            · rename_i branch' A hw''
              refine walk_sound (mode := { room := 0 }) sized ready rfl (Nat.div_mul_le_self _ _) hw'' hs fun s hs => ?_
              split at main
              · rename_i condition' exit next' hf'
                simp only [Bool.and_eq_true, decide_eq_true_eq] at main
                obtain ⟨⟨⟨⟨left_, nothing⟩, end_⟩, rfl⟩, given⟩ := main
                refine jump_step hf' (nothingLeft_sound hk left_ hs) ?_
                by_cases none_ : c.turns call % 2 ^ k = 0
                · have whole : c.turns call / 2 ^ k * 2 ^ k = c.turns call := by have := Nat.div_add_mod' (c.turns call) (2 ^ k); omega
                  simp only [none_, decide_true, ite_true]
                  exact ends_sound sized ready end_ (Holds.dropFlag (whole ▸ hs))
                · simp only [none_, decide_false, Bool.false_eq_true, ite_false]
                  exact rest_sound sized ready hk hr none_ (gives_now given hs nothing (fun _ => rfl) (fun _ => rfl))
              · cases main
            · cases main
          · cases main
        · cases main
    · cases h

theorem first_holds (call : Call) : Holds c call 0 .first call.state := by
  refine ⟨by omega, fun r e hr => ?_, fun r v hr => ?_, (fun e he => by cases he), (fun w hw => by cases hw), (fun w hw => by cases hw), fun _ _ => rfl,
    (fun _ _ _ hq => by omega), fun _ _ _ _ _ _ => rfl, (fun w hw => by cases hw)⟩
  · simp only [Symbolic.register, Symbolic.first, Array.getElem?_map, Array.getElem?_range] at hr
    split at hr
    · rename_i small
      cases hr
      rw [Linear.eval_name, names_register c call 0 small]
    · cases hr
  · simp only [Symbolic.vectorRegister, Symbolic.first, Array.getElem?_replicate] at hr
    split at hr <;> cases hr

/-- A kernel that passes the check is correct: for every call that keeps the rules of the caller, the
machine makes only steps that it has the right to, returns, and leaves the promised answer. -/
theorem Claim.check_sound {plan : Plan} (h : c.check program plan = true) : c.Correct program := by
  intro call rights ready
  simp only [Claim.check, Bool.and_eq_true] at h
  obtain ⟨sized, h⟩ := h
  split at h
  · cases h
  rename_i branch S hw
  refine walk_sound (mode := { room := 0 }) sized ready rfl (Nat.zero_le _) hw (first_holds call) fun s hs => ?_
  split at h
  · rename_i exit next hf
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨zero, nothing⟩, exit_⟩, h⟩ := h
    have flag : s.zero = _ := hs.flag _ zero
    rw [Linear.eval_name, names_passes, ofNat_zero (turns_lt c call)] at flag
    refine jump_step hf (by rw [Condition.holds, flag, Option.map_some]) ?_
    by_cases none_ : call.count / c.pass = 0
    · have : Holds c call (c.turns call) S s := by rw [Claim.turns, none_]; exact hs
      simpa [none_] using ends_sound sized ready exit_ this.dropFlag
    · simpa [none_] using body_sound sized ready h none_ hs
  · cases h

end Kernels

#print axioms Kernels.Claim.check_sound
