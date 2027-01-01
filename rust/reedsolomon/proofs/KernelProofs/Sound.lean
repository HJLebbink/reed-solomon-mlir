import KernelProofs.Steps

/-!
The main theorem: a kernel that passes the check is correct for every call.
-/

namespace Kernels

variable {c : Claim} {call : Call} {rights : Rights} {i : Nat} {S T : Symbolic} {s : State} {program : Program}

/-! ### From one pass to the next -/

theorem names_other {n j : Nat} (h : n ≠ current) : c.names call i n = c.names call j n := by
  simp only [Claim.names, h, ite_false]

theorem names_next : c.names call (i + 1) current = c.names call i current + 1 := by
  rw [names_current, names_current, BitVec.ofNat_add]; rfl

theorem value_next : ∀ parts : List (Nat × Word), Linear.value (c.names call (i + 1)) parts
    = Linear.value (c.names call i) parts + (parts.filter fun p => p.1 = current).foldr (fun p s => p.2 + s) 0
  | [] => by simp [Linear.value]
  | (n, times) :: rest => by
    simp only [Linear.value, value_next rest]
    by_cases h : n = current
    · subst h
      simp only [List.filter_cons, decide_true, ite_true, List.foldr_cons, names_next, BitVec.mul_add]
      ac_rfl
    · simp only [List.filter_cons, h, decide_false, Bool.false_eq_true, ite_false, names_other (j := i) h]
      ac_rfl

theorem eval_next (e : Linear) : e.next.eval (c.names call i) = e.eval (c.names call (i + 1)) := by
  simp only [Linear.eval, Linear.next, value_next]; ac_rfl

theorem eval_atFirst (e : Linear) : e.atFirst.eval (c.names call 0) = e.eval (c.names call 0) := by
  obtain ⟨constant, parts⟩ := e
  simp only [Linear.eval, Linear.atFirst]
  congr 1
  induction parts with
  | nil => rfl
  | cons p rest ih =>
    obtain ⟨n, times⟩ := p
    by_cases h : n = current
    · subst h
      simp only [List.filter_cons, ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true, ite_false, ih, Linear.value, names_current]
      simp
    · simp only [List.filter_cons, ne_eq, h, not_false_eq_true, decide_true, ite_true, Linear.value, ih]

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

/-! ### The answer of a pass -/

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

/-- After a pass, the outputs hold the answers of one more pass. -/
theorem pass_done (sized : c.sized = true) (ready : c.Ready call rights) (h : Holds c call i S s) (all : c.passDone S = true) :
    ∀ o, o < c.outputs → ∀ q, q < (i + 1) * c.pass → s.memory (call.place (c.inputs + o) q) = c.answer call o q := by
  intro o ho q hq
  obtain ⟨wide, hp, hp', hm, -, -⟩ := sizes sized
  by_cases before : q < i * c.pass
  · exact h.done o ho q before
  · rw [Nat.add_mul, Nat.one_mul] at hq
    simp only [Claim.passDone, List.all_eq_true, List.any_eq_true, List.mem_range, decide_eq_true_eq] at all
    have hw : 0 < c.width := by omega
    have parts : c.pass / c.width * c.width = c.pass := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hm)
    let t := q - i * c.pass
    have ht : t < c.pass := by omega
    obtain ⟨w, hw', h1, h2, h3⟩ := all o ho (t / c.width) (Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, parts]; exact ht))
    have split_ : t / c.width * c.width + t % c.width = t := Nat.div_add_mod' t c.width
    have hk : t % c.width < c.width := Nat.mod_lt _ hw
    obtain ⟨-, -, -, h4⟩ := h.written w hw'
    have := h4 _ hk
    rw [h1, h2, h3, show i * c.pass + t / c.width * c.width + t % c.width = q by omega] at this
    rw [this, Value.lane, expected_sound ready ho (by omega) _ _ (Nat.le_refl _),
      show i * c.pass + t / c.width * c.width + t % c.width = q by omega]
    rfl

/-! ### The end -/

theorem ends_sound (sized : c.sized = true) (ready : c.Ready call rights) {at_ : Nat} (hi : i = call.count / c.pass)
    (h : c.ends program at_ S = true) (holds : Holds c call i S s) : Reaches program rights (c.Done call) at_ s := by
  simp only [Claim.ends] at h
  split at h
  · rename_i end_ T hw
    refine walk_sound sized ready rfl (fun h => by cases h) hw holds fun t ht => ?_
    simp only [Bool.and_eq_true, decide_eq_true_eq, Option.map_eq_some_iff] at h
    obtain ⟨⟨⟨⟨instruction, next⟩, hf, h1⟩, h2⟩, h3⟩ := h
    simp only at h1
    subst h1
    simp only [Symbolic.finished, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h2
    obtain ⟨top, registers⟩ := h2
    have top : t.general stackPointer = call.state.general stackPointer := by
      rw [ht.general _ _ top, Linear.eval_name, names_register c call i (by decide)]
    have back : (t.load rights (call.state.general stackPointer) 8).map wordOf
        = some (wordOf fun k => call.state.memory (call.state.general stackPointer + BitVec.ofNat 64 k)) := by
      rw [load_eq fun k hk => (ready.back k hk).1, Option.map_some]
      exact congrArg some (wordOf_congr fun k hk => ht.kept _ (ready.back k hk).2)
    refine ⟨_, { t with general := set t.general stackPointer (call.state.general stackPointer + 8) },
      .back (by simp only [Program.step, hf, Option.bind_some, Instruction.run, top, back, Option.map_some]), rfl, rfl, fun r hr => ?_, fun o ho q hq => ?_,
      fun o ho q h1 h2 => ?_, ht.kept⟩
    · have small : r < 16 ∧ r ≠ stackPointer := by
        simp only [Claim.keptRegisters, List.mem_cons, List.not_mem_nil, or_false] at hr
        unfold stackPointer; omega
      show set t.general stackPointer _ r = _
      rw [set, ite_eq_right small.2, ht.general _ _ (registers r hr), Linear.eval_name, names_register c call i small.1]
    · exact ht.done o ho q (by rw [hi]; exact hq)
    · exact ht.rest o ho q (by rw [hi]; exact h1) h2 fun w hw => by rw [h3] at hw; cases hw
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

theorem toNat_zero : (0 : Word).toNat = 0 := rfl
theorem toNat_one : (1 : Word).toNat = 1 := rfl

theorem lastPass_zero {n : Nat} (hi : i < n) (hn : n = call.count / c.pass) : (lastPass.eval (c.names call i) == 0) = decide (i + 1 = n) := by
  have small : n < 2 ^ 64 := by rw [hn]; exact Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (count_lt call)
  rw [lastPass, Linear.eval_sub, Linear.eval_sub, Linear.eval_name, Linear.eval_name, Linear.eval_number, names_passes, names_current, ← hn]
  by_cases h : i + 1 = n
  · subst h
    rw [BitVec.ofNat_add]
    simp only [decide_true, beq_iff_eq]
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_sub, BitVec.toNat_add, BitVec.toNat_ofNat, toNat_zero, toNat_one]
    omega
  · simp only [h, decide_false, beq_eq_false_iff_ne, ne_eq]
    intro e
    have := congrArg BitVec.toNat e
    simp only [BitVec.toNat_sub, BitVec.toNat_ofNat, toNat_zero, toNat_one] at this
    omega

/-- A kernel that passes the check is correct: for every call that keeps the rules of the caller, the
machine makes only steps that it has the right to, returns, and leaves the promised answer. -/
theorem Claim.check_sound {plan : Plan} (h : c.check program plan = true) : c.Correct program := by
  intro call rights ready
  simp only [Claim.check, Bool.and_eq_true] at h
  obtain ⟨sized, h⟩ := h
  split at h
  · cases h
  rename_i branch S hw
  refine walk_sound (mode := { data := false }) sized ready rfl (fun h => by cases h) hw (first_holds call) fun s hs => ?_
  split at h
  · rename_i exit next hf
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨zero, nothing⟩, exit_⟩, h⟩ := h
    have flag := hs.zero _ zero
    rw [Linear.eval_name, names_passes] at flag
    have small : call.count / c.pass < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (count_lt call)
    have flag : s.zero = some (decide (call.count / c.pass = 0)) := by
      rw [flag]; congr 1
      by_cases e : call.count / c.pass = 0
      · simp [e]
      · simp only [e, decide_false, beq_eq_false_iff_ne, ne_eq]
        intro e'
        have := congrArg BitVec.toNat e'
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt small] at this
        exact e this
    by_cases none_ : call.count / c.pass = 0
    · refine .step (next := exit) (s' := s) (by rw [Program.step, hf]; simp [Instruction.run, flag, none_]) ?_
      exact ends_sound sized ready none_.symm exit_ hs.dropZero
    refine .step (next := next) (s' := s) (by rw [Program.step, hf]; simp [Instruction.run, flag, none_]) ?_
    split at h
    · cases h
    rename_i head F hw
    refine walk_sound (mode := { data := false }) sized ready rfl (fun h => by cases h) hw hs fun s hs => ?_
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨start, nothing⟩, given⟩, h⟩ := h
    subst start
    split at h
    · cases h
    rename_i jump L hw
    split at h
    · rename_i again after hf
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨⟨⟨rfl, zero⟩, all⟩, given'⟩, end_⟩ := h
      have start : Holds c call 0 plan.always s := gives_sound given hs eval_atFirst eval_atFirst (by omega) (fun _ _ _ hq => by omega)
        fun o ho q h1 h2 => hs.rest o ho q h1 h2 fun w hw => by rw [nothing] at hw; cases hw
      have hp := (sizes sized).2.1
      -- One pass, from its start to the jump at its end.
      have pass : ∀ i, i < call.count / c.pass → ∀ s, Holds c call i plan.always s →
          (∀ s, Holds c call (i + 1) plan.always s →
            Reaches program rights (c.Done call) (if i + 1 = call.count / c.pass then after else plan.start) s) →
          Reaches program rights (c.Done call) plan.start s := by
        intro i hi s hs goal
        refine walk_sound (mode := { data := true }) sized ready rfl (fun _ => hi) hw hs fun s hs => ?_
        have flag := hs.zero _ zero
        rw [lastPass_zero hi rfl] at flag
        have within : (i + 1) * c.pass ≤ call.count :=
          Nat.le_trans (Nat.mul_le_mul_right _ hi) (Nat.div_mul_le_self _ _)
        have next := gives_sound given' hs (fun _ => rfl) eval_next within (pass_done sized ready hs all) fun o ho q h1 h2 => by
          rw [Nat.add_mul, Nat.one_mul] at h1
          exact hs.rest o ho q (by omega) h2 fun w hw' => by have := (hs.written w hw').2.1; omega
        refine .step (s' := s) ?_ (goal s next)
        by_cases e : i + 1 = call.count / c.pass <;> simp [Program.step, hf, Instruction.run, flag, e]
      -- The rest of the run, from the start of any pass, by the count of passes that are left.
      suffices all_ : ∀ left i, i + (left + 1) = call.count / c.pass → ∀ s, Holds c call i plan.always s →
          Reaches program rights (c.Done call) plan.start s by
        exact all_ (call.count / c.pass - 1) 0 (by rw [Nat.zero_add, Nat.sub_add_cancel (Nat.pos_of_ne_zero none_)]) s start
      intro left
      induction left with
      | zero =>
        intro i hi s hs
        refine pass i (by omega) s hs fun s hs => ?_
        rw [ite_eq_left hi]
        exact ends_sound sized ready hi end_ hs
      | succ left ih =>
        intro i hi s hs
        refine pass i (by omega) s hs fun s hs => ?_
        rw [ite_eq_right (by omega)]
        exact ih (i + 1) (by omega) s hs
    · cases h
  · cases h

end Kernels

#print axioms Kernels.Claim.check_sound
