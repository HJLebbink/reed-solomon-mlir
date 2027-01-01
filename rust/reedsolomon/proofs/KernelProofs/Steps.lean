import KernelProofs.Holds

/-!
The symbolic machine follows the real one: through a write, through one instruction, and through a run.
-/

namespace Kernels

variable {c : Claim} {call : Call} {rights : Rights} {i : Nat} {S S' : Symbolic} {s : State} {program : Program} {mode : Mode}

/-! ### Writes -/

theorem apart_spec {p a q b : Nat} (h : Symbolic.apart p a q b = true) : p + a ≤ q ∨ q + b ≤ p := by
  simpa [Symbolic.apart] using h

/-- After a write to the stack, the state without what the write covers still holds. -/
theorem Holds.writeStack (sized : c.sized = true) (ready : c.Ready call rights) (h : Holds c call i S s) {p n : Nat} (hp : p + n ≤ c.frame)
    (bytes : Nat → Byte) :
    Holds c call i (S.forget c p n) { s with memory := put s.memory (c.low call + BitVec.ofNat 64 p) n bytes } := by
  obtain ⟨-, -, -, -, hf, -⟩ := sizes sized
  have out : ∀ a, ¬ c.InFrame call a → put s.memory (c.low call + BitVec.ofNat 64 p) n bytes a = s.memory a := fun a ha =>
    put_outside _ _ fun hb => ha (in_frame_of c call a hp hb)
  have own : ∀ q k size, k < size → q + size ≤ c.frame → (q + size ≤ p ∨ p + n ≤ q) →
      put s.memory (c.low call + BitVec.ofNat 64 p) n bytes (c.low call + BitVec.ofNat 64 q + BitVec.ofNat 64 k)
        = s.memory (c.low call + BitVec.ofNat 64 q + BitVec.ofNat 64 k) := by
    intro q k size hk hq ha
    refine put_outside _ _ fun hb => ?_
    rw [ofNat_step] at hb
    have := near _ (by omega) (by omega) hb
    omega
  refine ⟨h.within, h.general, h.vector, h.flag, fun w hw => ?_, fun w hw => ?_, fun a ha => ?_, fun o ho q hq => ?_, fun o ho q h1 h2 h3 => ?_, fun w hw => ?_⟩
  · obtain ⟨hw, ha⟩ := List.mem_filter.mp hw
    obtain ⟨h1, h2⟩ := h.words w hw
    refine ⟨h1, ?_⟩
    rw [← h2]
    exact wordOf_congr fun k hk => own _ _ 8 hk h1 (apart_spec ha)
  · obtain ⟨hw, ha⟩ := List.mem_filter.mp hw
    obtain ⟨h1, h2⟩ := h.vectors w hw
    refine ⟨h1, fun k hk => ?_⟩
    rw [← h2 k hk]
    exact own _ _ c.width hk h1 (apart_spec ha)
  · rw [← h.kept a ha]; exact out a ha.1
  · rw [← h.done o ho q hq]; exact out _ (ready.outputs o ho q (Nat.lt_of_lt_of_le hq h.within)).2.2.1
  · rw [← h.rest o ho q h1 h2 h3]; exact out _ (ready.outputs o ho q h2).2.2.1
  · obtain ⟨h1, h3, h4⟩ := h.written w hw
    refine ⟨h1, h3, fun k hk => ?_⟩
    rw [← h4 k hk]
    exact out _ (ready.outputs _ h1 _ (by omega)).2.2.1

theorem add_diff (a b : Word) : a + (b - a) = b := by rw [BitVec.add_comm, BitVec.sub_add_cancel]

/-- What a write to the stack leaves at its own bytes. -/
theorem put_stack {memory : Word → Byte} {a : Word} {n : Nat} (hn : n ≤ 2 ^ 64) (bytes : Nat → Byte) {k : Nat} (hk : k < n) :
    put memory a n bytes (a + BitVec.ofNat 64 k) = bytes k := put_inside _ _ _ hk (by omega)

theorem writeWord_sound (sized : c.sized = true) (ready : c.Ready call rights) (h : Holds c call i S s) {spot : Spot} {e : Linear}
    (hw : c.writeWord S e spot = some S') :
    ∃ memory, s.store rights ((c.addressOf spot).eval (c.names call i)) 8 (byteOf (e.eval (c.names call i))) = some { s with memory := memory }
      ∧ Holds c call i S' { s with memory := memory } := by
  cases spot with
  | frame p =>
    simp only [Claim.writeWord, Option.ite_none_right_eq_some, Option.some.injEq] at hw
    obtain ⟨hp, rfl⟩ := hw
    have next := h.writeStack sized ready hp (byteOf (e.eval (c.names call i)))
    refine ⟨_, by rw [address_frame, store_eq fun k hk => by rw [ofNat_step]; exact (ready.stack _ (by omega)).2], ?_⟩
    refine ⟨next.within, next.general, next.vector, next.flag, fun w hw => ?_, next.vectors, next.kept, next.done, next.rest, next.written⟩
    rcases List.mem_cons.mp hw with rfl | hw
    · refine ⟨hp, ?_⟩
      rw [wordOf_congr fun k hk => put_stack (by decide) _ hk, wordOf_byteOf]
    · exact next.words w hw
  | header => cases hw
  | factor => cases hw
  | data => cases hw

theorem writeVector_sound (sized : c.sized = true) (ready : c.Ready call rights) (h : Holds c call i S s)
    (during : i + mode.room ≤ call.count / c.pass) {spot : Spot} {v : Value} {lanes : Nat → Byte}
    (hv : ∀ k, k < c.width → lanes k = v.lane (c.meaning call i) k) (hw : c.writeVector mode S v spot = some S') :
    ∃ memory, s.store rights ((c.addressOf spot).eval (c.names call i)) c.width lanes = some { s with memory := memory }
      ∧ Holds c call i S' { s with memory := memory } := by
  obtain ⟨wide, hp, hp', -, hf, -⟩ := sizes sized
  cases spot with
  | frame p =>
    simp only [Claim.writeVector, Option.ite_none_right_eq_some, Option.some.injEq] at hw
    obtain ⟨hp, rfl⟩ := hw
    have next := h.writeStack sized ready hp lanes
    refine ⟨_, by rw [address_frame, store_eq fun k hk => by rw [ofNat_step]; exact (ready.stack _ (by omega)).2], ?_⟩
    refine ⟨next.within, next.general, next.vector, next.flag, next.words, fun w hw => ?_, next.kept, next.done, next.rest, next.written⟩
    rcases List.mem_cons.mp hw with rfl | hw
    · refine ⟨hp, fun k hk => ?_⟩
      exact (put_stack (by omega) _ hk).trans (hv k hk)
    · exact next.vectors w hw
  | header => cases hw
  | factor => cases hw
  | data r d =>
    simp only [Claim.writeVector, Option.ite_none_right_eq_some, Option.some.injEq] at hw
    obtain ⟨⟨hr, ho, hd, hfresh⟩, rfl⟩ := hw
    generalize hoo : r - c.inputs = o at *
    have hr' : r = c.inputs + o := by omega
    subst hr'
    have hc := count_lt call
    have last := room_inside (call := call) during hd
    have rightful := fun k (hk : k < c.width) => ready.outputs o ho (i * c.pass + d + k) (by omega)
    refine ⟨_, by rw [address_data, store_eq fun k hk => by rw [place_step]; exact (rightful k hk).2.1], ?_⟩
    -- A byte that is not in output `o` keeps its value, and so does a byte of output `o` outside the vector.
    have out : ∀ a, ¬ c.InOutput call o a → put s.memory (call.place (c.inputs + o) (i * c.pass + d)) c.width lanes a = s.memory a := fun a ha =>
      put_outside _ _ fun hb => ha (in_output_of c call o a last hb)
    have own : ∀ p, p < c.outputs → ∀ q, q < call.count → (p = o → q < i * c.pass + d ∨ i * c.pass + d + c.width ≤ q) →
        put s.memory (call.place (c.inputs + o) (i * c.pass + d)) c.width lanes (call.place (c.inputs + p) q) = s.memory (call.place (c.inputs + p) q) := by
      intro p hp q hq ha
      by_cases same : p = o
      · subst same
        refine put_outside _ _ fun hb => ?_
        have := near _ (by omega) (by omega) hb
        have := ha rfl
        omega
      · exact out _ ((ready.outputs p hp q hq).2.2.2 o ho (Ne.symm same))
    have frame : ∀ p, p < c.frame → put s.memory (call.place (c.inputs + o) (i * c.pass + d)) c.width lanes (c.low call + BitVec.ofNat 64 p)
        = s.memory (c.low call + BitVec.ofNat 64 p) := by
      intro p hp
      refine put_outside _ _ fun hb => ?_
      generalize ht : (c.low call + BitVec.ofNat 64 p - call.place (c.inputs + o) (i * c.pass + d)).toNat = t at hb
      have at_ : c.low call + BitVec.ofNat 64 p = call.place (c.inputs + o) (i * c.pass + d + t) := by
        rw [← place_step, ← ht, BitVec.ofNat_toNat, BitVec.setWidth_eq, add_diff]
      refine (rightful t hb).2.2.1 ?_
      rw [← at_, Claim.InFrame, add_sub_word, BitVec.toNat_ofNat]
      omega
    refine ⟨h.within, h.general, h.vector, h.flag, fun w hw => ?_, fun w hw => ?_, fun a ha => ?_, fun p hp q hq => ?_, fun p hp q h1 h2 h3 => ?_, fun w hw => ?_⟩
    · obtain ⟨h1, h2⟩ := h.words w hw
      refine ⟨h1, ?_⟩
      rw [← h2]
      exact wordOf_congr fun k hk => by rw [ofNat_step]; exact frame _ (by omega)
    · obtain ⟨h1, h2⟩ := h.vectors w hw
      refine ⟨h1, fun k hk => ?_⟩
      rw [← h2 k hk, ofNat_step]; exact frame _ (by omega)
    · rw [← h.kept a ha]; exact out a (ha.2 o ho)
    · have inside := Nat.lt_of_lt_of_le hq h.within
      rw [← h.done p hp q hq]; exact own p hp q inside fun _ => by omega
    · have new := h3 (o, d, v) List.mem_cons_self
      rw [← h.rest p hp q h1 h2 fun w hw => h3 w (List.mem_cons_of_mem _ hw)]
      exact own p hp q h2 fun same => by simp only [same, true_and] at new; omega
    · rcases List.mem_cons.mp hw with rfl | hw
      · refine ⟨ho, last, fun k hk => ?_⟩
        rw [← place_step call (c.inputs + o) (i * c.pass + d) k]
        exact (put_inside _ _ _ hk (by omega)).trans (hv k hk)
      · obtain ⟨h1, h3, h4⟩ := h.written w hw
        refine ⟨h1, h3, fun k hk => ?_⟩
        rw [← h4 k hk]
        exact own _ h1 _ (by omega) fun same => by have := fresh_spec hfresh hw same; omega

/-! ### Numbers of passes -/

theorem plus_zero (a : Word) : a + 0 = a := BitVec.add_zero a

theorem low32_ofNat (n : Nat) : low32 (BitVec.ofNat 64 n) = BitVec.ofNat 64 (n % 2 ^ 32) := by
  apply BitVec.eq_of_toNat_eq
  simp only [low32, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
  omega

theorem shiftLeft_times (a : Word) (n : Nat) : a <<< n = BitVec.ofNat 64 (2 ^ n) * a + 0 := by
  apply BitVec.eq_of_toNat_eq
  rw [plus_zero, BitVec.toNat_shiftLeft, BitVec.toNat_mul, BitVec.toNat_ofNat, Nat.shiftLeft_eq, Nat.mod_mul_mod, Nat.mul_comm]

theorem low32_small {n m : Nat} (h : n * 2 ^ m < 2 ^ 32) :
    low32 (BitVec.ofNat 64 (2 ^ m) * BitVec.ofNat 64 n + 0) = BitVec.ofNat 64 (2 ^ m) * BitVec.ofNat 64 n + 0 := by
  rw [plus_zero, ← BitVec.ofNat_mul, low32_ofNat, Nat.mul_comm, Nat.mod_eq_of_lt h]

theorem and_multiple (n : Nat) (h : n < 2 ^ 64) {k : Nat} (hk : k < 64) :
    BitVec.ofNat 64 n &&& -BitVec.ofNat 64 (2 ^ k) = BitVec.ofNat 64 (n / 2 ^ k * 2 ^ k) := by
  have big : 2 ^ 64 = 2 ^ k * 2 ^ (64 - k) := by rw [← Nat.pow_add]; congr 1; omega
  have pos := Nat.two_pow_pos k
  have small : 2 ^ k < 2 ^ 64 := Nat.pow_lt_pow_right (by decide) hk
  have mask : (-BitVec.ofNat 64 (2 ^ k)).toNat = (2 ^ (64 - k) - 1) <<< k := by
    rw [BitVec.toNat_neg, BitVec.toNat_ofNat, Nat.mod_eq_of_lt small, Nat.mod_eq_of_lt (by omega), Nat.shiftLeft_eq, Nat.sub_mul, Nat.one_mul,
      Nat.mul_comm, ← big]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_and, mask, BitVec.toNat_ofNat, BitVec.toNat_ofNat, Nat.mod_eq_of_lt h,
    Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.div_mul_le_self n (2 ^ k)) h), ← Nat.shiftRight_eq_div_pow, ← Nat.shiftLeft_eq]
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_and, Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one, Nat.testBit_shiftRight]
  by_cases above : i ≥ k
  · by_cases inside : i < 64
    · simp [above, show i - k < 64 - k by omega, show k + (i - k) = i by omega]
    · have : n.testBit i = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) (by omega)))
      simp [above, this, show k + (i - k) = i by omega]
  · simp [above]

theorem and_rest (n : Nat) {k : Nat} (hk : k < 32) :
    low32 (BitVec.ofNat 64 (n % 2 ^ 32)) &&& (BitVec.ofNat 32 (2 ^ k - 1)).setWidth 64 = BitVec.ofNat 64 (n % 2 ^ k) := by
  have small : 2 ^ k < 2 ^ 32 := Nat.pow_lt_pow_right (by decide) hk
  have pos := Nat.two_pow_pos k
  apply BitVec.eq_of_toNat_eq
  rw [low32_ofNat, BitVec.toNat_and, BitVec.toNat_ofNat, BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt (show 2 ^ k - 1 < 2 ^ 32 by omega), Nat.mod_eq_of_lt (show 2 ^ k - 1 < 2 ^ 64 by omega),
    Nat.mod_eq_of_lt (show n % 2 ^ 32 % 2 ^ 32 < 2 ^ 64 by omega), Nat.mod_mod, Nat.and_two_pow_sub_one_eq_mod,
    Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (Nat.le_of_lt hk))]
  have := Nat.mod_lt n pos
  exact (Nat.mod_eq_of_lt (by omega)).symm

/-! ### One instruction -/

theorem repeated_lane (m : Meaning) (w : Word) (k : Nat) : (repeated w).lane m k = byteOf w (k % 8) := by
  simp only [repeated]
  split
  · rename_i h
    have := List.all_eq_true.mp h (k % 8) (List.mem_range.mpr (Nat.mod_lt _ (by decide)))
    exact (eq_of_beq this).symm
  · rfl

theorem vectorSource_sound (sized : c.sized = true) (ready : c.Ready call rights) (strict : mode.loose = false) (h : Holds c call i S s)
    (during : i + mode.room ≤ call.count / c.pass) {source : VectorSource} {v : Value} (hs : c.vectorSource program mode S source = some v) :
    ∃ lanes, source.read program rights s = some lanes ∧ ∀ k, k < c.width → lanes k = v.lane (c.meaning call i) k := by
  cases source with
  | register r => exact ⟨_, rfl, h.vector r v hs⟩
  | memory a count =>
    simp only [Claim.vectorSource, Option.bind_eq_some_iff] at hs
    obtain ⟨spot, hf, hr⟩ := hs
    obtain ⟨bytes, hl, hb⟩ := readVector_sound sized ready h during hr
    exact ⟨_, by rw [VectorSource.read, find_eval h strict hf, hl, Option.map_some], hb⟩
  | constant at_ count =>
    simp only [Claim.vectorSource, Option.ite_none_right_eq_some, Option.some.injEq, Bool.and_eq_true] at hs
    obtain ⟨⟨h1, h2⟩, rfl⟩ := hs
    refine ⟨_, by rw [VectorSource.read, ite_eq_left fun k hk => List.all_eq_true.mp h1 k (List.mem_range.mpr hk)], fun k hk => ?_⟩
    rw [repeated_lane]
    exact eq_of_beq (List.all_eq_true.mp h2 k (List.mem_range.mpr hk))

theorem sources_sound (sized : c.sized = true) (ready : c.Ready call rights) (strict : mode.loose = false) (h : Holds c call i S s)
    (during : i + mode.room ≤ call.count / c.pass) : ∀ {sources : List VectorSource} {values : List Value},
    sources.mapM (c.vectorSource program mode S) = some values →
    ∃ lanes, sources.mapM (fun source => source.read program rights s) = some lanes ∧
      Each (fun v f => ∀ k, k < c.width → f k = Value.lane (c.meaning call i) v k) values lanes
  | [], _, e => by simp at e; subst e; exact ⟨[], by simp, .nil⟩
  | source :: sources, _, e => by
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at e
    obtain ⟨v, hv, values, hs, rfl⟩ := e
    obtain ⟨f, hf, hl⟩ := vectorSource_sound sized ready strict h during hv
    obtain ⟨lanes, hls, each⟩ := sources_sound sized ready strict h during hs
    exact ⟨f :: lanes, by simp [hf, hls], .cons hl each⟩

theorem compute_sound (sized : c.sized = true) (ready : c.Ready call rights) (strict : mode.loose = false) (h : Holds c call i S s)
    (during : i + mode.room ≤ call.count / c.pass) {target : Nat} {operation : Operation} {sources : List VectorSource}
    (hs : (((sources.mapM (c.vectorSource program mode S)).bind (operate operation)).map fun v => S.setVector target (some v)) = some S') :
    ∃ s', (Instruction.vector target c.width operation sources).run program rights next s = some (.go next, s') ∧ Holds c call i S' s' := by
  simp only [Option.map_eq_some_iff, Option.bind_eq_some_iff] at hs
  obtain ⟨v, ⟨values, hv, ho⟩, rfl⟩ := hs
  obtain ⟨lanes, hl, each⟩ := sources_sound sized ready strict h during hv
  obtain ⟨wide, -⟩ := sizes sized
  refine ⟨_, by rw [Instruction.run, hl, Option.map_some], h.setVector fun k hk => ?_⟩
  rw [ite_eq_left hk]
  exact operate_sound (by omega) ho each k hk

/-- One step of the symbolic machine is one step of the real machine. -/
theorem step_sound (sized : c.sized = true) (ready : c.Ready call rights) (strict : mode.loose = false) (h : Holds c call i S s)
    (during : i + mode.room ≤ call.count / c.pass) {instruction : Instruction} {next : Nat} (hs : c.step program mode instruction S = some S') :
    ∃ s', instruction.run program rights next s = some (.go next, s') ∧ Holds c call i S' s' := by
  cases instruction with
  | move target source =>
    by_cases hr : ∃ r, source = .register r
    · obtain ⟨r, rfl⟩ := hr
      cases hs
      exact ⟨_, rfl, h.setGeneral (h.general r)⟩
    · have : c.step program mode (.move target source) S = (c.source mode S source).map fun e => S.setGeneral target (some e) := by
        cases source with
        | register r => exact absurd ⟨r, rfl⟩ hr
        | number => rfl
        | memory => rfl
      rw [this, Option.map_eq_some_iff] at hs
      obtain ⟨e, he, rfl⟩ := hs
      exact ⟨_, by rw [Instruction.run, source_sound ready h strict he, Option.map_some], h.setGeneral fun _ h => by cases h; rfl⟩
  | save target source =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff] at hs
    obtain ⟨e, he, spot, hf, hw⟩ := hs
    obtain ⟨memory, hm, h'⟩ := writeWord_sound sized ready h hw
    exact ⟨_, by rw [Instruction.run, find_eval h strict hf, h.general _ e he, hm, Option.map_some], h'⟩
  | address target source =>
    simp only [Claim.step, Option.map_eq_some_iff] at hs
    obtain ⟨e, he, rfl⟩ := hs
    exact ⟨_, rfl, h.setGeneral fun _ h' => by cases h'; exact address_eval h he⟩
  | add target source =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hs
    obtain ⟨a, ha, b, hb, rfl⟩ := hs
    exact ⟨_, by rw [Instruction.run, source_sound ready h strict hb, Option.map_some], h.answer (by rw [Linear.eval_add, h.general _ a ha])⟩
  | sub target source =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hs
    obtain ⟨a, ha, b, hb, rfl⟩ := hs
    exact ⟨_, by rw [Instruction.run, source_sound ready h strict hb, Option.map_some], h.answer (by rw [Linear.eval_sub, h.general _ a ha])⟩
  | subMemory target value =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hs
    obtain ⟨spot, hf, e, he, S1, hw, rfl⟩ := hs
    obtain ⟨memory, hm, h'⟩ := writeWord_sound sized ready h hw
    rw [Linear.eval_sub, Linear.eval_number] at hm
    refine ⟨_, by rw [Instruction.run, find_eval h strict hf, readWord_sound ready h he, Option.bind_some, hm, Option.map_some], ?_⟩
    exact h'.result (by rw [Linear.eval_sub, Linear.eval_number])
  | compare left right =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hs
    obtain ⟨a, ha, b, hb, rfl⟩ := hs
    exact ⟨_, by rw [Instruction.run, source_sound ready h strict hb, Option.map_some], h.setFlags ⟨by rw [h.general _ a ha], by rw [h.general _ a ha]⟩⟩
  | shiftRight target count =>
    simp only [Claim.step, Option.ite_none_right_eq_some, Option.some.injEq] at hs
    obtain ⟨⟨hr, hp, h1, h2⟩, rfl⟩ := hs
    refine ⟨_, by rw [Instruction.run, ite_eq_left ⟨h1, h2⟩], h.answer ?_⟩
    rw [h.general _ _ hr, Linear.eval_name, Linear.eval_name, names_passes, names_register c call i (by decide)]
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hp, BitVec.toNat_ofNat]
    exact (Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (count_lt call))).symm
  | moveLow target source =>
    simp only [Claim.step, Option.ite_none_right_eq_some, Option.some.injEq] at hs
    obtain ⟨hr, rfl⟩ := hs
    refine ⟨_, rfl, h.setGeneral fun _ h' => ?_⟩
    cases h'
    rw [h.general _ _ hr, Linear.eval_name, Linear.eval_name, names_passes, names_low]
    exact low32_ofNat _
  | testByte source mask =>
    simp only [Claim.step, Option.ite_none_right_eq_some, Option.some.injEq] at hs
    obtain ⟨he, rfl⟩ := hs
    cases source with
    | register r =>
      refine ⟨_, rfl, h.setFlags ?_⟩
      have := h.general _ _ he
      rw [Linear.eval_name] at this
      exact ⟨by rw [this], by rw [this]⟩
    | number => cases he
    | memory a =>
      simp only [Claim.lowByte, Option.bind_eq_some_iff] at he
      obtain ⟨spot, hf, he⟩ := he
      cases spot with
      | frame p =>
        obtain ⟨hp, hw⟩ := h.words _ (mem_of_lookup he)
        rw [Linear.eval_name] at hw
        simp only at hp
        refine ⟨_, by
          simp only [Instruction.run]
          rw [find_eval h strict hf, address_frame, load_eq fun k hk => by rw [ofNat_step]; exact (ready.stack _ (by omega)).1]
          rfl, h.setFlags ?_⟩
        have : s.memory (c.low call + BitVec.ofNat 64 p + BitVec.ofNat 64 0) = byteOf (c.names call i 8) 0 := by
          rw [← hw, byteOf_wordOf _ (by decide)]
        exact ⟨congrArg (fun b => some (b &&& mask == 0)) this, congrArg (fun b => some ((b &&& mask).getLsbD 7)) this⟩
      | header => cases he
      | factor => cases he
      | data => cases he
  | and target value =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.ite_none_right_eq_some, Option.some.injEq] at hs
    obtain ⟨e, he, k, hk, rfl, rfl⟩ := hs
    have small : k < 10 := List.mem_range.mp (List.mem_of_find?_eq_some hk)
    have hv := List.find?_some hk
    simp only [decide_eq_true_eq] at hv
    refine ⟨_, rfl, h.answer ?_⟩
    rw [h.general _ _ he, Linear.eval_name, Linear.eval_name, names_passes, names_long c call i small, hv]
    exact and_multiple _ (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (count_lt call)) (by omega)
  | andLow target value =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.ite_none_right_eq_some, Option.some.injEq] at hs
    obtain ⟨e, he, k, hk, rfl, rfl⟩ := hs
    have small : k < 10 := List.mem_range.mp (List.mem_of_find?_eq_some hk)
    have hv := List.find?_some hk
    simp only [decide_eq_true_eq] at hv
    refine ⟨_, rfl, h.answer ?_⟩
    rw [h.general _ _ he, Linear.eval_name, Linear.eval_name, names_low, names_left c call i small, hv]
    exact and_rest _ (by omega)
  | shiftLeft target count =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.ite_none_right_eq_some, Option.some.injEq] at hs
    obtain ⟨hc, e, he, rfl⟩ := hs
    refine ⟨_, by rw [Instruction.run, ite_eq_left hc], h.answer ?_⟩
    rw [h.general _ _ he, Linear.eval_addTimes, Linear.eval_number]
    exact shiftLeft_times _ _
  | shiftLeftLow target count =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.ite_none_right_eq_some, Option.some.injEq] at hs
    obtain ⟨e, he, k, hk, ⟨h1, h2⟩, rfl⟩ := hs
    have small : k < 10 := List.mem_range.mp (List.mem_of_find?_eq_some hk)
    have hv := List.find?_some hk
    simp only [decide_eq_true_eq] at hv
    subst hv
    refine ⟨_, by rw [Instruction.run, ite_eq_left ⟨h1, by omega⟩], h.answer ?_⟩
    rw [h.general _ _ he, Linear.eval_addTimes, Linear.eval_number, Linear.eval_name, names_left c call i small, shiftLeft_times]
    have : call.count / c.pass % 2 ^ k * 2 ^ count < 2 ^ 32 := by
      have h3 : call.count / c.pass % 2 ^ k < 2 ^ k := Nat.mod_lt _ (Nat.two_pow_pos k)
      calc _ < 2 ^ k * 2 ^ count := Nat.mul_lt_mul_of_pos_right h3 (Nat.two_pow_pos _)
        _ = 2 ^ (k + count) := (Nat.pow_add ..).symm
        _ ≤ 2 ^ 32 := Nat.pow_le_pow_right (by decide) (by omega)
    exact low32_small this
  | clear target => cases hs; exact ⟨_, rfl, h.answer (by simp)⟩
  | push source =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hs
    obtain ⟨top, ht, e, he, spot, hf, S1, hw, rfl⟩ := hs
    obtain ⟨memory, hm, h'⟩ := writeWord_sound sized ready h hw
    have at_ : s.general stackPointer - 8 = (c.addressOf spot).eval (c.names call i) := by
      rw [spot_eq hf, Linear.eval_sub, Linear.eval_number, h.general _ _ ht]
    refine ⟨_, by simp only [Instruction.run, at_, h.general _ e he, hm, Option.map_some]; rfl, ?_⟩
    exact h'.setGeneral fun _ h => by cases h; rw [spot_eq hf]
  | pop target =>
    simp only [Claim.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hs
    obtain ⟨top, ht, spot, hf, e, he, rfl⟩ := hs
    have at_ : s.general stackPointer = (c.addressOf spot).eval (c.names call i) := by rw [spot_eq hf, h.general _ _ ht]
    refine ⟨_, by simp only [Instruction.run, at_, readWord_sound ready h he, Option.map_some]; rfl, ?_⟩
    refine (h.setGeneral (t := stackPointer) (v := some (top.add (.number 8))) fun _ h' => ?_).setGeneral fun _ h' => by cases h'; rfl
    cases h'; rw [Linear.eval_add, Linear.eval_number, spot_eq hf]
  | jumpIf => cases hs
  | jump => cases hs
  | vector target bytes operation sources =>
    by_cases zero : ∃ a, operation = .xor ∧ sources = [.register a, .register a]
    · obtain ⟨a, rfl, rfl⟩ := zero
      simp only [Claim.step, ite_true, Option.some.injEq] at hs
      subst hs
      refine ⟨_, rfl, h.setVector fun k _ => ?_⟩
      show (if k < bytes then s.vector a k ^^^ s.vector a k else 0) = 0#8
      simp
    · have : c.step program mode (.vector target bytes operation sources) S =
          if bytes = c.width then ((sources.mapM (c.vectorSource program mode S)).bind (operate operation)).map fun v => S.setVector target (some v) else none := by
        simp only [Claim.step]
        split
        · rename_i a b
          rw [ite_eq_right fun same => zero ⟨a, rfl, by rw [same]⟩]
        · rfl
      rw [this, Option.ite_none_right_eq_some] at hs
      obtain ⟨rfl, hs⟩ := hs
      exact compute_sound sized ready strict h during hs
  | saveVector target bytes source =>
    simp only [Claim.step, Option.ite_none_right_eq_some, Option.bind_eq_bind, Option.bind_eq_some_iff] at hs
    obtain ⟨rfl, v, hv, spot, hf, hw⟩ := hs
    obtain ⟨memory, hm, h'⟩ := writeVector_sound sized ready h during (h.vector _ v hv) hw
    exact ⟨_, by rw [Instruction.run, find_eval h strict hf, hm, Option.map_some], h'⟩
  | clearUpper =>
    cases hs
    refine ⟨_, rfl, h.within, h.general, fun r v hr => ?_, h.flag, h.words, h.vectors, h.kept, h.done, h.rest, h.written⟩
    simp only [Symbolic.vectorRegister, Array.getElem?_replicate] at hr
    split at hr <;> cases hr
  | nothing => cases hs; exact ⟨_, rfl, h⟩
  | return_ => cases hs

/-! ### A run -/

/-- From a place of the code and a state, the machine returns to the caller with a promised answer. -/
def Reaches (program : Program) (rights : Rights) (Promise : Word → State → Prop) (at_ : Nat) (s : State) : Prop :=
  ∃ to out, Returns program rights at_ s to out ∧ Promise to out

theorem Reaches.step {Promise : Word → State → Prop} {at_ next : Nat} {s s' : State} (h : program.step rights at_ s = some (.go next, s'))
    (r : Reaches program rights Promise next s') : Reaches program rights Promise at_ s := by
  obtain ⟨to, out, h', p⟩ := r
  exact ⟨to, out, .go h h', p⟩

/-- A run of the symbolic machine is a run of the real machine. -/
theorem walk_sound (sized : c.sized = true) (ready : c.Ready call rights) (strict : mode.loose = false)
    (during : i + mode.room ≤ call.count / c.pass) {stop : Option Nat} {Promise : Word → State → Prop} {end_ : Nat} {T : Symbolic} :
    ∀ {fuel at_ : Nat} {S : Symbolic} {s : State}, c.walk program mode stop fuel at_ S = some (end_, T) → Holds c call i S s →
      (∀ t, Holds c call i T t → Reaches program rights Promise end_ t) → Reaches program rights Promise at_ s
  | 0, _, _, _, h, _, _ => by cases h
  | fuel + 1, at_, S, s, h, holds, goal => by
    simp only [Claim.walk] at h
    split at h
    · cases h; exact goal s holds
    · simp only [Option.bind_eq_some_iff, Prod.exists] at h
      obtain ⟨instruction, next, hf, h⟩ := h
      split at h
      · cases h; exact goal s holds
      · cases h; exact goal s holds
      · exact .step (by rw [Program.step, hf]; rfl) (walk_sound sized ready strict during h holds goal)
      · simp only [Option.bind_eq_some_iff] at h
        obtain ⟨S', hs, h⟩ := h
        obtain ⟨s', hr, holds'⟩ := step_sound (next := next) sized ready strict holds during hs
        exact .step (by rw [Program.step, hf]; exact hr) (walk_sound sized ready strict during h holds' goal)

end Kernels
