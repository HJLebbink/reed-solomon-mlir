import KernelProofs.Machine

/-!
What the registers of a symbolic run hold.

A general register holds a sum of named numbers times constants: an address. A byte of a vector
register holds an XOR of terms, and each term is a matrix, and perhaps a factor of the caller,
times one byte of the data. Every kernel computes such an XOR, because every step of a kernel is linear.
-/

namespace Kernels

/-! ### Numbers of 64 bits -/

/-- A constant plus named numbers times constants. The names stand in order, each at most once. -/
structure Linear where
  constant : Word
  parts : List (Nat × Word)
  deriving DecidableEq, Repr, Inhabited

namespace Linear

def value (names : Nat → Word) : List (Nat × Word) → Word
  | [] => 0
  | (name, times) :: rest => times * names name + value names rest

def eval (e : Linear) (names : Nat → Word) : Word := e.constant + value names e.parts

def number (v : Word) : Linear := ⟨v, []⟩

def name (n : Nat) : Linear := ⟨0, [(n, 1)]⟩

/-- Adds a name times a constant. -/
def insert (n : Nat) (times : Word) : List (Nat × Word) → List (Nat × Word)
  | [] => if times = 0#64 then [] else [(n, times)]
  | (m, old) :: rest =>
    if n < m then (if times = 0#64 then (m, old) :: rest else (n, times) :: (m, old) :: rest)
    else if n = m then (if times + old = 0#64 then rest else (n, times + old) :: rest)
    else (m, old) :: insert n times rest

theorem value_insert (names : Nat → Word) (n : Nat) (times : Word) : ∀ parts,
    value names (insert n times parts) = times * names n + value names parts
  | [] => by
    simp only [insert]; split
    · rename_i h; simp [h, value]
    · simp [value]
  | (m, old) :: rest => by
    simp only [insert]
    split
    · split
      · rename_i h; simp [h, value]
      · simp [value]
    · split
      · rename_i h; subst h
        split
        · rename_i h
          have : times * names n + (old * names n + value names rest) = (times + old) * names n + value names rest := by
            rw [BitVec.add_mul, BitVec.add_assoc]
          rw [value, this, h]; simp
        · simp only [value, BitVec.add_mul, BitVec.add_assoc]
      · simp only [value, value_insert names n times rest]; ac_rfl

/-- The first number times a constant, plus the second number. -/
def addTimes (times : Word) (a b : Linear) : Linear :=
  ⟨times * a.constant + b.constant, a.parts.foldr (fun p => insert p.1 (times * p.2)) b.parts⟩

theorem eval_addTimes (names : Nat → Word) (times : Word) (a b : Linear) :
    (addTimes times a b).eval names = times * a.eval names + b.eval names := by
  obtain ⟨c, parts⟩ := a
  have : value names (parts.foldr (fun p => insert p.1 (times * p.2)) b.parts) = times * value names parts + value names b.parts := by
    induction parts with
    | nil => simp [value]
    | cons p rest ih =>
      simp only [List.foldr_cons, value_insert, ih, value, BitVec.mul_add, BitVec.mul_assoc, BitVec.add_assoc]
  simp only [Linear.eval, addTimes, this, BitVec.mul_add]
  ac_rfl

def add (a b : Linear) : Linear := addTimes 1 a b
def sub (a b : Linear) : Linear := addTimes (-1) b a

theorem eval_add (names : Nat → Word) (a b : Linear) : (add a b).eval names = a.eval names + b.eval names := by
  simp [add, eval_addTimes]

theorem eval_sub (names : Nat → Word) (a b : Linear) : (sub a b).eval names = a.eval names - b.eval names := by
  rw [sub, eval_addTimes, BitVec.sub_eq_add_neg, BitVec.add_comm, BitVec.neg_mul]; simp

@[simp] theorem eval_number (names : Nat → Word) (v : Word) : (number v).eval names = v := by simp [number, Linear.eval, value]
@[simp] theorem eval_name (names : Nat → Word) (n : Nat) : (name n).eval names = names n := by simp [name, Linear.eval, value]

end Linear

/-! ### Bytes of the data -/

/-- What a term multiplies: a byte of the data by its name, and the factors that multiply the byte after
the matrix of the term, the last one first. -/
structure Key where
  factors : List Nat
  data : Nat
  deriving DecidableEq, Repr, Inhabited, Hashable

/-- A rule that puts the keys in one order, so equal sums have equal lists. -/
def Key.before (a b : Key) : Bool :=
  a.data < b.data || (a.data == b.data && a.factors.foldl (fun n f => 65536 * n + f + 1) 0 < b.factors.foldl (fun n f => 65536 * n + f + 1) 0)

/-- What the names stand for: the factors of the caller, each as a bit matrix, and byte `lane` of a register full of data. -/
structure Meaning where
  factor : Nat → Word
  data : Nat → Nat → Byte

abbrev Sum := List (Key × Word)

/-- The byte of a term. -/
def Meaning.term (meaning : Meaning) (lane : Nat) (t : Key × Word) : Byte :=
  t.1.factors.foldr (fun f x => apply (meaning.factor f) x) (apply t.2 (meaning.data t.1.data lane))

/-- The byte of a sum. -/
def Meaning.sum (meaning : Meaning) (lane : Nat) : Sum → Byte
  | [] => 0#8
  | t :: rest => meaning.term lane t ^^^ meaning.sum lane rest

theorem factors_zero (meaning : Meaning) (fs : List Nat) : fs.foldr (fun f x => apply (meaning.factor f) x) 0#8 = 0#8 := by
  induction fs with
  | nil => rfl
  | cons f fs ih => rw [List.foldr_cons, ih, apply_zero]

theorem factors_xor (meaning : Meaning) (fs : List Nat) (x y : Byte) :
    fs.foldr (fun f x => apply (meaning.factor f) x) (x ^^^ y)
      = fs.foldr (fun f x => apply (meaning.factor f) x) x ^^^ fs.foldr (fun f x => apply (meaning.factor f) x) y := by
  induction fs with
  | nil => rfl
  | cons f fs ih => simp only [List.foldr_cons, ih, apply_xor]

theorem term_xor (meaning : Meaning) (lane : Nat) (k : Key) (m n : Word) :
    meaning.term lane (k, m ^^^ n) = meaning.term lane (k, m) ^^^ meaning.term lane (k, n) := by
  simp only [Meaning.term, xor_apply, factors_xor]

theorem term_zero (meaning : Meaning) (lane : Nat) (k : Key) : meaning.term lane (k, 0#64) = 0#8 := by
  simp only [Meaning.term, zero_apply, factors_zero]

/-- XORs a term into a sum. Two terms of one key become one term. -/
def insertTerm (k : Key) (m : Word) : Sum → Sum
  | [] => if m = 0#64 then [] else [(k, m)]
  | (l, n) :: rest =>
    if k = l then (if m ^^^ n = 0#64 then rest else (k, m ^^^ n) :: rest)
    else if k.before l then (if m = 0#64 then (l, n) :: rest else (k, m) :: (l, n) :: rest)
    else (l, n) :: insertTerm k m rest

theorem sum_insertTerm (meaning : Meaning) (lane : Nat) (k : Key) (m : Word) : ∀ s,
    meaning.sum lane (insertTerm k m s) = meaning.term lane (k, m) ^^^ meaning.sum lane s
  | [] => by
    simp only [insertTerm]; split
    · rename_i h; simp [h, Meaning.sum, term_zero]
    · simp [Meaning.sum]
  | (l, n) :: rest => by
    simp only [insertTerm]
    split
    · rename_i h; subst h
      split
      · rename_i h
        rw [Meaning.sum, ← BitVec.xor_assoc, ← term_xor, h, term_zero, BitVec.zero_xor]
      · simp only [Meaning.sum, term_xor, BitVec.xor_assoc]
    · split
      · split
        · rename_i h; simp [h, term_zero]
        · simp [Meaning.sum]
      · simp only [Meaning.sum, sum_insertTerm meaning lane k m rest]; ac_rfl

/-- The XOR of two sums. -/
def xorSums (a b : Sum) : Sum := a.foldr (fun t => insertTerm t.1 t.2) b

theorem sum_xorSums (meaning : Meaning) (lane : Nat) (a b : Sum) :
    meaning.sum lane (xorSums a b) = meaning.sum lane a ^^^ meaning.sum lane b := by
  induction a with
  | nil => simp [xorSums, Meaning.sum]
  | cons t a ih =>
    have : xorSums (t :: a) b = insertTerm t.1 t.2 (xorSums a b) := rfl
    rw [this, sum_insertTerm, ih, Meaning.sum, BitVec.xor_assoc]

/-- The sum after one more matrix, where no term has a factor of the caller. -/
def composeSum (m : Word) : Sum → Option Sum
  | [] => some []
  | (k, n) :: rest => if k.factors = [] then (composeSum m rest).map (insertTerm k (compose m n)) else none

theorem sum_composeSum (meaning : Meaning) (lane : Nat) (m : Word) : ∀ {s s'}, composeSum m s = some s' →
    meaning.sum lane s' = apply m (meaning.sum lane s)
  | [], s', h => by simp only [composeSum, Option.some.injEq] at h; subst h; simp [Meaning.sum, apply_zero]
  | (k, n) :: rest, s', h => by
    simp only [composeSum] at h
    split at h
    · rename_i hk
      simp only [Option.map_eq_some_iff] at h
      obtain ⟨r, hr, rfl⟩ := h
      rw [sum_insertTerm, sum_composeSum meaning lane m hr, Meaning.sum, apply_xor]
      simp only [Meaning.term, hk, List.foldr_nil, compose_apply]
    · cases h

/-- The sum times a factor of the caller. -/
def timesFactor (f : Nat) (s : Sum) : Sum := s.map fun (k, m) => ({ k with factors := f :: k.factors }, m)

theorem sum_timesFactor (meaning : Meaning) (lane f : Nat) : ∀ s,
    meaning.sum lane (timesFactor f s) = apply (meaning.factor f) (meaning.sum lane s)
  | [] => by simp [timesFactor, Meaning.sum, apply_zero]
  | (k, m) :: rest => by
    have := sum_timesFactor meaning lane f rest
    simp only [timesFactor] at this
    simp only [timesFactor, List.map_cons, Meaning.sum, this, apply_xor]
    rfl

end Kernels
