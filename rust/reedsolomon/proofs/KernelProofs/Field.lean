/-!
The arithmetic of the kernels: bytes, bit matrices, and the multiply of GF(2^8) with the polynomial
0x11D.
-/

namespace Kernels

abbrev Byte := BitVec 8
abbrev Word := BitVec 64

/-- The number whose bit `i` is `f i`. -/
def ofBits (f : Nat → Bool) : (width : Nat) → BitVec width
  | 0 => 0#0
  | width + 1 => BitVec.cons (f width) (ofBits f width)

theorem getLsbD_ofBits (f : Nat → Bool) (width i : Nat) : (ofBits f width).getLsbD i = (decide (i < width) && f i) := by
  induction width with
  | zero => simp [ofBits]
  | succ width ih =>
    rw [ofBits, BitVec.getLsbD_cons, ih]
    by_cases h : i = width
    · subst h; simp
    · by_cases h' : i < width
      · simp [h, h', Nat.lt_succ_of_lt h']
      · have : ¬ i < width + 1 := by omega
        simp [h, h', this]

/-- The sum over GF(2) of eight bits. -/
def sum8 (f : Nat → Bool) : Bool :=
  f 0 ^^ (f 1 ^^ (f 2 ^^ (f 3 ^^ (f 4 ^^ (f 5 ^^ (f 6 ^^ f 7))))))

theorem sum8_xor (f g : Nat → Bool) : sum8 (fun b => f b ^^ g b) = (sum8 f ^^ sum8 g) := by
  have pairs : ∀ a b c d : Bool, ((a ^^ b) ^^ (c ^^ d)) = ((a ^^ c) ^^ (b ^^ d)) := by decide
  simp only [sum8]
  rw [pairs (f 0) _ (g 0), pairs (f 1) _ (g 1), pairs (f 2) _ (g 2), pairs (f 3) _ (g 3), pairs (f 4) _ (g 4),
    pairs (f 5) _ (g 5), pairs (f 6) _ (g 6)]

theorem sum8_congr {f g : Nat → Bool} (h : ∀ b, b < 8 → f b = g b) : sum8 f = sum8 g := by
  simp [sum8, h]

theorem sum8_false : sum8 (fun _ => false) = false := rfl

theorem sum8_and (c : Bool) (f : Nat → Bool) : sum8 (fun b => c && f b) = (c && sum8 f) := by
  cases c <;> simp [sum8]

/-- A sum over two indices has the same value in both orders. -/
theorem sum8_swap (f : Nat → Nat → Bool) : sum8 (fun a => sum8 (f a)) = sum8 (fun b => sum8 fun a => f a b) := by
  have h : ∀ g : Nat → Bool, sum8 g = (g 0 ^^ (g 1 ^^ (g 2 ^^ (g 3 ^^ (g 4 ^^ (g 5 ^^ (g 6 ^^ g 7))))))) := fun _ => rfl
  rw [h (fun b => sum8 fun a => f a b), funext fun a => h (f a)]
  simp only [sum8_xor]

/-! ### Bit matrices

A matrix of 8 rows and 8 columns is one number of 64 bits, as `vgf2p8affineqb` reads it: byte `7 - i`
holds row `i`, and bit `b` of that byte holds column `b`. -/

/-- The product of a matrix and a byte. This is what `vgf2p8affineqb` computes for each byte. -/
def apply (m : Word) (x : Byte) : Byte :=
  ofBits (fun i => sum8 fun b => m.getLsbD (8 * (7 - i) + b) && x.getLsbD b) 8

theorem getLsbD_apply (m : Word) (x : Byte) (i : Nat) :
    (apply m x).getLsbD i = (decide (i < 8) && sum8 fun b => m.getLsbD (8 * (7 - i) + b) && x.getLsbD b) := by
  rw [apply, getLsbD_ofBits]

theorem apply_xor (m : Word) (x y : Byte) : apply m (x ^^^ y) = apply m x ^^^ apply m y := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [getLsbD_apply, BitVec.getLsbD_xor, Bool.and_xor_distrib_left, sum8_xor, hi]

theorem xor_apply (m n : Word) (x : Byte) : apply (m ^^^ n) x = apply m x ^^^ apply n x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [getLsbD_apply, BitVec.getLsbD_xor, Bool.and_xor_distrib_right, sum8_xor, hi, Bool.and_xor_distrib_left]

theorem zero_apply (x : Byte) : apply 0#64 x = 0#8 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [getLsbD_apply, sum8]

theorem apply_zero (m : Word) : apply m 0#8 = 0#8 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [getLsbD_apply, sum8]

/-- The matrix that changes nothing. -/
def identity : Word := 0x0102040810204080#64

theorem identity_apply (x : Byte) : apply identity x = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [getLsbD_apply]
  have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega
  rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [sum8, identity]

/-- The matrix of two steps: first `n`, then `m`. -/
def compose (m n : Word) : Word :=
  ofBits (fun k => sum8 fun a => m.getLsbD (8 * (k / 8) + a) && n.getLsbD (8 * (7 - a) + k % 8)) 64

theorem compose_apply (m n : Word) (x : Byte) : apply (compose m n) x = apply m (apply n x) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [getLsbD_apply, hi, decide_true, Bool.true_and]
  have left : ∀ b, b < 8 → ((compose m n).getLsbD (8 * (7 - i) + b) && x.getLsbD b)
      = sum8 fun a => m.getLsbD (8 * (7 - i) + a) && (n.getLsbD (8 * (7 - a) + b) && x.getLsbD b) := by
    intro b hb
    have h1 : 8 * (7 - i) + b < 64 := by omega
    have h2 : (8 * (7 - i) + b) / 8 = 7 - i := by omega
    have h3 : (8 * (7 - i) + b) % 8 = b := by omega
    rw [compose, getLsbD_ofBits, h2, h3, Bool.and_comm, decide_eq_true h1, Bool.true_and, ← sum8_and]
    exact sum8_congr fun a _ => by ac_rfl
  have right : ∀ a, a < 8 → (m.getLsbD (8 * (7 - i) + a) && (decide (a < 8) && sum8 fun b => n.getLsbD (8 * (7 - a) + b) && x.getLsbD b))
      = sum8 fun b => m.getLsbD (8 * (7 - i) + a) && (n.getLsbD (8 * (7 - a) + b) && x.getLsbD b) := by
    intro a ha
    rw [sum8_and]; simp [ha]
  rw [sum8_congr left, sum8_congr right, sum8_swap]

/-! ### The field -/

/-- Twice a value of the field. -/
def twice (a : Byte) : Byte := a <<< 1 ^^^ (if a.getLsbD 7 then 0x1D#8 else 0#8)

/-- `2 ^ k` times a value of the field. -/
def doubled (a : Byte) : Nat → Byte
  | 0 => a
  | k + 1 => twice (doubled a k)

/-- The product of two values of the field: the sum of `2 ^ k * a` over the bits `k` of `b`. -/
def mul (a b : Byte) : Byte := ofBits (fun i => sum8 fun k => (doubled a k).getLsbD i && b.getLsbD k) 8

/-- The matrix of the multiply by `c`. -/
def matrixOf (c : Byte) : Word := ofBits (fun k => (doubled c (k % 8)).getLsbD (7 - k / 8)) 64

theorem matrixOf_apply (c x : Byte) : apply (matrixOf c) x = mul c x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [getLsbD_apply, mul, getLsbD_ofBits]
  congr 1
  apply sum8_congr
  intro b hb
  have h1 : 8 * (7 - i) + b < 64 := by omega
  have h2 : (8 * (7 - i) + b) / 8 = 7 - i := by omega
  have h3 : (8 * (7 - i) + b) % 8 = b := by omega
  have h4 : 7 - (7 - i) = i := by omega
  rw [matrixOf, getLsbD_ofBits, h2, h3, h4]
  simp [h1]

theorem mul_xor (c x y : Byte) : mul c (x ^^^ y) = mul c x ^^^ mul c y := by
  simp only [← matrixOf_apply, apply_xor]

theorem mul_zero (c : Byte) : mul c 0#8 = 0#8 := by rw [← matrixOf_apply, apply_zero]

end Kernels
