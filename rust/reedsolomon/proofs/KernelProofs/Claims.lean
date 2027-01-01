import KernelProofs.Machine
import KernelProofs.Values

/-!
What a kernel of a dispatch table promises: `Claim.Ready` is the duty of the caller, and `Claim.Done` is
the duty of the kernel.

No theorem checks this page. It is the statement itself.
-/

namespace Kernels

/-- One kernel: its shape, and how it takes the factors. -/
structure Claim where
  inputs : Nat
  outputs : Nat
  /-- The bytes of one vector. -/
  width : Nat
  /-- The bytes per buffer that one pass of the loop codes. -/
  pass : Nat
  /-- The bytes below the stack pointer that the kernel may use. -/
  frame : Nat
  /-- A factor is two tables of this many bytes. Without this, a factor is a matrix of 8 bytes. -/
  tables : Option Nat
  /-- The factors, where the code itself holds them: for each output, one factor per input. -/
  fixed : Option (List Byte)
  /-- The kernel XORs the answer into the outputs. Without this, the kernel overwrites them. -/
  adds : Bool
  deriving Repr, Inhabited

/-- One call: the machine at the first instruction, the address of each buffer (the inputs, then the
outputs), and the factors. A factor is any matrix of 8 by 8 bits, so the statement covers every field with elements of
one byte. `products_field` gives the form for the field of the matrix codec. -/
structure Call where
  state : State
  buffer : Nat → Word
  factor : Nat → Word

namespace Call

/-- Every buffer is used from this distance on. The argument stands in `rcx`. -/
def start (call : Call) : Word := call.state.general 1
/-- The bytes per buffer. The argument stands in `r8`. -/
def count (call : Call) : Nat := (call.state.general 8).toNat
/-- Byte `q` of the part of buffer `r` that the call names. -/
def place (call : Call) (r q : Nat) : Word := call.buffer r + call.start + BitVec.ofNat 64 q

end Call

namespace Claim

/-- The lowest byte of the stack that the kernel may use. -/
def low (c : Claim) (call : Call) : Word := call.state.general stackPointer - BitVec.ofNat 64 c.frame

def InFrame (c : Claim) (call : Call) (a : Word) : Prop := (a - c.low call).toNat < c.frame

def InOutput (c : Claim) (call : Call) (o : Nat) (a : Word) : Prop := (a - call.place (c.inputs + o) 0).toNat < call.count

/-- A byte outside the stack of the kernel and outside every output. -/
def Kept (c : Claim) (call : Call) (a : Word) : Prop := ¬ c.InFrame call a ∧ ∀ o, o < c.outputs → ¬ c.InOutput call o a

/-- A byte that the kernel may read, and that no output and no stack byte overlaps. -/
def ReadOnly (c : Claim) (call : Call) (rights : Rights) (a : Word) : Prop := rights.read a = true ∧ c.Kept call a

/-- The caller keeps these rules. -/
structure Ready (c : Claim) (call : Call) (rights : Rights) : Prop where
  /-- `rsi` points to the headers of the inputs, 24 bytes each, and a header starts with the address of its buffer. -/
  inputHeaders : ∀ r, r < c.inputs → ∀ k, k < 8 →
    call.state.memory (call.state.general 6 + BitVec.ofNat 64 (24 * r) + BitVec.ofNat 64 k) = byteOf (call.buffer r) k
      ∧ c.ReadOnly call rights (call.state.general 6 + BitVec.ofNat 64 (24 * r) + BitVec.ofNat 64 k)
  /-- `rdx` points to the headers of the outputs. -/
  outputHeaders : ∀ o, o < c.outputs → ∀ k, k < 8 →
    call.state.memory (call.state.general 2 + BitVec.ofNat 64 (24 * o) + BitVec.ofNat 64 k) = byteOf (call.buffer (c.inputs + o)) k
      ∧ c.ReadOnly call rights (call.state.general 2 + BitVec.ofNat 64 (24 * o) + BitVec.ofNat 64 k)
  /-- `rdi` points to the factors: for each input, one factor per output. -/
  matrices : c.fixed = none → c.tables = none → ∀ f, f < c.inputs * c.outputs → ∀ k, k < 8 →
    call.state.memory (call.state.general 7 + BitVec.ofNat 64 (8 * f) + BitVec.ofNat 64 k) = byteOf (call.factor f) k
      ∧ c.ReadOnly call rights (call.state.general 7 + BitVec.ofNat 64 (8 * f) + BitVec.ofNat 64 k)
  tables : c.fixed = none → ∀ size, c.tables = some size → ∀ f, f < c.inputs * c.outputs → ∀ high, ∀ k, k < size →
    call.state.memory (call.state.general 7 + BitVec.ofNat 64 (2 * size * f + if high then size else 0) + BitVec.ofNat 64 k) = tableByte (call.factor f) high (k % 16)
      ∧ c.ReadOnly call rights (call.state.general 7 + BitVec.ofNat 64 (2 * size * f + if high then size else 0) + BitVec.ofNat 64 k)
  fixed : ∀ factors, c.fixed = some factors → ∀ r, r < c.inputs → ∀ o, o < c.outputs → call.factor (r * c.outputs + o) = matrixOf (factors.getD (o * c.inputs + r) 0)
  inputs : ∀ r, r < c.inputs → ∀ q, q < call.count → c.ReadOnly call rights (call.place r q)
  outputs : ∀ o, o < c.outputs → ∀ q, q < call.count →
    rights.read (call.place (c.inputs + o) q) = true ∧ rights.write (call.place (c.inputs + o) q) = true
      ∧ ¬ c.InFrame call (call.place (c.inputs + o) q) ∧ ∀ p, p < c.outputs → p ≠ o → ¬ c.InOutput call p (call.place (c.inputs + o) q)
  stack : ∀ k, k < c.frame → rights.read (c.low call + BitVec.ofNat 64 k) = true ∧ rights.write (c.low call + BitVec.ofNat 64 k) = true
  /-- The address that the kernel returns to. -/
  back : ∀ k, k < 8 → c.ReadOnly call rights (call.state.general stackPointer + BitVec.ofNat 64 k)

/-- The XOR of the products of the inputs `0` to `n - 1` with their factors, for byte `q` of output `o`. -/
def products (c : Claim) (call : Call) (o q : Nat) : Nat → Byte
  | 0 => 0#8
  | r + 1 => c.products call o q r ^^^ apply (call.factor (r * c.outputs + o)) (call.state.memory (call.place r q))

/-- With factors of the field of the matrix codec, a product is the product of that field. -/
theorem products_field (c : Claim) (call : Call) (own : Nat → Byte) (h : ∀ f, call.factor f = matrixOf (own f)) (o q : Nat) : ∀ n,
    c.products call o q (n + 1) = c.products call o q n ^^^ mul (own (n * c.outputs + o)) (call.state.memory (call.place n q)) := by
  intro n
  rw [products, h, matrixOf_apply]

/-- The byte `q` that belongs into output `o`. -/
def answer (c : Claim) (call : Call) (o q : Nat) : Byte :=
  c.products call o q c.inputs ^^^ if c.adds then call.state.memory (call.place (c.inputs + o) q) else 0#8

/-- The bytes per buffer that the kernel codes: whole passes only. -/
def coded (c : Claim) (call : Call) : Nat := call.count / c.pass * c.pass

/-- The registers that a function gives back as it got them: `rbx`, `rbp`, and `r12` to `r15`. -/
def keptRegisters : List Nat := [3, 5, 12, 13, 14, 15]

/-- The kernel gives this back. -/
structure Done (c : Claim) (call : Call) (to : Word) (out : State) : Prop where
  back : to = wordOf fun k => call.state.memory (call.state.general stackPointer + BitVec.ofNat 64 k)
  stack : out.general stackPointer = call.state.general stackPointer + 8
  registers : ∀ r, r ∈ keptRegisters → out.general r = call.state.general r
  outputs : ∀ o, o < c.outputs → ∀ q, q < c.coded call → out.memory (call.place (c.inputs + o) q) = c.answer call o q
  rest : ∀ o, o < c.outputs → ∀ q, c.coded call ≤ q → q < call.count →
    out.memory (call.place (c.inputs + o) q) = call.state.memory (call.place (c.inputs + o) q)
  kept : ∀ a, c.Kept call a → out.memory a = call.state.memory a

/-- The statement about a kernel: for every call that keeps the rules, the machine makes only steps that
it has the right to, returns to the caller, and leaves the promised state. -/
def Correct (c : Claim) (program : Program) : Prop :=
  ∀ call rights, c.Ready call rights → ∃ to out, Returns program rights 0 call.state to out ∧ c.Done call to out

end Claim
end Kernels
