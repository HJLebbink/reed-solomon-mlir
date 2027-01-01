import Emulate

/-!
Says what the machine of `Machine.lean` makes of single instructions, so that a script can run the same instructions on a
processor. Each input line holds the bytes of one instruction. The output starts with the states, and then holds one line per case.
-/

open Kernels

/-- The first address of the data. The script reserves the same addresses. -/
def dataAt : Nat := 0x200000000
def dataSize : Nat := 0x1000
def codeSize : Nat := 0x3000
def states : Nat := 8

def hex (bytes : List UInt8) : String :=
  String.join (bytes.map fun b => String.ofList [Nat.digitChar (b.toNat / 16), Nat.digitChar (b.toNat % 16)])

def hexWord (w : Word) : String := hex ((List.range 8).map fun k => ⟨byteOf w k⟩)

/-- The addresses in memory that an instruction uses. -/
def Kernels.Instruction.uses : Instruction → List Address
  | .move _ (.memory a) | .save a _ | .add _ (.memory a) | .sub _ (.memory a) | .subMemory a _ | .compare _ (.memory a)
  | .testByte (.memory a) _ | .saveVector a _ _ => [a]
  | .push _ | .pop _ => [⟨some stackPointer, none, 0⟩]
  | .vector _ _ _ sources => sources.filterMap fun | .memory a _ => some a | _ => none
  | _ => []

structure Pool where
  general : Array Word
  vector : Array ByteArray
  data : ByteArray
  code : ByteArray
  deriving Inhabited

def pool (seed : Nat) : Pool where
  general := (Array.range 16).map fun r =>
    -- Small numbers, zero and numbers with high bits all occur.
    let w := (mix seed r).toBitVec
    match mix seed (50 + r) % 4 with | 0 => w &&& 0xFF | 1 => w.setWidth 32 |>.setWidth 64 | _ => w
  vector := (Array.range 32).map fun r => ⟨(Array.range 64).map fun k => randomByte seed (10000 + 64 * r + k)⟩
  data := ⟨(Array.range dataSize).map fun k => randomByte seed (20000 + k)⟩
  code := ⟨(Array.range codeSize).map fun k => randomByte seed (40000 + k)⟩

def flag (b : Option Bool) : String := match b with | none => "-" | some true => "1" | some false => "0"

/-- One case: the state, the registers that the case sets, the flags, the instruction, and what the machine says. -/
def case_ (p : Pool) (index seed : Nat) (bytes : ByteArray) : Option String := do
  let code : ByteArray := bytes ++ p.code.extract bytes.size codeSize
  let program := X86.program code
  let (i, next) ← program.fetch 0
  if next ≠ bytes.size || i = .nothing || i = .return_ then none
  let mut general := p.general
  -- Equal operands and equal numbers must occur too.
  if mix seed 1 % 5 = 0 then general := general.map fun _ => general[0]!
  for a in i.uses do
    let target := BitVec.ofNat 64 (dataAt + 0x800 + (mix seed 2 % 64).toNat)
    let some base := a.base | none
    let mut rest := a.distance
    if let some (r, scale) := a.index then
      if r = base then none
      let small := BitVec.ofNat 64 (mix seed 3 % 0x400).toNat
      general := general.set! r small
      rest := rest + scale * small
    general := general.set! base (target - rest)
  let bits := (mix seed 4).toNat
  let start : State := ⟨fun r => general[r]!, fun r k => (p.vector[r]!)[k]!.toBitVec, some (bits % 2 = 1), some (bits / 2 % 2 = 1), some (bits / 4 % 2 = 1),
    fun a => let k := a.toNat - dataAt; if dataAt ≤ a.toNat ∧ k < dataSize then p.data[k]!.toBitVec else 0⟩
  let inside (a : Word) : Bool := dataAt ≤ a.toNat && a.toNat < dataAt + dataSize
  let (to, out) ← i.run program ⟨inside, inside⟩ next start
  let taken : Bool := match to with | .go at_ => at_ != next | .back _ => false
  let numbers := (List.range 16).filterMap fun r => if out.general r = general[r]! then none else some s!"{r}={hexWord (out.general r)}"
  let vectors := (List.range 32).filterMap fun r =>
    let lanes := (List.range 64).map fun k => (⟨out.vector r k⟩ : UInt8)
    if lanes = (p.vector[r]!).toList then none else some s!"{r}={hex lanes}"
  let stored := match i.stores start with
    | none => ""
    | some (a, n) => s!"{a.toNat - dataAt}={hex ((List.range n).map fun k => ⟨out.memory (a + BitVec.ofNat 64 k)⟩)}"
  let sets := (List.range 16).map fun r => hexWord general[r]!
  return ";".intercalate [toString index, hex bytes.toList, String.join sets, toString (bits % 8), ",".intercalate numbers, ",".intercalate vectors, stored,
    flag out.zero ++ flag out.below ++ flag out.sign, if taken then "1" else "0"]

def main (args : List String) : IO UInt32 := do
  let [input, output, rounds] := args | return 1
  let out ← IO.FS.Handle.mk output .write
  let pools := (Array.range states).map pool
  for p in pools do out.putStrLn s!"P;{String.join (p.vector.toList.map fun v => hex v.toList)};{hex p.data.toList};{hex p.code.toList}"
  let mut n := 0
  let mut without := 0
  for line in (← IO.FS.readFile input).splitOn "\n" do
    if line = "" then continue
    let bytes : ByteArray := ⟨((line.splitOn ",").filterMap String.toNat?).toArray.map UInt8.ofNat⟩
    let mut any := false
    for round in List.range (rounds.toNat?.getD 1) do
      n := n + 1
      let index := n % states
      if let some text := case_ pools[index]! index (n * 7 + round) bytes then
        out.putStrLn text; any := true
    if !any then without := without + 1
  IO.println s!"{without} instructions without a case"
  return 0
