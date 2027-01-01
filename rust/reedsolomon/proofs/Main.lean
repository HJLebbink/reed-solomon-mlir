import KernelProofs
import Std.Data.HashMap

/-!
Checks the kernels of the generated Rust files.

`check <file.rs>... <file.s>...` reads the machine code of each kernel and the rows of the dispatch tables that name the
kernel, and says for each pair whether the check passes. With the Go files, each kernel gets only the stack that the
Go file names, and both files must hold the same bytes. Without them, each kernel gets 4096 bytes. The exit code is 0
only when every kernel of every file has a row and passes.
-/

open Kernels

/-- The text between two marks. -/
def between (text start stop : String) : Option String :=
  match text.splitOn start with
  | _ :: rest :: _ => (rest.splitOn stop).head?
  | _ => none

def hexadecimal (text : String) : Option UInt8 := do
  let digits := (text.trimAscii.toString.drop 2).toString.toList
  let value ← digits.foldlM (init := 0) fun (value : Nat) c => do
    let digit ← if c.isDigit then some (c.toNat - '0'.toNat) else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10) else none
    return 16 * value + digit
  return UInt8.ofNat value

/-- The machine code of each kernel of a file, by name. -/
def kernels (text : String) : List (String × ByteArray) :=
  ((text.splitOn "extern \"sysv64\" fn ").drop 1).filterMap fun part => do
    let name := (part.takeWhile fun c => c.isAlphanum || c == '_').toString
    let body ← between part "2:\\n" "\")"
    let rows := (body.splitOn ".byte ").drop 1
    let bytes ← rows.mapM fun row => ((row.splitOn "\\n").headD "").splitOn "," |>.mapM hexadecimal
    return (name, ⟨bytes.flatten.toArray⟩)

/-- The machine code of each kernel of a Go file, with the bytes of stack that the comment above the kernel names. -/
def goKernels (text : String) : List (String × ByteArray × Nat) :=
  ((text.splitOn " bytes of stack.\nTEXT ·").zip ((text.splitOn " bytes of stack.\nTEXT ·").drop 1)).filterMap fun (before, part) => do
    let stack ← (((before.splitOn "\n").getLast?.getD "").splitOn " ").getLast? >>= String.toNat?
    let name := ((part.splitOn "Kernel(SB)").headD "")
    let code := (part.splitOn "\n// func ").headD ""
    let bytes ← ((code.splitOn "\n").drop 1).mapM fun line =>
      let data := (line.splitOn "//").headD ""
      (data.splitOn ";").mapM fun item => do
        let item := item.trimAscii.toString
        let some width := [("BYTE", 1), ("WORD", 2), ("LONG", 4), ("QUAD", 8)].findSome? fun (key, n) => if item.startsWith key then some n else none
          | some []
        let digits := (((item.splitOn "$0x").drop 1).headD "").toList
        let value ← digits.foldlM (init := 0) fun (value : Nat) c => do
          let digit ← if c.isDigit then some (c.toNat - '0'.toNat) else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10) else none
          return 16 * value + digit
        return (List.range width).map fun k => UInt8.ofNat (value / 256 ^ k % 256)
    return (name, ⟨bytes.flatten.flatten.toArray⟩, stack)

def number (part key : String) : Option Nat := do
  let rest ← ((part.splitOn (key ++ ": ")).drop 1).head?
  (rest.takeWhile Char.isDigit).toString.toNat?

/-- The matrices that the coefficient-bit kernels hold. -/
def matrices (text : String) : List (String × List Byte) :=
  ((text.splitOn "\nstatic FIXED_").drop 1).filterMap fun part => do
    let bytes ← (← between part "&[u8] = &[" "]").splitOn "," |>.mapM hexadecimal
    return ("FIXED_" ++ (part.takeWhile fun c => c.isAlphanum || c == '_').toString, bytes.map UInt8.toBitVec)

/-- The kernels that the rows and the pairs of a file name, each with the claim of its row. A kernel for the
bytes behind the last pass gets `none`. -/
def claims (text : String) : List (String × Option Claim) := Id.run do
  let some form := between text "form: Form::" "," | return []
  let width := if form.startsWith "Nibbles(32" || (text.splitOn "name: \"gfni256\"").length > 1 then 32 else 64
  let tables := if form.startsWith "Nibbles" then some width else none
  let fixed := matrices text
  let mut out := #[]
  for part in (text.splitOn "\n    Row { ").drop 1 ++ (text.splitOn "\n    Pair { ").drop 1 do
    let part := (part.splitOn "},\n").headD ""
    let some inputs := number part "inputs" | continue
    let some outputs := number part "outputs" | continue
    let some bytes := number part "bytes" | continue
    let matrix := (between part "fixed: Some(" ")").bind fun name => fixed.lookup name
    let claim (pass : Nat) (adds : Bool) : Option Claim := some { inputs, outputs, width, pass, frame := 4096, tables, fixed := matrix, adds }
    let name (text : String) : String := (text.takeWhile fun c => c.isAlphanum || c == '_').toString
    let field (key : String) : Option String := ((part.splitOn (key ++ ": ")).drop 1).head?.map fun rest =>
      if rest.startsWith "Some(" then name (rest.drop 5).toString else name rest
    if let some k := field "kernel" then out := out.push (k, claim bytes false)
    if let some k := field "add" then if k != "None" then out := out.push (k, claim bytes true)
    if let some k := field "tail" then if k != "None" then out := out.push (k, none)
    if let some wide := between part "wide: Some((" "))" then
      match (wide.splitOn ", ") with
      | [pass, k, add] =>
        if let some pass := pass.toNat? then
          out := out.push (k, claim pass false)
          out := out.push (add, claim pass true)
      | _ => pure ()
  return out.toList

/-- Where a check stops, for a message. -/
def explain (c : Claim) (program : Program) : String := Id.run do
  let gap (at_ : Nat) : Nat := Id.run do
    let mut at_ := at_
    for _ in List.range fuel do
      match program.fetch at_ with | some (_, next) => at_ := next | none => return at_
    return at_
  let run (mode : Mode) (stop : Option Nat) (at_ : Nat) (s : Symbolic) : String ⊕ (Nat × Symbolic) := Id.run do
    let mut at_ := at_
    let mut s := s
    for _ in List.range fuel do
      if stop = some at_ then return .inr (at_, s)
      match program.fetch at_ with
      | none => return .inl s!"no meaning of the code at {at_}"
      | some (i, next) =>
        match i with
        | .jumpIf .. | .return_ => return .inr (at_, s)
        | .jump to => at_ := to
        | i => match c.step program mode i s with
          | none => return .inl s!"no step at {at_}: {repr i}"
          | some s' => s := s'; at_ := next
    return .inl "no end"
  match run { data := false } none 0 .first with
  | .inl e => return e
  | .inr (branch, s) =>
    let some (_, next) := program.fetch branch | return "no branch"
    let some start := loopStart program fuel next | return s!"no meaning of the code at {gap next}"
    match run { data := false } (some start) next s with
    | .inl e => return "before the loop: " ++ e
    | .inr (_, first) => match run { data := true, loose := true } none start first with
      | .inl e => return "first pass: " ++ e
      | .inr (_, second) => match run { data := true } none start (first.propose second) with
        | .inl e => return "every pass: " ++ e
        | .inr (jump, last) =>
          let always := (first.propose second).refine last
          return s!"end of a pass at {jump}: zero {decide (last.zero = some lastPass)}, done {c.passDone last}, gives {last.gives always id .next}, first gives {first.gives always .atFirst .atFirst}"

def main (files : List String) : IO UInt32 := do
  let mut go : List (String × ByteArray × Nat) := []
  let goFiles := files.filter (·.endsWith ".s")
  for file in goFiles do go := goKernels (← IO.FS.readFile file) ++ go
  let stacks := Std.HashMap.ofList go
  let mut passed := 0
  let mut failed := 0
  for file in files.filter (!·.endsWith ".s") do
    let text ← IO.FS.readFile file
    let code := kernels text
    let started ← IO.monoMsNow
    let mut own := (0, 0)
    let mut seen : List String := []
    for (name, claim) in claims text do
      if seen.contains name then continue
      seen := name :: seen
      let verdict : Option String := match code.lookup name, claim, stacks[name]? with
        | none, _, _ => some "no code"
        | _, none, _ => some "a masked kernel"
        | some bytes, some c, stack =>
          if !goFiles.isEmpty && (stack.map fun s => s.1.data) != some bytes.data then some "the Go file holds other bytes" else
            let c := match stack with | some (_, frame) => { c with frame } | none => c
            let program := X86.program bytes
            match c.plan program with
            | none => some (explain c program)
            | some plan => if c.check program plan then none else some (explain c program)
      match verdict with
      | none => own := (own.1 + 1, own.2)
      | some reason => own := (own.1, own.2 + 1); IO.println s!"{name}: {reason}"
    for (name, _) in code do
      if !seen.contains name then own := (own.1, own.2 + 1); IO.println s!"{name}: no row names the kernel"
    if code.isEmpty then own := (own.1, own.2 + 1); IO.println s!"{file}: no kernel found"
    IO.println s!"{file}: {own.1} of {own.1 + own.2} kernels pass, {(← IO.monoMsNow) - started} ms"
    passed := passed + own.1
    failed := failed + own.2
  IO.println s!"{passed} pass, {failed} do not"
  return if failed = 0 && passed > 0 then 0 else 1
