import Emulate
import Std.Data.HashMap
import Std.Data.HashSet

/-!
Checks the kernels of the generated Rust files.

`check <file.rs>... <file.s>...` reads the machine code of each kernel and the rows of the dispatch tables that name the
kernel, and says for each pair whether the check passes. With the Go files, each kernel gets only the stack that the
Go file names, both files must hold the same bytes, and the glue of the Go file must give that stack. Without them, each kernel
gets 4096 bytes. The exit code is 0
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

/-- What is wrong with the glue of a Go file, by the name of the kernel, and the names of the kernels whose glue is right. `stack` gives the
bytes of stack of a kernel. -/
def glue (text : String) (stack : String → Option Nat) : List (String × Option String) :=
  ((text.splitOn "\nTEXT ·").drop 1).filterMap fun part => do
    let lines := ((((part.splitOn "\n\n").headD "").splitOn "\n").map fun line => ((line.splitOn "//").headD "").trimAscii.toString).filter (· != "")
    let [head, size] := (lines.headD "").splitOn "(SB), $" | none
    let some frame := ((size.splitOn "-").headD "").toNat? | some (head, some "the glue has no frame")
    let some target := lines.findSome? fun line => (between line "·" "Kernel(SB)") | some (head, some "the glue calls no kernel")
    let some depth := stack target | some (target, some "the glue calls a kernel that the file does not hold")
    let spare := (lines.findSome? fun line => (between line "ADDQ\t$" ", SP") >>= String.toNat?).getD 0
    let load := ["MOVQ\tmatrix_base+0(FP), DI", "MOVQ\tin_base+24(FP), SI", "MOVQ\tout_base+48(FP), DX", "MOVQ\tstart+72(FP), CX", "MOVQ\tn+80(FP), R8", "MOVQ\tSP, BX"]
    let whole := s!"{head}(SB), ${frame}-88" :: load ++ (if spare = 0 then [] else [s!"ADDQ\t${spare}, SP"])
      ++ ["ANDQ\t$-16, SP", s!"CALL\t·{target}Kernel(SB)", "MOVQ\tBX, SP", "RET"]
    -- A kernel of one input and one output has a second entry, which gives it the two slices of the caller as they stand.
    let slices := [s!"{head}(SB), $0-80", "MOVQ\tmatrix_base+0(FP), DI", "LEAQ\tin_base+24(FP), SI", "LEAQ\tout_base+48(FP), DX", "XORL\tCX, CX", "MOVQ\tn+72(FP), R8",
      s!"JMP\t·{target}Kernel(SB)"]
    if lines = whole then return (target, if Glue.fits depth spare frame then none else some "the glue gives the kernel too little stack")
    else if lines = slices then return (target, if depth = 0 ∧ (target.splitOn "_1x1_").length = 2 then none else some "the second entry gives the kernel no stack")
    else return (target, some "the glue has another form")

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

/-- Why a check fails, for a message. -/
def explain (c : Claim) (program : Program) : String := Id.run do
  let mut at_ := 0
  for _ in List.range fuel do
    match program.fetch at_ with
    | some (.return_, _) => break
    | some (_, next) => at_ := next
    | none => return s!"no meaning of the code at {at_}"
  return if (c.plan program).isSome then "the check of the parts fails" else "the search finds no parts"

/-- What is wrong with a kernel, or nothing. -/
def verdict (c : Claim) (program : Program) : Option String :=
  match c.plan program with
  | none => some (explain c program)
  | some plan =>
    if !c.check program plan then some (explain c program)
    else if !c.possible then some "no call keeps the rules"
    else none

def main (files : List String) : IO UInt32 := do
  let mut go : List (String × ByteArray × Nat) := []
  let goFiles := files.filter (·.endsWith ".s")
  let mut glues : List (String × Option String) := []
  for file in goFiles do
    let text ← IO.FS.readFile file
    let own := goKernels text
    go := own ++ go
    let depth := Std.HashMap.ofList (own.map fun (name, _, stack) => (name, stack))
    glues := glue text (depth[·]?) ++ glues
  let stacks := Std.HashMap.ofList go
  let faults := Std.HashMap.ofList (glues.filterMap fun (name, fault) => fault.map (name, ·))
  let called := Std.HashSet.ofList (glues.map Prod.fst)
  let mut passed := 0
  let mut failed := 0
  for file in files.filter (!·.endsWith ".s") do
    let text ← IO.FS.readFile file
    let code := kernels text
    let started ← IO.monoMsNow
    let mut own := (0, 0)
    let mut seen : List String := []
    -- One task for each kernel.
    let mut tasks : Array (String × Task (Option String)) := #[]
    for (name, claim) in claims text do
      if seen.contains name then continue
      seen := name :: seen
      let stack := stacks[name]?
      -- What is wrong with the Go side of the kernel.
      let goFault : Option String :=
        if goFiles.isEmpty then none
        else if (stack.map fun s => s.1.data) != (code.lookup name).map (·.data) then some "the Go file holds other bytes"
        else if !called.contains name then some "no glue calls the kernel"
        else faults[name]?
      tasks := tasks.push (name, Task.spawn fun _ =>
        match goFault, code.lookup name, claim with
        | some fault, _, _ => some fault
        | none, none, _ => some "no code"
        | none, some _, none => some "a masked kernel"
        | none, some bytes, some c => verdict (match stack with | some (_, frame) => { c with frame } | none => c) (X86.program bytes))
    for (name, task) in tasks do
      match task.get with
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
