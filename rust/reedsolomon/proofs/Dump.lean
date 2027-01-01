import KernelProofs

/-! Prints every instruction that the decoder reads, in a form that a script can compare with another disassembler. -/

open Kernels

def showAddress (a : Address) : String :=
  s!"[{a.base.getD 99},{(a.index.map fun p => s!"{p.1}*{p.2.toNat}").getD "-"},{a.distance.toInt}]"

def showSource : Source → String
  | .register r => s!"g{r}" | .number v => s!"#{v.toInt}" | .memory a => showAddress a

def showVector : VectorSource → String
  | .register r => s!"v{r}" | .memory a n => s!"{showAddress a}:{n}" | .constant at_ n => s!"@{at_}:{n}"

def showOperation : Operation → String
  | .move => "move" | .xor => "xor" | .and => "and" | .add => "add" | .greater => "greater" | .ternary t => s!"ternary{t.toNat}"
  | .shiftRight n => s!"shift{n}" | .lookup => "lookup" | .affine => "affine"

def showInstruction : Instruction → String
  | .move t s => s!"mov g{t} {showSource s}" | .save a r => s!"save {showAddress a} g{r}" | .address t a => s!"lea g{t} {showAddress a}"
  | .add t s => s!"add g{t} {showSource s}" | .sub t s => s!"sub g{t} {showSource s}" | .subMemory a v => s!"submem {showAddress a} #{v.toInt}"
  | .compare a s => s!"cmp g{a} {showSource s}" | .shiftRight t n => s!"shr g{t} {n}" | .clear t => s!"clear g{t}" | .push r => s!"push g{r}"
  | .moveLow t r => s!"movl g{t} g{r}" | .testByte s m => s!"testb {showSource s} {m.toNat}" | .and t v => s!"and g{t} #{v.toInt}"
  | .andLow t v => s!"andl g{t} #{v.toInt}" | .shiftLeft t n => s!"shl g{t} {n}" | .shiftLeftLow t n => s!"shll g{t} {n}"
  | .pop r => s!"pop g{r}" | .jumpIf c to => s!"{match c with | .zero true => "je" | .zero false => "jne" | .below true => "jb" | .below false => "jae" | .sign true => "js" | .sign false => "jns"} {to}" | .jump to => s!"jmp {to}"
  | .vector t n op s => s!"v {showOperation op} {n} v{t} {" ".intercalate (s.map showVector)}"
  | .saveVector a n r => s!"vsave {n} {showAddress a} v{r}" | .clearUpper => "vzeroupper" | .nothing => "nop" | .return_ => "ret"

/-- Each argument holds lines of a name and the bytes of its code. -/
def main (args : List String) : IO UInt32 := do
  let out ← IO.getStdout
  for file in args do
    for line in (← IO.FS.readFile file).splitOn "\n" do
      let [name, bytes] := line.splitOn " " | continue
      let program := X86.program ⟨((bytes.splitOn ",").filterMap String.toNat?).toArray.map UInt8.ofNat⟩
      out.putStrLn s!"= {name}"
      let mut at_ := 0
      for _ in List.range 20000 do
        match program.fetch at_ with
        | none => out.putStrLn s!"{at_} none"; break
        | some (i, next) => out.putStrLn s!"{at_} {showInstruction i}"; at_ := next; if i = .return_ then break
  return 0
