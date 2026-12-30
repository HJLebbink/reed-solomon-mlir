//! The assembly steps of the lowering: run `llvm-mc` over a listing, take its bytes and its
//! instructions, and write them as the byte-holding lines of Go assembly. The rules a kernel
//! follows for the registers of its architecture are here too. The x86-64 targets follow the
//! System V rules and the arm64 targets follow the Arm procedure call standard.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::Regex;

use crate::kernels::Target;
use crate::tools::Llvm;

/// Names the byte where the code of a listing ends. The object file reports from that byte where the
/// constant pool begins, the pool the listing puts after the `ret` of the function.
const END_LABEL: &str = "GoKernelCodeEnd";

/// The registers a kernel of this target may not write. The list is empty. Go leaves R14 and X15
/// undefined in ABI0 code and restores both on the way back to ABIInternal code. Every amd64 signal
/// handler of the runtime loads g from thread-local storage instead of from R14. An ABI0 kernel may
/// therefore write either register. The vector registers are all caller saved.
pub(crate) const RESERVED_AMD64: &[&str] = &[];

/// One instruction of a kernel: its address in `.text` and the text `objdump` read of it.
#[derive(Clone, Debug)]
pub(crate) struct Insn {
    pub addr: usize,
    pub text: String,
}

/// Returns the text of the listing up to and including its last `ret`.
fn code_of(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut last: isize = -1;
    for (i, l) in lines.iter().enumerate() {
        let s = l.trim().trim_end_matches(';');
        if s == "ret" || s == "retq" {
            last = i as isize;
        }
    }
    if last < 0 {
        return None;
    }
    Some(lines[..=last as usize].join("\n"))
}

/// Runs `llvm-mc` over the text of a listing of the target. The return holds the bytes of the
/// `.text` section and the length of the code in it, the part before the constant pool.
pub(crate) fn assemble_text(
    llvm: &Llvm,
    text: &str,
    stem: &Path,
    t: &Target,
) -> Result<(Vec<u8>, usize), String> {
    let code = code_of(text).ok_or_else(|| format!("{}: no ret", stem.display()))?;
    // The listings hold Intel syntax without the directive that asks for it.
    let head = if t.intel {
        ".intel_syntax noprefix\n"
    } else {
        ""
    };
    let src = {
        let mut s = stem.as_os_str().to_os_string();
        s.push(".s");
        s
    };
    let body = format!(
        "{head}{code}\n{END_LABEL}:\n{}",
        text.strip_prefix(code.as_str()).unwrap_or(text)
    );
    fs::write(&src, body.as_bytes()).map_err(|e| format!("{}: {e}", src.to_string_lossy()))?;
    let obj = {
        let mut s = stem.as_os_str().to_os_string();
        s.push(".o");
        PathBuf::from(s)
    };
    let args = [
        format!("-triple={}", t.triple),
        "-filetype=obj".to_string(),
        format!("-mattr={}", t.mc.join(",")),
        "-o".to_string(),
        obj.to_string_lossy().into_owned(),
        src.to_string_lossy().into_owned(),
    ];
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    llvm.tool("llvm-mc", &args, &[])
        .map_err(|e| format!("{}: {e}", src.to_string_lossy()))?;
    text_bytes(&obj)
}

/// Returns the `.text` of an object file with the length of the code in it. The call fails when the
/// object needs any relocation. A kernel that needs a loader cannot be copied as bytes.
pub(crate) fn text_bytes(obj: &Path) -> Result<(Vec<u8>, usize), String> {
    let bytes = fs::read(obj).map_err(|e| format!("{}: {e}", obj.display()))?;
    let file = Elf::parse(&bytes).ok_or_else(|| format!("{}: not an ELF object", obj.display()))?;
    for s in &file.sections {
        if s.name.starts_with(".rel") && s.size != 0 {
            return Err(format!(
                "{}: {} bytes of relocations in {}",
                obj.display(),
                s.size,
                s.name
            ));
        }
    }
    let text = file
        .section(".text")
        .ok_or_else(|| format!("{} has no .text", obj.display()))?;
    let end_of_text = text.start + text.size;
    if end_of_text as usize > bytes.len() {
        return Err(format!(
            "{}: .text reaches past the end of the file",
            obj.display()
        ));
    }
    let bs = bytes[text.start as usize..end_of_text as usize].to_vec();
    // A listing with no constant pool has no code to tell from data.
    let end = match file.symbol(END_LABEL) {
        Some(value) if (value as usize) <= bs.len() => value as usize,
        Some(_) => {
            return Err(format!(
                "{}: {END_LABEL} is past the end of .text",
                obj.display()
            ));
        }
        None => bs.len(),
    };
    Ok((bs, end))
}

/// One section header of an object file, with its name read from the section-name string table.
pub(crate) struct ElfSection {
    pub name: String,
    pub kind: u32,
    pub start: u64,
    pub size: u64,
}

impl ElfSection {
    fn end(&self) -> u64 {
        self.start + self.size
    }
}

/// A 64-bit object file, read enough to copy its `.text` as bytes.
pub(crate) struct Elf {
    sections: Vec<ElfSection>,
    syms: Vec<(String, u64)>,
}

impl Elf {
    /// Reads the section headers, their names and the symbol table of an object file. None when the
    /// bytes hold no ELF64 object.
    fn parse(bytes: &[u8]) -> Option<Self> {
        let u16 = |at: usize| -> Option<usize> {
            Some(i64::from(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?)) as usize)
        };
        let u32 = |at: usize| -> Option<u32> {
            Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
        };
        let u64 = |at: usize| -> Option<u64> {
            Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
        };
        if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
            return None;
        }
        let shoff = u64(0x28)? as usize;
        let shentsize = u16(0x3a)?;
        let shnum = u16(0x3c)?;
        let shstrndx = u16(0x3e)?;
        if shentsize < 64 || shoff + shnum * shentsize > bytes.len() {
            return None;
        }
        let header = |i: usize| shoff + i * shentsize;
        let name_at = |table: &[u8], off: usize| -> String {
            let end = table[off..]
                .iter()
                .position(|c| *c == 0)
                .map_or(table.len(), |e| off + e);
            String::from_utf8_lossy(&table[off..end]).into_owned()
        };
        // The names of the sections live in the string table the header names.
        let shstrtab_section = header(shstrndx);
        let strtab_start = u64(shstrtab_section + 0x18)? as usize;
        let strtab_size = u64(shstrtab_section + 0x20)? as usize;
        let strtab = bytes.get(strtab_start..strtab_start + strtab_size)?;
        let mut sections = Vec::with_capacity(shnum);
        for i in 0..shnum {
            let h = header(i);
            sections.push(ElfSection {
                name: name_at(strtab, u32(h)? as usize),
                kind: u32(h + 4)?,
                start: u64(h + 0x18)?,
                size: u64(h + 0x20)?,
            });
        }
        // The symbols of the object, with their names read from the string table the section links
        // to. The value of a symbol of an object file is its address inside its section.
        let mut syms = Vec::new();
        for i in 0..shnum {
            if sections[i].kind != 2 {
                continue; // SHT_SYMTAB
            }
            let link = u32(header(i) + 0x28)? as usize;
            let Some(strings) = sections.get(link) else {
                continue;
            };
            if strings.end() as usize > bytes.len() || sections[i].end() as usize > bytes.len() {
                continue;
            }
            let strings = &bytes[strings.start as usize..strings.end() as usize];
            let entsize = u64(header(i) + 0x38)?;
            if entsize < 24 {
                continue;
            }
            for e in 0..sections[i].size / entsize {
                let at = (sections[i].start + e * entsize) as usize;
                syms.push((name_at(strings, u32(at)? as usize), u64(at + 8)?));
            }
        }
        Some(Self { sections, syms })
    }

    fn section(&self, name: &str) -> Option<&ElfSection> {
        self.sections.iter().find(|s| s.name == name)
    }

    /// The value of the named symbol, which is its address inside `.text`.
    fn symbol(&self, name: &str) -> Option<u64> {
        self.syms.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
    }
}

/// Returns the instructions of an object file of the target in address order.
pub(crate) fn disassemble(llvm: &Llvm, obj: &Path, t: &Target) -> Result<Vec<Insn>, String> {
    let obj = obj.to_string_lossy().into_owned();
    let mut args: Vec<&str> = vec!["-d", "--no-show-raw-insn"];
    if t.intel {
        args.push("-Mintel");
    }
    args.push(&obj);
    let out = llvm
        .tool("llvm-objdump", &args, &[])
        .map_err(|e| format!("{obj}: {e}"))?;
    let mut insns: Vec<Insn> = Vec::new();
    for line in String::from_utf8_lossy(&out).split('\n') {
        // A line is "   12:\vmtupdqu64\tzmm0, zmmword ptr [rsp]". Only those start with a space:
        // the header line starts with the path of the object.
        if !line.starts_with(' ') {
            continue;
        }
        let Some(i) = line.find(':') else {
            continue;
        };
        let Ok(addr) = usize::from_str_radix(line[..i].trim(), 16) else {
            continue;
        };
        let text = line[i + 1..].trim();
        if text.is_empty() {
            continue;
        }
        insns.push(Insn {
            addr,
            text: text.split_whitespace().collect::<Vec<_>>().join(" "),
        });
    }
    insns.sort_by_key(|x| x.addr);
    Ok(insns)
}

/// Fails when an instruction of `insns` writes a register of `reserved`. A kernel runs with the
/// registers of the caller intact, because nothing saves them: the glue of the kernel is plain Go,
/// and the kernel is entered from there.
pub(crate) fn check_registers(insns: &[Insn], reserved: &[&str]) -> Result<(), String> {
    for in_ in insns {
        let Some(dst) = destination(&in_.text) else {
            continue;
        };
        if reserved.contains(&dst.to_lowercase().as_str()) {
            return Err(format!(
                "the kernel writes the reserved register {dst}: {}",
                in_.text
            ));
        }
    }
    Ok(())
}

/// Matches the register of the Go runtime that a signal handler reads, in any of the forms objdump
/// writes a general register in.
fn re_writes_g() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"\b[wx]28\b").expect("writes g"))
}

/// Reads the number of a general register an operand names.
fn re_reg_arm64() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^([wx])([0-9]{1,2})$").expect("general register"))
}

/// Fails when a kernel of the arm64 target touches the register that holds g: a signal handler reads
/// that register while the kernel runs. Fails as well when the kernel changes a register of the Go
/// runtime or of the Arm procedure call standard and does not put it back before it returns. A
/// kernel gets its frame record from the call of its glue. The store of R29 and R30 in the prologue
/// of the kernel is the save the check asks for, and the load of its epilogue puts both back.
pub(crate) fn check_aapcs(insns: &[Insn]) -> Result<(), String> {
    // The lower case text of every instruction is read once. The check of a register that a kernel
    // writes walks the whole listing, looking for the save of that register and the load of it.
    let lows: Vec<String> = insns.iter().map(|in_| in_.text.to_lowercase()).collect();
    for (i, low) in lows.iter().enumerate() {
        if re_writes_g().is_match(low) {
            return Err(format!(
                "the kernel writes the register R28, which holds g for the Go runtime: {}",
                insns[i].text
            ));
        }
    }
    for in_ in insns {
        for reg in written_arm64(&in_.text) {
            let Some(caps) = re_reg_arm64().captures(reg) else {
                continue;
            };
            let n = &caps[2];
            if !kept_arm64(n) {
                continue;
            }
            let (mut saved, mut loaded) = (false, false);
            for low in &lows {
                if !mentions_arm64(low, n) {
                    continue;
                }
                if low.starts_with("st") {
                    saved = true;
                } else if low.starts_with("ld") {
                    loaded = true;
                }
            }
            if !saved || !loaded {
                return Err(format!(
                    "the kernel changes x{n} without restoring it (saved {saved}, loaded {loaded}): {}",
                    in_.text
                ));
            }
        }
    }
    Ok(())
}

/// Reports whether the number is one of the registers a kernel may only change by putting it back,
/// R18 to R30. R18 is the platform register. R19 to R28 are the registers the Arm procedure call
/// standard saves. R26 to R28 also belong to the Go runtime, and R28 holds g. R29 and R30 are the
/// frame pointer and the link register.
fn kept_arm64(n: &str) -> bool {
    matches!(n.parse::<u32>(), Ok(v) if (18..=30).contains(&v))
}

/// Reports whether the text of an instruction names general register `n`. The x and the w are the two
/// widths objdump writes a general register in, and the character behind the number keeps x1 from
/// reading x18.
fn mentions_arm64(text: &str, n: &str) -> bool {
    let b = text.as_bytes();
    let digits = n.as_bytes();
    b.windows(digits.len() + 2).any(|w| {
        (w[0] == b'x' || w[0] == b'w')
            && w[1..=digits.len()] == *digits
            && matches!(w[digits.len() + 1], b' ' | b',' | b']' | b'!')
    })
}

/// Returns the registers an instruction of a kernel writes. That register is the first operand of
/// the instruction, and for the load of a pair also its second. The instructions that read their
/// operands and write no register are the stores, the comparisons, the branches and the prefetches.
/// A store exclusive writes its status into its first operand, so it counts as a write of that
/// register.
fn written_arm64(text: &str) -> Vec<&str> {
    let Some((mnemonic, rest)) = text.split_once(' ') else {
        return Vec::new();
    };
    let mnemonic = mnemonic.to_lowercase();
    let exclusive = mnemonic.starts_with("stx") || mnemonic.starts_with("stlx");
    if !exclusive
        && (mnemonic.starts_with("st")
            || mnemonic.starts_with("cmp")
            || mnemonic.starts_with("cmn")
            || mnemonic.starts_with("fcmp")
            || mnemonic.starts_with("tst")
            || mnemonic.starts_with("prfm")
            || branch_arm64(&mnemonic)
            || matches!(
                mnemonic.as_str(),
                "svc" | "brk" | "msr" | "dmb" | "dsb" | "isb" | "nop"
            ))
    {
        return Vec::new();
    }
    let ops = split_operands(rest.trim_start_matches([' ', '\t']));
    let mut n = 1;
    if mnemonic.starts_with("ldp")
        || mnemonic.starts_with("ldnp")
        || mnemonic.starts_with("ldxp")
        || mnemonic.starts_with("ldaxp")
    {
        n = 2;
    }
    let mut regs = Vec::new();
    for op in ops.iter().take(n) {
        let op = op.trim();
        if re_reg_arm64().is_match(op) {
            regs.push(op);
        }
    }
    regs
}

/// Reports whether `mnemonic` is a branch, which writes no register it names. The branch with link
/// writes x30, which the check of the restored registers covers. Other instructions that start with b,
/// such as bic, bfi and bsl, do write their first operand.
fn branch_arm64(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "b" | "bl" | "br" | "blr" | "ret" | "bti" | "cbz" | "cbnz" | "tbz" | "tbnz"
    ) || mnemonic.starts_with("b.")
        || mnemonic.starts_with("bc.")
}

/// Returns the register an instruction writes, when it writes one of its own. That is its first
/// operand, except for a push, which writes only memory, and for the instructions that read their
/// operands and write no register.
fn destination(text: &str) -> Option<String> {
    let (mnemonic, rest) = text.split_once(' ')?;
    let mnemonic = mnemonic.to_lowercase();
    if mnemonic == "push" || mnemonic == "pushq" {
        return None;
    }
    if mnemonic.starts_with("cmp")
        || mnemonic.starts_with("test")
        || matches!(mnemonic.as_str(), "bt" | "bts" | "lock")
    {
        return None;
    }
    let operands = split_operands(rest);
    let first = operands.first().map(|s| s.trim())?;
    // A broadcast operand, as `vmovapd zmm0, zmmword ptr [rax] {1to16}` ends with one, and a
    // register never holds a bracket, a space or the size word objdump writes before memory.
    let first = match first.find('{') {
        Some(i) => first[..i].trim_end(),
        None => first,
    };
    if !is_register(first) {
        return None;
    }
    Some(first.to_string())
}

/// Reports whether `text` names a register of the target, as opposed to a piece of memory or a
/// number.
fn is_register(text: &str) -> bool {
    if text.is_empty() || !text.bytes().all(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    // A number is not a register, and every register of the target starts with a letter.
    text.as_bytes()[0].is_ascii_alphabetic()
}

/// Returns the operands of an instruction line, split on the commas that sit outside every bracket.
fn split_operands(s: &str) -> Vec<&str> {
    let mut ops = Vec::new();
    let (mut depth, mut start) = (0i32, 0usize);
    for (i, c) in s.char_indices() {
        match c {
            '[' | '{' => depth += 1,
            ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                ops.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    ops.push(&s[start..]);
    ops
}

/// Writes `bs` as the byte-holding lines of the architecture of the target, one per instruction
/// where `insns` covers them. `bs[0]` is the byte at address 0 of `.text`.
pub(crate) fn emit_bytes(b: &mut String, bs: &[u8], insns: &[Insn], t: &Target) {
    let in_: Vec<&Insn> = insns.iter().filter(|x| x.addr < bs.len()).collect();
    let mut pos = 0usize;
    for (i, x) in in_.iter().enumerate() {
        let start = x.addr;
        let mut end = bs.len();
        if i + 1 < in_.len() && in_[i + 1].addr < end {
            end = in_[i + 1].addr;
        }
        if start < pos {
            continue;
        }
        if start > pos {
            emit_chunk(b, &bs[pos..start], "", t);
        }
        if end > start {
            emit_chunk(b, &bs[start..end], &x.text, t);
        }
        if end > pos {
            pos = end;
        }
    }
    if pos < bs.len() {
        emit_chunk(b, &bs[pos..], "", t);
    }
}

/// Writes `bs` as the widest byte-holding lines the architecture of the target knows, with `text` as
/// the comment of the first of them. x86-64 has QUAD, LONG, WORD and BYTE; aarch64 has WORD and
/// BYTE, and every instruction of it is four bytes wide anyway.
fn emit_chunk(b: &mut String, bs: &[u8], text: &str, t: &Target) {
    let mut comment = String::new();
    if !text.is_empty() {
        comment = format!("\t// {text}");
    }
    let mut i = 0;
    while i < bs.len() {
        let n = bs.len() - i;
        if t.intel && n >= 8 {
            b.push_str(&format!(
                "\tQUAD\t$0x{:016x}{}\n",
                u64::from_le_bytes(bs[i..i + 8].try_into().expect("eight bytes")),
                comment
            ));
            i += 8;
        } else if t.intel && n >= 4 {
            b.push_str(&format!(
                "\tLONG\t$0x{:08x}{}\n",
                u32::from_le_bytes(bs[i..i + 4].try_into().expect("four bytes")),
                comment
            ));
            i += 4;
        } else if t.intel && n >= 2 {
            b.push_str(&format!(
                "\tWORD\t$0x{:04x}{}\n",
                u16::from_le_bytes(bs[i..i + 2].try_into().expect("two bytes")),
                comment
            ));
            i += 2;
        } else if !t.intel && n >= 4 {
            b.push_str(&format!(
                "\tWORD\t$0x{:08x}{}\n",
                u32::from_le_bytes(bs[i..i + 4].try_into().expect("four bytes")),
                comment
            ));
            i += 4;
        } else {
            b.push_str(&format!("\tBYTE\t$0x{:02x}{}\n", bs[i], comment));
            i += 1;
        }
        comment = String::new();
    }
}

/// The shapes with which an x86-64 kernel moves or reaches its own stack. The stack pointer moves
/// with pushes and pops and with sub and add of the pointer, and a displacement names an address
/// above the pointer, growing up towards the entry.
fn re_push() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^\s*push(?:q)?\b").expect("push"))
}

fn re_pop() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^\s*pop(?:q)?\b").expect("pop"))
}

/// The verb of the move is the first group and the amount the second. One pattern therefore holds
/// both the form that takes the pointer down and the form that brings the pointer back.
fn re_rsp_move() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"^\s*(sub|add)(?:q)?\s+rsp\s*,\s*[#$]?(0x[0-9a-f]+|[0-9]+)")
            .expect("move of rsp")
    })
}

fn re_call() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^\s*(?:call|callq)\b").expect("call"))
}

fn re_rsp_disp() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"\[\s*rsp\s*(?:,\s*)?([+-]?)\s*(0x[0-9a-f]+|[0-9]+)\s*\]")
            .expect("displacement")
    })
}

/// Returns the deepest byte of the stack that the x86-64 code reaches below the stack pointer it is
/// entered with. The glue makes a frame deep enough to hold it. Go looks at the size of the stack
/// only where a function begins, and the stack of a goroutine can be small.
///
/// The follow walks the pointer as the code runs. Pushes and pops and sub and add of the pointer
/// move it. Every access that names the pointer reaches as deep as the address it reads.
pub(crate) fn max_stack_amd64(code: &str) -> Result<i64, String> {
    let mut f = StackFollow::default();
    for ln in asm_lines(code) {
        if re_push().is_match(&ln.low) {
            f.depth += 8;
        }
        if re_pop().is_match(&ln.low) {
            f.depth -= 8;
        }
        f.move_(&ln, re_rsp_move(), re_call())?;
        // The accesses the instruction makes of its own stack.
        for m in re_rsp_disp().captures_iter(&ln.low) {
            let n = signed(&m).ok_or_else(|| format!("bad displacement: {}", ln.text))?;
            f.reach(f.depth - n);
        }
    }
    Ok(f.deepest)
}

/// The number of bytes that an access of the stack is read as being wide. The widest thing an arm64
/// kernel moves on the stack is one data vector. The pair of a store pair is two of them. The follow
/// reads an access by the address it names, and an access of that width reaches that many bytes
/// above it.
pub(crate) const STACK_ACCESS: i64 = 16;

/// The shapes with which an arm64 kernel moves or reaches its own stack.
///
/// - A pre-index write moves the pointer down by the negative immediate it names and works the
///   space that it skipped.
/// - A post-index read gives that space back.
/// - A displacement names an address above the pointer, growing up towards the entry.
///
/// The pointer of aarch64 is sp, written with and without the x that names it a 64-bit register.
fn re_pre_index() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"\[\s*(?:x)?sp\s*,\s*#(-?)(0x[0-9a-f]+|[0-9]+)\]!").expect("pre-index")
    })
}

fn re_post_index() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"\[\s*(?:x)?sp\s*\]\s*,\s*#(-?)(0x[0-9a-f]+|[0-9]+)").expect("post-index")
    })
}

fn re_sp_disp() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"\[\s*(?:x)?sp\s*(?:,\s*#(-?)(0x[0-9a-f]+|[0-9]+))?\s*\]")
            .expect("displacement")
    })
}

/// The verb of the move is the first group and the amount the second, as in `re_rsp_move`.
fn re_sp_move() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"^\s*(sub|add)\s+(?:x)?sp\s*,\s*(?:x)?sp\s*,\s*#(0x[0-9a-f]+|[0-9]+)")
            .expect("move of sp")
    })
}

/// The stack forms that count in SVE registers: a move of the pointer by `addvl` or `addpl`, and an
/// access whose offset is a multiple of the vector length.
fn re_sve_stack() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"^\s*add[vp]l\b.*\bsp\b|\bsp\b.*\bvl\b|^\s*(?:str|ldr)\s+[zp][0-9]+\s*,\s*\[\s*sp\b|^\s*(?:st|ld)[1-4]r?[qbhwd]+\b.*\[\s*sp\b").expect("SVE stack")
    })
}

fn re_bl() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^\s*(?:bl|blr)\b").expect("bl"))
}

/// Returns the deepest byte of the stack the arm64 code reaches below the stack pointer it is entered
/// with, the way `max_stack_amd64` does for x86-64. Every access of the stack is read as
/// `STACK_ACCESS` bytes wide, because a store of one data vector reaches past the address it names.
///
/// The follow reads no offset that counts SVE registers, so a kernel that puts such a register on the
/// stack is an error.
pub(crate) fn max_stack_arm64(code: &str) -> Result<i64, String> {
    let mut f = StackFollow::default();
    for ln in asm_lines(code) {
        if re_sve_stack().is_match(&ln.low) {
            return Err(format!("an SVE register on the stack: {}", ln.text));
        }
        if let Some(m) = re_pre_index().captures(&ln.low) {
            // The instruction moves the pointer by the immediate it names and works the stack that is
            // left below it. The immediate of a store is negative: the pointer grows towards 0, so a
            // negative immediate takes it down and the depth goes up.
            let n = signed(&m).ok_or_else(|| format!("bad pre-index write: {}", ln.text))?;
            f.depth -= n;
            f.reach(f.depth + width_of(&ln.low));
            continue;
        }
        if let Some(m) = re_post_index().captures(&ln.low) {
            let n = signed(&m).ok_or_else(|| format!("bad post-index read: {}", ln.text))?;
            f.depth = (f.depth - n).max(0);
            f.reach(f.depth + width_of(&ln.low));
            continue;
        }
        // The instruction may move the pointer itself, and then works the stack that is left below it.
        f.move_(&ln, re_sp_move(), re_bl())?;
        // The accesses the instruction makes of its own stack. A displacement names an address above
        // the pointer, so the deepest byte of an access of it is that address.
        for m in re_sp_disp().captures_iter(&ln.low) {
            let mut n = 0;
            if m.get(2).is_some_and(|d| !d.as_str().is_empty()) {
                n = signed(&m).ok_or_else(|| format!("bad displacement: {}", ln.text))?;
            }
            f.reach(f.depth - n + width_of(&ln.low));
        }
    }
    Ok(f.deepest)
}

/// Reads the amount of an immediate whose first group may have caught a minus. None when the groups
/// hold no number.
fn signed(caps: &regex::Captures) -> Option<i64> {
    let mut n = num(&caps[2])?;
    if caps.get(1).is_some_and(|s| s.as_str() == "-") {
        n = -n;
    }
    Some(n)
}

/// Returns the number of bytes that an instruction of the stack reaches above the address it names.
/// A pair of a store pair or a load pair is two data vectors, and anything else is one.
fn width_of(low: &str) -> i64 {
    if low.starts_with("stp") || low.starts_with("ldp") {
        2 * STACK_ACCESS
    } else {
        STACK_ACCESS
    }
}

/// Follows the stack pointer through the code of a kernel: how far below its value at the entry it
/// is now, and how far below it the kernel has reached.
#[derive(Default)]
struct StackFollow {
    depth: i64,
    deepest: i64,
}

impl StackFollow {
    /// Records that the kernel touches the byte `n` below the pointer it was entered with.
    fn reach(&mut self, n: i64) {
        self.deepest = self.deepest.max(n);
    }

    /// Follows an instruction that moves the pointer. `mv` and `call` are the patterns of the two
    /// forms that change it, of the architecture of the code. The pointer never rises above its
    /// value at the entry, and a call leaves the address it returns to below the pointer.
    fn move_(&mut self, ln: &AsmLine, mv: &Regex, call: &Regex) -> Result<(), String> {
        if let Some((down, n)) = moved(mv, &ln.low, &ln.text)? {
            if down {
                self.depth += n;
            } else {
                self.depth -= n;
            }
        }
        self.depth = self.depth.max(0);
        self.reach(self.depth);
        if call.is_match(&ln.low) {
            self.reach(self.depth + 8);
        }
        Ok(())
    }
}

/// One instruction line of a listing: its text without the label in front of it, and the same text
/// in lower case, which the patterns of the stack follow match.
struct AsmLine {
    text: String,
    low: String,
}

/// Returns the instruction lines of `code`. Blank lines, comments and directives are left out, and
/// a label on a line of its own introduces the instruction that follows it.
fn asm_lines(code: &str) -> Vec<AsmLine> {
    let mut lines = Vec::new();
    for line in code.split('\n') {
        let mut l = line.trim();
        if l.is_empty() || l.starts_with("//") || l.starts_with('#') || l.starts_with('.') {
            continue;
        }
        if let Some(i) = l.find(':')
            && !l[..i].contains([' ', '\t'])
        {
            l = l[i + 1..].trim();
            if l.is_empty() {
                continue;
            }
        }
        lines.push(AsmLine {
            text: l.to_string(),
            low: l.to_lowercase(),
        });
    }
    lines
}

/// Reads the verb and the amount of an instruction matched by `re`, which holds the verb in its first
/// group and the amount in its second. None when `re` does not match the line. The pointer moves down
/// for a sub, which is the direction the follow counts, and up for an add.
fn moved(re: &Regex, low: &str, text: &str) -> Result<Option<(bool, i64)>, String> {
    let Some(caps) = re.captures(low) else {
        return Ok(None);
    };
    let n = num(&caps[2]).ok_or_else(|| format!("bad {}: {text}", re.as_str()))?;
    Ok(Some((caps.get(1).is_some_and(|v| v.as_str() == "sub"), n)))
}

/// Reads an assembly integer, decimal or hexadecimal.
fn num(s: &str) -> Option<i64> {
    let s = s.strip_prefix('$').unwrap_or(s);
    if let Some(hex) = s.strip_prefix("0x") {
        return i64::from_str_radix(hex, 16).ok();
    }
    s.parse::<i64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A nonempty list of registers to hold the check to. The amd64 list is empty, because every
    /// register of that target is free for a kernel of it.
    const RESERVED_FOR_TEST: &[&str] = &["r12", "r12d", "r12w", "r12b"];

    /// Walks an object file of each kind past the check that keeps a kernel free of relocations. One
    /// object needs no relocation, and the tool copies it as bytes. The second object reaches
    /// outside its own bytes, which the check rejects.
    #[test]
    fn text_bytes_keeps_relocations_out() {
        let text: Vec<u8> = vec![0x90, 0xf4, 0x48, 0x8b, 0x04, 0x25, 0x00, 0x00];
        let dir = work_dir("text-bytes");
        let clean = write_elf(&dir, "clean.o", &[elf_section(".text", 1, &text)]);
        let (bs, code_len) =
            text_bytes(&clean).expect("an object without relocations failed the check");
        assert_eq!(bs, text, "the bytes of .text");
        // A listing with no constant pool has no code to tell from data.
        assert_eq!(
            code_len,
            text.len(),
            "the code of a listing with no constant pool"
        );

        let mut sections = vec![elf_section(".text", 1, &text)];
        sections.push(elf_section(".rela.text", 4, &[0u8; 24]));
        let with_rel = write_elf(&dir, "with-rel.o", &sections);
        let err = text_bytes(&with_rel).expect_err("an object with a relocation passed the check");
        assert!(
            err.contains(".rela.text"),
            "the failure should name the section: {err}"
        );
    }

    /// Runs a kernel that writes a register of the list past the check of a whole disassembly.
    #[test]
    fn check_registers_rejects_a_reserved_write() {
        let insns = vec![
            Insn {
                addr: 0,
                text: "vmovups zmm0, zmmword ptr [rdi]".into(),
            },
            Insn {
                addr: 8,
                text: "mov r12, rax".into(),
            },
        ];
        let err = check_registers(&insns, RESERVED_FOR_TEST)
            .expect_err("a kernel writing a register of the list passed the check");
        assert!(
            err.contains("r12") && err.contains("mov r12, rax"),
            "the failure should name the register and the instruction: {err}"
        );
    }

    /// Runs the instructions a kernel may hold past the same check. The set holds a moved stack
    /// pointer, written memory, a comparison and a push. It also holds the registers that Go leaves
    /// undefined in ABI0 code, among them R14. A kernel of this target writes R14 freely.
    #[test]
    fn check_registers_passes_free_writes() {
        let texts = [
            "vmovups zmmword ptr [rsi], zmm0",
            "mov rax, r14",
            "cmp r14, rax",
            "push r14",
            "sub rsp, 0x40",
            "vgf2p8affineqb zmm1, zmm0, zmm15, 0",
            "mov r14, rax",
            "lea r14, qword ptr [rbx + 0x10]",
            "vmovdqu64 zmm14, zmmword ptr [r14]",
            "movzx r14b, al",
            "add rsp, 0x40",
            "pop r14",
        ];
        let insns: Vec<Insn> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| Insn {
                addr: i * 8,
                text: t.to_string(),
            })
            .collect();
        check_registers(&insns, RESERVED_AMD64)
            .expect("instructions that write no reserved register failed the check");
    }

    /// Checks that the amd64 list keeps no register back for the runtime. R14 holds g, but an ABI0
    /// kernel may write R14. The runtime restores R14 on the way back to ABIInternal code, and its
    /// amd64 signal handler reads g from thread-local storage.
    #[test]
    fn reserved_amd64_is_free() {
        assert!(
            RESERVED_AMD64.is_empty(),
            "the amd64 list of reserved registers holds something"
        );
        for a in crate::kernels::GFNI512.attrs {
            assert!(
                !a.contains("reserve-r14"),
                "the GFNI target asks llc to keep R14 away with {a}"
            );
        }
    }

    /// Walks the first operand of the instruction text objdump writes, which is where a write of a
    /// register shows up.
    #[test]
    fn destination_reads_the_first_operand() {
        let cases = [
            ("mov rax, rbx", "rax"),
            ("mov qword ptr [rsp + 0x10], rax", ""),
            ("vmovapd zmm1, zmmword ptr [rip + 0x40] {1to8}", "zmm1"),
            ("xor eax, eax", "eax"),
            ("pop r14", "r14"),
            ("push r14", ""),
            ("cmp rax, rbx", ""),
            ("ret", ""),
            ("vzeroupper", ""),
            ("add [rdi + rcx*8 + 0x20], eax", ""),
        ];
        for (text, want) in cases {
            let got = destination(text).unwrap_or_default();
            assert_eq!(got, want, "{text}");
        }
    }

    /// The prologue, the body and the epilogue of an arm64 kernel. The kernel spills two
    /// callee-saved registers and the vector registers it has no room for. The pre-index store of
    /// the prologue opens the frame, and the reads and writes of the body work it. The post-index
    /// load of the epilogue gives the space back.
    const ARM_LISTING: &str = r#"
	stp	x29, x30, [sp, #-0x40]!
	str	q8, [sp, #0x10]
	str	q9, [sp, #0x20]
	mov	x29, #1
	ldr	q8, [sp, #0x10]
	ldr	q9, [sp, #0x20]
	ldp	x29, x30, [sp], #0x40
	ret
"#;

    /// Follows the stack pointer of arm64 code. The pre-index store of the prologue opens a frame of
    /// 0x40 below the pointer the kernel is entered with. The writes of the body work that frame,
    /// and the post-index load of the epilogue gives the space back. The deepest byte is the bottom
    /// of that frame, read as the pair of vector registers that a store pair leaves there.
    #[test]
    fn max_stack_arm64_follows_the_frame_of_the_prologue() {
        let depth = max_stack_arm64(ARM_LISTING).expect("the listing failed the follow");
        assert_eq!(depth, 0x40 + 2 * STACK_ACCESS);
    }

    /// The follow counts bytes and not SVE registers, so it must refuse every listing that puts an SVE
    /// register on the stack. A depth that left such a register out would give the glue a frame that is
    /// too small. An SVE access of a shard and a saved general register are no such forms.
    #[test]
    fn max_stack_arm64_refuses_an_sve_register_on_the_stack() {
        for code in [
            "\taddvl\tsp, sp, #-3\n",
            "\tstr\tz8, [sp]\n",
            "\tldr\tz8, [sp, #2, mul vl]\n",
            "\tldr\tp4, [sp, #7, mul vl]\n",
            "\tst1b\t{ z8.b }, p0, [sp, #1, mul vl]\n",
            "\tld1rqb\t{ z8.b }, p0/z, [sp]\n",
        ] {
            assert!(max_stack_arm64(code).is_err(), "the follow took {code:?}");
        }
        let code = "\tstr\tx19, [sp, #-16]!\n\tldr\tz1, [x3, #2, mul vl]\n\tst1b\t{ z8.b }, p0, [x1, x3]\n\tldr\tx19, [sp], #16\n";
        assert_eq!(max_stack_arm64(code), Ok(16 + STACK_ACCESS));
    }

    /// Reads every shape with which an arm64 kernel moves or reaches its own stack. The pointer
    /// moves with a pre-index write, a post-index read and sub and add of the pointer. A
    /// displacement names an address above the pointer.
    #[test]
    fn max_stack_arm64_reads_every_form_of_a_stack_access() {
        let cases = [
            // The pointer goes down by the negative immediate and the store lands on it.
            (
                "pre-index store pair",
                "\tstp\tq0, q1, [sp, #-0x20]!\n\tret\n",
                0x20 + 2 * STACK_ACCESS,
            ),
            // The pointer comes back up by the immediate and nothing is left below it.
            (
                "post-index load pair",
                "\tstp\tq0, q1, [sp, #-0x20]!\n\tldp\tq0, q1, [sp], #0x20\n\tret\n",
                0x20 + 2 * STACK_ACCESS,
            ),
            // The frame of the kernel itself, with the write of one vector at its bottom.
            (
                "sub of the pointer",
                "\tsub\tsp, sp, #0x130\n\tstp\tq0, q1, [sp, #0xc0]\n\tadd\tsp, sp, #0x130\n\tret\n",
                0x130,
            ),
            // A call leaves the address it returns to below the pointer.
            ("call", "\tsub\tx29, sp, #0x10\n\tbl\thelper\n\tret\n", 8),
            // The label of the loop introduces its instruction, which moves the pointer.
            (
                "label before the instruction",
                "2:\n\tsub\tsp, sp, #0x10\n\tb\t2b\n",
                0x10,
            ),
        ];
        for (name, code, want) in cases {
            let got = max_stack_arm64(code).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(got, want, "{name}");
        }
    }

    /// Returns the instructions of `code`, the way the disassembler of the target returns them.
    fn insns_of(code: &str) -> Vec<Insn> {
        code.split('\n')
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .enumerate()
            .map(|(i, l)| Insn {
                addr: i * 4,
                text: l.split_whitespace().collect::<Vec<_>>().join(" "),
            })
            .collect()
    }

    /// Runs the arm64 check over the pieces of code each of which breaks one of its rules, and over
    /// the code that breaks none of them. A kernel runs with the registers of its caller intact.
    /// The glue that calls the kernel is plain Go and saves nothing. A signal can arrive while the
    /// kernel runs. The registers of the Go runtime and the registers the Arm procedure call
    /// standard saves must therefore be the same on both sides of the kernel.
    #[test]
    fn check_aapcs_fails_the_kernel_that_keeps_no_register() {
        let cases: [(&str, &str, &str); 10] = [
            ("clean", ARM_LISTING, ""),
            // The kernel of a goroutine runs with g in R28, which a signal handler reads.
            ("writes g", "\tadd\tx28, x0, #1\n\tret\n", "x28"),
            // The platform register of the ABI, which the allocator is told away from but which the
            // kernel may still reach for.
            (
                "writes the platform register",
                "\tmov\tx18, x0\n\tret\n",
                "x18",
            ),
            // R27 and R26 belong to the Go runtime.
            (
                "writes a register of the runtime",
                "\tmov\tx27, x0\n\tmov\tx26, x1\n\tret\n",
                "x27",
            ),
            // A callee-saved register of the convention, with no store and no load of it.
            (
                "writes a callee-saved register",
                "\tmov\tx19, x0\n\tret\n",
                "x19",
            ),
            // The frame record of the call of the glue, saved by the prologue and put back by the
            // epilogue, is the restore the check asks for.
            (
                "saves and restores the frame record",
                "\tstp\tx29, x30, [sp, #-16]!\n\tldp\tx29, x30, [sp], #16\n\tret\n",
                "",
            ),
            // A register saved without ever being loaded back is a register lost.
            (
                "saves without restoring",
                "\tmov\tx20, x0\n\tstr\tx20, [sp, #0x10]\n\tret\n",
                "x20",
            ),
            // The vector registers are all caller saved: a kernel of 32 of them is fine.
            (
                "writes the vector registers",
                "\tldr\tq29, [x0]\n\tldr\tq30, [x1]\n\tldr\tq31, [x2]\n\teor3\tv31.16b, v31.16b, v30.16b, v29.16b\n\tret\n",
                "",
            ),
            // A comparison names its registers and writes none of them.
            ("compares", "\tcmp\tx19, x20\n\tb.ne\t2b\n\tret\n", ""),
            // A store names its registers and writes memory, not registers.
            (
                "stores",
                "\tstp\tx19, x20, [x1]\n\tstp\tq0, q1, [sp, #-0x20]!\n\tret\n",
                "",
            ),
        ];
        for (name, code, want) in cases {
            let err = check_aapcs(&insns_of(code));
            if want.is_empty() {
                assert!(
                    err.is_ok(),
                    "{name}: a kernel that follows the rules failed: {err:?}"
                );
                continue;
            }
            let err = err.expect_err(&format!("{name}: the kernel that writes {want} passed"));
            assert!(err.contains(want), "{name}: {err}");
        }
    }

    /// Reads the registers an instruction writes, which is what the check of the registers works from.
    /// The instructions that name registers and write none of them are the ones a plain reading of the
    /// first operand would get wrong.
    #[test]
    fn written_arm64_reads_the_registers_an_instruction_writes() {
        let cases = [
            ("mov x19, x0", "x19"),
            ("ldp x29, x30, [sp], #16", "x29,x30"),
            ("add w2, w3, #1", "w2"),
            ("str x29, [sp, #0x40]", ""),
            ("stp q0, q1, [x1]", ""),
            ("cmp x8, x9", ""),
            ("b.ne 2b", ""),
            ("cbz x8, 0x258", ""),
            ("tbz w0, #3, 0x20", ""),
            ("ret", ""),
            ("blr x9", ""),
            ("tst x0, #1", ""),
            ("prfm pldl1keep, [x0]", ""),
            // A store exclusive writes its status, and some instructions that start with b are not
            // branches.
            ("stxr w18, x0, [x1]", "w18"),
            ("stlxp w26, x0, x1, [x2]", "w26"),
            ("ldxp x0, x1, [x2]", "x0,x1"),
            ("bic x28, x0, x1", "x28"),
            ("bfi w18, w0, #3, #4", "w18"),
            ("bl 0x40", ""),
            // A vector register names no register the check of the registers asks about: they are all
            // caller saved, and only the general ones carry the numbers of the convention.
            ("ldr q8, [sp, #0x10]", ""),
            ("eor3 v17.16b, v17.16b, v21.16b, v18.16b", ""),
        ];
        for (text, want) in cases {
            assert_eq!(written_arm64(text).join(","), want, "{text}");
        }
    }

    /// The directory a test writes its files into, under the work directory of a test. It goes away
    /// with the value that holds it.
    pub(crate) fn work_dir(tag: &str) -> crate::work::RunDir {
        crate::work::WorkDir::of_test().dir(tag)
    }

    /// One section of the object file a test needs.
    pub(crate) struct ElfSectionSpec {
        pub name: String,
        pub kind: u32,
        pub data: Vec<u8>,
    }

    pub(crate) fn elf_section(name: &str, kind: u32, data: &[u8]) -> ElfSectionSpec {
        ElfSectionSpec {
            name: name.to_string(),
            kind,
            data: data.to_vec(),
        }
    }

    /// Writes a 64-bit object file with the sections named and returns its path, so that the tests
    /// of the checks on an object file need no LLVM tools.
    pub(crate) fn write_elf(dir: &Path, name: &str, sections: &[ElfSectionSpec]) -> PathBuf {
        const EHSIZE: usize = 64;
        const SHENTSIZE: usize = 64;

        // The string table of the section names, with the empty name first as the format asks.
        let mut shstrtab: Vec<u8> = vec![0];
        let mut names: Vec<u32> = Vec::new();
        for s in sections {
            names.push(shstrtab.len() as u32);
            shstrtab.extend_from_slice(s.name.as_bytes());
            shstrtab.push(0);
        }
        let strtab_name = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab");
        shstrtab.push(0);

        // The data of every section, then the string table, then the section headers.
        let mut out: Vec<u8> = vec![0; EHSIZE];
        let mut offsets = Vec::new();
        for s in sections {
            offsets.push(out.len() as u64);
            out.extend_from_slice(&s.data);
        }
        let strtab_off = out.len() as u64;
        out.extend_from_slice(&shstrtab);
        while out.len() % 8 != 0 {
            out.push(0);
        }
        let shoff = out.len() as u64;

        // The null section at the head of the table holds no name and no data.
        out.extend_from_slice(&[0; SHENTSIZE]);
        for (i, s) in sections.iter().enumerate() {
            let kind = if s.kind == 0 { 1 } else { s.kind }; // SHT_PROGBITS
            out.extend_from_slice(&section_header(
                names[i],
                kind,
                offsets[i],
                s.data.len() as u64,
            ));
        }
        out.extend_from_slice(&section_header(
            strtab_name,
            3,
            strtab_off,
            shstrtab.len() as u64,
        )); // SHT_STRTAB

        // The header of the file.
        out[0..4].copy_from_slice(b"\x7fELF");
        out[4] = 2;
        out[5] = 1;
        out[6] = 1;
        out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        out[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        out[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        out[40..48].copy_from_slice(&shoff.to_le_bytes());
        out[52..54].copy_from_slice(&(EHSIZE as u16).to_le_bytes());
        out[56..58].copy_from_slice(&0u16.to_le_bytes()); // no program headers
        out[58..60].copy_from_slice(&(SHENTSIZE as u16).to_le_bytes());
        out[60..62].copy_from_slice(&((sections.len() + 2) as u16).to_le_bytes());
        out[62..64].copy_from_slice(&((sections.len() + 1) as u16).to_le_bytes());

        let path = dir.join(name);
        fs::write(&path, &out).expect("the test directory is writable");
        path
    }

    /// The section header of a section of the file.
    fn section_header(name: u32, kind: u32, off: u64, size: u64) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&name.to_le_bytes());
        b[4..8].copy_from_slice(&kind.to_le_bytes());
        b[0x18..0x20].copy_from_slice(&off.to_le_bytes());
        b[0x20..0x28].copy_from_slice(&size.to_le_bytes());
        b[0x30..0x38].copy_from_slice(&1u64.to_le_bytes()); // sh_addralign
        b
    }
}
