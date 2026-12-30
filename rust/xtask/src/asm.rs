//! The checks between the listing of a kernel and its bytes: `llvm-mc` assembles the listing, the object file must
//! need no relocation, and the code must keep the registers and the stack that its caller relies on.

use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use regex::{Captures, Regex};

use crate::kernels::Target;
use crate::tools::Llvm;

/// The symbol between the code and the constant pool behind it.
const END_LABEL: &str = "GoKernelCodeEnd";

/// One instruction: its address and the text of `llvm-objdump`.
pub(crate) struct Insn {
    pub addr: usize,
    pub text: String,
}

/// Assembles the body of a kernel into the files `<stem>.s` and `<stem>.o`. Returns the bytes of its `.text`, the
/// count of them that are code, and the instructions of the code.
pub(crate) fn assemble(
    llvm: &Llvm,
    body: &str,
    stem: &Path,
    t: &Target,
) -> Result<(Vec<u8>, usize, Vec<Insn>), String> {
    let ret = body.rfind("\tret").ok_or("the kernel has no return")?;
    let end = body[ret..].find('\n').map_or(body.len(), |n| ret + n + 1);
    let (code, pool) = body.split_at(end);
    // The listing holds Intel syntax without the directive that asks for it.
    let syntax = if t.arm() {
        ""
    } else {
        ".intel_syntax noprefix\n"
    };
    let (source, object) = (stem.with_extension("s"), stem.with_extension("o"));
    fs::write(&source, format!("{syntax}{code}{END_LABEL}:\n{pool}"))
        .map_err(|e| format!("{}: {e}", source.display()))?;
    let (source, object_name) = (source.to_string_lossy(), object.to_string_lossy());
    let args = [
        &format!("-triple={}", t.arch.triple),
        "-filetype=obj",
        &format!("-mattr={}", t.mc_attrs()),
        "-o",
        &object_name,
        &source,
    ];
    llvm.tool("llvm-mc", &args, &[])?;
    let binary = stem.with_extension("bin");
    let args = ["-O", "binary", "-j", ".text", &object_name];
    llvm.tool(
        "llvm-objcopy",
        &[&args[..], &[&binary.to_string_lossy()]].concat(),
        &[],
    )?;
    let text = fs::read(&binary).map_err(|e| format!("{}: {e}", binary.display()))?;

    let mut args = vec!["-dr", "--no-show-raw-insn"];
    if !t.arm() {
        args.push("-Mintel");
    }
    args.push(&object_name);
    let listing = llvm.tool("llvm-objdump", &args, &[])?;
    let (len, insns) = instructions(&String::from_utf8_lossy(&listing), text.len())?;
    Ok((text, len, insns))
}

/// Reads a listing of `llvm-objdump -dr`: the bytes of the code, and its instructions. The listing names the label
/// between the code and the pool only where a pool follows it. A kernel is copied as bytes, so an object that needs a
/// relocation is an error.
fn instructions(listing: &str, bytes: usize) -> Result<(usize, Vec<Insn>), String> {
    if let Some(line) = listing.lines().find(|l| l.contains(":  R_")) {
        return Err(format!(
            "the kernel reaches outside its own bytes, by the relocation {}",
            line.trim()
        ));
    }
    let label = format!(" <{END_LABEL}>:");
    let end = listing.lines().find_map(|l| l.strip_suffix(&label));
    let len = end.map_or(Ok(bytes), |n| usize::from_str_radix(n, 16));
    let len = len.map_err(|e| e.to_string())?;
    let insns = listing.lines().filter_map(instruction);
    Ok((len, insns.filter(|insn| insn.addr < len).collect()))
}

/// Reads a line such as `   12:  vmovdqu64  zmm0, zmmword ptr [rsp]`.
fn instruction(line: &str) -> Option<Insn> {
    let (addr, text) = line.strip_prefix(' ')?.split_once(':')?;
    let words: Vec<&str> = text.split_whitespace().collect();
    Some(Insn {
        addr: usize::from_str_radix(addr.trim(), 16).ok()?,
        text: words.join(" "),
    })
}

/// Fails when an arm64 kernel names R28 or changes one of X18 to X30 without a save and a restore.
///
/// R28 holds the running goroutine, and a signal handler reads it while the kernel runs. X18 is the platform
/// register. The Arm procedure call standard makes the kernel keep the others, and the glue saves none of them.
///
/// An amd64 kernel needs no such check. The convention of LLVM keeps the registers of the caller, and the signal
/// handler of Go loads the goroutine from thread-local storage.
pub(crate) fn check_aapcs(insns: &[Insn]) -> Result<(), String> {
    let texts: Vec<String> = insns.iter().map(|i| i.text.to_lowercase()).collect();
    let names = |text: &str, n: u32| {
        text.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|word| general_register(word) == Some(n))
    };
    for text in &texts {
        if names(text, 28) {
            return Err(format!("the kernel names R28, which holds g: {text}"));
        }
        for n in written(text).into_iter().filter(|n| (18..=30).contains(n)) {
            let any = |verb| texts.iter().any(|t| t.starts_with(verb) && names(t, n));
            if !any("st") || !any("ld") {
                return Err(format!(
                    "the kernel changes x{n} without restoring it: {text}"
                ));
            }
        }
    }
    Ok(())
}

/// The number of a general register of arm64, named as x or as w.
fn general_register(word: &str) -> Option<u32> {
    word.strip_prefix(['x', 'w'])?.parse().ok()
}

/// The general registers that an arm64 instruction writes: its first operand, and for the load of a pair the second
/// one too.
fn written(text: &str) -> Vec<u32> {
    let (mnemonic, operands) = text.split_once(' ').unwrap_or((text, ""));
    // A store exclusive writes its status into its first operand.
    let store =
        mnemonic.starts_with("st") && !mnemonic.starts_with("stx") && !mnemonic.starts_with("stlx");
    let reads = ["cmp", "cmn", "ccmp", "fcmp", "tst", "prfm", "b.", "bc."];
    let writes_none = store
        || reads.iter().any(|m| mnemonic.starts_with(m))
        || matches!(
            mnemonic,
            "b" | "bl" | "br" | "blr" | "ret" | "cbz" | "cbnz" | "tbz" | "tbnz" | "msr"
        );
    if writes_none {
        return Vec::new();
    }
    let pair = ["ldp", "ldnp", "ldxp", "ldaxp"];
    let count = if pair.iter().any(|m| mnemonic.starts_with(m)) {
        2
    } else {
        1
    };
    let registers = operands.split(',').take(count);
    registers
        .filter_map(|op| general_register(op.trim()))
        .collect()
}

/// Returns the deepest byte of stack that a kernel reaches below the pointer it is entered with. The follow walks the
/// lines of the listing and keeps the depth of the pointer.
pub(crate) fn max_stack(t: &Target, body: &str) -> Result<i64, String> {
    let lines = body
        .lines()
        .map(|l| l.trim().to_lowercase())
        .filter(|l| !l.is_empty() && !l.starts_with(['.', '#', '/']) && !l.ends_with(':'));
    let mut stack = Stack::default();
    for line in lines {
        match t.arm() {
            true => stack.arm64(&line)?,
            false => stack.amd64(&line),
        }
    }
    Ok(stack.deepest)
}

/// The depth of the stack pointer below its value at the entry, and the deepest byte that the kernel reached.
#[derive(Default)]
struct Stack {
    depth: i64,
    deepest: i64,
}

/// The bytes that an access of the arm64 stack is taken to cover above its address: one data vector. A pair covers two.
const STACK_ACCESS: i64 = 16;

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("a pattern of this file")
}

/// A move of the pointer: the verb and the amount.
static RSP_MOVE: LazyLock<Regex> =
    LazyLock::new(|| regex(r"^(sub|add)\s+rsp\s*,\s*(0x[0-9a-f]+|-?[0-9]+)"));
static SP_MOVE: LazyLock<Regex> =
    LazyLock::new(|| regex(r"^(sub|add)\s+sp\s*,\s*sp\s*,\s*#(0x[0-9a-f]+|[0-9]+)"));

/// An access of the stack: the sign and the amount of its displacement, which counts up from the pointer.
static RSP_ACCESS: LazyLock<Regex> =
    LazyLock::new(|| regex(r"\[\s*rsp\s*([+-]?)\s*(0x[0-9a-f]+|[0-9]+)?\s*\]"));
static SP_ACCESS: LazyLock<Regex> =
    LazyLock::new(|| regex(r"\[\s*sp\s*(?:,\s*#(-?)(0x[0-9a-f]+|[0-9]+))?\s*\]"));

/// A write that first moves the pointer, and a read that moves it afterwards.
static PRE_INDEX: LazyLock<Regex> =
    LazyLock::new(|| regex(r"\[\s*sp\s*,\s*#(-?)(0x[0-9a-f]+|[0-9]+)\]!"));
static POST_INDEX: LazyLock<Regex> =
    LazyLock::new(|| regex(r"\[\s*sp\s*\]\s*,\s*#(-?)(0x[0-9a-f]+|[0-9]+)"));

/// The forms that count the stack in SVE registers.
static SVE_STACK: LazyLock<Regex> = LazyLock::new(|| {
    regex(concat!(
        r"^add[vp]l\b.*\bsp\b|\bsp\b.*\bvl\b",
        r"|^(?:str|ldr)\s+[zp][0-9]+\s*,\s*\[\s*sp\b",
        r"|^(?:st|ld)[1-4]r?[qbhwd]+\b.*\[\s*sp\b"
    ))
});

/// The amount that the second group of a match holds, with the sign of the first one. A missing amount is zero.
fn amount(m: &Captures) -> i64 {
    let Some(digits) = m.get(2).map(|d| d.as_str()) else {
        return 0;
    };
    let n = match digits.strip_prefix("0x") {
        Some(hex) => i64::from_str_radix(hex, 16),
        None => digits.parse(),
    };
    let n = n.expect("the pattern matches digits");
    if m.get(1).is_some_and(|sign| sign.as_str() == "-") {
        -n
    } else {
        n
    }
}

impl Stack {
    fn reach(&mut self, depth: i64) {
        self.deepest = self.deepest.max(depth);
    }

    /// Moves the pointer down by `n` bytes. The pointer never rises above its value at the entry.
    fn down(&mut self, n: i64) {
        self.depth = (self.depth + n).max(0);
        self.reach(self.depth);
    }

    fn amd64(&mut self, line: &str) {
        match line.split_whitespace().next() {
            Some("push") => self.down(8),
            Some("pop") => self.down(-8),
            _ => {}
        }
        if let Some(m) = RSP_MOVE.captures(line) {
            self.down(if &m[1] == "sub" {
                amount(&m)
            } else {
                -amount(&m)
            });
        }
        for m in RSP_ACCESS.captures_iter(line) {
            self.reach(self.depth - amount(&m));
        }
    }

    fn arm64(&mut self, line: &str) -> Result<(), String> {
        if SVE_STACK.is_match(line) {
            return Err(format!("an SVE register on the stack: {line}"));
        }
        let pair = line.starts_with("stp") || line.starts_with("ldp");
        let width = if pair { 2 * STACK_ACCESS } else { STACK_ACCESS };
        if let Some(m) = PRE_INDEX.captures(line).or(POST_INDEX.captures(line)) {
            self.down(-amount(&m));
            self.reach(self.depth + width);
            return Ok(());
        }
        if let Some(m) = SP_MOVE.captures(line) {
            self.down(if &m[1] == "sub" {
                amount(&m)
            } else {
                -amount(&m)
            });
        }
        for m in SP_ACCESS.captures_iter(line) {
            self.reach(self.depth - amount(&m) + width);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{GFNI512, NEON};

    #[test]
    fn a_listing_gives_its_code_and_refuses_a_relocation() {
        let code = "0000000000000000 <.text>:\n       0:      \tnop\n       1:      \tret\n";
        let pool = format!("{code}\n0000000000000002 <{END_LABEL}>:\n       2:      \tnop\n");
        for (listing, bytes) in [(code, 2), (&pool, 3)] {
            let (len, insns) = instructions(listing, bytes).unwrap();
            assert_eq!((len, insns.len(), insns[1].text.as_str()), (2, 2, "ret"));
        }
        let relocated = format!("{pool}\t\t0000000000000002:  R_X86_64_64\tfoo\n");
        assert!(instructions(&relocated, 3).is_err());
    }

    fn check(code: &str) -> Result<(), String> {
        let insns: Vec<Insn> = code
            .split("; ")
            .map(|text| Insn {
                addr: 0,
                text: text.to_string(),
            })
            .collect();
        check_aapcs(&insns)
    }

    #[test]
    fn an_arm64_kernel_must_keep_the_registers_of_its_caller() {
        for code in [
            "add x28, x0, #1",
            "ldr x0, [x28]",
            "mov x18, x0",
            "mov w27, w0",
            "mov x20, x0; str x20, [sp, #0x10]",
            "ldp x0, x19, [x1]",
            "stxr w18, x0, [x1]",
            "bic x19, x0, x1",
        ] {
            assert!(check(code).is_err(), "{code}");
        }
        for code in [
            "stp x29, x30, [sp, #-16]!; mov x29, sp; ldp x29, x30, [sp], #16; ret",
            "cmp x19, x20; b.ne 0x40; cbz x21, 0x40",
            "stp x19, x20, [x1]; prfm pldl1keep, [x22]",
            "ldr q29, [x0]; eor3 v31.16b, v31.16b, v30.16b, v29.16b; mov x17, x0",
        ] {
            assert_eq!(check(code), Ok(()), "{code}");
        }
    }

    #[test]
    fn the_follow_counts_the_stack_of_an_amd64_kernel() {
        let code = "\tpush\trbp\n\tpush\trbx\n\tsub\trsp, 0xe88\n\tvmovups\tzmm0, zmmword ptr [rsp + 0x20]\n\
                    .LBB0_1:\n\tadd\trsp, 0xe88\n\tpop\trbx\n\tpop\trbp\n\tret\n";
        assert_eq!(max_stack(&GFNI512, code), Ok(16 + 0xe88));
        // LLVM writes a sub of 128 as an add of -128, whose encoding is shorter.
        assert_eq!(max_stack(&GFNI512, "\tadd\trsp, -128\n"), Ok(128));
        let red_zone = "\tmov\tqword ptr [rsp - 0x18], rax\n";
        assert_eq!(max_stack(&GFNI512, red_zone), Ok(0x18));
    }

    #[test]
    fn the_follow_counts_the_stack_of_an_arm64_kernel() {
        for (code, want) in [
            (
                "stp x29, x30, [sp, #-0x40]!\nstr q8, [sp, #0x10]\nldp x29, x30, [sp], #0x40",
                0x60,
            ),
            (
                "sub sp, sp, #0x130\nstp q0, q1, [sp, #0xc0]\nadd sp, sp, #0x130\nret",
                0x130,
            ),
            (
                "str x19, [sp, #-16]!\nldr z1, [x3, #2, mul vl]\nldr x19, [sp], #16",
                32,
            ),
        ] {
            assert_eq!(max_stack(&NEON, code), Ok(want), "{code}");
        }
    }

    /// The follow counts bytes. A depth without an SVE register would give the glue a frame that is too small.
    #[test]
    fn an_sve_register_on_the_stack_is_refused() {
        for code in [
            "addvl sp, sp, #-3",
            "str z8, [sp]",
            "ldr p4, [sp, #7, mul vl]",
            "st1b { z8.b }, p0, [sp, #1, mul vl]",
            "ld1rqb { z8.b }, p0/z, [sp]",
        ] {
            assert!(max_stack(&NEON, code).is_err(), "{code}");
        }
    }
}
