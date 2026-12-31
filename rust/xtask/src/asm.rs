//! The checks between the listing of a kernel and its bytes: `llvm-mc` assembles the listing, the object file must
//! need no relocation, and the code must leave the reserved registers and the stack of its caller alone.

use std::fs;
use std::path::Path;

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

/// Fails when a kernel names a register that its target reserves, such as X28 of arm64, which holds the running
/// goroutine. LLVM only warns about a reserved register that it does not know.
///
/// The kernel keeps the other registers of its caller, because LLVM follows the calling convention.
pub(crate) fn check_reserved(t: &Target, insns: &[Insn]) -> Result<(), String> {
    for insn in insns {
        let text = insn.text.to_lowercase();
        let mut words = text.split(|c: char| !c.is_ascii_alphanumeric());
        let reserved = |word: &str| {
            let number = word.strip_prefix(['x', 'w'])?;
            let feature = format!("+reserve-x{number}");
            t.arch.reserved.contains(&&*feature).then_some(())
        };
        if words.any(|word| reserved(word).is_some()) {
            return Err(format!("the kernel names a reserved register: {text}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::NEON;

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

    #[test]
    fn an_arm64_kernel_must_not_name_a_reserved_register() {
        let check = |t, text: &str| {
            let text = text.to_string();
            check_reserved(t, &[Insn { addr: 0, text }])
        };
        for text in ["add x28, x0, #1", "ldr x0, [x28]", "mov w18, w0"] {
            assert!(check(&NEON, text).is_err(), "{text}");
        }
        for text in ["ldr q28, [x0]", "stp x29, x30, [sp, #-16]!", "mov x2, x8"] {
            assert_eq!(check(&NEON, text), Ok(()), "{text}");
        }
    }
}
