//! Reads the listing that `llc` wrote for a kernel: the code of the kernel with the constants it reads, and
//! its block loop.

use std::ops::Range;

/// Returns the body of the function `name` of the listing, without its label. The constant pool entries that the
/// body reads follow it, in the order of their first use.
///
/// The code of a kernel is copied as bytes, so a call or a jump out of the body is an error.
pub(crate) fn extract(listing: &str, name: &str) -> Result<String, String> {
    let all: Vec<&str> = listing.lines().collect();
    let mut body: Vec<&str> = Vec::new();
    let mut pools: Vec<&str> = Vec::new();
    for line in &all[function(&all, name)?] {
        let text = line.trim();
        if text.is_empty() || text.starts_with(".cfi_") {
            continue;
        }
        if leaves_the_body(text) {
            return Err(format!("{name} leaves its body: {text}"));
        }
        for (at, _) in text.match_indices(".LCPI") {
            let end = text[at + 1..].find(|c: char| !c.is_ascii_alphanumeric() && c != '_');
            let label = &text[at..end.map_or(text.len(), |n| at + 1 + n)];
            if !pools.contains(&label) {
                pools.push(label);
            }
        }
        body.push(line);
    }
    for label in pools {
        let at = all
            .iter()
            .position(|l| l.strip_suffix(':') == Some(label))
            .ok_or_else(|| format!("{name} reads {label}, which the listing does not hold"))?;
        let align = all[..at]
            .iter()
            .rfind(|l| l.trim_start().starts_with(".p2align"));
        let data = all[at + 1..].iter().take_while(|l| is_data(l)).count();
        // The body would read whatever follows a pool whose data this function does not know.
        if data == 0 {
            return Err(format!("{name}: no data follows the constant pool {label}"));
        }
        body.extend(align);
        body.extend(&all[at..=at + data]);
    }
    Ok(body.join("\n") + "\n")
}

/// Returns the instructions of the block loop of the function `name`: the widest range of lines between a label
/// and a branch back to it.
pub(crate) fn block_loop<'a>(listing: &'a str, name: &str) -> Result<Vec<&'a str>, String> {
    let all: Vec<&str> = listing.lines().collect();
    let body = &all[function(&all, name)?];
    let mut range = 0..0;
    for (i, line) in body.iter().enumerate() {
        // An instruction names a label of the body only to branch to it.
        let Some(target) = line
            .split_whitespace()
            .skip(1)
            .find(|w| w.starts_with(".LBB"))
        else {
            continue;
        };
        let above = body[..i]
            .iter()
            .position(|l| l.strip_suffix(':') == Some(target));
        if let Some(at) = above
            && i - at >= range.len()
        {
            range = at..i + 1;
        }
    }
    if range.is_empty() {
        return Err(format!("{name}: the listing holds no loop"));
    }
    let instruction =
        |l: &&str| !l.is_empty() && !l.ends_with(':') && !l.trim_start().starts_with(['.', '#']);
    Ok(body[range].iter().copied().filter(instruction).collect())
}

/// The lines of the function `name`, between its label and the `.Lfunc_end` line that ends it.
fn function(lines: &[&str], name: &str) -> Result<Range<usize>, String> {
    let label = lines
        .iter()
        .position(|l| l.strip_suffix(':') == Some(name))
        .ok_or_else(|| format!("the listing holds no function {name}"))?;
    let len = lines[label..]
        .iter()
        .take_while(|l| !l.starts_with(".Lfunc_end"))
        .count();
    Ok(label + 1..label + len)
}

/// Reports whether an instruction calls a function or jumps to a target that is no label of the listing.
fn leaves_the_body(text: &str) -> bool {
    let mut words = text.split_whitespace();
    let mnemonic = words.next().unwrap_or_default();
    let branch = matches!(mnemonic, "call" | "callq" | "b" | "bl" | "br" | "blr")
        || mnemonic.starts_with('j')
        || mnemonic.starts_with("b.");
    branch && words.next_back().is_some_and(|w| !w.starts_with(".L"))
}

/// Reports whether a line holds the data of a constant pool entry.
fn is_data(line: &str) -> bool {
    matches!(
        line.split_whitespace().next(),
        Some(".quad" | ".long" | ".word" | ".short" | ".hword" | ".byte" | ".zero" | ".space")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A listing of `llc`: a kernel with two nested loops that reads two constants, and a second function.
    const LISTING: &str = "\
	.text
	.p2align	6, 0x0
.LCPI0_0:
	.quad	0x123456789abcdef0
	.quad	0xfedcba9876543210
	.p2align	2, 0x0
.LCPI0_1:
	.long	7
	.text
	.globl	kernel
kernel:
	.cfi_startproc
	shr	r8, 6
	je	.LBB0_3
	mov	eax, dword ptr [rip + .LCPI0_1]
	.p2align	4
.LBB0_1:
	vpxorq	zmm1, zmm1, zmmword ptr [rip + .LCPI0_0]
.LBB0_2:
	add	rcx, 64
	jne	.LBB0_2
	dec	r8
	jne	.LBB0_1
	vzeroupper
.LBB0_3:
	ret
.Lfunc_end0:
	.size	kernel, .Lfunc_end0-kernel
	.cfi_endproc
other:
	ret
.Lfunc_end1:
";

    #[test]
    fn a_body_ends_with_the_constants_it_reads_in_order_of_use() {
        let body = extract(LISTING, "kernel").unwrap();
        let end = "\tret\n\
                   \t.p2align\t2, 0x0\n.LCPI0_1:\n\t.long\t7\n\
                   \t.p2align\t6, 0x0\n.LCPI0_0:\n\t.quad\t0x123456789abcdef0\n\t.quad\t0xfedcba9876543210\n";
        assert!(body.starts_with("\tshr\tr8, 6\n"), "{body}");
        assert!(body.ends_with(end), "{body}");
        assert_eq!(extract(LISTING, "other").unwrap(), "\tret\n");
    }

    #[test]
    fn code_that_reaches_outside_the_body_is_refused() {
        for (from, to) in [
            ("dec\tr8", "call\tprintf"),
            ("dec\tr8", "jmp\tother"),
            ("dec\tr8", "blr\tx9"),
            (".LCPI0_1:", ".LCPI0_9:"),
            (".long\t7", ".octa\t7"),
        ] {
            let listing = LISTING.replace(from, to);
            assert!(extract(&listing, "kernel").is_err(), "{to} passed");
        }
        assert!(extract(LISTING, "nowhere").is_err());
    }

    #[test]
    fn the_block_loop_is_the_widest_loop_without_its_labels() {
        let insns = block_loop(LISTING, "kernel").unwrap();
        assert_eq!(insns.len(), 5, "{insns:?}");
        assert!(insns[0].contains("vpxorq") && insns[4] == "\tjne\t.LBB0_1");
        assert!(block_loop(LISTING, "other").is_err());
    }
}
