//! The body extraction: what `llc` writes becomes one function body followed by the constant pool
//! it reads. The functions of the kernel's own assembly that it calls follow the body, so a call
//! stays inside the bytes, and anything else fails the run.

use std::collections::HashMap;

use crate::tools::split_lines;

/// A constant pool entry: the alignment directive in front of it and its data lines.
struct Pool {
    align: String,
    data: Vec<String>,
}

/// A label of the listing: the number it becomes, and the line of the body it sits on.
#[derive(Clone, Copy)]
struct Label {
    n: i32,
    line: usize,
}

/// Returns the body of the function `name` in `asm`, followed by the constant pool it reads. Each
/// label of `llc` becomes a numeric local label, so the text defines no name of its own and can be
/// copied as bytes. The functions of the same assembly that the kernel calls come after its own
/// body, under a numeric label its calls name; a call to anything else is an error.
pub(crate) fn extract(asm: &str, name: &str) -> Result<String, String> {
    let all: Vec<&str> = asm.split('\n').collect();
    // Every function keeps its label and the lines of its body that are neither empty nor a frame
    // directive. The lines of a function are no line of a constant pool.
    let mut functions: HashMap<String, Vec<String>> = HashMap::new();
    let mut outside = vec![true; all.len()];
    for span in function_spans(&all) {
        let mut lines = vec![all[span.start].to_string()];
        for line in &all[span.start + 1..span.end] {
            let directive = trim_left(line);
            if !directive.is_empty() && !directive.starts_with(".cfi_") {
                lines.push(line.to_string());
            }
        }
        functions.insert(span.name.to_string(), lines);
        outside[span.start..all.len().min(span.end + 1)].fill(false);
    }
    let mut pools: HashMap<String, Pool> = HashMap::new();
    let mut align = String::new();
    let mut cur_pool = String::new();
    for (line, _) in all.iter().zip(&outside).filter(|(_, out)| **out) {
        let directive = trim_left(line);
        if let Some(def) = definition(line, ".LCPI") {
            pools.insert(
                def.to_string(),
                Pool {
                    align: align.clone(),
                    data: Vec::new(),
                },
            );
            cur_pool = def.to_string();
            continue;
        }
        if directive.starts_with(".p2align") {
            align = line.to_string();
            cur_pool = String::new();
            continue;
        }
        if !cur_pool.is_empty() && is_data(directive) {
            pools
                .get_mut(&cur_pool)
                .expect("cur_pool names a pool")
                .data
                .push(line.to_string());
            continue;
        }
        if !directive.is_empty() {
            cur_pool = String::new();
        }
    }
    if !functions.contains_key(name) {
        return Err(format!("no function {name}"));
    }

    // The kernel and the functions it calls, in the order of their first call.
    let mut order: Vec<String> = vec![name.to_string()];
    let mut k = 0;
    while k < order.len() {
        for line in functions.get(&order[k]).expect("order names a function") {
            let Some(f) = callee(line) else {
                continue;
            };
            if !functions.contains_key(f) {
                return Err(format!(
                    "{} calls out of its body: {}",
                    order[k],
                    line.trim()
                ));
            }
            if !order.iter().any(|e| e == f) {
                order.push(f.to_string());
            }
        }
        k += 1;
    }

    // The lines of the body, without the kernel's own label, and each label's number and the index
    // of the line where it lies.
    let mut lines: Vec<String> = Vec::new();
    let mut labels: HashMap<String, Label> = HashMap::new();
    let mut n_labels: i32 = 0;
    for (k, f) in order.iter().enumerate() {
        for (j, line) in functions
            .get(f)
            .expect("order names a function")
            .iter()
            .enumerate()
        {
            if k == 0 && j == 0 {
                continue;
            }
            if let Some(l) = definition(line, ".LBB") {
                n_labels += 1;
                labels.insert(
                    l.to_string(),
                    Label {
                        n: 10 * n_labels - 8,
                        line: lines.len(),
                    },
                );
            } else if j == 0 {
                n_labels += 1;
                labels.insert(
                    f.to_string(),
                    Label {
                        n: 10 * n_labels - 8,
                        line: lines.len(),
                    },
                );
            }
            lines.push(line.clone());
        }
    }

    let mut b = String::new();
    let mut used: Vec<String> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(l) = definition(line, ".LBB") {
            b.push_str(&format!(
                "{}:\n",
                labels.get(l).expect("the label of a body line").n
            ));
            continue;
        }
        if let Some(f) = function(line) {
            b.push_str(&format!(
                "\t.p2align\t4\n{}:\n",
                labels.get(f).expect("the label of a function").n
            ));
            continue;
        }
        if let Some(f) = callee(line) {
            let at = line.rfind(f).expect("the callee appears in its line");
            let lab = labels.get(f).expect("a called function holds a label");
            b.push_str(&format!("{}{}{}\n", &line[..at], lab.n, dir(lab.line, i)));
            continue;
        }
        let mut rest = line.as_str();
        while let Some((at, n)) = reference(rest) {
            let lab = &rest[at..at + n];
            let lab_label = match labels.get(lab) {
                Some(l) => *l,
                None => {
                    if !pools.contains_key(lab) {
                        return Err(format!("{name} refers to {lab}, defined elsewhere"));
                    }
                    // A pool entry gets its number at its first use and comes after every line.
                    n_labels += 1;
                    let l = Label {
                        n: 10 * n_labels - 8,
                        line: lines.len(),
                    };
                    labels.insert(lab.to_string(), l);
                    used.push(lab.to_string());
                    l
                }
            };
            b.push_str(&rest[..at]);
            b.push_str(&format!("{}{}", lab_label.n, dir(lab_label.line, i)));
            rest = &rest[at + n..];
        }
        b.push_str(rest);
        b.push('\n');
    }
    for lab in &used {
        let p = pools.get(lab).expect("a used label names a pool");
        // A pool without data has data directives this file does not know; the body would read
        // whatever follows it.
        if p.data.is_empty() {
            return Err(format!(
                "{name}: constant pool {lab} has no data this tool knows"
            ));
        }
        if !p.align.is_empty() {
            b.push_str(&p.align);
            b.push('\n');
        }
        b.push_str(&format!(
            "{}:\n",
            labels.get(lab).expect("a used label holds a number").n
        ));
        for d in &p.data {
            b.push_str(d);
            b.push('\n');
        }
    }
    Ok(b)
}

/// Returns the suffix of a reference to a label defined at line `def` from the line at `i`.
fn dir(def: usize, i: usize) -> &'static str {
    if is_backward(def, i) {
        "b"
    } else {
        "f"
    }
}

/// Whether a branch of the line `i` returns to the label its line `def`: the label stands on a line the
/// branch already passed. A listing that writes one label twice counts its last line, so the number of
/// `def` is that of the line the label was last seen on.
pub(crate) fn is_backward(def: usize, i: usize) -> bool {
    def <= i
}

/// One function of an llc listing: the lines of its body, the labels it defines and the label each of
/// its branches names. Every line number is the index of a line of `lines`.
pub(crate) struct ListingFunction<'a> {
    pub lines: Vec<&'a str>,
    pub labels: Vec<(&'a str, usize)>,
    pub branches: Vec<(usize, &'a str)>,
}

/// The function `name` of the listing `asm`. The result holds three things.
///
/// - The lines from the label of the function to the `.Lfunc_end` line that ends it.
/// - The labels that those lines define.
/// - The label that every branch of those lines names.
pub(crate) fn listing_function<'a>(
    asm: &'a str,
    name: &str,
) -> Result<ListingFunction<'a>, String> {
    let all = split_lines(asm);
    let Some(span) = function_spans(&all).into_iter().find(|s| s.name == name) else {
        return Err(format!("the listing of {name} holds no such function"));
    };
    let body = &all[span.start..span.end];
    let mut f = ListingFunction {
        lines: body.to_vec(),
        labels: Vec::new(),
        branches: Vec::new(),
    };
    for (i, line) in body.iter().enumerate() {
        if let Some(l) = label_definition(trim_both(line)) {
            f.labels.push((l, i));
        }
        if let Some(target) = branch_target(trim_left(line)) {
            f.branches.push((i, target));
        }
    }
    Ok(f)
}

/// One function of an llc listing. The struct holds its name, the index of the line of its label,
/// and the index of the `.Lfunc_end` line that ends it. That index is the count of lines where no
/// `.Lfunc_end` line follows. The lines from the label up to that index are the function.
struct FunctionSpan<'a> {
    name: &'a str,
    start: usize,
    end: usize,
}

/// The functions of the lines of an llc listing, in the order of the listing. A line outside every
/// function starts one when it names one, and only a `.Lfunc_end` line ends it, so a line inside a
/// function never starts another. The `.Lfunc_end` line belongs to no function.
fn function_spans<'a>(lines: &[&'a str]) -> Vec<FunctionSpan<'a>> {
    let mut spans = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let Some(name) = function(trim_right(lines[i])) else {
            i += 1;
            continue;
        };
        let end = (i + 1..lines.len())
            .find(|&j| lines[j].starts_with(".Lfunc_end"))
            .unwrap_or(lines.len());
        spans.push(FunctionSpan {
            name,
            start: i,
            end,
        });
        i = end + 1;
    }
    spans
}

/// Trims the spaces and tabs off the left end of a line of a listing.
pub(crate) fn trim_left(l: &str) -> &str {
    l.trim_start_matches([' ', '\t'])
}

/// Trims the spaces and tabs off the right end of a line of a listing.
pub(crate) fn trim_right(l: &str) -> &str {
    l.trim_end_matches([' ', '\t'])
}

/// Trims the spaces and tabs off both ends of a line of a listing.
pub(crate) fn trim_both(l: &str) -> &str {
    l.trim_matches([' ', '\t'])
}

/// The label a line of a listing holds, for a line already stripped of its indentation. The label is
/// the text before a colon. The line must hold that text, the colon and nothing else.
pub(crate) fn label_definition(line: &str) -> Option<&str> {
    if !line.ends_with(':') || line == ":" || line[..line.len() - 1].contains([' ', '\t']) {
        return None;
    }
    Some(&line[..line.len() - 1])
}

/// The label a branch line of a listing jumps to, and nothing for any other instruction.
pub(crate) fn branch_target(line: &str) -> Option<&str> {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() < 2 {
        return None;
    }
    let mnemonic = words[0].to_ascii_lowercase();
    let branch = mnemonic.starts_with('j')
        || mnemonic == "b"
        || mnemonic.starts_with("b.")
        || mnemonic == "cbz"
        || mnemonic == "cbnz"
        || mnemonic == "tbz"
        || mnemonic == "tbnz";
    if !branch {
        return None;
    }
    // The label is the first word of the operands that is one of the function, which is what an
    // assembler writes for a local label. Everything behind a comment of the listing is no operand,
    // and the # of an arm64 immediate is no label.
    for word in &words[1..] {
        let word = match word.find("//") {
            Some(i) => &word[..i],
            None => word,
        };
        if word.starts_with(".L") {
            return Some(trim_right(word));
        }
    }
    None
}

/// Returns the function that `line` starts: a name and a colon at the start of the line, which is
/// not a label of `llc`'s own.
fn function(line: &str) -> Option<&str> {
    let name = line.strip_suffix(':')?;
    if name.is_empty() || name.starts_with(".L") {
        return None;
    }
    if !name
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'$'))
    {
        return None;
    }
    Some(name)
}

/// Returns the function that `line` calls or jumps to. The target of a call or a branch counts only
/// when it is not a label of `llc`'s own. The answer leaves out the `@PLT` that a call through the
/// procedure linkage table carries.
fn callee(line: &str) -> Option<&str> {
    let mut words = line.split_whitespace();
    let mnemonic = words.next()?;
    let branch = matches!(mnemonic, "call" | "callq" | "bl" | "blr" | "b")
        || mnemonic.starts_with('j')
        || mnemonic.starts_with("b.");
    if !branch {
        return None;
    }
    let target = words.next_back()?;
    let target = target.strip_suffix("@PLT").unwrap_or(target);
    if target.starts_with(".L") {
        return None;
    }
    Some(target)
}

/// Returns the label that `line` defines, when it starts with `prefix`, digits and a colon.
fn definition<'a>(line: &'a str, prefix: &str) -> Option<&'a str> {
    let n = label_len(line, prefix);
    if n == 0 || !line[n..].starts_with(':') {
        return None;
    }
    Some(&line[..n])
}

/// Returns the length of the label at the start of `s`: `prefix` and then digits or underscores.
fn label_len(s: &str, prefix: &str) -> usize {
    let Some(rest) = s.strip_prefix(prefix) else {
        return 0;
    };
    let n = rest
        .bytes()
        .take_while(|c| c.is_ascii_digit() || *c == b'_')
        .count();
    if n == 0 {
        return 0;
    }
    prefix.len() + n
}

/// Returns the offset and length of the first label of a body that `s` refers to.
fn reference(s: &str) -> Option<(usize, usize)> {
    let mut at = 0;
    loop {
        let i = s[at..].find(".L")? + at;
        let n = label_len(&s[i..], ".LBB");
        if n > 0 {
            return Some((i, n));
        }
        let n = label_len(&s[i..], ".LCPI");
        if n > 0 {
            return Some((i, n));
        }
        at = i + 2;
    }
}

/// Reports whether a line, without its indentation, holds constant pool data.
fn is_data(directive: &str) -> bool {
    [
        ".quad", ".long", ".word", ".short", ".hword", ".byte", ".zero", ".space",
    ]
    .iter()
    .any(|d| {
        directive
            .strip_prefix(d)
            .is_some_and(|rest| rest.starts_with(' ') || rest.starts_with('\t'))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small piece of what `llc` writes. The listing holds two functions. It holds a branch of the
    /// kernel to its own label and a call of a second function of the same file. It holds a constant
    /// pool entry the kernel reads.
    const LISTING: &str = r#"	.text
	.globl	mulGFNI_4x4_64_test
	.type	mulGFNI_4x4_64_test,@function
mulGFNI_4x4_64_test:
	.cfi_startproc
	shr	r8, 6
	je	.LBB1_3
	mov	rax, qword ptr [rip + .LCPI0_0]
	.p2align	4
.LBB1_2:
	vmovdqu64	zmm1, zmmword ptr [rdi + rcx]
	add	rcx, 64
	dec	r8
	jne	.LBB1_2
	call	inner
	vzeroupper
	ret
.LBB1_3:
	vzeroupper
	ret
.Lfunc_end0:
	.size	mulGFNI_4x4_64_test, .Lfunc_end0-mulGFNI_4x4_64_test
	.cfi_endproc
	.p2align	4, 0x90
.LCPI0_0:
	.quad	0x123456789abcdef0
	.quad	0xfedcba9876543210
	.globl	inner
	.type	inner,@function
inner:
	.cfi_startproc
	xor	eax, eax
	ret
.Lfunc_end1:
	.cfi_endproc
"#;

    /// Reads the body of the kernel out of a listing and looks at every part of it.
    #[test]
    fn extract_walks_every_part_of_a_body() {
        let body = extract(LISTING, "mulGFNI_4x4_64_test").expect("the listing holds the kernel");
        for gone in [
            "mulGFNI_4x4_64_test:",
            ".LBB",
            ".LCPI",
            ".cfi_",
            ".size",
            ".globl",
            ".type",
        ] {
            assert!(!body.contains(gone), "the body still holds {gone}:\n{body}");
        }
        for want in [
            "shr\tr8, 6",
            "je\t12f",
            "\t.p2align\t4\n2:\n",
            "jne\t2b",
            "call\t22f",
            "[rip + 32f]",
            "\t.p2align\t4, 0x90\n32:\n\t.quad\t0x123456789abcdef0\n\t.quad\t0xfedcba9876543210\n",
        ] {
            assert!(body.contains(want), "the body holds no {want:?}:\n{body}");
        }
        // The order of the parts of the body: code, called function, pool.
        let code = body.find("shr\tr8, 6").expect("the code of the kernel");
        let called = body
            .find("xor\teax, eax")
            .expect("the body of the called function");
        let pool = body
            .find(".quad\t0x123456789abcdef0")
            .expect("the constant pool");
        assert!(
            code < called && called < pool,
            "the parts of the body are out of order:\n{body}"
        );
    }

    /// Reads the body of a function that holds no label and no constant pool. That is the shape of an
    /// arm64 kernel of this package: the code alone, with nothing to name.
    #[test]
    fn extract_reads_a_body_with_no_pool() {
        let body = extract(LISTING, "inner").expect("the listing holds the function");
        assert_eq!(body, "\txor\teax, eax\n\tret\n");
    }

    /// The label of a branch line, of both syntaxes and of the arm64 ones, and nothing at all out of
    /// any other instruction.
    #[test]
    fn the_label_of_a_branch_is_read_and_nothing_else() {
        for line in [
            "\tjne\t.LBB0_1",
            "\tjmp\t.LBB0_2 // of the prologue",
            "\tb\t.LBB0_3",
            "\tcbnz\tx10, .LBB0_4",
            "\ttbnz\tx3, #3, .LBB0_5",
        ] {
            assert!(
                branch_target(line).is_some_and(|t| t.starts_with(".L")),
                "{line:?}: read {:?}, want the label",
                branch_target(line)
            );
        }
        for line in [
            "\tadd\t$1, %rbx",
            "\tcbnz\tx10, foo",
            "\tcall\tqsort",
            "\t.section .note.GNU-stack",
        ] {
            assert_eq!(branch_target(line), None, "{line:?}: read a label");
        }
    }

    /// The lines, the labels and the branches of the function of a listing, with the line numbers of
    /// the body the search measures its loop on. The body of a called function is no part of it.
    #[test]
    fn listing_function_reads_the_lines_labels_and_branches_of_one_function() {
        let f =
            listing_function(LISTING, "mulGFNI_4x4_64_test").expect("the listing holds the kernel");
        assert_eq!(
            f.labels,
            vec![("mulGFNI_4x4_64_test", 0), (".LBB1_2", 6), (".LBB1_3", 14),],
            "the labels of the kernel: {:?}",
            f.lines
        );
        assert_eq!(
            f.branches,
            vec![(3, ".LBB1_3"), (10, ".LBB1_2")],
            "the branches of the kernel: {:?}",
            f.lines
        );
        assert!(
            !f.branches.iter().any(|(_, t)| *t == "inner"),
            "the branch of a function outside the kernel was read"
        );
        assert!(is_backward(6, 10), "the loop of the kernel reads forward");
        assert!(!is_backward(13, 3), "a branch ahead reads backward");
        assert!(
            listing_function(LISTING, "nowhere").is_err(),
            "a function the listing does not hold was accepted"
        );
    }

    /// Fails a kernel that calls a function the assembly does not hold, because the bytes of the
    /// kernel cannot reach a loader for it.
    #[test]
    fn extract_fails_a_call_out_of_the_body() {
        let out = LISTING.replacen("call\tinner", "call\tprintf", 1);
        let err =
            extract(&out, "mulGFNI_4x4_64_test").expect_err("a call out of the assembly passed");
        assert!(
            err.contains("printf"),
            "the failure should name the callee: {err}"
        );
    }

    /// Fails a request for a function the listing does not hold.
    #[test]
    fn extract_fails_a_missing_function() {
        assert!(extract(LISTING, "nowhere").is_err());
    }
}
