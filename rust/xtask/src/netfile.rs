//! The files of `kernels/nets/`, which hold the networks that `search net` found. docs/nets.md gives the format.
//!
//! A shape with a file takes its network from the file and never from the greedy builder. A file that does not
//! compute the matrix of its shape stops the lowering.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::cbit::{CbitNet, CbitOp, CbitShape, CbitStep, XorKind, ZERO, greedy_net};
use crate::work::repository;

/// The directory of the files in this repository.
pub(crate) fn nets_dir() -> PathBuf {
    repository().join("kernels/nets")
}

/// The file of a shape and a kind of XOR, such as `12x4-145-ternary.txt`.
pub(crate) fn net_path(dir: &Path, s: &CbitShape, kind: XorKind) -> PathBuf {
    let name = format!("{}-{}-{}.txt", s.shape, s.beta_text("."), kind.name());
    dir.join(name)
}

/// The network that the kernels of a shape are built from.
pub(crate) fn cbit_net(s: &CbitShape, kind: XorKind) -> Result<CbitNet, String> {
    match read_net(&net_path(&nets_dir(), s, kind), s, kind)? {
        Some(net) => Ok(net),
        None => greedy_net(s),
    }
}

/// The network of a file, or `None` when the file does not exist.
pub(crate) fn read_net(
    path: &Path,
    s: &CbitShape,
    kind: XorKind,
) -> Result<Option<CbitNet>, String> {
    let named = |e| format!("{}: {e}", path.display());
    match std::fs::read_to_string(path) {
        Ok(text) => parse_net(&text, s, kind).map(Some).map_err(named),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(named(e.to_string())),
    }
}

/// The two lines that open the network of a shape.
fn header(s: &CbitShape) -> [String; 2] {
    let betas: Vec<String> = s.betas.iter().map(u8::to_string).collect();
    [
        format!("shape {}", s.shape),
        format!("beta {}", betas.join(" ")),
    ]
}

/// Reads the network of the shape `s` and checks that it computes the matrix of the shape.
pub(crate) fn parse_net(text: &str, s: &CbitShape, kind: XorKind) -> Result<CbitNet, String> {
    let mut net = CbitNet::new(s)?;
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    for want in header(s) {
        if lines.next() != Some(&want) {
            return Err(format!("the file must open with the line {want:?}"));
        }
    }
    let inputs = (0..net.inputs).map(|j| (format!("in{j}"), j));
    let mut signals: HashMap<String, i32> = inputs.collect();
    signals.insert("zero".into(), ZERO);
    for line in lines {
        let (name, signal) =
            parse_line(line, &signals, &mut net).ok_or_else(|| format!("bad line {line:?}"))?;
        if signals.insert(name.to_string(), signal).is_some() {
            return Err(format!("{name} is defined twice"));
        }
    }
    let named = |name: String| {
        let signal = signals.get(&name).copied();
        signal.ok_or_else(|| format!("the file does not define {name}"))
    };
    net.fold(|_, i, k| {
        let mul = match k {
            7 => ZERO,
            _ => named(format!("m{i}_{}", k + 1))?,
        };
        let value = named(format!("h{i}_{k}"))?;
        if k == 0 && named(format!("out{i}"))? != value {
            return Err(format!("out{i} is not h{i}_0"));
        }
        Ok(CbitStep { mul, value })
    })?;
    if kind == XorKind::Binary && net.xor3 > 0 {
        return Err("a binary network holds an XOR of three values".into());
    }
    net.check()?;
    Ok(net)
}

/// Reads `name = xor a b [c]`, `name = mul a` or `name = a`. The name of a multiply is `m<i>_<k>`, and output i
/// gives its beta.
fn parse_line<'a>(
    line: &'a str,
    signals: &HashMap<String, i32>,
    net: &mut CbitNet,
) -> Option<(&'a str, i32)> {
    let (name, value) = line.split_once('=')?;
    let name = name.trim();
    let mut words = value.split_whitespace().peekable();
    let verb = words.next_if(|w| ["xor", "mul"].contains(w));
    let operands: Vec<i32> = words
        .map(|w| signals.get(w).copied())
        .collect::<Option<_>>()?;
    let signal = match (verb, &operands[..]) {
        (Some("xor"), [_, _] | [_, _, _]) => net.xor(&operands),
        (Some("mul"), [a]) => {
            let output = name.strip_prefix('m')?.split_once('_')?.0;
            let beta = *net.betas.get(output.parse::<usize>().ok()?)?;
            net.mul(*a, beta)
        }
        (None, [a]) => *a,
        _ => return None,
    };
    Some((name, signal))
}

/// The text of the file of a network.
pub(crate) fn net_text(s: &CbitShape, kind: XorKind, n: &CbitNet) -> String {
    // A signal takes the name of the first slot that it fills. The other slots copy that name.
    let mut names: Vec<String> = (0..n.inputs).map(|j| format!("in{j}")).collect();
    names.resize(names.len() + n.ops.len(), String::new());
    let mut claim = |signal: i32, name: String| {
        if signal != ZERO && names[signal as usize].is_empty() {
            names[signal as usize] = name;
        }
    };
    for (i, steps) in n.steps.iter().enumerate() {
        for k in 1..=7 {
            claim(steps[k - 1].mul, format!("m{i}_{k}"));
        }
    }
    for k in (0..8).rev() {
        for (i, steps) in n.steps.iter().enumerate() {
            claim(steps[k].value, format!("h{i}_{k}"));
        }
    }
    let gates = names.iter_mut().filter(|n| n.is_empty());
    for (g, name) in gates.enumerate() {
        *name = format!("g{g}");
    }
    let name = |signal: i32| match signal {
        ZERO => "zero",
        _ => &names[signal as usize],
    };

    let [shape, beta] = header(s);
    let mut text = format!(
        "# {} coefficient-bit XOR network of {} inputs and {} outputs of the default\n\
         # encode matrix, folded with beta {}: {} XORs, {} of them ternary, and\n\
         # {} multiplies per data vector. Written by xtask search net and\n\
         # read by xtask lower, which checks it against the matrix.\n\
         {shape}\n{beta}\n",
        kind.name(),
        s.shape.inputs,
        s.shape.outputs,
        beta["beta ".len()..].replace(' ', ", "),
        n.xors(),
        n.xor3,
        n.muls,
    );
    for (at, op) in n.ops.iter().enumerate().filter(|(at, _)| n.live[*at]) {
        let verb = if matches!(op, CbitOp::Mul(..)) {
            "mul"
        } else {
            "xor"
        };
        let operands: Vec<&str> = op.operands().iter().map(|s| name(*s)).collect();
        let to = name(n.inputs + at as i32);
        text += &format!("{to} = {verb} {}\n", operands.join(" "));
    }
    let mut copy = |slot: String, signal: i32| {
        if name(signal) != slot {
            text += &format!("{slot} = {}\n", name(signal));
        }
    };
    for k in (0..8).rev() {
        for (i, steps) in n.steps.iter().enumerate() {
            copy(format!("h{i}_{k}"), steps[k].value);
        }
    }
    for (i, steps) in n.steps.iter().enumerate() {
        for k in 1..=7 {
            copy(format!("m{i}_{k}"), steps[k - 1].mul);
        }
    }
    for i in 0..n.steps.len() {
        text += &format!("out{i} = h{i}_0\n");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::shape;

    /// A file that no kernel reads would go stale unseen.
    #[test]
    fn every_committed_file_is_read_and_writes_the_same_text() {
        let mut files = 0;
        for (s, kind) in crate::cbit::cbit_shapes() {
            let path = net_path(&nets_dir(), &s, kind);
            if let Some(net) = read_net(&path, &s, kind).unwrap() {
                let text = std::fs::read_to_string(&path).unwrap();
                assert_eq!(net_text(&s, kind, &net), text, "{}", path.display());
                files += 1;
            }
        }
        assert_eq!(files, std::fs::read_dir(nets_dir()).unwrap().count());
    }

    #[test]
    fn a_wrong_file_is_refused() {
        let s = CbitShape::tagged(shape(3, 2), 2);
        let text = net_text(&s, XorKind::Binary, &greedy_net(&s).unwrap());
        parse_net(&text, &s, XorKind::Binary).unwrap();
        for (from, to) in [
            ("shape 3x2", "shape 4x2"),
            ("beta 2 2", "beta 2 3"),
            (" = xor in0 in1", " = xor in0 in2"),
            (" = xor in0 in1", " = xor in0 in3"),
            (" = xor in0 in1", " = xor in0"),
            (" = xor in0 in1", " in0 in1"),
            ("h1_0 =", "h0_0 ="),
        ] {
            assert!(text.contains(from), "{from}: {text}");
            let wrong = text.replacen(from, to, 1);
            assert!(parse_net(&wrong, &s, XorKind::Binary).is_err(), "{to}");
        }
    }

    #[test]
    fn a_binary_network_holds_no_ternary_xor() {
        let s = CbitShape::tagged(shape(14, 2), 2);
        let path = net_path(&nets_dir(), &s, XorKind::Ternary);
        let text = std::fs::read_to_string(path).unwrap();
        parse_net(&text, &s, XorKind::Ternary).unwrap();
        assert!(parse_net(&text, &s, XorKind::Binary).is_err());
    }
}
