//! The committed XOR networks of the coefficient-bit family.
//!
//! The network of a shape normally follows from the greedy pass of `cbit.rs`. It can also be written
//! down in a text file, which lets a search spend its time on the network instead of on the generator.
//! The file of a shape lives in the `nets` directory. `cargo xtask lower` reads it and checks it against
//! the matrix product of the shape before it writes a kernel from it. `xtask search net` writes these
//! files.
//!
//! A shape has up to two files, one per kind of XOR its targets have. A binary network holds only
//! binary XORs, for the targets that XOR two registers per instruction. A ternary network also holds
//! ternary XORs, for the targets that XOR three registers in one instruction. The kind ends the name
//! of the file, as in 12x4-2-binary.txt and 12x4-2-ternary.txt.
//!
//! The format has blank lines and lines that start with a `#` ignored. The first two lines that are not
//! give the shape and the beta of every output. Every later line names one signal. The shape of such a
//! line:
//!
//! ```text
//! shape 12x4                  the counts of inputs and outputs of the network
//! beta 145 145 145 145        the field element that folds the levels of each output
//! t0 = xor in0 in2            a binary or a ternary XOR
//! t1 = xor t0 in8 in11
//! h0_7 = t1                   the Horner value of output 0 and level 7
//! m0_7 = mul h0_7             the multiply by beta 0 of that value, which level 6 reads
//! h0_6 = xor t3 m0_7          the value of the level below, folded with the multiply
//! h3_6 = h0_6                 an output that shares the Horner step of a level
//! out0 = h0_0                 the signal of an output of the shape
//! ```
//!
//! An operand is `zero`, the constant zero, `in<j>` for the input register j, or a name that an
//! earlier line defined. A gate holds one to three operands: one names a signal that is already there,
//! two are a binary XOR and three a ternary XOR. A binary network holds no ternary XOR. The line of a
//! multiply names its signal `m<i>_<k>`. That signal is the multiply by the beta of output i of the
//! Horner value of output i and level k. The constant therefore comes from the beta, and a file cannot
//! name another one. The line of a Horner value names its signal `h<i>_<k>`. That value is the XOR sum
//! of the inputs whose coefficient in output i holds the coordinate bit k, XORed with the multiply of
//! the value one level above. `out<i>` must name the same signal as `h<i>_0`.
//!
//! A file that fails a check is an error of the lowering, not a fallback to the greedy pass. The
//! coefficients a kernel was built from would then be unknown, which is worse than a slower kernel.

use std::collections::HashMap;
use std::rc::Rc;

use crate::cbit::{build_cbit_net, CbitGroup, CbitNet, CbitShape, CbitXor, ZERO_SIGNAL};
use crate::gf::naive_word;
use crate::tools::split_lines;

/// The name of the committed network of the shape for a kind of XOR. The name holds the shape, the
/// basis its outputs fold their levels with, and the kind. That basis is the shared beta of the shape,
/// or the betas of its outputs separated by dots.
pub(crate) fn cbit_net_file_name(s: &CbitShape, kind: CbitXor) -> String {
    match s.single_beta() {
        Some(b) => format!("{}x{}-{b}-{}.txt", s.inputs, s.outputs, kind.as_str()),
        None => format!(
            "{}x{}-{}-{}.txt",
            s.inputs,
            s.outputs,
            cbit_beta_text(s.betas).replace(' ', "."),
            kind.as_str()
        ),
    }
}

/// Writes the beta of every output the way the beta line of a file of the nets directory holds them.
/// The line holds one number per output separated by a space, which is what the reader of that line
/// splits on.
pub(crate) fn cbit_beta_text(betas: &[u8]) -> String {
    betas
        .iter()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The file a shape reads its network of a kind of XOR from, which is the empty string when no
/// directory of networks is known.
pub(crate) fn cbit_net_path(dir: &str, s: &CbitShape, kind: CbitXor) -> String {
    if dir.is_empty() {
        return String::new();
    }
    let name = cbit_net_file_name(s, kind);
    if dir.ends_with('/') || dir.ends_with('\\') {
        format!("{dir}{name}")
    } else {
        format!("{dir}/{name}")
    }
}

/// One naming line of a network file.
pub(crate) struct CbitNetEntry {
    /// The signal the line defines.
    name: String,
    /// Names the operands of an XOR gate, or the one signal a multiply or a copy reads.
    rhs: Vec<String>,
    /// Tells a multiply from an XOR gate. `xor` tells a gate from a line that copies a signal an earlier
    /// line already produced. That copy is how two outputs say that they share a value.
    mul: bool,
    xor: bool,
    /// The line of the file the entry came from, for the error that names it.
    line: usize,
}

/// A parsed network file.
pub(crate) struct CbitNetFile {
    inputs: i32,
    outputs: i32,
    betas: Option<Vec<u8>>,
    entries: Vec<CbitNetEntry>,
}

/// Parses the text of a network file, naming it `name` in the errors it reports.
pub(crate) fn parse_cbit_net_text(name: &str, text: &str) -> Result<CbitNetFile, String> {
    let mut nf = CbitNetFile {
        inputs: 0,
        outputs: 0,
        betas: None,
        entries: Vec::new(),
    };
    let mut bad: Vec<String> = Vec::new();
    let mut header = 0;
    let mut defined: HashMap<String, bool> = HashMap::new();
    for (i, raw) in split_lines(text).iter().enumerate() {
        let (no, line) = (i + 1, raw.trim());
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if header < 2 {
            // The two header lines come first: the shape and the beta of every output.
            let field: Vec<&str> = line.split_whitespace().collect();
            let mut failed = false;
            if field[0] == "shape" && field.len() == 2 && nf.inputs == 0 {
                match parse_shape_name(field[1]) {
                    Some((inp, out)) => {
                        nf.inputs = inp;
                        nf.outputs = out;
                    }
                    None => {
                        bad.push(format!("{name}:{no}: {:?} is no shape", field[1]));
                        failed = true;
                    }
                }
            } else if field[0] == "beta" && nf.betas.is_none() {
                if nf.outputs == 0 {
                    bad.push(format!(
                        "{name}:{no}: {line:?} is a beta line without the shape line above it"
                    ));
                    failed = true;
                } else if field.len() - 1 != nf.outputs as usize {
                    bad.push(format!(
                        "{name}:{no}: beta names {} outputs, want {}",
                        field.len() - 1,
                        nf.outputs
                    ));
                    failed = true;
                } else {
                    let mut betas: Vec<u8> = Vec::new();
                    for f in &field[1..] {
                        match f.parse::<i64>() {
                            Ok(v) if (1..=255).contains(&v) => betas.push(v as u8),
                            _ => bad.push(format!("{name}:{no}: {f:?} is no field element")),
                        }
                    }
                    if betas.is_empty() {
                        bad.push(format!("{name}:{no}: {line:?} is no beta line"));
                        failed = true;
                    } else {
                        nf.betas = Some(betas);
                    }
                }
            } else {
                bad.push(format!(
                    "{name}:{no}: {line:?} is neither the shape nor the beta line of a network"
                ));
                failed = true;
            }
            if failed {
                continue;
            }
            header += 1;
            continue;
        }
        let Some((name_part, rhs)) = line.split_once('=') else {
            bad.push(format!("{name}:{no}: {line:?} holds no ="));
            continue;
        };
        let mut e = CbitNetEntry {
            name: name_part.trim().to_string(),
            rhs: Vec::new(),
            mul: false,
            xor: false,
            line: no,
        };
        let fields: Vec<&str> = rhs.split_whitespace().collect();
        if fields.is_empty() {
            bad.push(format!("{name}:{no}: {line:?} holds nothing after ="));
            continue;
        }
        match fields[0] {
            "xor" => {
                e.xor = true;
                e.rhs = fields[1..].iter().map(|s| s.to_string()).collect();
            }
            "mul" => {
                e.mul = true;
                e.rhs = fields[1..].iter().map(|s| s.to_string()).collect();
            }
            _ => {
                // A bare name copies a signal that is already there.
                e.rhs = fields.iter().map(|s| s.to_string()).collect();
            }
        }
        // A gate has two or three operands, which is what one instruction of the target is; a multiply
        // and a copy read one signal.
        let n = e.rhs.len();
        if (e.mul || !e.xor) && n != 1 {
            bad.push(format!("{name}:{no}: {line:?} reads {n} signals, want 1"));
            continue;
        }
        if e.xor && !(2..=3).contains(&n) {
            bad.push(format!(
                "{name}:{no}: {line:?} is an XOR gate of {n} operands, want 2 or 3"
            ));
            continue;
        }
        // The name of a multiply says which output and level it multiplies. No file can call an XOR gate
        // by the name of a multiply and have the reader agree with it. A line of that name is either the
        // multiply itself or the signal of the multiply another line already wrote. That is how two
        // outputs say that one instruction serves them both.
        if let Some((i, k)) = cbit_slot_name(&e.name, 'm') {
            if e.xor {
                bad.push(format!(
                    "{name}:{no}: {:?} is an XOR gate, though its name is the multiply of output {} \
                     and level {}",
                    e.name, i, k
                ));
                continue;
            }
            if k == 0 {
                bad.push(format!(
                    "{name}:{no}: {:?} names the multiply of level {}, which no level reads",
                    e.name, k
                ));
                continue;
            }
        } else if e.mul {
            bad.push(format!(
                "{name}:{no}: {line:?} multiplies with the name {:?}: the name of a multiply is \
                 m<i>_<k>",
                e.name
            ));
            continue;
        }
        if defined.contains_key(e.name.as_str()) {
            bad.push(format!("{name}:{no}: {:?} is defined twice", e.name));
            continue;
        }
        // Every operand is the constant zero, an input register of the shape, or a signal a line above
        // this one defined.
        let mut wrong = false;
        for operand in &e.rhs {
            if operand == "zero" || defined.contains_key(operand.as_str()) {
                continue;
            }
            if let Some(num) = operand.strip_prefix("in") {
                if let Ok(input) = num.parse::<i32>() {
                    if input >= 0 && input < nf.inputs {
                        continue;
                    }
                }
            }
            bad.push(format!(
                "{name}:{no}: {operand:?} of {:?} names no signal that an earlier line defined",
                e.name
            ));
            wrong = true;
        }
        if wrong {
            continue;
        }
        defined.insert(e.name.clone(), true);
        nf.entries.push(e);
    }
    if !bad.is_empty() {
        return Err(bad.join("\n"));
    }
    if nf.inputs == 0 || nf.betas.is_none() {
        return Err(format!("{name}: the file holds no shape or no beta line"));
    }
    Ok(nf)
}

/// Reads the "12x4" of a shape line.
pub(crate) fn parse_shape_name(s: &str) -> Option<(i32, i32)> {
    let (in_part, out_part) = s.split_once('x')?;
    Some((in_part.parse().ok()?, out_part.parse().ok()?))
}

impl CbitNetFile {
    /// The signal an operand of a network file names. `zero` is the constant zero, `in<j>` an input
    /// register, and every other name a signal an earlier line of the file defined.
    fn signal_of(&self, sig: &HashMap<String, i32>, name: &str) -> Result<i32, String> {
        if name == "zero" {
            return Ok(ZERO_SIGNAL);
        }
        if let Some(num) = name.strip_prefix("in") {
            return match num.parse::<i32>() {
                Ok(j) if j >= 0 && j < self.inputs => Ok(j),
                _ => Err(format!("{name:?} names no input register")),
            };
        }
        match sig.get(name) {
            Some(&s) => Ok(s),
            None => Err(format!(
                "{name:?} names no signal that an earlier line defined"
            )),
        }
    }
}

/// The network the parsed file describes for the coefficients and the betas of a shape. Every gate of
/// the file becomes an operation of the network. The Horner values of every level become its groups.
/// The counts of the network are those of the operations an output reaches.
pub(crate) fn cbit_net_from_file(
    nf: &CbitNetFile,
    coef: &[Vec<u8>],
    betas: &[u8],
) -> Result<CbitNet, String> {
    if nf.inputs != coef[0].len() as i32 || nf.outputs != coef.len() as i32 {
        return Err(format!(
            "the file is for {}x{}, want {}x{}",
            nf.inputs,
            nf.outputs,
            coef[0].len(),
            coef.len()
        ));
    }
    for (i, &b) in nf.betas.iter().flatten().enumerate() {
        if b != betas[i] {
            return Err(format!(
                "output {i} folds its levels with beta {b}, want {}",
                betas[i]
            ));
        }
    }
    let mut n = CbitNet::new(coef.to_vec(), betas.to_vec());
    n.cbit_rows()?;

    // The operations of the file, in the order of its lines, which is an order in which the operands of
    // every line precede the line that reads them.
    let mut sig: HashMap<String, i32> = HashMap::new();
    for e in &nf.entries {
        if sig.contains_key(e.name.as_str()) {
            return Err(format!("line {} defines {:?} twice", e.line, e.name));
        }
        let mut ops: Vec<i32> = Vec::with_capacity(e.rhs.len());
        for name in &e.rhs {
            let s = nf
                .signal_of(&sig, name)
                .map_err(|err| format!("line {}, {}: {}", e.line, e.name, err))?;
            ops.push(s);
        }
        if e.mul {
            let (i, k) = match cbit_slot_name(&e.name, 'm') {
                Some(ik) => ik,
                None => {
                    return Err(format!(
                        "line {}: {:?} is no multiply: the name of one is m<i>_<k>",
                        e.line, e.name
                    ))
                }
            };
            if !(1..=7).contains(&k) {
                return Err(format!(
                    "line {}: {:?} multiplies the value of level {}, which no level reads",
                    e.line, e.name, k
                ));
            }
            let s = n.mul_of(ops[0], betas[i]);
            sig.insert(e.name.clone(), s);
            continue;
        }
        let s = n.xor_of_signals(&ops);
        sig.insert(e.name.clone(), s);
    }

    // The Horner steps. Two outputs share the step of a level when the value of that level and the
    // multiply that feeds it are both the same signal. One group records that sharing.
    for k in (0..8).rev() {
        let mut here: HashMap<(i32, i32), Rc<CbitGroup>> = HashMap::new();
        for i in 0..n.outputs as usize {
            let h = match sig.get(&format!("h{i}_{k}")) {
                Some(&h) => h,
                None => return Err(format!("the file holds no Horner value h{i}_{k}")),
            };
            let mut dbl = ZERO_SIGNAL;
            if k < 7 {
                // A file leaves the name of a multiply out when the value it multiplies is the constant
                // zero, which is the only case that asks for no instruction.
                if let Some(&s) = sig.get(&format!("m{i}_{}", k + 1)) {
                    if s != ZERO_SIGNAL {
                        if s < n.inputs || !n.ops[(s - n.inputs) as usize].mul {
                            return Err(format!(
                                "m{i}_{} names a signal that is no multiply",
                                k + 1
                            ));
                        }
                        dbl = s;
                    }
                }
            }
            let g = match here.get(&(h, dbl)) {
                Some(g) => g.clone(),
                None => {
                    let g = Rc::new(CbitGroup { dbl, h });
                    here.insert((h, dbl), g.clone());
                    n.groups[k].push(g.clone());
                    g
                }
            };
            n.group[i][k] = g;
            if k == 0 {
                n.out[i] = h;
            }
        }
    }
    for (i, &have) in n.out.iter().enumerate() {
        let o = match sig.get(&format!("out{i}")) {
            Some(&o) => o,
            None => return Err(format!("the file holds no output out{i}")),
        };
        if o != have {
            return Err(format!("out{i} names another signal than h{i}_0"));
        }
    }
    n.count_live();
    n.xors = n.xor2 + n.xor3;
    n.horners = 0;
    n.muls = n.mul_live;
    Ok(n)
}

/// Reads the output and the level out of the name of a Horner value or a multiply of one, `m3_5` and
/// `h3_5` both naming output 3 and level 5.
fn cbit_slot_name(name: &str, prefix: char) -> Option<(usize, i32)> {
    let (i, k) = name.split_once('_')?;
    let digits = i.strip_prefix(prefix)?;
    let out: usize = digits.parse().ok()?;
    let lvl: i32 = k.parse().ok()?;
    if !(0..=7).contains(&lvl) {
        return None;
    }
    Some((out, lvl))
}

/// Reports whether the network writes what the matrix of the shape says it should.
///
/// Every operation of a network is linear over GF(2), so a network is a linear map from the input bits
/// to the output bits. Two linear maps that agree on every basis vector agree everywhere. The check
/// therefore runs the network on every single bit of every input register, which settles the map
/// instead of sampling it. The check adds random words on top, which read the inputs together the way a
/// kernel does.
pub(crate) fn check_cbit_net(n: &CbitNet) -> Result<(), String> {
    if n.out.len() != n.outputs as usize || n.coef.len() != n.outputs as usize {
        return Err(format!(
            "the network holds {} outputs for {} rows of coefficients",
            n.out.len(),
            n.coef.len()
        ));
    }
    let probe = |input: &[u64]| -> Result<(), String> {
        let val = n.eval_word(input);
        for i in 0..n.outputs as usize {
            let got = n.value_at(&val, n.out[i]);
            let want = naive_word(&n.coef[i], input);
            if got != want {
                let words: Vec<String> = input.iter().map(|w| format!("{w:#018x}")).collect();
                return Err(format!(
                    "output {i} of the inputs [{}]: got {got:#018x}, want {want:#018x}",
                    words.join(" ")
                ));
            }
        }
        Ok(())
    };
    for j in 0..n.inputs as usize {
        for b in 0..64 {
            let mut input = vec![0u64; n.inputs as usize];
            input[j] = 1u64 << b;
            probe(&input).map_err(|err| format!("input {j}, bit {b}: {err}"))?;
        }
    }
    let mut r = CbitRand::new(0x5eed);
    for round in 0..400 {
        let input: Vec<u64> = (0..n.inputs as usize).map(|_| r.next_u64()).collect();
        let input = if round % 4 == 0 {
            // A few bytes of few bits, so that a term dropped from one level shows.
            let mask = 0x0101_0101_0101_0101u64 << (round % 8);
            input.iter().map(|&v| v & mask).collect()
        } else {
            input
        };
        probe(&input).map_err(|err| format!("random round {round}: {err}"))?;
    }
    Ok(())
}

/// The random source of a check, which is the same for the same seed on every machine. It is only ever
/// asked for words to multiply and XOR, so any fixed deterministic generator of good quality serves.
/// This source is the 64-bit multiply-with-carry of one state word, seeded from the two mixtures of the
/// seed that the Go tool uses.
struct CbitRand {
    state: u64,
    inc: u64,
}

impl CbitRand {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
            inc: seed.wrapping_mul(0xff51_afd7_ed55_8ccd),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc | 1);
        let mut x = self.state;
        x ^= x >> 31;
        x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 29;
        x
    }
}

/// The network that the text of a file of the nets directory describes for a shape and a kind of XOR.
/// The check is the one the lowering runs on a file before it builds a kernel from it. A binary network
/// holds no ternary XOR, and the gates of the network write the matrix of the shape. `path` names the
/// file the text came from in the errors the checks report. `coef` is the matrix of the shape.
pub(crate) fn cbit_net_of_text(
    path: &str,
    s: &CbitShape,
    kind: CbitXor,
    coef: &[Vec<u8>],
    text: &str,
) -> Result<CbitNet, String> {
    let name = base_name(path);
    let nf = parse_cbit_net_text(&name, text)?;
    let betas = s.beta_vec();
    let n = cbit_net_from_file(&nf, coef, &betas).map_err(|err| format!("{name}: {err}"))?;
    if kind == CbitXor::Binary && n.xor3 > 0 {
        return Err(format!(
            "{name}: a binary network holds {} ternary XORs",
            n.xor3
        ));
    }
    check_cbit_net(&n).map_err(|err| format!("{name}: the network writes no matrix: {err}"))?;
    Ok(n)
}

/// The network of the shape and kind of XOR that the committed file of the directory describes, and
/// whether the directory holds one. [`cbit_net_of_text`] checks the file, so that a file written by
/// hand or damaged is an error rather than a kernel that writes other bytes.
fn load_cbit_net(
    dir: &str,
    s: &CbitShape,
    kind: CbitXor,
    coef: &[Vec<u8>],
) -> Result<(Option<CbitNet>, bool), String> {
    let path = cbit_net_path(dir, s, kind);
    if path.is_empty() {
        return Ok((None, false));
    }
    if !std::path::Path::new(&path).exists() {
        return Ok((None, false));
    }
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let mut n = cbit_net_of_text(&path, s, kind, coef, &text)?;
    n.path = path;
    Ok((Some(n), true))
}

/// The network a kernel of the shape is generated from on the targets of a kind of XOR. That is the
/// committed file when the directory of networks holds one for the shape and kind, and the greedy pass
/// otherwise. The greedy pass builds binary XORs only, so it serves both kinds.
pub(crate) fn cbit_net_of_shape(
    dir: &str,
    s: &CbitShape,
    kind: CbitXor,
) -> Result<(CbitNet, bool), String> {
    let coef = s.coef()?;
    let (net, from_file) = load_cbit_net(dir, s, kind, &coef)?;
    if let Some(n) = net {
        return Ok((n, from_file));
    }
    let mut n = build_cbit_net(coef, s.beta_vec())?;
    n.count_live();
    Ok((n, false))
}

/// The last element of a path, which is what an error names.
pub(crate) fn base_name(path: &str) -> String {
    path.rsplit(['/', '\\']).next().unwrap_or(path).to_string()
}

/// Renders a network in the format of a file of the nets directory. The lowering reads that format
/// back, and the round trip through it is what shows that the reader and the writer of a network agree.
/// The gates come in the order of the operations that produced them. Every Horner value and every
/// multiply of every level follows from the top down. The outputs come last. The kind of XOR only names
/// the targets in the comment.
pub(crate) fn cbit_net_text(s: &CbitShape, kind: CbitXor, n: &mut CbitNet) -> String {
    if n.live.is_empty() {
        n.count_live();
    }
    // The name of a signal names an input register by its number or a multiply by the output and the
    // level whose value it multiplies. A Horner value takes its output and level as its name, and
    // anything else takes the number of a gate. A signal that several slots share keeps the first name
    // it was given. The slots that come after it name that name instead. That is how a file says that
    // two outputs take the same step of a level.
    let mut name: Vec<String> = (0..n.inputs as usize).map(|j| format!("in{j}")).collect();
    name.resize(n.inputs as usize + n.ops.len(), String::new());
    let mut defined: Vec<i32> = Vec::new();
    for (i, groups) in n.group.iter().enumerate() {
        for k in 1..=7 {
            let g = &groups[k - 1];
            if g.dbl == ZERO_SIGNAL || !name[g.dbl as usize].is_empty() {
                continue;
            }
            name[g.dbl as usize] = format!("m{i}_{k}");
            defined.push(g.dbl);
        }
    }
    for k in (0..8).rev() {
        for (i, groups) in n.group.iter().enumerate() {
            let g = &groups[k];
            if g.h == ZERO_SIGNAL || !name[g.h as usize].is_empty() {
                continue;
            }
            name[g.h as usize] = format!("h{i}_{k}");
            defined.push(g.h);
        }
    }
    let mut next = 0;
    for i in 0..n.ops.len() {
        let sig = n.inputs as usize + i;
        if name[sig].is_empty() {
            name[sig] = format!("g{next}");
            next += 1;
        }
    }
    let operand = |s: i32| -> String {
        if s == ZERO_SIGNAL {
            "zero".to_string()
        } else {
            name[s as usize].clone()
        }
    };

    let mut b = format!(
        "# {} coefficient-bit XOR network of {} inputs and {} outputs of the default\n",
        kind.as_str(),
        n.inputs,
        n.outputs
    );
    b.push_str(&format!(
        "# encode matrix, folded with beta {}: {} XORs, {} of them ternary, and\n",
        s.betas_line(),
        n.xor2 + n.xor3,
        n.xor3
    ));
    b.push_str(&format!(
        "# {} multiplies per data vector. Written by xtask search net and\n",
        n.mul_live
    ));
    b.push_str("# read by xtask lower, which checks it against the matrix.\n");
    b.push_str(&format!("shape {}x{}\n", n.inputs, n.outputs));
    b.push_str(&format!("beta {}\n", cbit_beta_text(&n.beta)));
    for (i, op) in n.ops.iter().enumerate() {
        if !n.live[i] {
            continue;
        }
        let at = n.inputs as usize + i;
        if op.mul {
            b.push_str(&format!("{} = mul {}\n", name[at], operand(op.src[0])));
            continue;
        }
        let mut ops = vec![operand(op.src[0]), operand(op.src[1])];
        if op.three {
            ops.push(operand(op.src[2]));
        }
        b.push_str(&format!("{} = xor {}\n", name[at], ops.join(" ")));
    }
    // The lines that name a signal some other line already produced. Such a line holds a Horner value
    // that is a row of one input or the multiply of the level above. It holds every value or multiply a
    // second output takes from the first output.
    for k in (0..8).rev() {
        for (i, groups) in n.group.iter().enumerate() {
            let g = &groups[k];
            let want = format!("h{i}_{k}");
            if defined.contains(&g.h) && name[g.h as usize] == want {
                continue;
            }
            b.push_str(&format!("h{i}_{k} = {}\n", operand(g.h)));
        }
    }
    for (i, groups) in n.group.iter().enumerate() {
        for k in 1..=7 {
            let g = &groups[k - 1];
            let want = format!("m{i}_{k}");
            if defined.contains(&g.dbl) && name[g.dbl as usize] == want {
                continue;
            }
            b.push_str(&format!("m{i}_{k} = {}\n", operand(g.dbl)));
        }
    }
    for i in 0..n.outputs as usize {
        b.push_str(&format!("out{i} = h{i}_0\n"));
    }
    b
}

/// The networks of every shape, indexed by shape and then by kind of XOR, which the lowering builds
/// once and every target of one kind then shares. The inner array holds the binary network at index 0
/// and the ternary one at index 1, and a shape that needs no network of a kind holds `None` there.
pub(crate) fn cbit_nets(
    nets_dir: &str,
    check: bool,
    x: &crate::cli::Out,
) -> Result<Vec<[Option<CbitNet>; 2]>, String> {
    let mut nets: Vec<[Option<CbitNet>; 2]> = Vec::with_capacity(crate::cbit::CBIT_SHAPES.len());
    for s in crate::cbit::CBIT_SHAPES {
        let mut row: [Option<CbitNet>; 2] = [None, None];
        for kind in s.xor_kinds() {
            let (n, from_file) = cbit_net_of_shape(nets_dir, s, kind)?;
            if !check {
                let source = if from_file {
                    "the committed network"
                } else {
                    "the greedy pass"
                };
                x.step(&format!(
                    "cbit {}x{}, betas {}, {}, from {}: {} ones, {} distinct rows, {} XORs ({} \
                     ternary), {} multiplies",
                    s.inputs,
                    s.outputs,
                    s.betas_line(),
                    kind.as_str(),
                    source,
                    n.ones,
                    n.distinct,
                    n.xor2 + n.xor3,
                    n.xor3,
                    n.mul_live
                ));
            }
            row[kind as usize] = Some(n);
        }
        nets.push(row);
    }
    Ok(nets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbit::CBIT_SHAPES;

    /// The committed networks of this repository, beside the crate of the tool that reads them.
    const NETS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../nets");

    /// The name of a shape in a test message: its shape and the beta of its outputs.
    fn key(s: &CbitShape) -> String {
        format!("{}x{} of beta {}", s.inputs, s.outputs, s.betas_line())
    }

    /// The network of every shape computes the encode matrix of that shape. That holds whether the
    /// network is the one a committed file holds or the one the greedy pass builds. A probe of one bit of
    /// one input fixes the column of the linear map the network stands for. The random rounds reach sums
    /// of many inputs.
    #[test]
    fn network_of_every_shape_computes_its_matrix() {
        for s in CBIT_SHAPES {
            for kind in s.xor_kinds() {
                // The second directory holds no file, which leaves every shape to the greedy pass.
                for (dir, source) in [
                    (NETS_DIR, "the committed network"),
                    ("no-such-networks", "the greedy pass"),
                ] {
                    let (n, _) = cbit_net_of_shape(dir, s, kind)
                        .unwrap_or_else(|e| panic!("{} of {}: {e}", key(s), source));
                    assert!(!n.ops.is_empty(), "{} of {} holds no gate", key(s), source);
                    check_cbit_net(&n).unwrap_or_else(|e| panic!("{} of {}: {e}", key(s), source));
                }
            }
        }
    }

    /// A file of another shape, or one whose beta is not the beta of the shape, is refused before
    /// its gates are worth trusting.
    #[test]
    fn file_of_another_shape_is_refused() {
        let s = CBIT_SHAPES
            .iter()
            .find(|sh| sh.outputs == 2)
            .expect("a shape of two outputs");
        let kind = CbitXor::Ternary;
        let coef = s.coef().expect("the matrix of the shape");
        let mut n = build_cbit_net(coef.clone(), s.beta_vec()).expect("the greedy network");
        let text = cbit_net_text(s, kind, &mut n);
        let name = cbit_net_file_name(s, kind);
        let nf = parse_cbit_net_text(&name, &text).expect("the text of the network parses");
        cbit_net_from_file(&nf, &coef, &s.beta_vec()).expect("the file of the shape builds");

        let shape_line = format!("shape {}x{}", s.inputs, s.outputs);
        let wrong_shape = text.replacen(
            &shape_line,
            &format!("shape {}x{}", s.inputs + 1, s.outputs),
            1,
        );
        let nf = parse_cbit_net_text(&name, &wrong_shape).expect("the wrong shape line parses");
        assert!(
            cbit_net_from_file(&nf, &coef, &s.beta_vec()).is_err(),
            "a file of another count of inputs is refused"
        );

        let mut betas = s.beta_vec();
        betas[0] ^= 1;
        if betas[0] == 0 {
            betas[0] = 1;
        }
        let beta_line = format!("beta {}", cbit_beta_text(&s.beta_vec()));
        let wrong_beta = text.replacen(&beta_line, &format!("beta {}", cbit_beta_text(&betas)), 1);
        let nf = parse_cbit_net_text(&name, &wrong_beta).expect("the wrong beta line parses");
        assert!(
            cbit_net_from_file(&nf, &coef, &s.beta_vec()).is_err(),
            "a file whose beta is not the beta of the shape is refused"
        );
    }
}
