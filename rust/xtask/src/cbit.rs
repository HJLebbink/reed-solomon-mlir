//! The coefficient-bit kernels, which encode with the default matrix of one shape.
//!
//! Such a kernel holds the coefficients inside itself. It writes a coefficient as a sum of powers of a field element
//! beta, `c = a_0 + a_1*beta + ... + a_7*beta^7` with bits `a_k`. Let `y[i][k]` be the XOR of the inputs whose
//! coefficient in output i has bit k. Horner's rule then folds the eight sums of an output into it:
//!
//!     h[i][7] = y[i][7]
//!     h[i][k] = y[i][k] XOR beta*h[i][k+1]   for k = 6 down to 0
//!     out[i]  = h[i][0]
//!
//! The network of a shape is these XORs and multiplies as a list of operations, in which outputs share work. The
//! greedy builder here makes one for any shape, and `netfile.rs` reads a better one from `kernels/nets/`.
//! docs/kernels.md explains the method with an example.

use std::collections::HashMap;

use clap::ValueEnum;

use crate::gf::{cbit_coords, gf_affine, gf_encode_matrix, naive_word};
use crate::kernels::{
    Arch, Form, KERNEL_TARGETS, Kernel, Model, Multiply, Shape, Target, access_file, kernel_name,
    left_text, masked_text, shape,
};
use crate::netfile::cbit_net;
use crate::rows::{Setting, rows_of};

/// The signal of the constant zero. Signal j is input j, and the operations follow the inputs.
pub(crate) const ZERO: i32 = -1;

/// The widest XOR that a network may hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
pub(crate) enum XorKind {
    /// XORs of two values.
    Binary,
    /// Also XORs of three values, which some targets do in one instruction.
    Ternary,
}

impl XorKind {
    pub(crate) fn of(t: &Target) -> XorKind {
        match t.ternary {
            true => XorKind::Ternary,
            false => XorKind::Binary,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            XorKind::Binary => "binary",
            XorKind::Ternary => "ternary",
        }
    }
}

/// A shape and the beta of every output. The beta decides how a kernel reaches the coefficients and never what the
/// kernel writes.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct CbitShape {
    pub shape: Shape,
    /// Stands behind `cbit` in the name of a kernel. A tag that is not empty is the beta of every output.
    pub tag: String,
    pub betas: Vec<u8>,
}

/// The betas of the shapes whose rows carry no tag. A target that multiplies by lookups takes the first entry of its
/// shape that holds 2 alone. The test `a_beta_is_a_cheapest_one` checks the choice.
const UNTAGGED: [(Shape, &[u8]); 8] = [
    (shape(7, 4), &[216; 4]),
    (shape(9, 4), &[154, 33, 242, 172]),
    (shape(10, 4), &[130; 4]),
    (shape(11, 4), &[242; 4]),
    (shape(12, 4), &[2; 4]),
    (shape(14, 2), &[3; 2]),
    (shape(14, 2), &[2; 2]),
    (shape(13, 3), &[2; 3]),
];

impl CbitShape {
    /// The shape with one beta for every output.
    pub(crate) fn tagged(shape: Shape, beta: u8) -> CbitShape {
        CbitShape {
            shape,
            tag: beta.to_string(),
            betas: vec![beta; shape.outputs as usize],
        }
    }

    /// The shape that a row of the target `t` names.
    fn of_row(t: &Target, shape: Shape, tag: &str) -> CbitShape {
        if !tag.is_empty() {
            let beta = tag.parse().expect("the tag of a row is a beta");
            return CbitShape::tagged(shape, beta);
        }
        let serves = |b: &[u8]| t.affine() || all_two(b);
        let entry = UNTAGGED
            .iter()
            .find(|(sh, betas)| *sh == shape && serves(betas));
        let (_, betas) = entry.unwrap_or_else(|| panic!("no beta for {shape} on {}", t.name));
        CbitShape {
            shape,
            tag: String::new(),
            betas: betas.to_vec(),
        }
    }

    /// The betas as text: one number where the outputs share it.
    pub(crate) fn beta_text(&self, separator: &str) -> String {
        let shared = self.betas.iter().all(|b| *b == self.betas[0]);
        let betas = if shared {
            &self.betas[..1]
        } else {
            &self.betas
        };
        let betas: Vec<String> = betas.iter().map(u8::to_string).collect();
        betas.join(separator)
    }
}

/// Reports whether every output folds with 2, the only beta of a target without GFNI.
fn all_two(betas: &[u8]) -> bool {
    betas.iter().all(|b| *b == 2)
}

/// The coefficient-bit kernels of a target: the shape, the data vectors per input, and whether the kernel is masked.
///
/// The shapes with the tag 2 stand last, by their counts and not by the order of their rows. The generated files hold
/// the kernels in this order.
pub(crate) fn cbit_variants(t: &Target) -> Vec<(CbitShape, i32, Form)> {
    let mut all = Vec::new();
    for r in rows_of(t) {
        if let Setting::Cbit(tag, vectors) = r.setting {
            let s = CbitShape::of_row(t, r.shape, tag);
            all.push((s.clone(), vectors, Form::Overwrite));
            if r.tail {
                all.push((s, 1, Form::Masked));
            }
        }
    }
    all.sort_by_key(|(s, ..)| (s.tag == "2").then_some(s.shape));
    all
}

/// The shapes of the committed kernels with the kinds of network that they need, each once.
pub(crate) fn cbit_shapes() -> Vec<(CbitShape, XorKind)> {
    let mut all = Vec::new();
    for t in KERNEL_TARGETS {
        for (s, ..) in cbit_variants(t) {
            if !all.contains(&(s.clone(), XorKind::of(t))) {
                all.push((s, XorKind::of(t)));
            }
        }
    }
    all
}

/// The shapes of the coefficient-bit kernels of an architecture, each once.
pub(crate) fn cbit_shapes_of(arch: &Arch) -> Vec<Shape> {
    let mut all = Vec::new();
    for t in KERNEL_TARGETS.iter().filter(|t| t.arch.go == arch.go) {
        for (s, ..) in cbit_variants(t) {
            if !all.contains(&s.shape) {
                all.push(s.shape);
            }
        }
    }
    all
}

/// The coefficient-bit kernels of every target.
pub(crate) fn cbit_kernels() -> Result<Vec<Kernel>, String> {
    let mut all = Vec::new();
    for t in KERNEL_TARGETS {
        for (s, vectors, form) in cbit_variants(t) {
            let net = cbit_net(&s, XorKind::of(t))?;
            all.push(cbit_kernel(t, &s, vectors, form, &net, None));
        }
    }
    Ok(all)
}

/// The names of the kernels that [`cbit_kernels`] makes.
pub(crate) fn cbit_kernel_names() -> Vec<String> {
    let names = |t: &&'static Target| {
        let t = *t;
        let variants = cbit_variants(t).into_iter();
        variants.map(move |(s, vectors, form)| {
            cbit_kernel_name(t, s.shape, &s.tag, vectors, form, None)
        })
    };
    KERNEL_TARGETS.iter().flat_map(names).collect()
}

/// The name of a kernel. A masked kernel codes one data vector per pass, so its name carries no count of them.
pub(crate) fn cbit_kernel_name(
    t: &Target,
    sh: Shape,
    tag: &str,
    vectors: i32,
    form: Form,
    model: Option<&Model>,
) -> String {
    let mut tail = match form {
        Form::Masked => format!("cbit{tag}_tail"),
        _ => format!("cbit{tag}_u{vectors}"),
    };
    if let Some(m) = model {
        tail += &format!("_{}", m.short);
    }
    kernel_name(t, sh, &tail)
}

/// The kernel of the shape `s` from its network. A kernel of the search names its model, and a committed one does not.
pub(crate) fn cbit_kernel(
    t: &'static Target,
    s: &CbitShape,
    vectors: i32,
    form: Form,
    net: &CbitNet,
    model: Option<&'static Model>,
) -> Kernel {
    let name = cbit_kernel_name(t, s.shape, &s.tag, vectors, form, model);
    let mut k = Kernel::new(t, name, vectors * t.width);
    k.files = vec![access_file(form == Form::Masked)];
    k.files.extend(t.multiply_files());
    k.body = cbit_body(net, t, vectors);
    k.model = model;
    k.doc = cbit_doc(&k, s, net, form == Form::Masked);
    k
}

/// The comment of the Go declaration of a kernel.
fn cbit_doc(k: &Kernel, s: &CbitShape, net: &CbitNet, masked: bool) -> String {
    let (t, betas) = (k.target, s.beta_text(", "));
    let (levels, unit) = if all_two(&s.betas) {
        let text = "The beta of every output is 2. Each level of an output is one bit of its coefficients.";
        (text.to_string(), "bit")
    } else if s.betas.iter().all(|b| *b == s.betas[0]) {
        let text = format!(
            "The beta of every output is {betas}. Each level of an output is one coordinate of its \
             coefficients in the basis of {betas}."
        );
        (text, "coordinate")
    } else {
        let text = format!(
            "The betas of the {} outputs are {betas}, in output order. Each level of an output is one \
             coordinate of its coefficients in the basis of the beta of that output.",
            s.betas.len()
        );
        (text, "coordinate")
    };
    let (multiplies, step, muls, table_muls) = match t.multiply {
        Multiply::Affine(_) => {
            let step = match (all_two(&s.betas), betas.contains(',')) {
                (true, _) => "an affine transform by 2".to_string(),
                (_, false) => format!("an affine transform by beta {betas}"),
                _ => "an affine transform by the beta of the output".to_string(),
            };
            (t.phrase, step, "affine transforms", "affine transforms")
        }
        _ => {
            let (multiplies, step) = match t.width {
                64 => (
                    "with an add, a mask of the sign bits and a masked XOR",
                    "a vpaddb of the vector with itself, a vpmovb2m of its sign bits into a mask register \
                     and a masked XOR with the reduction",
                ),
                _ => (
                    "with a shift, a mask and an XOR",
                    "a shift for the top bit, a mask of the reduction and an XOR",
                ),
            };
            let table_muls = match t.arm() {
                true => "multiplies by a coefficient",
                false => "pairs of vpshufb lookups",
            };
            (multiplies, step.to_string(), "multiplies by 2", table_muls)
        }
    };
    // The Go file holds the coefficients of a committed kernel in a table.
    let coefs = match k.model {
        None => format!("cbitMatrix{}", s.shape),
        Some(_) => "the default parity rows of the shape".to_string(),
    };
    format!(
        "{} takes {} inputs and produces {} {} of the default encode matrix of the shape. {}One pass of the block \
         loop covers {} bytes, and the kernel multiplies {multiplies}. The coefficients are those of {coefs}. \
         {levels} A level XORs the inputs whose coefficient holds the {unit} of that level. A level's sum goes \
         through {step}. The levels fold into one another by XOR, from the top level down. The network of the shape \
         needs {} {muls} and {} XORs per data vector. A table kernel of the same shape needs {} {table_muls} per \
         data vector. No kernel of the family reads matrix. Every kernel of the package takes matrix, so the glue of \
         a coefficient-bit kernel takes matrix too. {}",
        k.name,
        s.shape.inputs,
        s.shape.outputs,
        if s.shape.outputs == 1 {
            "output"
        } else {
            "outputs"
        },
        masked_text(masked),
        k.bytes,
        net.muls,
        net.xors(),
        s.shape.coefs(),
        left_text(k, masked),
    )
}

/// One operation of a network. Its operands are signals.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum CbitOp {
    Xor2([i32; 2]),
    Xor3([i32; 3]),
    /// The multiply of a signal by a field element.
    Mul(i32, u8),
}

impl CbitOp {
    pub(crate) fn operands(&self) -> &[i32] {
        match self {
            CbitOp::Xor2(ops) => ops,
            CbitOp::Xor3(ops) => ops,
            CbitOp::Mul(op, _) => std::slice::from_ref(op),
        }
    }
}

/// One step of Horner's rule: the multiply of the value one level above, and the value of the level.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct CbitStep {
    pub mul: i32,
    pub value: i32,
}

/// The network of a shape.
pub(crate) struct CbitNet {
    pub inputs: i32,
    /// The parity rows of the default encode matrix.
    pub coef: Vec<Vec<u8>>,
    pub betas: Vec<u8>,
    /// The operations, each behind those whose signals it reads. No operation stands twice.
    pub ops: Vec<CbitOp>,
    signals: HashMap<CbitOp, i32>,
    /// `sums[i][k]` is the signal of the sum of level k of output i, where the builder has one of its own.
    sums: Vec<[i32; 8]>,
    /// `steps[i][k]` is the step of level k of output i.
    pub steps: Vec<[CbitStep; 8]>,
    /// The operations that an output reaches, and their counts.
    pub live: Vec<bool>,
    pub xor2: usize,
    pub xor3: usize,
    pub muls: usize,
}

impl CbitNet {
    /// A network without operations for the default matrix of a shape.
    pub(crate) fn new(s: &CbitShape) -> Result<CbitNet, String> {
        let outputs = s.shape.outputs as usize;
        let none = CbitStep {
            mul: ZERO,
            value: ZERO,
        };
        Ok(CbitNet {
            inputs: s.shape.inputs,
            coef: gf_encode_matrix(s.shape.inputs, s.shape.outputs)?,
            betas: s.betas.clone(),
            ops: Vec::new(),
            signals: HashMap::new(),
            sums: vec![[ZERO; 8]; outputs],
            steps: vec![[none; 8]; outputs],
            live: Vec::new(),
            xor2: 0,
            xor3: 0,
            muls: 0,
        })
    }

    /// The signal of an operation, which joins the network when it is new.
    fn signal_of(&mut self, op: CbitOp) -> i32 {
        *self.signals.entry(op).or_insert_with(|| {
            self.ops.push(op);
            self.inputs + self.ops.len() as i32 - 1
        })
    }

    /// The signal of the XOR of at most three signals. Zeros and pairs of equal signals drop out.
    pub(crate) fn xor(&mut self, signals: &[i32]) -> i32 {
        let mut left: Vec<i32> = Vec::new();
        for &s in signals.iter().filter(|s| **s != ZERO) {
            match left.iter().position(|l| *l == s) {
                Some(at) => drop(left.remove(at)),
                None => left.push(s),
            }
        }
        left.sort_unstable();
        match left[..] {
            [] => ZERO,
            [a] => a,
            [a, b] => self.signal_of(CbitOp::Xor2([a, b])),
            [a, b, c] => self.signal_of(CbitOp::Xor3([a, b, c])),
            _ => panic!("an XOR of {} signals", left.len()),
        }
    }

    /// The signal of a signal multiplied by a field element.
    pub(crate) fn mul(&mut self, signal: i32, by: u8) -> i32 {
        match signal {
            ZERO => ZERO,
            _ => self.signal_of(CbitOp::Mul(signal, by)),
        }
    }

    /// Fills in the steps, from the top level down. `step` answers the step of an output and a level.
    pub(crate) fn fold(
        &mut self,
        mut step: impl FnMut(&mut CbitNet, usize, usize) -> Result<CbitStep, String>,
    ) -> Result<(), String> {
        for k in (0..8).rev() {
            for i in 0..self.steps.len() {
                self.steps[i][k] = step(self, i, k)?;
            }
        }
        self.count_live();
        Ok(())
    }

    /// The signals of the outputs.
    pub(crate) fn outputs(&self) -> impl Iterator<Item = i32> + '_ {
        self.steps.iter().map(|s| s[0].value)
    }

    /// Marks and counts the operations that an output reaches. A kernel holds no other operation.
    fn count_live(&mut self) {
        self.live = vec![false; self.ops.len()];
        let mut reached: Vec<i32> = self.outputs().collect();
        while let Some(signal) = reached.pop() {
            let at = (signal - self.inputs) as usize;
            if signal >= self.inputs && !std::mem::replace(&mut self.live[at], true) {
                reached.extend(self.ops[at].operands());
            }
        }
        let live = |kind: fn(&CbitOp) -> bool| {
            let ops = self.ops.iter().zip(&self.live);
            ops.filter(|(op, live)| **live && kind(op)).count()
        };
        self.xor2 = live(|op| matches!(op, CbitOp::Xor2(_)));
        self.xor3 = live(|op| matches!(op, CbitOp::Xor3(_)));
        self.muls = live(|op| matches!(op, CbitOp::Mul(..)));
    }

    pub(crate) fn xors(&self) -> usize {
        self.xor2 + self.xor3
    }

    /// The instructions per data vector, on a target of the kind of the network.
    pub(crate) fn cost(&self) -> usize {
        self.xors() + self.muls
    }

    /// Fails when the network does not compute the matrix of its shape.
    ///
    /// Every operation is linear over GF(2), so a network is a linear map of the input bits. Two linear maps are
    /// equal when they agree on every single bit, and the check runs all of them.
    pub(crate) fn check(&self) -> Result<(), String> {
        for bit in 0..64 * self.inputs as usize {
            let mut words = vec![0u64; self.inputs as usize];
            words[bit / 64] = 1 << (bit % 64);
            let mut values = words.clone();
            for op in &self.ops {
                values.push(match op {
                    CbitOp::Mul(a, by) => naive_word(&[*by], &[values[*a as usize]]),
                    op => op
                        .operands()
                        .iter()
                        .fold(0, |sum, s| sum ^ values[*s as usize]),
                });
            }
            for (i, signal) in self.outputs().enumerate() {
                let got = if signal == ZERO {
                    0
                } else {
                    values[signal as usize]
                };
                if got != naive_word(&self.coef[i], &words) {
                    return Err(format!("output {i} is wrong for bit {bit} of the inputs"));
                }
            }
        }
        Ok(())
    }
}

/// The network that the greedy builder makes for a shape. It builds each distinct sum once and shares the pairs of
/// signals that several sums hold. Two outputs share a step where the beta and all levels above agree.
pub(crate) fn greedy_net(s: &CbitShape) -> Result<CbitNet, String> {
    let mut n = CbitNet::new(s)?;
    // The distinct sums, and the number of the sum of every output and level.
    let mut sums: Vec<Vec<i32>> = Vec::new();
    let mut number = vec![[None; 8]; s.betas.len()];
    for (i, numbers) in number.iter_mut().enumerate() {
        let coords = cbit_coords(s.betas[i])?;
        for (k, number) in numbers.iter_mut().enumerate() {
            let bit = |j: &i32| coords[n.coef[i][*j as usize] as usize] >> k & 1 != 0;
            let sum: Vec<i32> = (0..n.inputs).filter(bit).collect();
            if !sum.is_empty() {
                let at = sums.iter().position(|held| *held == sum);
                *number = at.or(Some(sums.len()));
                if at.is_none() {
                    sums.push(sum);
                }
            }
        }
    }
    share_pairs(&mut n, &mut sums);
    let mut signals = Vec::new();
    for sum in &sums {
        signals.push(sum[1..].iter().fold(sum[0], |a, b| n.xor(&[a, *b])));
    }
    for (sum, number) in n.sums.iter_mut().zip(&number) {
        *sum = number.map(|n| n.map_or(ZERO, |at| signals[at]));
    }
    n.fold(|n, i, k| {
        let sum = n.sums[i][k];
        if k == 7 {
            // The top level has no multiply. Input 0 in its place makes the kernel load that input first, which is
            // the order that the committed kernels run in.
            return Ok(CbitStep { mul: 0, value: sum });
        }
        let mul = n.mul(n.steps[i][k + 1].value, n.betas[i]);
        Ok(CbitStep {
            mul,
            value: n.xor(&[mul, sum]),
        })
    })?;
    Ok(n)
}

/// Paar's greedy elimination: while at least two sums hold the same pair of signals, the pair becomes a signal of its
/// own. The most common pair goes first, and the least of a tie.
fn share_pairs(n: &mut CbitNet, sums: &mut [Vec<i32>]) {
    loop {
        let mut count: HashMap<(i32, i32), i32> = HashMap::new();
        for sum in sums.iter() {
            for (at, a) in sum.iter().enumerate() {
                for b in &sum[at + 1..] {
                    *count.entry((*a, *b)).or_default() += 1;
                }
            }
        }
        let best = count.into_iter().filter(|(_, c)| *c >= 2);
        let Some(((a, b), _)) = best.min_by_key(|(pair, c)| (-c, *pair)) else {
            return;
        };
        let pair = n.xor(&[a, b]);
        for sum in sums.iter_mut().filter(|s| s.contains(&a) && s.contains(&b)) {
            sum.retain(|s| *s != a && *s != b);
            // A sum that already held the pair as a signal holds it twice now, which is zero.
            match sum.iter().position(|s| *s == pair) {
                Some(at) => drop(sum.remove(at)),
                None => sum.push(pair),
            }
            sum.sort_unstable();
        }
    }
}

/// The beta with the cheapest greedy network, and the least of those that cost the same.
pub(crate) fn cheapest_beta(shape: Shape) -> Option<u8> {
    let cost = |b| Some((greedy_net(&CbitShape::tagged(shape, b)).ok()?.cost(), b));
    (2..=255).filter_map(cost).min().map(|(_, b)| b)
}

/// The MLIR of a kernel: the block loop of the table body with the network in place of the multiplies by a matrix.
fn cbit_body(n: &CbitNet, t: &Target, vectors: i32) -> String {
    let outputs = n.coef.len();
    let mut lines = vec!["  %pass = arith.constant #pass".to_string()];
    for c in 0..n.inputs.max(outputs as i32).max(2) {
        lines.push(format!("  %c{c} = arith.constant {c} : index"));
    }
    // The bit matrix of a beta fills every word of a register, as @coef of gfni.mlir fills it for a coefficient.
    for (i, b) in n.betas.iter().enumerate() {
        if t.affine() && !n.betas[..i].contains(b) {
            lines.push(format!(
                "  %w{b} = arith.constant {:#018x} : i64",
                gf_affine(*b)
            ));
            lines.push(format!("  %b{b} = vector.broadcast %w{b} : i64 to !words"));
            lines.push(format!("  %m{b} = vector.bitcast %b{b} : !words to !vec"));
        }
    }
    for (list, count) in [("in", n.inputs as usize), ("out", outputs)] {
        for j in 0..count {
            let shard = format!("%{list}{j}");
            lines.push(format!(
                "  {shard}h = func.call @slice(%{list}, %c{j}) : (!p, index) -> !p"
            ));
            lines.push(format!(
                "  {shard} = func.call @at({shard}h, %start) : (!p, index) -> !p"
            ));
        }
    }
    lines.push("  %blocks = func.call @blocks(%n, %pass) : (index, index) -> index".into());
    lines.push("  scf.for %b = %c0 to %blocks step %c1 {".into());
    lines.push("    %o0 = arith.muli %b, %pass : index".into());
    for vector in 0..vectors {
        if vector > 0 {
            let offset = vector * t.width;
            lines.push(format!("    %d{vector} = arith.constant {offset} : index"));
            lines.push(format!(
                "    %o{vector} = arith.addi %o0, %d{vector} : index"
            ));
        }
        let mut e = Emitter {
            net: n,
            affine: t.affine(),
            vector,
            done: vec![false; n.inputs as usize + n.ops.len()],
            lines: &mut lines,
        };
        for k in (0..8).rev() {
            for sum in &n.sums {
                e.emit(sum[k]);
            }
            for step in &n.steps {
                e.emit(step[k].mul);
                e.emit(step[k].value);
            }
        }
        for (i, signal) in n.outputs().enumerate() {
            lines.push(format!(
                "    func.call @store(%out{i}, %o{vector}, %v{vector}_{signal}, %n) : (!p, index, !vec, index) -> ()"
            ));
        }
    }
    format!(
        "func.func @kernel(%matrix: !p, %in: !p, %out: !p, %start: index, %n: index) {{\n{}\n  }}\n  \
         func.return\n}}\n",
        lines.join("\n")
    )
}

/// Writes the network for data vector `vector` of a pass. Signal s becomes the value `%v<vector>_<s>`.
struct Emitter<'a> {
    net: &'a CbitNet,
    affine: bool,
    vector: i32,
    done: Vec<bool>,
    lines: &'a mut Vec<String>,
}

impl Emitter<'_> {
    /// Writes the lines that compute a signal, unless they stand there already.
    fn emit(&mut self, signal: i32) {
        if signal == ZERO || std::mem::replace(&mut self.done[signal as usize], true) {
            return;
        }
        let u = self.vector;
        let v = |s: i32| format!("%v{u}_{s}");
        let to = v(signal);
        let text = if signal < self.net.inputs {
            format!("{to} = func.call @load(%in{signal}, %o{u}, %n) : (!p, index, index) -> !vec")
        } else {
            let op = self.net.ops[(signal - self.net.inputs) as usize];
            op.operands().iter().for_each(|s| self.emit(*s));
            match op {
                CbitOp::Xor2([a, b]) => format!("{to} = arith.xori {}, {} : !vec", v(a), v(b)),
                // LLVM folds the two XORs into one ternary XOR.
                CbitOp::Xor3([a, b, c]) => format!(
                    "{to}x = arith.xori {}, {} : !vec\n    {to} = arith.xori {to}x, {} : !vec",
                    v(a),
                    v(b),
                    v(c)
                ),
                CbitOp::Mul(a, b) if self.affine => {
                    format!(
                        "{to} = func.call @mul({}, %m{b}) : (!vec, !vec) -> !vec",
                        v(a)
                    )
                }
                CbitOp::Mul(a, _) => format!("{to} = func.call @mul2({}) : (!vec) -> !vec", v(a)),
            }
        };
        self.lines.push(format!("    {text}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A target without GFNI multiplies only by 2. Elsewhere the greedy builder must find no cheaper beta. The scan
    /// gives every output the same beta, so a shape with several betas must cost no more than the best of the scan.
    #[test]
    fn a_beta_is_a_cheapest_one() {
        for t in KERNEL_TARGETS {
            for (s, ..) in cbit_variants(t) {
                if !t.affine() {
                    assert!(all_two(&s.betas), "{} {}", t.name, s.shape);
                } else if !all_two(&s.betas) {
                    let best = CbitShape::tagged(s.shape, cheapest_beta(s.shape).unwrap());
                    let cost = |s| greedy_net(s).unwrap().cost();
                    assert!(cost(&s) <= cost(&best), "{} {}", t.name, s.shape);
                }
            }
        }
    }

    /// The counts that docs/kernels.md gives.
    #[test]
    fn the_greedy_networks_have_the_documented_costs() {
        for (sh, beta, xors, muls) in [
            (shape(14, 2), 3, 28, 3),
            (shape(14, 2), 2, 31, 3),
            (shape(12, 4), 2, 66, 20),
        ] {
            let n = greedy_net(&CbitShape::tagged(sh, beta)).unwrap();
            assert_eq!((n.xors(), n.muls), (xors, muls), "{sh} with beta {beta}");
        }
        let n = greedy_net(&CbitShape::tagged(shape(13, 3), 2)).unwrap();
        assert_eq!(n.cost(), 47);
    }

    #[test]
    fn the_greedy_network_of_every_shape_computes_its_matrix() {
        for (s, _) in cbit_shapes() {
            greedy_net(&s).unwrap().check().unwrap();
        }
    }

    #[test]
    fn a_network_with_a_wrong_operation_fails_the_check() {
        let mut n = greedy_net(&CbitShape::tagged(shape(3, 2), 2)).unwrap();
        n.ops[0] = CbitOp::Xor2([0, 0]);
        assert!(n.check().is_err());
    }
}
