//! The search for a smaller XOR network than the one of the greedy builder. docs/nets.md describes it for a reader who
//! does not know the code.
//!
//! The greedy builder of `cbit.rs` first builds the sum of each level and then folds the levels. It cannot share a gate
//! between the two steps. The search builds all Horner values of all outputs as one problem. A value is a set of atoms,
//! and an atom is an input or the multiply of the value one level above. A gate XORs sets, and the search needs a gate
//! for every value.
//!
//! A run adds the gate that shortens the values the most, until every value has a gate. Runs differ because some steps
//! take a gate that is a little worse. The best network then loses a few gates and gets new ones, many times. The seed
//! fixes every choice, so a run can be repeated on any machine.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::cbit::{CbitNet, CbitShape, CbitStep, XorKind, ZERO, cbit_shapes, greedy_net};
use crate::cli::Out;
use crate::gf::{cbit_coords, gf_encode_matrix};
use crate::kernels::Shape;
use crate::netfile::{net_path, net_text, nets_dir, parse_net, read_net};

/// The widest parts of a target that may be operands. More of them would make the search slow.
const OPERANDS: usize = 10;

/// How often a round removes gates and builds them again, and how many at most.
const RUINS: usize = 24;
const RUIN_MAX: usize = 4;

const DEFAULT_SEED: u64 = 20261129;

/// splitmix64.
struct Random(u64);

impl Random {
    /// A value below `n`.
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((u128::from(z ^ z >> 31) * n as u128) >> 64) as usize
    }
}

/// The XOR problem of one shape. An atom is one bit: the inputs first, and then the multiplies.
struct CbitJob {
    inputs: usize,
    betas: Vec<u8>,
    /// `values[i][k]` is the value of output i and level k. An empty set is zero and needs no multiply.
    values: Vec<[u64; 8]>,
    /// The output and the level of the value that atom `inputs + r` multiplies.
    slots: Vec<(usize, usize)>,
    /// The distinct values that need a gate, the smallest first.
    targets: Vec<u64>,
}

impl CbitJob {
    fn new(s: &CbitShape) -> Self {
        let inputs = s.shape.inputs as usize;
        let coef = gf_encode_matrix(s.shape.inputs, s.shape.outputs);
        let mut values = vec![[0; 8]; coef.len()];
        for ((value, row), beta) in values.iter_mut().zip(&coef).zip(&s.betas) {
            let coords = cbit_coords(*beta).expect("the beta of a shape is a basis");
            for (j, c) in row.iter().enumerate() {
                for (k, set) in value.iter_mut().enumerate() {
                    *set |= u64::from(coords[*c as usize] >> k & 1) << j;
                }
            }
        }
        let rows = values.clone();
        // Two equal values with the same beta share a multiply. The first pass finds them, from the top level down. The
        // second pass numbers the atoms.
        let mut seen: Vec<(u64, u8)> = Vec::new();
        for (value, beta) in values.iter_mut().zip(&s.betas) {
            for k in (0..7).rev() {
                if value[k + 1] != 0 {
                    value[k] |= 1 << (inputs + place(&mut seen, (value[k + 1], *beta)));
                }
            }
        }
        let (mut seen, mut slots) = (Vec::new(), Vec::new());
        let mut numbered = rows;
        for i in 0..values.len() {
            for k in (0..8).filter(|k| values[i][*k] != 0) {
                let at = place(&mut seen, (values[i][k], s.betas[i]));
                if at == slots.len() {
                    slots.push((i, k));
                }
                if k > 0 {
                    numbered[i][k - 1] |= 1 << (inputs + at);
                }
            }
        }
        let mut targets: Vec<u64> = numbered.concat();
        targets.retain(|set| set.count_ones() > 1);
        targets.sort_unstable_by_key(|set| (set.count_ones(), *set));
        targets.dedup();
        CbitJob {
            inputs,
            betas: s.betas.clone(),
            values: numbered,
            slots,
            targets,
        }
    }

    /// The network of a run in the form that the generator reads.
    fn net(&self, s: &CbitShape, gates: &[Gate]) -> Result<CbitNet, String> {
        let mut n = CbitNet::new(s);
        n.fold(|n, i, k| {
            let value = self.signal(n, gates, self.values[i][k]);
            let mul = match k {
                7 => ZERO,
                _ => self.multiply(n, gates, i, k + 1),
            };
            Ok(CbitStep { mul, value })
        })?;
        n.check()?;
        Ok(n)
    }

    /// The signal of a set. Asking for the same set twice adds no operation, because the network holds each one once.
    fn signal(&self, n: &mut CbitNet, gates: &[Gate], set: u64) -> i32 {
        let atom = set.trailing_zeros() as usize;
        match set.count_ones() {
            0 => ZERO,
            1 if atom < self.inputs => atom as i32,
            1 => {
                let (i, k) = self.slots[atom - self.inputs];
                self.multiply(n, gates, i, k)
            }
            _ => {
                let gate = gates.iter().find(|g| g.out == set);
                let ops = &gate.expect("a run builds every target").ops;
                let ops: Vec<i32> = ops.iter().map(|op| self.signal(n, gates, *op)).collect();
                n.xor(&ops)
            }
        }
    }

    fn multiply(&self, n: &mut CbitNet, gates: &[Gate], i: usize, k: usize) -> i32 {
        let value = self.signal(n, gates, self.values[i][k]);
        n.mul(value, self.betas[i])
    }
}

/// The index of `item`, which joins the list when it is new.
fn place<T: PartialEq>(list: &mut Vec<T>, item: T) -> usize {
    list.iter()
        .position(|held| *held == item)
        .unwrap_or_else(|| {
            list.push(item);
            list.len() - 1
        })
}

/// One XOR instruction over sets of atoms.
#[derive(Clone)]
struct Gate {
    ops: Vec<u64>,
    out: u64,
}

/// One run of the constructive search.
struct CbitGreedy<'a> {
    j: &'a CbitJob,
    kind: XorKind,
    /// The gates, each behind those that it reads.
    gates: Vec<Gate>,
    /// The sets that exist so far: the atoms and the results of the gates.
    pool: HashSet<u64>,
    /// `subs[t]` holds the sets of the pool that are part of target t, the oldest first.
    subs: Vec<Vec<u64>>,
    /// `pieces[t]` holds the sets of the pool that make up target t, as few as the run knows. One piece means that the
    /// target is built.
    pieces: Vec<Vec<u64>>,
    /// The answers of `widest`. They become invalid when `subs[t]` changes.
    widest: Vec<HashMap<u64, u64>>,
}

impl<'a> CbitGreedy<'a> {
    /// A run that starts with those gates whose operands exist.
    fn new(j: &'a CbitJob, kind: XorKind, gates: &[Gate]) -> Self {
        let atoms: Vec<u64> = (0..j.inputs + j.slots.len()).map(|b| 1 << b).collect();
        let subs = |t: &u64| atoms.iter().copied().filter(|a| t & a != 0).collect();
        let subs: Vec<Vec<u64>> = j.targets.iter().map(subs).collect();
        let mut g = CbitGreedy {
            j,
            kind,
            gates: Vec::new(),
            pool: atoms.into_iter().collect(),
            pieces: subs.clone(),
            widest: vec![HashMap::new(); subs.len()],
            subs,
        };
        for gate in gates {
            if gate.ops.iter().all(|op| g.pool.contains(op)) {
                g.add(gate);
            }
        }
        g
    }

    /// The targets that are not built yet.
    fn open(&self) -> impl Iterator<Item = usize> + use<> {
        let open: Vec<usize> = (0..self.pieces.len())
            .filter(|t| self.pieces[*t].len() > 1)
            .collect();
        open.into_iter()
    }

    /// Covers target `t` with few sets of the pool and `extra`. It takes the widest set that fits, and of two equally
    /// wide ones the older.
    fn cover(&mut self, t: usize, extra: u64) -> Vec<u64> {
        let (mut rest, mut pieces) = (self.j.targets[t], Vec::new());
        while rest != 0 {
            let subs = self.subs[t].iter().rev().filter(|m| *m & rest == **m);
            let mut best = *self.widest[t].entry(rest).or_insert_with(|| {
                let widest = subs.max_by_key(|m| m.count_ones());
                *widest.expect("the pool holds every atom")
            });
            if extra & rest == extra && extra.count_ones() > best.count_ones() {
                best = extra;
            }
            pieces.push(best);
            rest ^= best;
        }
        pieces
    }

    /// Adds a gate, and uses its result where that shortens a target.
    fn add(&mut self, gate: &Gate) {
        if !self.pool.insert(gate.out) {
            return;
        }
        self.gates.push(gate.clone());
        for t in 0..self.pieces.len() {
            if self.j.targets[t] & gate.out != gate.out {
                continue;
            }
            self.subs[t].push(gate.out);
            self.widest[t].clear();
            let pieces = self.cover(t, 0);
            if pieces.len() < self.pieces[t].len() {
                self.pieces[t] = pieces;
            }
        }
    }

    /// How many pieces the targets lose with a new set.
    fn gain(&mut self, set: u64) -> usize {
        let mut gain = 0;
        for t in self.open() {
            if self.j.targets[t] & set == set {
                gain += self.pieces[t]
                    .len()
                    .saturating_sub(self.cover(t, set).len());
            }
        }
        gain
    }

    /// The gates worth trying. Their operands are pieces of an open target or its widest parts. All pairs would be too
    /// many.
    fn candidates(&self) -> Vec<Gate> {
        let (mut seen, mut all) = (HashSet::new(), Vec::new());
        let mut push = |ops: &[u64]| {
            let out = ops.iter().fold(0, |sum, op| sum ^ op);
            if out != 0 && seen.insert(out) {
                let ops = ops.to_vec();
                all.push(Gate { ops, out });
            }
        };
        for t in self.open() {
            let mut wide = self.subs[t].clone();
            wide.sort_by_key(|m| Reverse(m.count_ones()));
            wide.truncate(OPERANDS);
            let mut from = self.subs[t].clone();
            from.retain(|m| wide.contains(m) || self.pieces[t].contains(m));
            for (i, a) in from.iter().enumerate() {
                for b in &from[i + 1..] {
                    push(&[*a, *b]);
                }
            }
            if self.kind == XorKind::Binary {
                continue;
            }
            for (i, a) in from.iter().enumerate() {
                for (k, b) in from.iter().enumerate().skip(i + 1) {
                    for c in &from[k + 1..] {
                        push(&[*a, *b, *c]);
                    }
                }
            }
        }
        all
    }

    /// Adds gates until all targets are built, and returns those that the targets need.
    ///
    /// Each step takes the gate with the most gain. With `mix`, one step in four takes a gate that gains one piece
    /// less. When no gate gains anything, the step joins the two widest pieces of the longest target.
    fn run(mut self, mix: bool, rnd: &mut Random) -> Vec<Gate> {
        while self.open().next().is_some() {
            let gates = self.candidates();
            let gains: Vec<usize> = gates.iter().map(|g| self.gain(g.out)).collect();
            let best = gains.iter().copied().max().unwrap_or(0);
            if best == 0 {
                self.join_widest();
                continue;
            }
            let of = |gain| (0..gates.len()).filter(|at| gains[*at] == gain).collect();
            let mut top: Vec<usize> = of(best);
            if mix && rnd.below(4) == 0 {
                let second: Vec<usize> = of(best - 1);
                if !second.is_empty() {
                    top = second;
                }
            }
            self.add(&gates[top[rnd.below(top.len())]]);
        }
        let mut need: HashSet<u64> = self.j.targets.iter().copied().collect();
        for gate in self.gates.iter().rev() {
            if need.contains(&gate.out) {
                need.extend(&gate.ops);
            }
        }
        self.gates.retain(|gate| need.contains(&gate.out));
        self.gates
    }

    fn join_widest(&mut self) {
        let longest = (0..self.pieces.len())
            .rev()
            .max_by_key(|t| self.pieces[*t].len());
        let t = longest.expect("a target is open");
        let mut ops = self.subs[t].clone();
        ops.retain(|m| self.pieces[t].contains(m));
        ops.sort_by_key(|m| Reverse(m.count_ones()));
        ops.truncate(2);
        let out = ops[0] ^ ops[1];
        self.pieces[t].retain(|m| !ops.contains(m));
        self.pieces[t].push(out);
        self.add(&Gate { ops, out });
    }
}

/// Runs the search `rounds` times. After each run, it removes a few gates and builds them again, many times.
fn search_net(s: &CbitShape, kind: XorKind, rounds: u32, seed: u64) -> Result<CbitNet, String> {
    let j = CbitJob::new(s);
    let mut rnd = Random(seed);
    let mut best: Option<Vec<Gate>> = None;
    for round in 0..rounds {
        let mut gates = CbitGreedy::new(&j, kind, &[]).run(round > 0, &mut rnd);
        for _ in 0..RUINS {
            let count = (1 + rnd.below(RUIN_MAX)).min(gates.len());
            let gone: Vec<usize> = (0..count).map(|_| rnd.below(gates.len())).collect();
            let mut left = gates.clone();
            let mut at = 0..;
            left.retain(|_| !gone.contains(&at.next().expect("a range without end")));
            let rebuilt = CbitGreedy::new(&j, kind, &left).run(true, &mut rnd);
            if rebuilt.len() < gates.len() {
                gates = rebuilt;
            }
        }
        if best.as_ref().is_none_or(|b| gates.len() < b.len()) {
            best = Some(gates);
        }
    }
    j.net(s, &best.ok_or("a search takes a round")?)
}

/// The shapes with these names, or all without a name. In `14x2/2`, the 2 is the beta, because two networks can have
/// the same counts.
fn shapes_named(names: &[String]) -> Result<Vec<(CbitShape, XorKind)>, String> {
    let all = cbit_shapes();
    if names.is_empty() {
        return Ok(all);
    }
    let mut out = Vec::new();
    for name in names {
        let (counts, beta) = match name.split_once('/') {
            Some((counts, beta)) => (counts, Some(beta)),
            None => (name.as_str(), None),
        };
        let shape =
            Shape::parse(counts).ok_or_else(|| format!("{name:?} is no shape such as 12x4"))?;
        let mut hits = all.clone();
        hits.retain(|(s, _)| s.shape == shape && beta.is_none_or(|b| s.beta_text(".") == b));
        let first = hits
            .first()
            .ok_or_else(|| format!("no kernel has the shape {name}"))?;
        if hits.iter().any(|(s, _)| s.betas != first.0.betas) {
            let beta = first.0.beta_text(".");
            return Err(format!(
                "{name} is several shapes: name the beta, as {counts}/{beta}"
            ));
        }
        out.extend(hits);
    }
    Ok(out)
}

/// The search for the network of a shape.
#[derive(clap::Args)]
pub(crate) struct SearchNetCmd {
    /// The shapes, such as 12x4/145 with the beta behind the slash [default: every shape]
    #[arg(long, value_name = "LIST", value_delimiter = ',')]
    pub shape: Vec<String>,
    /// The kind of network, also one that no target of the shape has [default: those that a target has]
    #[arg(long)]
    pub xor: Option<XorKind>,
    /// The starts of the greedy search per shape
    #[arg(long, default_value_t = 200, value_parser = clap::value_parser!(u32).range(1..))]
    pub rounds: u32,
    /// The seed that fixes every choice
    #[arg(long, default_value_t = DEFAULT_SEED)]
    pub seed: u64,
    /// Write the file even when its network is no cheaper
    #[arg(long)]
    pub force: bool,
    /// The directory of the files. A test names its own.
    #[arg(skip = nets_dir())]
    pub nets: PathBuf,
}

impl SearchNetCmd {
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let mut jobs = Vec::new();
        for (s, kind) in shapes_named(&self.shape)? {
            let job = (s, self.xor.unwrap_or(kind));
            if !jobs.contains(&job) {
                jobs.push(job);
            }
        }
        jobs.iter()
            .try_for_each(|(s, kind)| self.search_one(x, s, *kind))
    }

    /// Searches one shape. It writes the file only when the new network costs less than the old one, which is that of
    /// the file or else that of the greedy builder. A shorter search or another seed therefore never makes a file
    /// worse.
    fn search_one(&self, x: &Out, s: &CbitShape, kind: XorKind) -> Result<(), String> {
        let path = net_path(&self.nets, s, kind);
        let net = search_net(s, kind, self.rounds, self.seed)?;
        let held = match read_net(&path, s, kind) {
            Err(e) if self.force => {
                x.plain(&e);
                None
            }
            held => held?,
        };
        let (bound, from) = match &held {
            Some(held) => (held.cost(), "the file"),
            None => (greedy_net(s)?.cost(), "the greedy builder"),
        };
        let counts = format!(
            "{}: {} XORs and {} multiplies, against {bound} operations of {from}",
            path.display(),
            net.xors(),
            net.muls
        );
        if net.cost() >= bound && !self.force {
            x.plain(&format!("kept   {counts}"));
            return Ok(());
        }
        // Reading the text back runs every check of the lowering before the file is written.
        let text = net_text(s, kind, &net);
        parse_net(&text, s, kind)?;
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        x.step(&format!("wrote {counts}"));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(name: &str, kind: XorKind) -> CbitShape {
        let shapes = shapes_named(&[name.to_string()]).unwrap();
        let mut hits = shapes.into_iter().filter(|(_, k)| *k == kind);
        hits.next().expect("a shape with this kind of network").0
    }

    #[test]
    fn a_name_picks_one_shape_with_all_of_its_kinds() {
        assert_eq!(shapes_named(&[]).unwrap().len(), cbit_shapes().len());
        let kinds: Vec<XorKind> = shapes_named(&["14x2/2".into()])
            .unwrap()
            .into_iter()
            .map(|(_, kind)| kind)
            .collect();
        assert_eq!(kinds, [XorKind::Ternary, XorKind::Binary]);
        for name in ["99x99", "14x2", "14x2/0", "14x2/x", "14"] {
            assert!(shapes_named(&[name.into()]).is_err(), "{name}");
        }
    }

    /// The committed files hold these networks.
    #[test]
    fn the_search_finds_the_committed_networks() {
        for (name, kind, xors) in [
            ("14x2/2", XorKind::Ternary, 15),
            ("14x2/2", XorKind::Binary, 27),
            ("12x4/145", XorKind::Ternary, 39),
        ] {
            let s = named(name, kind);
            let n = search_net(&s, kind, 200, DEFAULT_SEED).unwrap();
            assert!(n.cost() < greedy_net(&s).unwrap().cost(), "{name}");
            assert_eq!(n.xors(), xors, "{name}");
            let file = read_net(&net_path(&nets_dir(), &s, kind), &s, kind);
            assert_eq!(n.cost(), file.unwrap().unwrap().cost(), "{name}");
        }
    }

    #[test]
    fn one_seed_writes_the_same_network_twice() {
        let s = named("14x2/2", XorKind::Ternary);
        let text = || {
            let n = search_net(&s, XorKind::Ternary, 20, DEFAULT_SEED).unwrap();
            net_text(&s, XorKind::Ternary, &n)
        };
        assert_eq!(text(), text());
    }

    /// A search of one round finds a network that beats the greedy one and not the committed one.
    #[test]
    fn a_file_is_kept_against_a_dearer_network() {
        let kind = XorKind::Ternary;
        let s = named("12x4/145", kind);
        let dir = crate::work::RunDir::of_test("search-net");
        let path = net_path(&dir, &s, kind);
        std::fs::copy(net_path(&nets_dir(), &s, kind), &path).unwrap();
        let committed = std::fs::read_to_string(&path).unwrap();
        let mut cmd = SearchNetCmd {
            shape: vec!["12x4/145".into()],
            xor: Some(kind),
            rounds: 1,
            seed: DEFAULT_SEED,
            force: false,
            nets: dir.to_path_buf(),
        };
        let x = Out::new(clap::ColorChoice::Never);
        cmd.run(&x).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), committed);
        cmd.force = true;
        cmd.run(&x).unwrap();
        assert_ne!(std::fs::read_to_string(&path).unwrap(), committed);
        assert!(read_net(&path, &s, kind).unwrap().is_some());
    }
}
