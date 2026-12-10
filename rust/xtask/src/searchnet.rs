//! The search for the XOR network of a shape of the coefficient-bit family.
//!
//! The greedy pass of `cbit.rs` builds the XOR sum of every coefficient row on its own and only then
//! folds the levels of an output together, so a gate that two levels would share is built twice. The
//! search here asks one question instead: what does it cost to write down every Horner value of the
//! shape at once. The value of output i and level k is the XOR sum of the inputs whose coefficient in
//! that output holds coordinate bit k, together with the multiply by the beta of the value one level
//! above, so every value is a set of atoms, an atom being an input register or one of those
//! multiplies. Two values that ask for the same set of atoms share the gates that build them, whatever
//! level or output they belong to, which is what the search exploits: it adds one gate at a time,
//! always the gate that shortens the sums of the values the most, until every value stands as one atom
//! or one gate.
//!
//! The multiplies of the Horner rule enter the same set of atoms: the values that a pair of outputs
//! reaches together are the same value, so the multiply under them is one instruction for both, and
//! the union-find of [`CbitJob::new`] is what finds those pairs.
//!
//! The greedy is run many times over with the random source of the seed, once in a while taking the
//! gate of the tier below the best so that the runs differ, and the best network of a round is
//! destroyed and rebuilt a number of times to look for a cheaper one. The seed decides every choice,
//! so the same seed writes the same network on every machine. [`GoRand`] is the random source of the
//! Go tool, which is what makes one seed write one file in both tools.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::cbit::{
    build_cbit_net, CbitGroup, CbitNet, CbitShape, CbitXor, CBIT_SHAPES, ZERO_SIGNAL,
};
use crate::cli::Out;
use crate::gf::cbit_coords;
use crate::lower::Paths;
use crate::netfile::{
    cbit_net_file_name, cbit_net_of_text, cbit_net_path, cbit_net_text, check_cbit_net,
    parse_shape_name,
};

/// `CBIT_SRC_LIM` is the greatest count of values of one sum the search takes as operands of a gate,
/// and `CBIT_RUIN_ROUNDS` and `CBIT_RUIN_MAX` are the settings of the destruction that looks for a
/// cheaper network around the best network of a round.
const CBIT_SRC_LIM: usize = 10;
const CBIT_RUIN_ROUNDS: usize = 24;
const CBIT_RUIN_MAX: usize = 4;

/// The count of starts of the greedy that a run of the search takes per shape.
pub(crate) const DEFAULT_ROUNDS: i64 = 200;

/// The seed a run of the search takes when the command line names none.
pub(crate) const DEFAULT_SEED: i64 = 20261129;

/// The random source of the search: the 128-bit permuted congruential generator that the Go tool uses,
/// seeded the same way. A seed fixes every choice the search makes, so one seed writes one network on
/// every machine and in both tools.
pub(crate) struct GoRand {
    hi: u64,
    lo: u64,
}

impl GoRand {
    /// The source of a search run. The two mixtures of the seed are the ones the Go tool seeds the
    /// generator with.
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            hi: seed ^ 0x9e37_79b9_7f4a_7c15,
            lo: seed.wrapping_mul(0xff51_afd7_ed55_8ccd),
        }
    }

    /// The next 64 bits of the source: the state is advanced by a multiply-add, and the value is the
    /// double xorshift multiply of the new state.
    fn uint64(&mut self) -> u64 {
        const MUL_HI: u64 = 2_549_297_995_355_413_924;
        const MUL_LO: u64 = 4_865_540_595_714_422_341;
        const INC_HI: u64 = 6_364_136_223_846_793_005;
        const INC_LO: u64 = 1_442_695_040_888_963_407;
        const CHEAP_MUL: u64 = 0xda94_2042_e4dd_58b5;
        let wide = (self.lo as u128) * (MUL_LO as u128);
        let mut hi = (wide >> 64) as u64;
        let mut lo = wide as u64;
        hi = hi
            .wrapping_add(self.hi.wrapping_mul(MUL_LO))
            .wrapping_add(self.lo.wrapping_mul(MUL_HI));
        let (sum, carry) = lo.overflowing_add(INC_LO);
        lo = sum;
        hi = hi.wrapping_add(INC_HI).wrapping_add(carry as u64);
        self.hi = hi;
        self.lo = lo;
        let mut x = hi;
        x ^= x >> 32;
        x = x.wrapping_mul(CHEAP_MUL);
        x ^= x >> 48;
        x.wrapping_mul(lo | 1)
    }

    /// A value in the half-open interval `[0, n)`, taken the way the Go tool takes one: the wide
    /// multiply of a draw by `n`, with the values of the low half that would bias the result drawn
    /// again. A power of two is a mask, which is one draw too.
    fn intn(&mut self, n: usize) -> usize {
        let n = n as u64;
        assert!(n > 0, "intn takes a count above zero");
        if n & (n - 1) == 0 {
            return (self.uint64() & (n - 1)) as usize;
        }
        let wide = (self.uint64() as u128) * (n as u128);
        let mut hi = (wide >> 64) as u64;
        let mut lo = wide as u64;
        if lo < n {
            let thresh = n.wrapping_neg() % n;
            while lo < thresh {
                let wide = (self.uint64() as u128) * (n as u128);
                hi = (wide >> 64) as u64;
                lo = wide as u64;
            }
        }
        hi as usize
    }

    /// A value in the half-open interval `[0, 1)`: the Go tool takes one by shifting a draw left and
    /// back, which keeps its 53 least significant bits, and divides them by 2^53.
    fn float64(&mut self) -> f64 {
        let x = self.uint64() << 11 >> 11;
        x as f64 / (1u64 << 53) as f64
    }
}

/// The joint XOR problem of one shape: the Horner value of every output and level as a set of atoms,
/// where an atom is an input register or the multiply by the beta of a Horner value.
pub(crate) struct CbitJob {
    inputs: usize,
    outputs: usize,
    coef: Vec<Vec<u8>>,
    beta: Vec<u8>,

    /// `mask[i][k]` is the set of atoms the Horner value of output i and level k is the XOR of, and
    /// `live[i][k]` says whether that value is worth a multiply at all. `rep[i][k]` numbers the
    /// multiply that two slots ask for as one atom, and `owner[r]` is the first slot of atom r.
    mask: Vec<[u64; 8]>,
    live: Vec<[bool; 8]>,
    rep: Vec<[i32; 8]>,
    owner: Vec<i32>,

    /// `cid[i*8+k]` is the atom the multiply of the value of output i and level k is in, or -1 for a
    /// value no output multiplies.
    cid: Vec<i32>,

    /// `targets` are the distinct values that need at least one gate, and `vals` is the pool of atoms a
    /// network builds on: one bit each, the inputs first, then one per multiply.
    targets: Vec<u64>,
    vals: Vec<u64>,
    val_of: HashSet<u64>,
}

/// The union-find of the multiply slots of a job.
struct CbitUF {
    p: Vec<usize>,
}

impl CbitUF {
    fn new(n: usize) -> Self {
        Self {
            p: (0..n).collect(),
        }
    }

    fn find(&mut self, x: usize) -> usize {
        let mut x = x;
        while self.p[x] != x {
            let g = self.p[self.p[x]];
            self.p[x] = g;
            x = g;
        }
        x
    }

    /// Joins two slots and reports whether the join changed anything. The smaller root survives, so
    /// that the classes do not depend on the order of the joins.
    fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        if ra < rb {
            self.p[rb] = ra;
        } else {
            self.p[ra] = rb;
        }
        true
    }
}

impl CbitJob {
    /// The joint problem of the coefficients and the betas of a shape.
    fn new(coef: Vec<Vec<u8>>, betas: Vec<u8>) -> Self {
        let outputs = coef.len();
        let inputs = coef.first().map_or(0, |row| row.len());
        let mut j = CbitJob {
            inputs,
            outputs,
            coef,
            beta: betas,
            mask: vec![[0; 8]; outputs],
            live: vec![[false; 8]; outputs],
            rep: vec![[-1; 8]; outputs],
            owner: Vec::new(),
            cid: Vec::new(),
            targets: Vec::new(),
            vals: Vec::new(),
            val_of: HashSet::new(),
        };
        // The rows of the outputs: the inputs whose coefficient holds the coordinate bit of the level.
        let mut row: Vec<[u64; 8]> = vec![[0; 8]; outputs];
        for i in 0..outputs {
            let coord = cbit_coords(j.beta[i]).expect("the beta of a shape is a basis");
            for (k, set) in row[i].iter_mut().enumerate() {
                let mut bits = 0u64;
                for input in 0..inputs {
                    if coord[j.coef[i][input] as usize] & (1 << k) != 0 {
                        bits |= 1u64 << input;
                    }
                }
                *set = bits;
            }
        }

        // The value of a level is its row plus the multiply of the value one level above, and the
        // multiply of two slots is the same work when both the value and the constant agree. Which
        // slots agree depends on the values, which depends on which slots agree, so both are settled
        // together.
        let mut set = CbitUF::new(outputs * 8);
        loop {
            j.masks_with(&row, &mut |slot| set.find(slot));
            if !j.unify(&mut set) {
                break;
            }
        }
        j.masks_with(&row, &mut |slot| set.find(slot));

        // Whether a value is worth a multiply stands on its rows alone and not on the numbering of the
        // atoms, so the live slots are settled first and only the classes that hold one get a number.
        // The values that need no multiply are left unnumbered: no atom is wasted on them, and no atom
        // of the pool stands for nothing.
        let mut live_slot = vec![false; outputs * 8];
        for slot in 0..outputs * 8 {
            live_slot[slot] = j.mask[slot / 8][slot % 8] != 0;
        }
        j.cid = vec![-1; outputs * 8];
        let mut owner: Vec<i32> = Vec::new();
        let mut cls: HashMap<usize, usize> = HashMap::new();
        for slot in 0..outputs * 8 {
            if !live_slot[slot] {
                continue;
            }
            let r = set.find(slot);
            let c = match cls.get(&r) {
                Some(&c) => c,
                None => {
                    let c = owner.len();
                    cls.insert(r, c);
                    owner.push(-1);
                    c
                }
            };
            j.cid[slot] = c as i32;
            if owner[c] < 0 {
                owner[c] = slot as i32;
            }
        }
        // The class of a slot is the atom it multiplies into, which is the position of that multiply in
        // the pool of the job. Only a value another value multiplies has one, so a slot that feeds one
        // without having one itself is an error.
        let cid = j.cid.clone();
        j.masks_with(&row, &mut |slot| {
            let c = cid[slot];
            assert!(
                c >= 0,
                "the multiply of a value no output reads feeds a value one reads"
            );
            c as usize
        });
        let n_owner = owner.len();
        for i in 0..outputs {
            for k in 0..8 {
                j.live[i][k] = j.mask[i][k] != 0;
                if j.live[i][k] {
                    j.rep[i][k] = j.cid[i * 8 + k];
                }
            }
        }
        j.owner = owner;

        let mut seen: HashSet<u64> = HashSet::new();
        for i in 0..outputs {
            for k in 0..8 {
                let m = j.mask[i][k];
                if m == 0 || m.count_ones() < 2 || seen.contains(&m) {
                    continue;
                }
                seen.insert(m);
                j.targets.push(m);
            }
        }
        j.targets.sort_unstable_by_key(|&m| (m.count_ones(), m));

        // The pool of atoms: the input registers, then the multiply of every class, which are numbered
        // in order, so that the atom of class r is the value at the position inputs+r of the pool.
        for b in 0..inputs {
            j.vals.push(1u64 << b);
        }
        for r in 0..n_owner {
            j.vals.push(1u64 << (inputs + r));
        }
        j.val_of = j.vals.iter().copied().collect();
        j
    }

    /// Computes the atom set of every Horner value from the classes of the multiplies, which `cls`
    /// numbers.
    fn masks_with(&mut self, row: &[[u64; 8]], cls: &mut dyn FnMut(usize) -> usize) {
        for i in 0..self.outputs {
            self.mask[i][7] = row[i][7];
            for k in (0..7).rev() {
                let mut m = row[i][k];
                let up = self.mask[i][k + 1];
                if up != 0 {
                    m |= 1u64 << (self.inputs + cls(i * 8 + k + 1));
                }
                self.mask[i][k] = m;
            }
        }
    }

    /// Joins the multiply slots whose value and constant agree, and reports whether it joined any.
    fn unify(&self, set: &mut CbitUF) -> bool {
        let mut changed = false;
        let n = self.outputs * 8;
        for a in 0..n {
            let (ai, ak) = (a / 8, a % 8);
            if self.mask[ai][ak] == 0 {
                continue;
            }
            for b in (a + 1)..n {
                let (bi, bk) = (b / 8, b % 8);
                if self.mask[bi][bk] != self.mask[ai][ak] || self.beta[ai] != self.beta[bi] {
                    continue;
                }
                if set.union(a, b) {
                    changed = true;
                }
            }
        }
        changed
    }

    /// The output and the level of the first slot that asks for the multiply behind the pool value `r`,
    /// which is the multiply a network writes for that atom.
    fn mul_slot(&self, r: usize) -> Option<(usize, usize)> {
        if r < self.inputs || r - self.inputs >= self.owner.len() || self.owner[r - self.inputs] < 0
        {
            return None;
        }
        let slot = self.owner[r - self.inputs] as usize;
        Some((slot / 8, slot % 8))
    }

    /// The search of the job with the gates it can build already in its pool, skipping the gates whose
    /// operands a ruin took away, which is how a network is rebuilt around the gates that survived.
    fn rebuild(
        &self,
        gates: &[CbitGate],
        kind: CbitXor,
        src_lim: usize,
        mix: f64,
    ) -> CbitGreedy<'_> {
        let mut g = CbitGreedy::new(self, kind, src_lim, mix);
        for gt in gates {
            let mut ops: Vec<usize> = Vec::with_capacity(gt.ops.len());
            let mut ok = gt.ops.len() >= 2;
            for &om in &gt.ops {
                match g.val_idx.get(&om) {
                    Some(&v) => ops.push(v),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut m = 0u64;
            for &om in &gt.ops {
                m ^= om;
            }
            if m == 0 {
                continue;
            }
            g.add(m, &ops);
        }
        g
    }

    /// The network of the job with a searched list of gates, in the shape the generator of a kernel
    /// reads: the operations of the gates and of the multiplies, the Horner step of every level, and
    /// the output of the shape.
    fn net(&self, gates: &[CbitGate]) -> Result<CbitNet, String> {
        let mut b = NetBuilder {
            j: self,
            n: CbitNet::new(self.coef.clone(), self.beta.clone()),
            sig: HashMap::new(),
            muls: HashMap::new(),
            gate_of: HashMap::new(),
            gates,
        };
        for (gi, gt) in gates.iter().enumerate() {
            b.gate_of.entry(gt.out).or_insert(gi);
        }
        b.n.cbit_rows();

        // The Horner steps, from the top down. Two outputs take the same step of a level when the
        // value of that level and the multiply that feeds it are both the same signal.
        for k in (0..8).rev() {
            let mut here: HashMap<(i32, i32), usize> = HashMap::new();
            for i in 0..self.outputs {
                let h = b.mask_sig(self.mask[i][k])?;
                let mut dbl = ZERO_SIGNAL;
                if k < 7 && self.mask[i][k + 1] != 0 {
                    dbl = b.mul_of(i, k + 1)?;
                }
                let idx = match here.get(&(h, dbl)) {
                    Some(&g) => g,
                    None => {
                        b.n.groups[k].push(Rc::new(CbitGroup { dbl, h }));
                        let g = b.n.groups[k].len() - 1;
                        here.insert((h, dbl), g);
                        g
                    }
                };
                let g = b.n.groups[k][idx].clone();
                b.n.group[i][k] = g;
                if k == 0 {
                    b.n.out[i] = h;
                }
            }
        }
        b.n.count_live();
        b.n.xors = b.n.xor2 + b.n.xor3;
        b.n.horners = 0;
        b.n.muls = b.n.mul_live;
        Ok(b.n)
    }
}

/// Writes the operations of a network from the atom sets of a job. The signal of a set of atoms is an
/// input register, the multiply of a Horner value, or the gate that built it. A value is written down
/// when something asks for it and not when the search found it, because the multiply of a Horner value
/// is an atom the search reads as given, while the gates that produce that value can well have been
/// found after the gates that read the atom.
struct NetBuilder<'a> {
    j: &'a CbitJob,
    n: CbitNet,
    /// The signal of a set of atoms.
    sig: HashMap<u64, i32>,
    /// The signal of the multiply of a class of the job, keyed by the atom of the class: two classes
    /// can hold the same set of atoms and still be two multiplies, when their betas differ.
    muls: HashMap<u64, i32>,
    gate_of: HashMap<u64, usize>,
    gates: &'a [CbitGate],
}

impl NetBuilder<'_> {
    /// The signal of an atom: an input register by its number, or the multiply of the Horner value that
    /// the atom stands for.
    fn atom_sig(&mut self, m: u64) -> Result<i32, String> {
        let b = m.trailing_zeros() as usize;
        if b < self.j.inputs {
            return Ok(b as i32);
        }
        let (i, k) = self
            .j
            .mul_slot(b)
            .ok_or_else(|| format!("the atom {} of the pool multiplies nothing", b))?;
        self.mul_of(i, k)
    }

    /// The signal of a set of atoms: one atom, or the gate that XORs its operands into it. The operands
    /// of a gate hold fewer atoms than the gate, so they were found before it and the recursion ends.
    fn mask_sig(&mut self, m: u64) -> Result<i32, String> {
        if m == 0 {
            return Ok(ZERO_SIGNAL);
        }
        if let Some(&s) = self.sig.get(&m) {
            return Ok(s);
        }
        if m.count_ones() == 1 {
            return self.atom_sig(m);
        }
        let &gi = self
            .gate_of
            .get(&m)
            .ok_or_else(|| format!("the sum {:#018x} of the shape holds no gate", m))?;
        let mut ops: Vec<i32> = Vec::with_capacity(self.gates[gi].ops.len());
        for i in 0..self.gates[gi].ops.len() {
            let om = self.gates[gi].ops[i];
            ops.push(self.mask_sig(om)?);
        }
        let s = self.n.xor_of_signals(&ops);
        self.sig.insert(m, s);
        Ok(s)
    }

    /// The signal of the Horner value of output i and level k multiplied by the beta of output i.
    fn mul_of(&mut self, i: usize, k: usize) -> Result<i32, String> {
        let m = self.j.mask[i][k];
        if m == 0 {
            return Ok(ZERO_SIGNAL);
        }
        let key = 1u64 << (self.j.inputs + self.j.cid[i * 8 + k] as usize);
        if let Some(&s) = self.muls.get(&key) {
            return Ok(s);
        }
        let h = self.mask_sig(m)?;
        let s = self.n.mul_of(h, self.j.beta[i]);
        self.muls.insert(key, s);
        Ok(s)
    }
}

/// One XOR instruction of a searched network over the atom pool, held by the sets of atoms of its
/// operands and of its result, so that a network can be rebuilt without the numbering of the run that
/// found it.
#[derive(Clone)]
struct CbitGate {
    ops: Vec<u64>,
    out: u64,
}

/// One run of the constructive search over the pool of a job.
struct CbitGreedy<'a> {
    j: &'a CbitJob,
    vals: Vec<u64>,
    val_idx: HashMap<u64, usize>,
    gates: Vec<CbitGate>,

    /// `pieces[ti]` are the values the sum of target ti is cut into, and `done[ti]` says that one of
    /// them is the whole target, in which case `n_left` counts what is left to reach.
    pieces: Vec<Vec<isize>>,
    /// `subs_of[ti]` holds the values of the pool that are a subset of the sum of target ti, in the
    /// order of the pool. `add` appends the value it pushes, which is the only one a target can gain.
    subs_of: Vec<Vec<isize>>,
    done: Vec<bool>,
    n_left: usize,
    src_lim: usize,
    mix: f64,

    /// `pick[ti]` holds what `widest` found for the atoms a cut of target ti had left. The entries of a
    /// target are dropped when the pool gains a value that is a subset of its sum, the only event that
    /// can change one.
    pick: Vec<HashMap<u64, (isize, usize, u64)>>,

    /// The kind of XOR the run may add: binary XORs only, or ternary XORs as well.
    kind: CbitXor,
}

/// One gate under consideration.
#[derive(Clone)]
struct CbitCand {
    mask: u64,
    ops: Vec<usize>,
    gain: usize,
}

impl<'a> CbitGreedy<'a> {
    /// The search of a job at its start, where every target is a sum of atoms.
    fn new(j: &'a CbitJob, kind: CbitXor, src_lim: usize, mix: f64) -> Self {
        let vals = j.vals.clone();
        let mut val_idx: HashMap<u64, usize> = HashMap::with_capacity(vals.len() + 64);
        for (v, &m) in vals.iter().enumerate() {
            val_idx.insert(m, v);
        }
        // The values of the pool that are a subset of the sum of each target, in the order of the pool.
        let mut subs_of: Vec<Vec<isize>> = vec![Vec::new(); j.targets.len()];
        for (ti, &t) in j.targets.iter().enumerate() {
            for (v, &m) in vals.iter().enumerate() {
                if t & m == m {
                    subs_of[ti].push(v as isize);
                }
            }
        }
        let mut g = CbitGreedy {
            j,
            vals,
            val_idx,
            gates: Vec::new(),
            pieces: vec![Vec::new(); j.targets.len()],
            subs_of,
            done: vec![false; j.targets.len()],
            n_left: j.targets.len(),
            src_lim,
            mix,
            kind,
            pick: vec![HashMap::new(); j.targets.len()],
        };
        for ti in 0..j.targets.len() {
            let pc = g.cover(ti, 0);
            g.pieces[ti] = pc;
        }
        g
    }

    /// The widest value of the pool that is a subset of the atoms `res` a cut of target `ti` has left,
    /// with how wide it is and its set of atoms, or the value -2 when the pool holds no subset of them.
    /// Of two values as wide as each other it names the one that stands earlier in the pool, which is
    /// the order the list of the target holds.
    fn widest(&mut self, ti: usize, res: u64) -> (isize, usize, u64) {
        if let Some(&hit) = self.pick[ti].get(&res) {
            return hit;
        }
        let mut best: isize = -2;
        let mut best_n = 0;
        let mut best_m = 0u64;
        for &v in &self.subs_of[ti] {
            let m = self.vals[v as usize];
            if m & res != m {
                continue;
            }
            if m.count_ones() as usize > best_n {
                best = v;
                best_n = m.count_ones() as usize;
                best_m = m;
            }
        }
        self.pick[ti].insert(res, (best, best_n, best_m));
        (best, best_n, best_m)
    }

    /// Cuts the sum of a target into as few values of the pool as it finds, always taking the widest
    /// subset of what is left, with the trial value `extra` in the pool beside them. A target that is a
    /// value of the pool itself comes out as one piece.
    fn cover(&mut self, ti: usize, extra: u64) -> Vec<isize> {
        let mut res = self.j.targets[ti];
        let mut out: Vec<isize> = Vec::new();
        while res != 0 {
            let (mut best, best_n, mut best_m) = self.widest(ti, res);
            if extra != 0 && extra & res == extra && extra.count_ones() as usize > best_n {
                best = -1;
                best_m = extra;
            }
            if best == -2 {
                // No value covers what is left, so the atoms of that go in one by one.
                let b = res.trailing_zeros() as usize;
                let v = *self
                    .val_idx
                    .get(&(1u64 << b))
                    .expect("an atom of a target is missing from the pool");
                out.push(v as isize);
                res ^= 1u64 << b;
                continue;
            }
            out.push(best);
            res ^= best_m;
        }
        out
    }

    /// Pushes a new value into the pool with the gate that produced it, adds it to the subset lists of
    /// the targets it belongs to, drops their remembered widest values, and refreshes their cuts.
    fn add(&mut self, m: u64, ops: &[usize]) -> usize {
        if let Some(&v) = self.val_idx.get(&m) {
            return v;
        }
        let v = self.vals.len();
        self.vals.push(m);
        self.val_idx.insert(m, v);
        self.gates.push(CbitGate {
            ops: ops.iter().map(|&o| self.vals[o]).collect(),
            out: m,
        });
        for ti in 0..self.j.targets.len() {
            let t = self.j.targets[ti];
            if t & m != m {
                continue;
            }
            self.subs_of[ti].push(v as isize);
            self.pick[ti].clear();
            if self.done[ti] {
                continue;
            }
            if m == t {
                self.done[ti] = true;
                self.n_left -= 1;
                self.pieces[ti] = vec![v as isize];
                continue;
            }
            let pc = self.cover(ti, 0);
            if pc.len() < self.pieces[ti].len() {
                self.pieces[ti] = pc;
            }
        }
        v
    }

    /// Replaces two pieces of the cut of a target with the value that is their XOR, which is a subset of
    /// the target whenever both pieces are, so the cut stays a cut of it.
    fn merge(&mut self, ti: usize, a: usize, b: usize) {
        let m = self.vals[a] ^ self.vals[b];
        let v = self.add(m, &[a, b]);
        let (a, b) = (a as isize, b as isize);
        let mut pc: Vec<isize> = self.pieces[ti]
            .iter()
            .copied()
            .filter(|&p| p != a && p != b)
            .collect();
        pc.push(v as isize);
        self.pieces[ti] = pc;
    }

    /// Scores a value by how many pieces it takes off the sums of the targets.
    fn gain(&mut self, m: u64) -> usize {
        let mut gain = 0;
        for ti in 0..self.j.targets.len() {
            if self.done[ti] {
                continue;
            }
            let t = self.j.targets[ti];
            if t & m != m {
                continue;
            }
            let old = self.pieces[ti].len();
            let nw = self.cover(ti, m).len();
            if nw < old {
                gain += old - nw;
            }
        }
        gain
    }

    /// Lists the binary XORs, and for a ternary run also the ternary XORs, of values of the pool that
    /// build a subset of a target still outstanding. Only the widest values and the values of the
    /// current cut of a target are taken as operands, which is what keeps the count of gates to look at
    /// sane.
    fn candidates(&self) -> Vec<CbitCand> {
        let mut seen: HashSet<u64> = HashSet::new();
        let mut out: Vec<CbitCand> = Vec::new();
        for ti in 0..self.j.targets.len() {
            if self.done[ti] {
                continue;
            }
            let mut src: Vec<usize> = self.subs_of[ti].iter().map(|&v| v as usize).collect();
            if src.len() > self.src_lim {
                src.sort_unstable_by(|&a, &b| {
                    let pa = self.vals[a].count_ones();
                    let pb = self.vals[b].count_ones();
                    pb.cmp(&pa).then(a.cmp(&b))
                });
                let mut keep: HashSet<usize> =
                    self.pieces[ti].iter().map(|&p| p as usize).collect();
                for &v in &src[..self.src_lim] {
                    keep.insert(v);
                }
                src = keep.into_iter().collect();
                src.sort_unstable();
            }
            let n = src.len();
            for a in 0..n {
                for b in (a + 1)..n {
                    push_cand(&mut seen, &mut out, &self.vals, &[src[a], src[b]]);
                }
            }
            if self.kind != CbitXor::Ternary {
                continue;
            }
            for a in 0..n {
                for b in (a + 1)..n {
                    for c in (b + 1)..n {
                        push_cand(&mut seen, &mut out, &self.vals, &[src[a], src[b], src[c]]);
                    }
                }
            }
        }
        out
    }

    /// Adds the gate that takes the most pieces off the sums of the targets, or, while no gate does, the
    /// gate that merges the two widest pieces of the sum with the most pieces left. It reports false
    /// when every target stands on its own.
    fn step(&mut self, rnd: &mut GoRand) -> bool {
        if self.n_left == 0 {
            return false;
        }
        let mut cands = self.candidates();
        let mut best = 0;
        for c in cands.iter_mut() {
            c.gain = self.gain(c.mask);
            if c.gain > best {
                best = c.gain;
            }
        }
        if best == 0 {
            // Force progress: the two widest pieces of the sum with the most pieces left merge into
            // one, which takes exactly one piece off that sum.
            let mut ti: isize = -1;
            let mut pn = 0;
            for t in 0..self.j.targets.len() {
                if !self.done[t] && self.pieces[t].len() > pn {
                    ti = t as isize;
                    pn = self.pieces[t].len();
                }
            }
            if ti < 0 {
                return false;
            }
            let ti = ti as usize;
            let mut pc = self.pieces[ti].clone();
            pc.sort_unstable_by(|&a, &b| {
                let pa = self.vals[a as usize].count_ones();
                let pb = self.vals[b as usize].count_ones();
                pb.cmp(&pa).then(a.cmp(&b))
            });
            self.merge(ti, pc[0] as usize, pc[1] as usize);
            return true;
        }
        let mut top: Vec<usize> = Vec::new();
        for (i, c) in cands.iter().enumerate() {
            if c.gain == best {
                top.push(i);
            }
        }
        if self.mix > 0.0 && rnd.float64() < self.mix {
            // Now and then take a gate of the tier below the best, so that the runs of a search differ.
            let mut second: Vec<usize> = Vec::new();
            for (i, c) in cands.iter().enumerate() {
                if c.gain + 1 == best {
                    second.push(i);
                }
            }
            if !second.is_empty() {
                top = second;
            }
        }
        let p = cands[top[rnd.intn(top.len())]].clone();
        self.add(p.mask, &p.ops);
        true
    }

    /// Adds gates until every target of the job stands on its own, and returns the count of gates of the
    /// run, or -1 when the run cannot finish.
    fn run(&mut self, rnd: &mut GoRand) -> i32 {
        let mut n = 0usize;
        loop {
            if !self.step(rnd) {
                if self.n_left != 0 {
                    return -1;
                }
                self.prune();
                return self.gates.len() as i32;
            }
            if n > 6 * self.j.targets.len() + 16 {
                return -1;
            }
            n += 1;
        }
    }

    /// Takes the gates no target needs any more off the network: the gate a later gate replaced is not
    /// worth an instruction, and the network should not be charged for it.
    fn prune(&mut self) {
        let mut gate_of: HashMap<u64, usize> = HashMap::new();
        for (gi, gt) in self.gates.iter().enumerate() {
            gate_of.entry(gt.out).or_insert(gi);
        }
        let mut need: HashSet<u64> = HashSet::new();
        for &t in &self.j.targets {
            walk_mask(t, &self.gates, &self.j.val_of, &gate_of, &mut need);
        }
        let kept: Vec<CbitGate> = self
            .gates
            .iter()
            .filter(|gt| need.contains(&gt.out))
            .cloned()
            .collect();
        self.gates = kept;
    }
}

/// Adds a gate over the pool values `ops`, when their XOR is neither nothing nor a value the search has
/// already looked at.
fn push_cand(seen: &mut HashSet<u64>, out: &mut Vec<CbitCand>, vals: &[u64], ops: &[usize]) {
    let mut m = 0u64;
    for &o in ops {
        m ^= vals[o];
    }
    if m == 0 || seen.contains(&m) {
        return;
    }
    seen.insert(m);
    out.push(CbitCand {
        mask: m,
        ops: ops.to_vec(),
        gain: 0,
    });
}

/// Marks the set of atoms `m` and the sets behind its operands as needed, walking the gates of the run.
/// An atom of the job is the end of a walk, because no gate produces it.
fn walk_mask(
    m: u64,
    gates: &[CbitGate],
    atoms: &HashSet<u64>,
    gate_of: &HashMap<u64, usize>,
    need: &mut HashSet<u64>,
) {
    if atoms.contains(&m) || need.contains(&m) {
        return;
    }
    let Some(&gi) = gate_of.get(&m) else {
        return;
    };
    need.insert(m);
    for i in 0..gates[gi].ops.len() {
        let om = gates[gi].ops[i];
        walk_mask(om, gates, atoms, gate_of, need);
    }
}

/// The gates of a network with a few of them taken out at random, and the count of those that were
/// taken out.
fn cbit_drop(gates: &[CbitGate], drop: usize, rnd: &mut GoRand) -> (Vec<CbitGate>, usize) {
    if gates.is_empty() {
        return (Vec::new(), 0);
    }
    let drop = drop.min(gates.len());
    let mut doomed = vec![false; gates.len()];
    for _ in 0..drop {
        let i = rnd.intn(gates.len());
        doomed[i] = true;
    }
    let kept: Vec<CbitGate> = gates
        .iter()
        .enumerate()
        .filter(|(i, _)| !doomed[*i])
        .map(|(_, gt)| gt.clone())
        .collect();
    let gone = gates.len() - kept.len();
    (kept, gone)
}

/// Looks for the network of a shape for the targets of a kind of XOR. The rounds are the starts of the
/// greedy, each of which is destroyed and rebuilt a number of times, and the seed decides every choice
/// the search makes, so that the same seed gives the same network everywhere. It returns the network it
/// found beside the network of the greedy pass of the generator, which is what a kernel of the shape is
/// built from when the search found nothing cheaper.
pub(crate) fn search_cbit_net(
    s: &CbitShape,
    kind: CbitXor,
    rounds: usize,
    seed: u64,
) -> Result<(CbitNet, CbitNet), String> {
    let coef = s.coef()?;
    let betas = s.beta_vec();
    let greedy = build_cbit_net(coef.clone(), betas.clone())?;
    let j = CbitJob::new(coef, betas);
    let mut rnd = GoRand::new(seed);
    let mut best: Option<Vec<CbitGate>> = None;
    let mut best_count: i64 = -1;
    for round in 0..rounds {
        let mix = if round > 0 { 0.25 } else { 0.0 };
        let mut g = CbitGreedy::new(&j, kind, CBIT_SRC_LIM, mix);
        if g.run(&mut rnd) < 0 {
            continue;
        }
        let mut cur = g.gates.clone();
        if best_count < 0 || (cur.len() as i64) < best_count {
            best_count = cur.len() as i64;
            best = Some(cur.clone());
        }
        for _ in 0..CBIT_RUIN_ROUNDS {
            let drop = 1 + rnd.intn(CBIT_RUIN_MAX);
            let (split, gone) = cbit_drop(&cur, drop, &mut rnd);
            if gone == 0 {
                continue;
            }
            let mut c = j.rebuild(&split, kind, CBIT_SRC_LIM, 0.25);
            if c.run(&mut rnd) < 0 {
                continue;
            }
            if c.gates.len() < cur.len() {
                cur = c.gates.clone();
            }
        }
        if (cur.len() as i64) < best_count {
            best_count = cur.len() as i64;
            best = Some(cur.clone());
        }
    }
    let gates = best.ok_or_else(|| {
        format!(
            "the search built no network of {}x{}, want one",
            s.inputs, s.outputs
        )
    })?;
    let n = j.net(&gates)?;
    check_cbit_net(&n).map_err(|err| format!("the searched network writes no matrix: {err}"))?;
    Ok((n, greedy))
}

/// What a network costs per data vector: one instruction for every XOR gate and for every multiply.
pub(crate) fn cbit_net_cost(n: &CbitNet) -> usize {
    n.xor2 + n.xor3 + n.mul_live
}

/// The count of instructions of the network the file `path` holds, and nothing when the directory
/// holds no file of the shape and kind. The checks of [`cbit_net_of_text`] run on the file, so a file
/// the lowering would refuse is reported instead of being written over.
fn held_net_cost(path: &str, s: &CbitShape, kind: CbitXor) -> Result<Option<usize>, String> {
    if path.is_empty() {
        return Ok(None);
    }
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{path}: {e}")),
    };
    let held = cbit_net_of_text(path, s, kind, &s.coef()?, &text)?;
    Ok(Some(cbit_net_cost(&held)))
}

/// The kind of XOR a flag names, and nothing else.
pub(crate) fn parse_cbit_xor(s: &str) -> Option<CbitXor> {
    match s {
        "binary" => Some(CbitXor::Binary),
        "ternary" => Some(CbitXor::Ternary),
        _ => None,
    }
}

/// The shapes of the family that a list of names asks for, which is every shape of the family when the
/// list is empty. A name is the count of inputs and outputs, with the beta of the outputs behind a
/// slash to tell two shapes of the same counts apart.
pub(crate) fn cbit_shapes_named<S: AsRef<str>>(
    list: &[S],
) -> Result<Vec<&'static CbitShape>, String> {
    if list.is_empty() {
        return Ok(CBIT_SHAPES.iter().collect());
    }
    let mut out: Vec<&'static CbitShape> = Vec::new();
    for w in list {
        let w = w.as_ref();
        let (name, beta) = match w.split_once('/') {
            Some((a, b)) => (a, Some(b)),
            None => (w, None),
        };
        let (in_c, out_c) =
            parse_shape_name(name).ok_or_else(|| format!("{w:?} is no shape of the form 12x4"))?;
        let mut want_beta = None;
        if let Some(beta) = beta {
            let v: i32 = beta
                .parse()
                .map_err(|_| format!("beta {beta} of {w} is no number of a byte"))?;
            if !(1..=255).contains(&v) {
                return Err(format!("beta {beta} of {w} is no number of a byte"));
            }
            want_beta = Some(v);
        }
        let hit: Vec<&'static CbitShape> = CBIT_SHAPES
            .iter()
            .filter(|s| {
                if s.inputs != in_c || s.outputs != out_c {
                    return false;
                }
                match (want_beta, s.single_beta()) {
                    (Some(b), Some(shared)) => i32::from(shared) == b,
                    (Some(_), None) => false,
                    (None, _) => true,
                }
            })
            .collect();
        match hit.len() {
            0 => {
                return Err(format!(
                    "no shape {w} of the coefficient-bit family is generated"
                ))
            }
            1 => out.push(hit[0]),
            n => {
                return Err(format!(
                    "{w} is {n} shapes of the family, name their beta as {w}/{}",
                    hit[0].betas[0]
                ))
            }
        }
    }
    Ok(out)
}

/// The net part of the search command: it looks for the network of a shape and writes the file of the
/// nets directory that holds it.
pub(crate) struct SearchNetCmd {
    pub paths: Paths,
    pub shapes: Vec<String>,
    pub xor: String,
    pub rounds: i64,
    pub seed: i64,
    pub force: bool,
}

impl SearchNetCmd {
    /// The line the help of the search command lists beside the name of the part.
    pub(crate) fn summary() -> &'static str {
        "search for the XOR network of a shape and write the file of the nets directory"
    }

    /// The detail of the help of the net part, beside its summary.
    pub(crate) fn detail() -> &'static str {
        "The search cuts the Horner values of a shape into XOR gates of the atoms its outputs\n\
         share, and keeps the network with the fewest gates. A binary network holds binary XORs\n\
         only, for the targets without a ternary XOR. A ternary network also holds ternary XORs,\n\
         for the targets that do one in one instruction. The seed decides every choice, so the\n\
         same seed writes the same file on every machine. A shape whose file would hold no cheaper\n\
         network than the greedy pass of the generator is left without a file. An existing file is\n\
         written over only when the network the search found costs fewer instructions than the\n\
         network the file holds, so a run with fewer rounds or another seed cannot lose a\n\
         committed network. --force writes in every case. Run xtask lower after a run of this\n\
         command."
    }

    /// Runs the part over the shapes and the kinds of XOR that the flags name.
    pub(crate) fn run(&mut self, x: &Out) -> Result<(), String> {
        if self.rounds < 1 {
            return Err(format!(
                "--rounds {}: the search needs at least one start of the greedy",
                self.rounds
            ));
        }
        if self.seed < 0 {
            return Err(format!(
                "--seed {}: the seed of the search is no negative number",
                self.seed
            ));
        }
        self.paths.resolve()?;
        let shapes = cbit_shapes_named(&self.shapes)?;
        let only = if self.xor.is_empty() {
            None
        } else {
            let kind = parse_cbit_xor(&self.xor)
                .ok_or_else(|| format!("--xor {:?}: want binary or ternary", self.xor))?;
            Some(kind)
        };
        std::fs::create_dir_all(&self.paths.nets)
            .map_err(|e| format!("{}: {e}", self.paths.nets))?;
        let mut wrote = 0;
        for s in &shapes {
            let kinds = match only {
                Some(k) => vec![k],
                None => s.xor_kinds(),
            };
            for kind in kinds {
                if self.search_one(x, s, kind)? {
                    wrote += 1;
                }
            }
        }
        if wrote == 0 && !self.force {
            x.plain(&format!(
                "no shape of the family needed a file of {}",
                self.paths.nets
            ));
        }
        Ok(())
    }

    /// Searches the network of one shape and kind of XOR, reports what it cost against the network the
    /// file of the shape holds, and writes that file when the network of the search is the cheaper one.
    /// A file that is there is replaced only when the new network costs fewer instructions, which keeps
    /// a committed network through a run with fewer rounds or another seed. It returns whether the run
    /// wrote the file. A count is instructions on the targets of the kind, where a ternary XOR is one
    /// instruction.
    fn search_one(&self, x: &Out, s: &CbitShape, kind: CbitXor) -> Result<bool, String> {
        let name = cbit_net_file_name(s, kind);
        let path = cbit_net_path(&self.paths.nets, s, kind);
        let (mut n, base) = search_cbit_net(s, kind, self.rounds as usize, self.seed as u64)?;
        let now = cbit_net_cost(&n);
        let was = cbit_net_cost(&base);
        x.plain(&format!(
            "{name}: greedy {was} instructions ({} XOR, {} multiply), search {now} ({} XOR, {} \
             multiply)",
            base.xor2 + base.xor3,
            base.mul_live,
            n.xor2 + n.xor3,
            n.mul_live
        ));
        // The network the file already holds is the bound a write has to beat, and the greedy pass is
        // the bound only where no file of the shape is there yet. With --force the run writes whatever
        // the search found, so an unreadable file costs the run only the line that names it.
        let held = match held_net_cost(&path, s, kind) {
            Ok(held) => held,
            Err(err) if self.force => {
                x.plain(&format!("{err}, --force writes over the file"));
                None
            }
            Err(err) => return Err(err),
        };
        let (bound, bound_from) = match held {
            Some(cost) => (cost, "of the network the file held"),
            None => (was, "of the greedy pass"),
        };
        if now >= bound && !self.force {
            match held {
                Some(cost) => x.plain(&format!(
                    "{name} keeps the file of {}: the file holds {cost} instructions against the \
                     {now} of the network the search found",
                    self.paths.nets
                )),
                None => x.plain(&format!(
                    "{name} keeps the greedy pass: the search found {now} instructions against its \
                     {was}"
                )),
            }
            return Ok(false);
        }
        // The checks run before the write, so a run never leaves a file of the nets directory that the
        // lowering would refuse.
        let text = cbit_net_text(s, kind, &mut n);
        let back = cbit_net_of_text(&path, s, kind, &s.coef()?, &text)?;
        std::fs::write(&path, text.as_bytes()).map_err(|e| format!("{path}: {e}"))?;
        x.step(&format!(
            "wrote {path}: {} XOR gates and {} multiplies per data vector, against {bound} \
             {bound_from}",
            back.xor2 + back.xor3,
            back.mul_live
        ));
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::cli::Color;
    use crate::netfile::{cbit_net_from_file, parse_cbit_net_text};
    use crate::work::WorkDir;

    /// The networks of this repository, beside the crate of the tool that writes them.
    const NETS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../nets");

    /// The draws of the seed 0 of the Go tool, printed by a program that reads the source of
    /// `newCbitRand`. The table is the check that the Rust source is the same generator.
    const SEED0_UINT64: [u64; 8] = [
        0x8a75_eb94_72b3_0058,
        0xd619_b1b2_1e82_8105,
        0xbdc0_d36d_147e_a528,
        0x7649_39ca_2947_2d83,
        0x12c0_f17f_b691_1ec2,
        0x4774_6e04_b843_3af0,
        0xf198_3148_a2f1_c330,
        0x7a0b_0b8a_2c28_59ed,
    ];

    /// The draws of the seed the search command takes when the line names none.
    const DEFAULT_SEED_UINT64: [u64; 8] = [
        0x86b7_535b_08d8_1184,
        0xd5c8_8ac0_d229_e36a,
        0xe4ad_709e_3405_c5e3,
        0x4982_f1d1_4b31_7f40,
        0x4a1d_c0da_c731_bb67,
        0x5bd7_786b_e729_4f17,
        0x9372_1c67_47ff_ef76,
        0x8cd4_d909_bbf6_d666,
    ];

    /// The random source of the search is the source of the Go tool: one seed gives the same draws in
    /// both programs, which is what makes one seed write one network file.
    #[test]
    fn go_rand_draws_the_same_values_as_the_go_tool() {
        let mut r = GoRand::new(0);
        for (i, &w) in SEED0_UINT64.iter().enumerate() {
            assert_eq!(
                r.uint64(),
                w,
                "draw {i} of the seed 0 differs from the Go tool"
            );
        }
        let mut r = GoRand::new(DEFAULT_SEED as u64);
        for (i, &w) in DEFAULT_SEED_UINT64.iter().enumerate() {
            assert_eq!(
                r.uint64(),
                w,
                "draw {i} of the default seed differs from the Go tool"
            );
        }
    }

    /// A seed is mixed into both words of the state, so that two seeds give unrelated streams.
    #[test]
    fn go_rand_spreads_a_seed_over_its_state() {
        let mut first = GoRand::new(1);
        let one: Vec<u64> = (0..8).map(|_| first.uint64()).collect();
        let mut second = GoRand::new(2);
        let two: Vec<u64> = (0..8).map(|_| second.uint64()).collect();
        assert_ne!(one, two, "two seeds gave the same stream");
    }

    /// The bounded draws of the Go tool, for a bound that is a power of two and for one that is not. The
    /// second needs the rejection of the values that would bias the result.
    #[test]
    fn go_rand_intn_matches_the_go_tool() {
        let want4 = [0, 2, 3, 0, 3, 3, 2, 2, 1, 0, 3, 2];
        let want7 = [3, 5, 6, 2, 2, 2, 4, 3, 0, 1, 4, 1];
        let mut r = GoRand::new(DEFAULT_SEED as u64);
        for (i, &w) in want4.iter().enumerate() {
            assert_eq!(r.intn(4), w, "intn(4) number {i} of the default seed");
        }
        let mut r = GoRand::new(DEFAULT_SEED as u64);
        for (i, &w) in want7.iter().enumerate() {
            assert_eq!(r.intn(7), w, "intn(7) number {i} of the default seed");
        }
        let want7_seed0 = [3, 5, 5, 3, 0, 1, 6, 3, 0, 6, 0, 2];
        let mut r = GoRand::new(0);
        for (i, &w) in want7_seed0.iter().enumerate() {
            assert_eq!(r.intn(7), w, "intn(7) number {i} of the seed 0");
        }
    }

    /// The unit doubles of the Go tool for the default seed and for the seed 0, copied from the draws
    /// the scratch program randdump printed. The comparison is exact: a draw of the source decides one
    /// of the 2 to the 53 doubles of the interval, and it is the 53 low bits of a draw that decide it,
    /// so a shift that keeps the wrong half of a draw shows up here and nowhere else.
    #[test]
    fn go_rand_float64_matches_the_go_tool() {
        let want = [
            "0.72892524459216235",
            "0.2669376473196341",
            "0.41999731217054792",
            "0.092018744337089231",
        ];
        let mut r = GoRand::new(DEFAULT_SEED as u64);
        for (i, &w) in want.iter().enumerate() {
            let got = r.float64();
            assert_eq!(
                got,
                w.parse::<f64>().unwrap(),
                "float64 {i} of the default seed"
            );
            assert!((0.0..1.0).contains(&got));
        }
        let want_seed0 = [
            "0.68500730898086726",
            "0.80294137915555608",
            "0.025808849362111808",
            "0.28830440580479466",
        ];
        let mut r = GoRand::new(0);
        for (i, &w) in want_seed0.iter().enumerate() {
            assert_eq!(
                r.float64(),
                w.parse::<f64>().unwrap(),
                "float64 {i} of the seed 0"
            );
        }
    }

    /// The shapes that a list of names asks for, including the beta that tells two shapes of one count
    /// of inputs and outputs apart.
    #[test]
    fn shapes_named_pick_the_shapes_of_the_family() {
        let all = cbit_shapes_named::<&str>(&[]).unwrap();
        assert!(!all.is_empty());
        let one = cbit_shapes_named(&["14x2/2"]).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!((one[0].inputs, one[0].outputs), (14, 2));
        let two = cbit_shapes_named(&["14x2/2", "10x4/130"]).unwrap();
        assert_eq!(two.len(), 2);
        assert!(cbit_shapes_named(&["99x99"]).is_err());
        assert!(cbit_shapes_named(&["14x2/0"]).is_err());
        assert!(cbit_shapes_named(&["14x2/300"]).is_err());
        assert!(cbit_shapes_named(&["14x2/x"]).is_err());
    }

    /// The kinds of XOR a flag names.
    #[test]
    fn the_xor_kind_parses_the_two_words() {
        assert_eq!(parse_cbit_xor("binary"), Some(CbitXor::Binary));
        assert_eq!(parse_cbit_xor("ternary"), Some(CbitXor::Ternary));
        assert_eq!(parse_cbit_xor("both"), None);
    }

    /// The search beats the greedy builder on the shapes that have a committed file, which is the claim
    /// those files make.
    #[test]
    fn the_search_is_cheaper_than_the_greedy_pass() {
        let cases = [
            ("14x2/2", CbitXor::Ternary, 15),
            ("14x2/2", CbitXor::Binary, 27),
            ("10x4/130", CbitXor::Binary, 52),
            ("12x4/145", CbitXor::Ternary, 39),
        ];
        for (shape, kind, want_xor) in cases {
            let s = &cbit_shapes_named(&[shape]).unwrap()[0];
            let (n, base) = search_cbit_net(s, kind, 200, DEFAULT_SEED as u64).unwrap();
            assert!(
                cbit_net_cost(&n) < cbit_net_cost(&base),
                "{shape} {} of the search is no cheaper than the greedy pass",
                kind.as_str()
            );
            assert_eq!(
                n.xor2 + n.xor3,
                want_xor,
                "{shape} {} wrote {} XOR gates, want {want_xor}",
                kind.as_str(),
                n.xor2 + n.xor3
            );
        }
    }

    /// Two runs of one seed write the same network, which is what makes the seed the whole input of a
    /// file of the nets directory.
    #[test]
    fn one_seed_writes_the_same_network_twice() {
        let s = &cbit_shapes_named(&["14x2/2"]).unwrap()[0];
        let (mut a, _) = search_cbit_net(s, CbitXor::Ternary, 20, DEFAULT_SEED as u64).unwrap();
        let (mut b, _) = search_cbit_net(s, CbitXor::Ternary, 20, DEFAULT_SEED as u64).unwrap();
        assert_eq!(
            cbit_net_text(s, CbitXor::Ternary, &mut a),
            cbit_net_text(s, CbitXor::Ternary, &mut b),
            "the same seed wrote two different networks"
        );
    }

    /// A network the search wrote is a network the reader of a file accepts, and reading it back keeps
    /// the counts, which is the check the command runs before it writes a file.
    #[test]
    fn a_searched_network_reads_back_from_its_text() {
        let s = &cbit_shapes_named(&["10x4/130"]).unwrap()[0];
        let (mut n, _) = search_cbit_net(s, CbitXor::Binary, 3, DEFAULT_SEED as u64).unwrap();
        let text = cbit_net_text(s, CbitXor::Binary, &mut n);
        let nf = parse_cbit_net_text("10x4-130-binary.txt", &text).unwrap();
        let back = cbit_net_from_file(&nf, &s.coef().unwrap(), &s.beta_vec()).unwrap();
        check_cbit_net(&back).expect("the network read back writes no matrix");
        assert_eq!(cbit_net_cost(&back), cbit_net_cost(&n));
    }

    /// A file of the nets directory is written over only by a cheaper network. The committed network of
    /// the shape is the cheaper one here, and the dearer network of the one start still beats the greedy
    /// pass, which is the case that would lose a committed network. The run keeps the file and says so,
    /// and `--force` writes the dearer network anyway.
    #[test]
    fn a_file_of_the_nets_directory_is_kept_against_a_dearer_network() {
        let s = &cbit_shapes_named(&["12x4/145"]).unwrap()[0];
        let kind = CbitXor::Ternary;
        let name = cbit_net_file_name(s, kind);
        let committed = std::fs::read_to_string(format!("{}/{}", NETS_DIR, name))
            .unwrap_or_else(|e| panic!("{NETS_DIR}/{name}: {e}"));
        let held = cbit_net_of_text(&name, s, kind, &s.coef().unwrap(), &committed)
            .expect("the committed network");
        let held_cost = cbit_net_cost(&held);

        // A run of one start is what a smaller --rounds leaves the search with. Its network is dearer
        // than the committed one and still cheaper than the greedy pass, so the greedy pass alone would
        // not have stopped the run.
        let (found, base) = search_cbit_net(s, kind, 1, DEFAULT_SEED as u64).unwrap();
        let found_cost = cbit_net_cost(&found);
        let greedy_cost = cbit_net_cost(&base);
        assert!(
            found_cost > held_cost,
            "the run of one start found {found_cost} instructions, which is no dearer than the \
             {held_cost} of the committed network of {name}"
        );
        assert!(
            found_cost < greedy_cost,
            "the run of one start found {found_cost} instructions, which is no cheaper than the \
             {greedy_cost} of the greedy pass"
        );

        let work = WorkDir::of_test();
        let dir = work.dir("search-net");
        let nets = dir.to_string_lossy().into_owned();
        let path = cbit_net_path(&nets, s, kind);
        std::fs::write(&path, committed.as_bytes()).expect("the copy of the committed network");
        let mut cmd = SearchNetCmd {
            paths: Paths {
                nets: nets.clone(),
                ..Default::default()
            },
            shapes: vec!["12x4/145".to_string()],
            xor: "ternary".to_string(),
            rounds: 1,
            seed: DEFAULT_SEED,
            force: false,
        };
        let x = Out::new(Color::Never);
        cmd.run(&x).expect("the run of the search over one shape");
        assert_eq!(
            std::fs::read_to_string(&path).expect("the file of the shape after the run"),
            committed,
            "the run wrote a network of {found_cost} instructions over the file of {held_cost}"
        );

        cmd.force = true;
        cmd.run(&x).expect("the run of --force");
        let wrote = std::fs::read_to_string(&path).expect("the file of the shape after --force");
        assert_ne!(wrote, committed, "--force left the file of {name} alone");
        let back = cbit_net_of_text(&path, s, kind, &s.coef().unwrap(), &wrote)
            .expect("the network --force wrote");
        assert_eq!(
            cbit_net_cost(&back),
            found_cost,
            "--force wrote another network than the search found"
        );
    }
}
