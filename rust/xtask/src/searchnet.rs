//! The search for the XOR network of a shape of the coefficient-bit family.
//!
//! The greedy pass of `cbit.rs` builds the XOR sum of every coefficient row on its own and only then
//! folds the levels of an output together. A gate that two levels would share is built twice. The
//! search here asks one question instead: what does it cost to write down every Horner value of the
//! shape at once. The value of output i and level k is the XOR sum of the inputs whose coefficient in
//! that output holds coordinate bit k. That XOR sum stands beside the multiply by the beta of the value
//! one level above. Every value is therefore a set of atoms, an atom being an input register or one of
//! those multiplies. Two values that ask for the same set of atoms share the gates that build them,
//! whatever level or output they belong to. That is what the search exploits. The search adds one gate
//! at a time, always the gate that shortens the sums of the values the most. It stops when every value
//! stands as one atom or one gate.
//!
//! The multiplies of the Horner rule enter the same set of atoms. The values that a pair of outputs
//! reaches together are the same value, so the multiply under them is one instruction for both. The
//! union-find of [`CbitJob::new`] is what finds those pairs.
//!
//! The greedy is run many times over with the random source of the seed. A run takes the gate of the
//! tier below the best once in a while, so that the runs differ. The best network of a round is
//! destroyed and rebuilt a number of times to look for a cheaper one. The seed decides every choice, so
//! the same seed writes the same network on every machine.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::cbit::{CbitNet, CbitShape, CbitStep, XorKind, ZERO, cbit_shapes, greedy_net};
use crate::cli::Out;
use crate::gf::{cbit_coords, gf_encode_matrix};
use crate::kernels::Shape;
use crate::netfile::{net_path, net_text, nets_dir, parse_net, read_net};

/// `CBIT_SRC_LIM` is the greatest count of values of one sum the search takes as operands of a gate.
/// `CBIT_RUIN_ROUNDS` and `CBIT_RUIN_MAX` are the settings of the destruction. That destruction looks
/// for a cheaper network around the best network of a round.
const CBIT_SRC_LIM: usize = 10;
const CBIT_RUIN_ROUNDS: usize = 24;
const CBIT_RUIN_MAX: usize = 4;

/// The seed a run of the search takes when the command line names none.
const DEFAULT_SEED: u64 = 20261129;

/// The random source of the search: the generator PCG-DXSM of the Go package math/rand/v2. A seed must keep writing
/// the network that a committed file holds, so the generator and its draws never change.
struct GoRand {
    hi: u64,
    lo: u64,
}

impl GoRand {
    fn new(seed: u64) -> Self {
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

    /// A value in the half-open interval `[0, n)`: the high half of a draw times `n`. A low half that would
    /// bias the result is drawn again. For a power of two, the value is the low bits of one draw.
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

    /// A value in the half-open interval `[0, 1)`: the low 53 bits of a draw over 2^53.
    fn float64(&mut self) -> f64 {
        let x = self.uint64() << 11 >> 11;
        x as f64 / (1u64 << 53) as f64
    }
}

/// The joint XOR problem of one shape. The Horner value of every output and level stands as a set of
/// atoms. An atom is an input register or the multiply by the beta of a Horner value.
pub(crate) struct CbitJob {
    inputs: usize,
    outputs: usize,
    coef: Vec<Vec<u8>>,
    beta: Vec<u8>,

    /// `mask[i][k]` is the set of atoms the Horner value of output i and level k is the XOR of. A value
    /// with an empty set is zero and needs no multiply. `owner[r]` is the first slot of atom r.
    mask: Vec<[u64; 8]>,
    owner: Vec<i32>,

    /// `cid[i*8+k]` is the atom the multiply of the value of output i and level k is in, or -1 for a
    /// value no output multiplies.
    cid: Vec<i32>,

    /// `targets` are the distinct values that need at least one gate. `vals` is the pool of atoms a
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

        // The value of a level is its row plus the multiply of the value one level above. The multiply
        // of two slots is the same work when both the value and the constant agree. Which slots agree
        // depends on the values, and the values depend on which slots agree. Both are therefore settled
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
        // atoms. The live slots are therefore settled first, and only the classes that hold one get a
        // number. The values that need no multiply are left unnumbered. No atom is wasted on them, and
        // no atom of the pool stands for nothing.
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

        // The pool of atoms holds the input registers, then the multiply of every class. The classes are
        // numbered in order, so the atom of class r is the value at the position inputs+r of the pool.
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

    /// The search of the job with the gates it can build already in its pool. The search skips the gates
    /// whose operands a ruin took away. That is how a network is rebuilt around the gates that survived.
    fn rebuild(
        &self,
        gates: &[CbitGate],
        kind: XorKind,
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
    /// reads. The network holds the operations of the gates and of the multiplies, the Horner step of
    /// every level, and the output of the shape.
    fn net(&self, s: &CbitShape, gates: &[CbitGate]) -> Result<CbitNet, String> {
        let mut gate_of = HashMap::new();
        for (at, gate) in gates.iter().enumerate() {
            gate_of.entry(gate.out).or_insert(at);
        }
        let mut b = NetBuilder {
            j: self,
            sig: HashMap::new(),
            muls: HashMap::new(),
            gate_of,
            gates,
        };
        let mut n = CbitNet::new(s)?;
        n.fold(|n, i, k| {
            let value = b.mask_sig(n, self.mask[i][k])?;
            let mul = if k < 7 { b.mul_of(n, i, k + 1)? } else { ZERO };
            Ok(CbitStep { mul, value })
        })?;
        Ok(n)
    }
}

/// Writes the operations of a network from the atom sets of a job. The signal of a set of atoms is an
/// input register, the multiply of a Horner value, or the gate that built it. A value is written down
/// when something asks for it and not when the search found it. The multiply of a Horner value is an
/// atom the search reads as given. The gates that produce that value can well have been found after the
/// gates that read the atom.
struct NetBuilder<'a> {
    j: &'a CbitJob,
    /// The signal of a set of atoms.
    sig: HashMap<u64, i32>,
    /// The signal of the multiply of a class of the job, keyed by the atom of the class. Two classes can
    /// hold the same set of atoms and still be two multiplies, when their betas differ.
    muls: HashMap<u64, i32>,
    gate_of: HashMap<u64, usize>,
    gates: &'a [CbitGate],
}

impl NetBuilder<'_> {
    /// The signal of an atom: an input register by its number, or the multiply of the Horner value that
    /// the atom stands for.
    fn atom_sig(&mut self, n: &mut CbitNet, m: u64) -> Result<i32, String> {
        let b = m.trailing_zeros() as usize;
        if b < self.j.inputs {
            return Ok(b as i32);
        }
        let (i, k) = self
            .j
            .mul_slot(b)
            .ok_or_else(|| format!("the atom {} of the pool multiplies nothing", b))?;
        self.mul_of(n, i, k)
    }

    /// The signal of a set of atoms: one atom, or the gate that XORs its operands into it. The operands
    /// of a gate hold fewer atoms than the gate, so they were found before it and the recursion ends.
    fn mask_sig(&mut self, n: &mut CbitNet, m: u64) -> Result<i32, String> {
        if m == 0 {
            return Ok(ZERO);
        }
        if let Some(&s) = self.sig.get(&m) {
            return Ok(s);
        }
        if m.count_ones() == 1 {
            return self.atom_sig(n, m);
        }
        let &gi = self
            .gate_of
            .get(&m)
            .ok_or_else(|| format!("the sum {:#018x} of the shape holds no gate", m))?;
        let mut ops: Vec<i32> = Vec::with_capacity(self.gates[gi].ops.len());
        for i in 0..self.gates[gi].ops.len() {
            let om = self.gates[gi].ops[i];
            ops.push(self.mask_sig(n, om)?);
        }
        let s = n.xor(&ops);
        self.sig.insert(m, s);
        Ok(s)
    }

    /// The signal of the Horner value of output i and level k multiplied by the beta of output i.
    fn mul_of(&mut self, n: &mut CbitNet, i: usize, k: usize) -> Result<i32, String> {
        let m = self.j.mask[i][k];
        if m == 0 {
            return Ok(ZERO);
        }
        let key = 1u64 << (self.j.inputs + self.j.cid[i * 8 + k] as usize);
        if let Some(&s) = self.muls.get(&key) {
            return Ok(s);
        }
        let h = self.mask_sig(n, m)?;
        let s = n.mul(h, self.j.beta[i]);
        self.muls.insert(key, s);
        Ok(s)
    }
}

/// One XOR instruction of a searched network over the atom pool. The gate is held by the sets of atoms
/// of its operands and of its result. A network can therefore be rebuilt without the numbering of the
/// run that found it.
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

    /// `pieces[ti]` are the values the sum of target ti is cut into. `done[ti]` says that one of them is
    /// the whole target. `n_left` counts what is left to reach for the targets that are not done.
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
    kind: XorKind,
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
    fn new(j: &'a CbitJob, kind: XorKind, src_lim: usize, mix: f64) -> Self {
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

    /// The widest value of the pool that is a subset of the atoms `res` a cut of target `ti` has left.
    /// The answer holds how wide it is and its set of atoms, or the value -2 when the pool holds no
    /// subset of them. Of two values as wide as each other it names the one that stands earlier in the
    /// pool. That is the order the list of the target holds.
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
    /// subset of what is left. The trial value `extra` stands in the pool beside them. A target that is
    /// a value of the pool itself comes out as one piece.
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

    /// Pushes a new value into the pool with the gate that produced it. The push adds the value to the
    /// subset lists of the targets it belongs to, drops their remembered widest values, and refreshes
    /// their cuts.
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

    /// Replaces two pieces of the cut of a target with the value that is their XOR. That value is a
    /// subset of the target whenever both pieces are, so the cut stays a cut of it.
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
            if self.kind != XorKind::Ternary {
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

    /// Adds the gate that takes the most pieces off the sums of the targets. While no gate does that, it
    /// adds the gate that merges the two widest pieces of the sum with the most pieces left. It reports
    /// false when every target stands on its own.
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

    /// Takes the gates no target needs any more off the network. The gate a later gate replaced is not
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
/// greedy. Each start is destroyed and rebuilt a number of times. The seed decides every choice the
/// search makes, so the same seed gives the same network everywhere. The function returns the network it
/// found beside the network of the greedy pass of the generator. A kernel of the shape is built from
/// that greedy network when the search found nothing cheaper.
fn search_net(
    s: &CbitShape,
    kind: XorKind,
    rounds: usize,
    seed: u64,
) -> Result<(CbitNet, CbitNet), String> {
    let greedy = greedy_net(s)?;
    let coef = gf_encode_matrix(s.shape.inputs, s.shape.outputs)?;
    let j = CbitJob::new(coef, s.betas.clone());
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
    let gates =
        best.ok_or_else(|| format!("the search built no network of {}, want one", s.shape))?;
    let n = j.net(s, &gates)?;
    n.check()?;
    Ok((n, greedy))
}

/// The shapes that the names ask for, and all of them without a name. A name such as `14x2/2` holds the counts and,
/// behind the slash, the beta that tells two shapes of the same counts apart.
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

    /// Searches one shape and writes its file when the network costs fewer instructions than the one it replaces.
    /// That is the network of the file, or the greedy network where the shape has no file. A run with fewer rounds
    /// or another seed therefore never loses a committed network.
    fn search_one(&self, x: &Out, s: &CbitShape, kind: XorKind) -> Result<(), String> {
        let path = net_path(&self.nets, s, kind);
        let (net, greedy) = search_net(s, kind, self.rounds as usize, self.seed)?;
        let held = match read_net(&path, s, kind) {
            Err(e) if self.force => {
                x.plain(&e);
                None
            }
            held => held?,
        };
        let (bound, from) = match &held {
            Some(held) => (held.cost(), "the file"),
            None => (greedy.cost(), "the greedy builder"),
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
        // The lowering reads the text back, so the run reads it back before it writes the file.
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

    /// The first draws of the default seed in Go. Another draw would make a seed write another network.
    #[test]
    fn the_random_source_draws_what_go_draws() {
        let rand = || GoRand::new(DEFAULT_SEED);
        let mut r = rand();
        let draws = [
            0x86b7_535b_08d8_1184,
            0xd5c8_8ac0_d229_e36a,
            0xe4ad_709e_3405_c5e3,
        ];
        assert_eq!([(); 3].map(|()| r.uint64()), draws);
        let mut r = rand();
        assert_eq!(
            [(); 12].map(|()| r.intn(4)),
            [0, 2, 3, 0, 3, 3, 2, 2, 1, 0, 3, 2]
        );
        let mut r = rand();
        assert_eq!(
            [(); 12].map(|()| r.intn(7)),
            [3, 5, 6, 2, 2, 2, 4, 3, 0, 1, 4, 1]
        );
        let mut r = rand();
        assert_eq!(
            [(); 2].map(|()| r.float64()),
            [0.7289252445921623, 0.2669376473196341]
        );
    }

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
            let (n, greedy) = search_net(&s, kind, 200, DEFAULT_SEED).unwrap();
            assert!(n.cost() < greedy.cost(), "{name}");
            assert_eq!(n.xors(), xors, "{name}");
            let file = read_net(&net_path(&nets_dir(), &s, kind), &s, kind);
            assert_eq!(n.cost(), file.unwrap().unwrap().cost(), "{name}");
        }
    }

    #[test]
    fn one_seed_writes_the_same_network_twice() {
        let s = named("14x2/2", XorKind::Ternary);
        let text = || {
            let (n, _) = search_net(&s, XorKind::Ternary, 20, DEFAULT_SEED).unwrap();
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
