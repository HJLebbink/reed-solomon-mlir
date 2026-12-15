//! The coefficient-bit kernels: the encode kernels of the default matrix of a shape. A table kernel
//! multiplies once for every input and output of the matrix. A coefficient-bit kernel instead reads
//! the bits of the coefficients of that matrix.
//!
//! Every coefficient of the matrix is the sum of the powers of two that its bits name, with 2 the
//! field element x of GF(2^8). Multiplying an input by a coefficient therefore needs one XOR sum per
//! bit of the coefficient. y[i][k] is the XOR of the inputs whose coefficient in output i has bit k
//! set. The output is:
//!
//!     out[i] = 2^0 * y[i][0] XOR 2^1 * y[i][1] XOR ... XOR 2^7 * y[i][7].
//!
//! Horner's rule folds that sum into eight steps.
//!
//!     h[i][7] = y[i][7]
//!     h[i][k] = y[i][k] XOR 2*h[i][k+1]   for k = 6 down to 0
//!     out[i]  = h[i][0]
//!
//! The rule needs no multiplication but the multiply by 2. The target of a family says how the kernel
//! writes that multiply. On GFNI the multiply is one affine transform with the bit matrix of 2. On
//! NEON the multiply is an arithmetic shift for the top bit, a mask of the reduction polynomial and
//! an add of the byte to itself. Every other step of the rule is an XOR. LLVM folds an XOR into
//! vpternlogq and eor3 where LLVM can.
//!
//! An XOR sum that several (i, k) ask for is built once. The sums of the distinct rows come from
//! Paar's greedy common-pair elimination. h[i][k] equals h[i'][k] whenever y[i][m] equals y[i'][m]
//! for every m at or above k. The multiply by 2 under such a shared prefix is one instruction for
//! all of the outputs that share the prefix.
//!
//! The lower command writes these kernels with the steps of the other kernels, on the hooks of the
//! same target files. The family has one pair of generated files per architecture, not per target.
//! The amd64 pair, galois_gf256cbit_amd64.s and
//! galois_gf256cbit_amd64.go, stands beside the files of the kernel table, and the two NEON targets
//! share the pair of arm64. The lower command builds the matrix of the shape itself over GF(2^8).
//! The command therefore still runs when the generated files of the package are broken.

use std::collections::HashMap;
use std::rc::Rc;

use crate::bench::plural;
use crate::gf::{cbit_coords, gf_affine, gf_encode_matrix};
use crate::kernels::{Kernel, Model, Target};

/// The value of a row that holds no input at all, the constant zero. The signals at or above it number
/// the inputs of the shape and then the operations of the network.
pub(crate) const ZERO_SIGNAL: i32 = -1;

/// The kind of XOR a network may hold, which is the kind the targets of its kernels have.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CbitXor {
    /// Binary networks hold only binary XORs, for the targets without a ternary XOR: AVX2, GFNI on
    /// 256-bit registers, and NEON without SHA3.
    Binary,
    /// Ternary networks also hold ternary XORs, for the targets that do one in one instruction:
    /// vpternlogq on AVX-512, and eor3 on NEON with SHA3.
    Ternary,
}

impl CbitXor {
    /// The kind as a file name and the --xor flags write it.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            CbitXor::Ternary => "ternary",
            CbitXor::Binary => "binary",
        }
    }
}

/// One shape of the coefficient-bit family. `inputs` and `outputs` are the counts of data shards and
/// parity shards. `betas` is the beta of every output, which the Horner rule of its kernels folds the
/// levels with. `tag` is the part of a kernel name that tells two representations of one shape apart.
/// The `u_*` fields are the settings of the U knob to generate for each target.
///
/// The coefficients of a shape are those of the default encode matrix. No kernel reads the matrix.
/// The beta of an output only says how the kernel reaches the coefficients. Every output writes the
/// same bytes whoever its beta is.
pub(crate) struct CbitShape {
    pub inputs: i32,
    pub outputs: i32,
    pub betas: &'static [u8],
    /// `tag` stands behind cbit in the name of a kernel of the shape. The empty tag is the plain
    /// name, which a shape uses while it holds no second representation.
    pub tag: &'static str,
    /// The settings of the U knob to generate for the target, per selector, and `None` leaves the
    /// shape to the other targets.
    pub u_gfni: Option<&'static [i32]>,
    pub u_gfni256: Option<&'static [i32]>,
    pub u_neon: Option<&'static [i32]>,
    pub u_avx2: Option<&'static [i32]>,
    pub u_avx512bw: Option<&'static [i32]>,
    /// `tail_gfni` and `tail_avx512bw` each ask the target they name for a masked kernel. The masked
    /// kernel codes the bytes a call of the shape leaves below its last whole iteration. A target
    /// answers the ask only where the target holds the masked hooks of those bytes. The target must
    /// also generate a kernel of the shape for the masked kernel to stand beside. A shape asks for
    /// a masked kernel of a target only where a row of the dispatch table of that target names one.
    /// The lowering of a masked kernel that no row runs is work for nothing.
    pub tail_gfni: bool,
    pub tail_avx512bw: bool,
}

/// A shape with no second representation and no kernel but the one of the plain name.
pub(crate) const fn cbit_shape(inputs: i32, outputs: i32, betas: &'static [u8]) -> CbitShape {
    CbitShape {
        inputs,
        outputs,
        betas,
        tag: "",
        u_gfni: None,
        u_gfni256: None,
        u_neon: None,
        u_avx2: None,
        u_avx512bw: None,
        tail_gfni: false,
        tail_avx512bw: false,
    }
}

/// The shapes the generator writes kernels for. The beta of an output is a constant here. The greedy
/// builder of this file charges the fewest operations for that beta on the default matrix of the
/// shape. The test `cbit_beta_is_the_cheap_one` runs that builder over every beta whose eight powers
/// are independent. The test checks that an entry whose targets all have GFNI carries a cheapest beta,
/// and that an entry a target without GFNI runs carries beta 2. The powers of two stand beside beta
/// 145 at 12x4. The generator writes both builds there so that the timing decides between them. The
/// counts of the network of every shape are what the builder of the network counts for the same
/// representation.
pub(crate) static CBIT_SHAPES: &[CbitShape] = &[
    CbitShape {
        u_gfni: Some(&[2]),
        ..cbit_shape(5, 4, &[7, 8, 14, 216])
    },
    CbitShape {
        u_gfni: Some(&[2]),
        ..cbit_shape(6, 4, &[2, 2, 156, 156])
    },
    CbitShape {
        u_gfni: Some(&[2]),
        ..cbit_shape(7, 4, &[216, 216, 216, 216])
    },
    CbitShape {
        u_gfni: Some(&[2]),
        ..cbit_shape(8, 4, &[38, 38, 38, 38])
    },
    CbitShape {
        u_gfni: Some(&[2]),
        ..cbit_shape(9, 4, &[154, 33, 242, 172])
    },
    CbitShape {
        u_gfni: Some(&[2]),
        u_gfni256: Some(&[2, 4]),
        ..cbit_shape(10, 4, &[130, 130, 130, 130])
    },
    CbitShape {
        u_gfni: Some(&[2]),
        tail_gfni: true,
        ..cbit_shape(11, 4, &[242, 242, 242, 242])
    },
    CbitShape {
        u_gfni: Some(&[1, 2]),
        u_gfni256: Some(&[1, 2, 4]),
        u_neon: Some(&[1, 2, 4]),
        u_avx2: Some(&[1, 2, 4]),
        u_avx512bw: Some(&[1, 2, 4]),
        // The masked kernel of the bytes a call leaves is the tail of the coefficient-bit row of the
        // AVX-512 table with no GFNI. An encode of 12 data shards and 4 parity shards runs that row
        // on such a server. The GFNI table runs the beta 145 build of the shape, so no row of the
        // GFNI table reaches the masked kernel of the beta 2 entry.
        tail_avx512bw: true,
        ..cbit_shape(12, 4, &[2, 2, 2, 2])
    },
    CbitShape {
        tag: "145",
        u_gfni: Some(&[2]),
        tail_gfni: true,
        ..cbit_shape(12, 4, &[145, 145, 145, 145])
    },
    // The rows of two and three parity shards. The AVX-512 GFNI target runs the beta that the greedy
    // builder charges the fewest operations for, and `cbit_beta_is_the_cheap_one` checks that claim.
    // A target whose multiply is arithmetic knows no beta but 2. The NEON targets therefore run the
    // shape again with the powers of two, as 12x4 does. 13x3 needs no second entry: beta 2 is the
    // cheapest beta there, and the kernels of 13x3 only ever run on the NEON targets.
    CbitShape {
        u_gfni: Some(&[2]),
        ..cbit_shape(14, 2, &[3, 3])
    },
    CbitShape {
        u_neon: Some(&[1, 2]),
        ..cbit_shape(14, 2, &[2, 2])
    },
    CbitShape {
        u_neon: Some(&[1, 2]),
        ..cbit_shape(13, 3, &[2, 2, 2])
    },
    // The rows that the search of the block left standing on the targets whose multiply is
    // arithmetic. Such a target knows no beta but 2. Every output folds its levels with the beta that
    // `cbit_beta_is_the_cheap_one` checks against the scan of the builder. All timings are at the
    // shard a block of 1 MiB gives the shape. The AVX2 setting of the U knob is the one the search
    // measured fastest. The NEON setting is the one with the best mean of the Cortex-X925 and the
    // Cortex-A725. The candidates are the settings that encode at least 2% faster than the table
    // kernel on both cores. NEON has no row of 1x1, because the codec copies the data shard there.
    CbitShape {
        tag: "2",
        u_neon: Some(&[4]),
        ..cbit_shape(2, 1, &[2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[4]),
        ..cbit_shape(2, 2, &[2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[4]),
        ..cbit_shape(3, 1, &[2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[4]),
        ..cbit_shape(3, 2, &[2, 2])
    },
    CbitShape {
        tag: "2",
        u_avx2: Some(&[4]),
        u_neon: Some(&[2]),
        ..cbit_shape(3, 3, &[2, 2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[4]),
        ..cbit_shape(5, 1, &[2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[4]),
        ..cbit_shape(5, 2, &[2, 2])
    },
    CbitShape {
        tag: "2",
        u_avx2: Some(&[1]),
        u_neon: Some(&[4]),
        ..cbit_shape(5, 3, &[2, 2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[2]),
        ..cbit_shape(6, 1, &[2])
    },
    CbitShape {
        tag: "2",
        u_avx2: Some(&[2]),
        u_neon: Some(&[4]),
        ..cbit_shape(6, 2, &[2, 2])
    },
    CbitShape {
        tag: "2",
        u_avx2: Some(&[4]),
        ..cbit_shape(6, 3, &[2, 2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[4]),
        ..cbit_shape(7, 1, &[2])
    },
    CbitShape {
        tag: "2",
        u_avx2: Some(&[4]),
        ..cbit_shape(7, 2, &[2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[4]),
        ..cbit_shape(11, 1, &[2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[1]),
        ..cbit_shape(11, 3, &[2, 2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[1]),
        ..cbit_shape(11, 5, &[2, 2, 2, 2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[1]),
        ..cbit_shape(12, 3, &[2, 2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[1]),
        ..cbit_shape(13, 1, &[2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[1]),
        ..cbit_shape(13, 2, &[2, 2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[1]),
        ..cbit_shape(14, 1, &[2])
    },
    CbitShape {
        tag: "2",
        u_neon: Some(&[1]),
        ..cbit_shape(15, 1, &[2])
    },
];

/// The beta that every output of a coefficient-bit family folds the eight Horner levels with, when the
/// multiply of the family reads no operand.
pub(crate) const SINGLE_LEVEL_BETA: u8 = 2;

/// Reports whether every output of a shape folds its levels with 2, which is the only multiply the
/// arithmetic form of the hook knows.
pub(crate) fn betas_powers_of2(betas: &[u8]) -> bool {
    !betas.is_empty() && betas.iter().all(|&b| b == SINGLE_LEVEL_BETA)
}

/// The beta every output of a shape shares, when one beta serves the whole shape.
pub(crate) fn betas_single(betas: &[u8]) -> Option<u8> {
    if betas.is_empty() {
        return None;
    }
    if betas[1..].iter().all(|&b| b == betas[0]) {
        Some(betas[0])
    } else {
        None
    }
}

/// The beta of every output as one line of the comment of a kernel.
pub(crate) fn betas_line(betas: &[u8]) -> String {
    betas
        .iter()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Says how the eight Horner levels of an output are read off its coefficients, in the comment of a
/// kernel. The beta of an output decides what one level of that output holds.
pub(crate) fn betas_levels(betas: &[u8]) -> String {
    if betas_powers_of2(betas) {
        return "The beta of every output is 2. Each level of an output is one bit of its \
                coefficients."
            .to_string();
    }
    match betas_single(betas) {
        Some(b) => format!(
            "The beta of every output is {b}. Each level of an output is one coordinate of its \
             coefficients in the basis of {b}."
        ),
        None => format!(
            "The betas of the {} outputs are {}, in output order. Each level of an output is one \
             coordinate of its coefficients in the basis of the beta of that output.",
            betas.len(),
            betas_line(betas)
        ),
    }
}

/// Names one of the eight XOR sums of an output.
pub(crate) fn betas_unit(betas: &[u8]) -> &'static str {
    if betas_powers_of2(betas) {
        "bit"
    } else {
        "coordinate"
    }
}

/// The shape a coefficient-bit kernel is built for. `inputs` and `outputs` are the counts of the
/// multiply. `betas` is the beta every output folds its levels with. `tag` is the part of the kernel
/// name that tells two representations of one shape apart.
/// [`CbitShape`] holds the shapes of the committed kernels, and their betas and tags are constants of
/// the generator. The search builds a kernel of a shape the generator does not hold, and the search
/// arrives at the beta of that shape itself. The spec of such a kernel therefore owns its betas.
pub(crate) struct CbitSpec {
    pub inputs: i32,
    pub outputs: i32,
    /// The beta of every output, which is 2 for every output of a shape whose target multiplies
    /// arithmetically.
    pub betas: Vec<u8>,
    /// `tag` stands behind cbit in the name of a kernel of the shape. The empty tag is the plain name.
    pub tag: String,
    /// The coefficients of the shape as the comment of a kernel names them. The name is the table of a
    /// committed shape, or the rows of a shape the generator holds no table of.
    pub coef: String,
}

impl CbitSpec {
    /// The spec of a committed shape, whose betas and tag the generator holds.
    pub(crate) fn of(s: &CbitShape) -> CbitSpec {
        CbitSpec {
            inputs: s.inputs,
            outputs: s.outputs,
            betas: s.betas.to_vec(),
            tag: s.tag.to_string(),
            coef: format!("cbitMatrix{}x{}", s.inputs, s.outputs),
        }
    }

    /// The spec of a shape that the search builds, where every output folds its levels with the same
    /// beta. The tag names that beta. The tag tells two kernels of one shape and one target apart when
    /// no other part of the setting of the kernels differs.
    pub(crate) fn beta(inputs: i32, outputs: i32, beta: u8) -> CbitSpec {
        CbitSpec {
            inputs,
            outputs,
            betas: vec![beta; outputs as usize],
            tag: beta.to_string(),
            coef: "the default parity rows of the shape".to_string(),
        }
    }
}

/// The cost of the greedy network of the shape with the beta `betas` of every output. The result
/// counts the XORs of the row sums and of the Horner steps, the multiplies of the Horner steps, and
/// the total of both.
pub(crate) fn cbit_net_cost(
    inputs: i32,
    outputs: i32,
    betas: &[u8],
) -> Result<(usize, usize, usize), String> {
    let matrix = gf_encode_matrix(inputs, outputs)?;
    let net = build_cbit_net(matrix, betas.to_vec())?;
    let xors = net.xors + net.horners;
    Ok((xors, net.muls, xors + net.muls))
}

/// The beta a coefficient-bit kernel of the search folds every output of the shape with. The search
/// takes the beta whose greedy network costs the fewest operations over every beta whose eight powers
/// are independent. Where two betas cost the same, the search takes the least of them.
/// `cbit_beta_is_the_cheap_one` checks the same rule of the betas of `CBIT_SHAPES`. The function
/// answers `None` for a shape with no beta at all.
pub(crate) fn cheapest_beta(inputs: i32, outputs: i32) -> Option<u8> {
    let betas = |beta: u8| vec![beta; outputs as usize];
    (2..=255u8)
        .filter(|&b| cbit_coords(b).is_ok())
        .filter_map(|b| Some((cbit_net_cost(inputs, outputs, &betas(b)).ok()?, b)))
        .min()
        .map(|(_, b)| b)
}

/// The network a coefficient-bit kernel of the search folds the shape with, beside the spec of the
/// shape for the family `f` of the target that runs the kernel. The greedy pass builds the network. A
/// shape whose network the search of the networks improved has a file of its own in the directory of
/// networks. Only the committed kernel of such a shape is lowered from that file. A family whose
/// multiply reads no operand knows no beta but 2, so every output of such a family takes beta 2. For
/// a family whose multiply does read an operand, every output takes the beta of the shape that costs
/// the fewest operations.
pub(crate) fn cbit_search_net(
    inputs: i32,
    outputs: i32,
    f: &CbitFamily,
) -> Result<(CbitSpec, CbitNet), String> {
    let coef = gf_encode_matrix(inputs, outputs)?;
    let beta = match f.mul_arg.is_empty() {
        true => SINGLE_LEVEL_BETA,
        false => cheapest_beta(inputs, outputs).ok_or_else(|| {
            format!("{inputs}x{outputs}: no beta of the outputs is a basis of GF(2^8)")
        })?,
    };
    let spec = CbitSpec::beta(inputs, outputs, beta);
    let net = build_cbit_net(coef, spec.betas.clone())?;
    Ok((spec, net))
}

impl CbitShape {
    /// The beta every output shares, when one beta serves the whole shape.
    pub(crate) fn single_beta(&self) -> Option<u8> {
        betas_single(self.betas)
    }

    /// The coefficients of the shape: the parity rows of its default encode matrix.
    pub(crate) fn coef(&self) -> Result<Vec<Vec<u8>>, String> {
        gf_encode_matrix(self.inputs, self.outputs)
    }

    /// The beta of every output as a vector, which the builders of a network take and may keep.
    pub(crate) fn beta_vec(&self) -> Vec<u8> {
        self.betas.to_vec()
    }

    /// The beta of every output as one line of the comment of a kernel.
    pub(crate) fn betas_line(&self) -> String {
        betas_line(self.betas)
    }

    /// The settings of the U knob of the shape for the target, which is the empty list when the
    /// target generates no kernel of the shape. Both NEON targets read the same list, because they
    /// lower the same kernels.
    fn knob_list(&self, sel: KnobSel) -> &'static [i32] {
        let list = match sel {
            KnobSel::Gfni => self.u_gfni,
            KnobSel::Gfni256 => self.u_gfni256,
            KnobSel::Neon => self.u_neon,
            KnobSel::Avx2 => self.u_avx2,
            KnobSel::Avx512Bw => self.u_avx512bw,
        };
        list.unwrap_or(&[])
    }

    /// The kernels of the shape for the target. The list holds one kernel per setting of the U knob of
    /// the shape. The list also holds the masked kernel of the bytes a call leaves, when three checks
    /// hold. The shape must ask that target for a masked kernel. The target must hold the masked hooks
    /// those bytes need. The target must generate a kernel of the shape that the masked kernel stands
    /// beside.
    pub(crate) fn variants(&self, f: &CbitFamily) -> Vec<CbitVariant> {
        let knobs = self.knob_list(f.knobs);
        let mut vs: Vec<CbitVariant> = knobs
            .iter()
            .map(|&u| CbitVariant {
                vectors: u,
                tail: false,
            })
            .collect();
        if self.asks_tail(f) && f.t.can_tail && !knobs.is_empty() {
            // A masked kernel writes the vectors of the target, whatever the kernel whose tail it
            // writes writes.
            vs.push(CbitVariant {
                vectors: 1,
                tail: true,
            });
        }
        vs
    }

    /// Reports whether the shape asks the target of `f` for a masked kernel. Only the two AVX-512
    /// targets hold the masked hooks, so the other selectors answer no.
    fn asks_tail(&self, f: &CbitFamily) -> bool {
        match f.knobs {
            KnobSel::Gfni => self.tail_gfni,
            KnobSel::Avx512Bw => self.tail_avx512bw,
            KnobSel::Gfni256 | KnobSel::Neon | KnobSel::Avx2 => false,
        }
    }

    /// The kinds of XOR of the targets that generate kernels of the shape, binary first, which are
    /// the kinds of network the shape needs.
    pub(crate) fn xor_kinds(&self) -> Vec<CbitXor> {
        let mut has = [false; 2];
        for f in CBIT_FAMILIES {
            if !self.knob_list(f.knobs).is_empty() {
                has[f.xor as usize] = true;
            }
        }
        let mut kinds = Vec::new();
        for k in [CbitXor::Binary, CbitXor::Ternary] {
            if has[k as usize] {
                kinds.push(k);
            }
        }
        kinds
    }
}

/// The name of the coefficient-bit kernel of the target `f` and the shape of `inputs` inputs and
/// `outputs` outputs. The kernel writes `vectors` data vectors of one input per iteration of its block
/// loop. With `tail` set, the name is that of the masked kernel of the bytes a call leaves. The masked
/// kernel stands beside the kernel of the shape and writes one data vector at a time. `tag` stands
/// behind cbit in the name. The short name of `model` stands behind the knobs. A variant of the search
/// tells the builds of one setting of a shape apart by that model name. The committed kernel of a
/// shape names its own tag and no model.
fn cbit_kernel_name(
    f: &CbitFamily,
    inputs: i32,
    outputs: i32,
    tag: &str,
    vectors: i32,
    tail: bool,
    model: Option<&Model>,
) -> String {
    let mut tail_name = format!("cbit{tag}");
    if tail {
        // A masked kernel writes the vectors of the target. The name of the masked kernel therefore
        // holds no U-knob setting. A U-knob setting would otherwise name the masked kernel and the
        // kernel whose tail the masked kernel writes alike.
        tail_name.push_str("_tail");
    } else {
        tail_name.push_str(&format!("_u{vectors}"));
    }
    if let Some(m) = model {
        tail_name.push('_');
        tail_name.push_str(m.short);
    }
    Kernel::kernel_name(f.t, inputs, outputs, &tail_name)
}

/// The names of the coefficient-bit kernels that the lower command writes for an architecture. These
/// are the kernels of the committed files of the package. The generated file of the search lives in
/// the same package as those files. The file of the search must not declare one of these names a
/// second time.
pub(crate) fn cbit_kernel_names(goarch: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for f in CBIT_FAMILIES {
        if f.t.goarch != goarch {
            continue;
        }
        for sh in CBIT_SHAPES {
            for v in sh.variants(f) {
                names.push(cbit_kernel_name(
                    f, sh.inputs, sh.outputs, sh.tag, v.vectors, v.tail, None,
                ));
            }
        }
    }
    names
}

/// One kernel of a shape of the coefficient-bit family. `vectors` is the setting of the U knob of the
/// kernel. `tail` marks the masked kernel of the bytes a call leaves below its last whole iteration.
pub(crate) struct CbitVariant {
    pub vectors: i32,
    pub tail: bool,
}

/// Which count of U-knob settings of a shape a family reads. The two NEON targets read one list.
#[derive(Clone, Copy)]
pub(crate) enum KnobSel {
    Gfni,
    Gfni256,
    Neon,
    Avx2,
    Avx512Bw,
}

/// One target of the coefficient-bit family: the target, and how the multiply by the beta of an
/// output is written for it.
pub(crate) struct CbitFamily {
    pub t: &'static Target,
    /// The kind of XOR the target has, which picks the network its kernels are built from.
    pub xor: CbitXor,
    /// `mul2` is the hook that multiplies every byte of a data vector by the beta of an output.
    /// `mul_arg` is the name of the operand that hook reads beside the vector, empty for the hook that
    /// reads none. A hook that reads none is arithmetic and multiplies by 2 alone. The betas of such a
    /// family are therefore the powers of two.
    pub mul2: &'static str,
    pub mul_arg: &'static str,
    /// The words that name the instructions of the multiply in the comment of a kernel. `phrase` says
    /// how the kernel multiplies. `step` names one such multiply in the sentence of Horner's rule.
    /// `mul_noun` names the multiplies of the network, and `table_noun` names the multiplies of the
    /// kernel table.
    pub phrase: &'static str,
    pub step: &'static str,
    pub mul_noun: &'static str,
    pub table_noun: &'static str,
    /// The count of U-knob settings of a shape the family reads.
    pub knobs: KnobSel,
}

/// The targets the coefficient-bit kernels are written for. A GFNI target multiplies by a beta with the
/// affine transform by the bit matrix of that beta, on the registers of the target. A table kernel of
/// the same target uses the same instruction with the matrix of a coefficient. The NEON and AVX2
/// targets multiply by 2 with a shift, a mask and an XOR. That multiply needs no table at all, so
/// those targets know no beta but 2. The two GFNI targets, the AVX2 target and the AVX-512BW target
/// share one pair of files of the amd64 architecture. The two NEON targets share the pair of files of
/// arm64.
pub(crate) static CBIT_FAMILIES: &[&CbitFamily] = &[
    &CbitFamily {
        t: &crate::kernels::GFNI512,
        xor: CbitXor::Ternary,
        mul2: "@mul",
        mul_arg: "%mb",
        phrase: "with the AVX-512 GFNI affine transform",
        step: "an affine transform by 2",
        mul_noun: "affine transforms",
        table_noun: "affine transforms",
        knobs: KnobSel::Gfni,
    },
    // The 256-bit GFNI family is for the x86 CPUs that have GFNI with 256-bit AVX and no AVX-512.
    // Without these kernels the package runs the AVX2 kernels below on such a CPU. The multiply by 2
    // of the AVX2 family costs four instructions.
    &CbitFamily {
        t: &crate::kernels::GFNI256,
        xor: CbitXor::Binary,
        mul2: "@mul",
        mul_arg: "%mb",
        phrase: "with the GFNI affine transform of a 256-bit register",
        step: "an affine transform by 2",
        mul_noun: "affine transforms",
        table_noun: "affine transforms",
        knobs: KnobSel::Gfni256,
    },
    &CbitFamily {
        t: &crate::kernels::NEON,
        xor: CbitXor::Ternary,
        mul2: "@mul2",
        mul_arg: "",
        phrase: "with a shift, a mask and an XOR",
        step: "a shift for the top bit, a mask of the reduction and an XOR",
        mul_noun: "multiplies by 2",
        table_noun: "multiplies by a coefficient",
        knobs: KnobSel::Neon,
    },
    // The NEON family of the cores without SHA3 does the same multiplies. It joins its sums with
    // binary XORs, because those cores have no ternary XOR.
    &CbitFamily {
        t: &crate::kernels::NEON_NOSHA3,
        xor: CbitXor::Binary,
        mul2: "@mul2",
        mul_arg: "",
        phrase: "with a shift, a mask and an XOR",
        step: "a shift for the top bit, a mask of the reduction and an XOR",
        mul_noun: "multiplies by 2",
        table_noun: "multiplies by a coefficient",
        knobs: KnobSel::Neon,
    },
    // The AVX2 family is for the x86 servers that have AVX2 and neither AVX-512 nor GFNI. Without
    // these kernels the package runs the table kernels on such a server. The table kernel of that
    // target does two vpshufb lookups per input and output.
    &CbitFamily {
        t: &crate::kernels::AVX2,
        xor: CbitXor::Binary,
        mul2: "@mul2",
        mul_arg: "",
        phrase: "with a shift, a mask and an XOR",
        step: "a shift for the top bit, a mask of the reduction and an XOR",
        mul_noun: "multiplies by 2",
        table_noun: "pairs of vpshufb lookups",
        knobs: KnobSel::Avx2,
    },
    // The AVX-512BW family is for the x86 servers that have AVX-512 and neither form of GFNI. On such
    // a server the doubling of a byte reaches the mask register of a masked XOR, not an affine
    // transform. One data vector of the AVX-512BW target holds twice the bytes of one data vector of
    // the AVX2 target.
    &CbitFamily {
        t: &crate::kernels::AVX512BW,
        xor: CbitXor::Ternary,
        mul2: "@mul2",
        mul_arg: "",
        phrase: "with an add, a mask of the sign bits and a masked XOR",
        step:
            "a vpaddb of the vector with itself, a vpmovb2m of its sign bits into a mask register \
               and a masked XOR with the reduction",
        mul_noun: "multiplies by 2",
        table_noun: "pairs of vpshufb lookups",
        knobs: KnobSel::Avx512Bw,
    },
];

impl CbitFamily {
    /// The line of MLIR that multiplies every byte of `d` by a beta into `name`. The line calls the
    /// hook of the family with the vector type of the target. When the hook reads an operand beside
    /// the vector, the line passes `arg` as that operand.
    fn mul_call(&self, name: &str, d: &str, vec: &str, arg: &str) -> String {
        if self.mul_arg.is_empty() {
            return format!(
                "    {name} = func.call {}({d}) : ({vec}) -> {vec}\n",
                self.mul2
            );
        }
        format!(
            "    {name} = func.call {}({d}, {arg}) : ({vec}, {vec}) -> {vec}\n",
            self.mul2
        )
    }

    /// Names one multiply of Horner's rule in the comment of a kernel of the shape.
    fn step_text(&self, betas: &[u8]) -> String {
        if self.mul_arg.is_empty() || betas_powers_of2(betas) {
            return self.step.to_string();
        }
        match betas_single(betas) {
            Some(b) => format!("an affine transform by beta {b}"),
            None => "an affine transform by the beta of the output".to_string(),
        }
    }
}

/// The start of the names of the generated files of the coefficient-bit kernels, one pair per
/// architecture. The name of a Go file ends in its architecture. Each file of a pair therefore holds
/// the cbitMatrix12x4 of its own architecture, so the two definitions are never both in one build.
pub(crate) const CBIT_STEM: &str = "galois_gf256cbit";

/// One operation of the network: the XOR of two or three signals, or the affine transform of one
/// signal by the bit matrix of the beta of an output. Three operands is the widest an instruction of
/// the target is, so a network of a committed file never holds a wider gate.
#[derive(Clone, Copy, Default)]
pub(crate) struct CbitOp {
    pub src: [i32; 3],
    pub mul: bool,
    /// Tells a ternary gate from a binary gate. The third operand of a binary gate is meaningless.
    pub three: bool,
    /// The field element a multiply by multiplies with, meaningless for an XOR.
    pub cst: u8,
}

/// Names an operation, so that the work two outputs ask for is built once. The operands of an XOR are
/// in increasing order, and a multiply keeps its operand in both slots and its constant.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CbitKey {
    a: i32,
    b: i32,
    c: i32,
    mul: bool,
    three: bool,
    cst: u8,
}

/// The Horner step of one level that several outputs share: the multiply by their beta of the step one
/// level above, and the signal of the step.
#[derive(Clone, Copy, Default)]
pub(crate) struct CbitGroup {
    pub dbl: i32,
    pub h: i32,
}

/// How much work the builder shares between rows and outputs. The lowering builds the full network.
/// The tests of the family compare the full network with the other two levels. The comparison shows
/// that the three levels compute the same matrix and differ only in the number of operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CbitLevel {
    /// Shares nothing. Every row and every Horner step is built again for the output that asks for
    /// it, even when another output asks for the same work.
    None,
    /// Builds identical rows once, as plain chains of XORs, and shares the Horner steps of a common
    /// prefix. It leaves out Paar's pair elimination.
    Naive,
    /// The greedy network of the generator: the shared rows and Horner steps, and Paar's pair
    /// elimination on top. Most of the saved XORs come from the pair elimination.
    Full,
}

/// The network of a shape: the operations in the order that produces their signals, the XOR sum of
/// every coefficient row, and the Horner steps of every level.
pub(crate) struct CbitNet {
    pub inputs: i32,
    pub outputs: i32,
    pub coef: Vec<Vec<u8>>,
    /// `beta[i]` is the field element every level of output i is folded with. The coordinates of a
    /// coefficient in the basis 1, beta, beta^2, ..., beta^7 are the bits of the rows of its output.
    pub beta: Vec<u8>,
    pub ops: Vec<CbitOp>,
    seen: HashMap<CbitKey, i32>,
    /// `fresh` makes every use of an operation build a new one. Only the none level sets it, and the
    /// zero value shares, which is what every other builder of the package needs.
    fresh: bool,
    /// `y[i][k]` is the signal of the XOR sum of the inputs whose coefficient in output i has
    /// coordinate bit k set. `id[i][k]` numbers the distinct set of input registers of that sum. The
    /// number is -1 for the set that holds none.
    pub y: Vec<Vec<i32>>,
    pub id: Vec<Vec<i32>>,
    /// `groups[k]` holds the distinct Horner steps of level k, and `group[i][k]` the one output i
    /// takes at that level.
    pub groups: Vec<Vec<Rc<CbitGroup>>>,
    pub group: Vec<Vec<Rc<CbitGroup>>>,
    /// `out[i]` is the signal of the output of the shape, the Horner step of level 0.
    pub out: Vec<i32>,
    /// The ones of the eight rows of every output, the rows that differ, the XORs that build the sums,
    /// the multiplies by 2 and the XORs of the Horner steps.
    pub ones: usize,
    pub distinct: usize,
    pub xors: usize,
    pub muls: usize,
    pub horners: usize,
    /// What an output of the shape reaches: the binary and ternary XOR gates and the
    /// multiplies. `count_live` writes them, and a network read from a committed file sets xors and
    /// muls from them.
    pub xor2: usize,
    pub xor3: usize,
    pub mul_live: usize,
    /// Marks the operations an output reaches, which are the only ones a file of the nets directory
    /// writes down.
    pub live: Vec<bool>,
    /// The file the network was read from, empty for the network of the greedy pass.
    pub path: String,
}

impl CbitNet {
    /// A network with no operations, for the coefficients and the betas of a shape.
    pub(crate) fn new(coef: Vec<Vec<u8>>, beta: Vec<u8>) -> Self {
        let outputs = coef.len();
        let inputs = coef.first().map_or(0, |row| row.len());
        CbitNet {
            inputs: inputs as i32,
            outputs: outputs as i32,
            coef,
            beta,
            ops: Vec::new(),
            seen: HashMap::new(),
            fresh: false,
            y: vec![vec![ZERO_SIGNAL; 8]; outputs],
            id: vec![vec![0; 8]; outputs],
            groups: (0..8).map(|_| Vec::new()).collect(),
            group: (0..outputs)
                .map(|_| (0..8).map(|_| Rc::new(CbitGroup::default())).collect())
                .collect(),
            out: vec![ZERO_SIGNAL; outputs],
            ones: 0,
            distinct: 0,
            xors: 0,
            muls: 0,
            horners: 0,
            xor2: 0,
            xor3: 0,
            mul_live: 0,
            live: Vec::new(),
            path: String::new(),
        }
    }

    /// The signal of the operation of `a` and `b`, adding the operation to the network when it holds
    /// no such one yet.
    fn cbit_of(&mut self, a: i32, b: i32, mul: bool, cst: u8) -> i32 {
        self.cbit_share(a, b, mul, cst, true)
    }

    /// `cbit_of` with the sharing made explicit. The network reuses an operation it already holds only
    /// when `share` is true and the network itself shares. The naive level builds the chains of its
    /// rows with share false, so that every row keeps a chain of its own.
    fn cbit_share(&mut self, a: i32, b: i32, mul: bool, cst: u8, share: bool) -> i32 {
        let (mut a, mut b) = (a, b);
        if mul {
            if a == ZERO_SIGNAL {
                return ZERO_SIGNAL;
            }
            b = a;
        } else {
            if a == ZERO_SIGNAL {
                return b;
            }
            if b == ZERO_SIGNAL {
                return a;
            }
            if a == b {
                return ZERO_SIGNAL;
            }
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
        }
        let share = share && !self.fresh;
        let key = CbitKey {
            a,
            b,
            c: 0,
            mul,
            three: false,
            cst,
        };
        if share {
            if let Some(&s) = self.seen.get(&key) {
                return s;
            }
        }
        self.ops.push(CbitOp {
            src: [a, b, 0],
            mul,
            three: false,
            cst,
        });
        let s = self.inputs + self.ops.len() as i32 - 1;
        if share {
            self.seen.insert(key, s);
        }
        s
    }

    /// The signal of the XOR of a list of signals. The zeros go away and equal operands cancel each
    /// other, so that a sum which cancels to nothing or to one signal asks for no instruction. A sum
    /// of three signals is one ternary gate, which is one instruction of the target, and a
    /// wider sum is a chain of binary gates.
    pub(crate) fn xor_of_signals(&mut self, sigs: &[i32]) -> i32 {
        let mut list: Vec<i32> = sigs.iter().copied().filter(|&s| s != ZERO_SIGNAL).collect();
        list.sort_unstable();
        let mut cleared: Vec<i32> = Vec::with_capacity(list.len());
        let mut i = 0;
        while i < list.len() {
            if i + 1 < list.len() && list[i] == list[i + 1] {
                i += 2;
                continue;
            }
            cleared.push(list[i]);
            i += 1;
        }
        match cleared.len() {
            0 => ZERO_SIGNAL,
            1 => cleared[0],
            2 => self.xor_of(cleared[0], cleared[1]),
            3 => {
                let key = CbitKey {
                    a: cleared[0],
                    b: cleared[1],
                    c: cleared[2],
                    mul: false,
                    three: true,
                    cst: 0,
                };
                if let Some(&s) = self.seen.get(&key) {
                    return s;
                }
                self.ops.push(CbitOp {
                    src: [cleared[0], cleared[1], cleared[2]],
                    mul: false,
                    three: true,
                    cst: 0,
                });
                let s = self.inputs + self.ops.len() as i32 - 1;
                self.seen.insert(key, s);
                s
            }
            _ => {
                // A sum wider than one instruction is folded from the left, the way the tree of a row
                // is.
                let mut cur = cleared[0];
                for &s in &cleared[1..] {
                    cur = self.xor_of(cur, s);
                }
                cur
            }
        }
    }

    /// The signal of the XOR of two signals.
    fn xor_of(&mut self, a: i32, b: i32) -> i32 {
        self.cbit_of(a, b, false, 0)
    }

    /// The signal of `a` multiplied by the field element `c`.
    pub(crate) fn mul_of(&mut self, a: i32, c: u8) -> i32 {
        self.cbit_of(a, 0, true, c)
    }

    /// Counts the ones of the eight rows of every output. The function also numbers the distinct sets
    /// of input registers those rows ask for. A network of the family has to build exactly those sets.
    pub(crate) fn cbit_rows(&mut self) {
        let mut ids: HashMap<Vec<i32>, usize> = HashMap::new();
        for i in 0..self.outputs as usize {
            let coord = cbit_coords(self.beta[i]).expect("the beta of a shape is a basis");
            for k in 0..8 {
                let set: Vec<i32> = (0..self.inputs)
                    .filter(|&j| coord[self.coef[i][j as usize] as usize] & (1 << k) != 0)
                    .collect();
                self.ones += set.len();
                if set.is_empty() {
                    self.id[i][k] = -1;
                    continue;
                }
                let n = ids.len();
                let id = *ids.entry(set).or_insert(n);
                self.id[i][k] = id as i32;
            }
        }
        self.distinct = ids.len();
    }

    /// Counts what an output of the shape reaches: the XOR gates by width and the multiplies. A gate
    /// no output reaches was written down without a use and costs nothing, because the emitter writes
    /// the operations the outputs of the shape ask for and nothing else.
    pub(crate) fn count_live(&mut self) {
        let mut live = vec![false; self.ops.len()];
        let mut mark: Vec<i32> = self.out.clone();
        while let Some(signal) = mark.pop() {
            if signal == ZERO_SIGNAL || signal < self.inputs {
                continue;
            }
            let i = (signal - self.inputs) as usize;
            if live[i] {
                continue;
            }
            live[i] = true;
            mark.push(self.ops[i].src[0]);
            if !self.ops[i].mul {
                mark.push(self.ops[i].src[1]);
                if self.ops[i].three {
                    mark.push(self.ops[i].src[2]);
                }
            }
        }
        self.xor2 = 0;
        self.xor3 = 0;
        self.mul_live = 0;
        for (i, op) in self.ops.iter().enumerate() {
            if !live[i] {
                continue;
            }
            if op.mul {
                self.mul_live += 1;
            } else if op.three {
                self.xor3 += 1;
            } else {
                self.xor2 += 1;
            }
        }
        self.live = live;
    }

    /// The value of every signal of the network on one word of every input, which is one eight byte
    /// block of a shard.
    pub(crate) fn eval_word(&self, input: &[u64]) -> Vec<u64> {
        let mut val: Vec<u64> = Vec::with_capacity(self.inputs as usize + self.ops.len());
        val.extend_from_slice(input);
        for op in &self.ops {
            let v = if op.mul {
                crate::gf::naive_word(&[op.cst], &[val[op.src[0] as usize]])
            } else if op.three {
                val[op.src[0] as usize] ^ val[op.src[1] as usize] ^ val[op.src[2] as usize]
            } else {
                val[op.src[0] as usize] ^ val[op.src[1] as usize]
            };
            val.push(v);
        }
        val
    }

    /// The word a signal holds in the table of `eval_word`.
    pub(crate) fn value_at(&self, val: &[u64], s: i32) -> u64 {
        if s == ZERO_SIGNAL {
            0
        } else {
            val[s as usize]
        }
    }
}

/// The network of the shape with the parity rows `coef`, folded with the beta of every output.
/// `coef[i][j]` is the coefficient of input j of output i. The builder shares all the work it knows
/// how to share.
pub(crate) fn build_cbit_net(coef: Vec<Vec<u8>>, beta: Vec<u8>) -> Result<CbitNet, String> {
    build_cbit_net_level(coef, beta, CbitLevel::Full)
}

/// The network of the shape at one sharing level. The three levels compute the same matrix and differ
/// only in the number of operations.
pub(crate) fn build_cbit_net_level(
    coef: Vec<Vec<u8>>,
    beta: Vec<u8>,
    level: CbitLevel,
) -> Result<CbitNet, String> {
    let mut n = CbitNet::new(coef, beta);
    n.fresh = level == CbitLevel::None;
    // The coordinates of the betas, which every row of the shape is read through. A beta that is no
    // basis is an error of the caller: no coordinate of an element is then settled.
    let coords: Vec<[u8; 256]> = n
        .beta
        .iter()
        .map(|&b| cbit_coords(b))
        .collect::<Result<Vec<_>, _>>()?;

    // The rows of every output: the inputs whose coefficient holds the coordinate bit of the level, in
    // the basis of the beta of the output. Above the none level, the sets that several rows have in
    // common are kept once.
    let mut ids: HashMap<Vec<i32>, usize> = HashMap::new();
    let mut sets: Vec<Vec<i32>> = Vec::new();
    for i in 0..n.outputs as usize {
        for k in 0..8 {
            let set: Vec<i32> = (0..n.inputs)
                .filter(|&j| coords[i][n.coef[i][j as usize] as usize] & (1 << k) != 0)
                .collect();
            n.ones += set.len();
            if set.is_empty() {
                n.id[i][k] = -1;
                continue;
            }
            let fresh_id = !ids.contains_key(&set) || level == CbitLevel::None;
            if fresh_id {
                let id = sets.len();
                if level != CbitLevel::None {
                    ids.insert(set.clone(), id);
                }
                sets.push(set);
                n.id[i][k] = id as i32;
                continue;
            }
            n.id[i][k] = ids[&set] as i32;
        }
    }
    n.distinct = sets.len();

    // The sums of the distinct rows. At the full level, the pairs that several of them hold first turn
    // into signals of their own. Then the chains finish what each row still holds.
    let mut held: Vec<Vec<i32>> = sets;
    if level == CbitLevel::Full {
        paar(&mut n, &mut held);
    }
    let tops: Vec<i32> = held
        .iter()
        .map(|r| n.tree(r, level == CbitLevel::Full))
        .collect();
    for i in 0..n.outputs as usize {
        for k in 0..8 {
            n.y[i][k] = if n.id[i][k] < 0 {
                ZERO_SIGNAL
            } else {
                tops[n.id[i][k] as usize]
            };
        }
    }
    n.xors = n.ops.len();

    // The Horner steps, from the top level down. Two outputs take the same step of a level when their
    // beta, their rows from that level upward and their parent of the rule are all the same. These
    // are the outputs that share a prefix. The multiply under such a prefix is one operation for all
    // of them.
    for k in (0..8).rev() {
        let mut here: HashMap<Vec<i32>, Rc<CbitGroup>> = HashMap::new();
        for i in 0..n.outputs as usize {
            // The key of a group is its beta followed by its rows from the level upward, which is what
            // two outputs have to agree on to be the same work.
            let mut key = vec![n.beta[i] as i32];
            key.extend_from_slice(&n.id[i][k..]);
            let g = match here.get(&key) {
                Some(g) => g.clone(),
                None => {
                    // The multiply of a group of the top level is never named. The field
                    // therefore keeps the zero of an unset number, which is the signal of
                    // input 0. The emitter writes the load of input 0 and LLVM drops the
                    // load again.
                    let mut g = CbitGroup {
                        dbl: 0,
                        h: n.y[i][k],
                    };
                    if k < 7 {
                        let above = n.group[i][k + 1].h;
                        g.dbl = n.mul_of(above, n.beta[i]);
                        g.h = n.xor_of(g.dbl, n.y[i][k]);
                    }
                    let g = Rc::new(g);
                    here.insert(key, g.clone());
                    n.groups[k].push(g.clone());
                    g
                }
            };
            n.group[i][k] = g;
            if k == 0 {
                n.out[i] = n.group[i][k].h;
            }
        }
    }
    for op in &n.ops[n.xors..] {
        if op.mul {
            n.muls += 1;
        } else {
            n.horners += 1;
        }
    }
    n.count_live();
    Ok(n)
}

/// Runs the greedy common-pair elimination over the rows. While one pair of signals occurs in at
/// least two rows, one XOR turns that pair into a signal of its own. Every row that held the pair
/// holds the new signal in place of the two. The function returns what the rows hold when no pair is
/// left to take.
fn paar(n: &mut CbitNet, rows: &mut [Vec<i32>]) {
    loop {
        // The pairs every row holds, with how many rows hold each of them. The pair to take is the one
        // the most rows hold, and the least of a tie, which is what the loop below picks.
        let mut count: HashMap<(i32, i32), usize> = HashMap::new();
        for r in rows.iter() {
            for i in 0..r.len() {
                for j in i + 1..r.len() {
                    *count.entry((r[i], r[j])).or_insert(0) += 1;
                }
            }
        }
        let best = count
            .iter()
            .filter(|(_, &c)| c >= 2)
            .map(|(&p, &c)| (c, p))
            .max_by(|(c1, p1), (c2, p2)| c1.cmp(c2).then_with(|| p2.cmp(p1)));
        let Some((_, best)) = best else {
            return;
        };
        let (a, b) = best;
        let s = n.xor_of(a, b);
        for r in rows.iter_mut() {
            if !cbit_has(r, a) || !cbit_has(r, b) {
                continue;
            }
            let mut left: Vec<i32> = r.iter().copied().filter(|&v| v != a && v != b).collect();
            // A row that already held the new signal held it together with the pair that makes it,
            // which is the same value twice over: the row loses all three.
            if cbit_has(&left, s) {
                left.retain(|&v| v != s);
            } else {
                left.push(s);
            }
            left.sort_unstable();
            *r = left;
        }
    }
}

/// Reports whether the sorted set holds `v`.
fn cbit_has(set: &[i32], v: i32) -> bool {
    set.binary_search(&v).is_ok()
}

impl CbitNet {
    /// Sums the signals one row holds left to right with binary XORs and returns the signal of the
    /// row. The signal is zero for the row that holds nothing, and the one signal itself for the row
    /// that holds one signal. With `share` false the builder builds the chain again. No chain of
    /// another row then supplies a part of that chain.
    fn tree(&mut self, r: &[i32], share: bool) -> i32 {
        match r.len() {
            0 => ZERO_SIGNAL,
            1 => r[0],
            _ => {
                let mut cur = self.cbit_share(r[0], r[1], false, 0, share);
                for &s in &r[2..] {
                    cur = self.cbit_share(cur, s, false, 0, share);
                }
                cur
            }
        }
    }
}

/// The kernel of the coefficient-bit family of the target `f` and the shape `s`, built from the network
/// `n`. The kernel writes `vectors` data vectors of one input per iteration of its block loop. With
/// `tail` set, the kernel is the masked kernel of the bytes a call of the shape leaves below its last
/// whole iteration. The masked kernel writes one data vector at a time and masks the bytes the call
/// does not reach. With `model` set, the kernel is lowered for that scheduling model. The kernel then
/// names the model behind the knobs of its own name, as a variant of the search does. The committed
/// kernel of a shape is lowered for the model of its target and names no model.
pub(crate) fn cbit_kernel(
    f: &CbitFamily,
    s: &CbitSpec,
    vectors: i32,
    tail: bool,
    n: &CbitNet,
    model: Option<&'static Model>,
) -> Kernel {
    let vectors = if tail { 1 } else { vectors };
    let name = cbit_kernel_name(f, s.inputs, s.outputs, &s.tag, vectors, tail, model);
    let mut k = Kernel::blank(f.t, s.inputs, s.outputs, vectors, tail, name.clone());
    k.mcpu = model.map(|m| m.mcpu);
    let doc = cbit_doc_text(&k, n, f, s);
    k.declare(doc);
    k.body = Some(cbit_body(n, f, &name, vectors, tail));
    k
}

/// The comment of the Go declaration of the glue of `k`. The coefficients are the ones the network was
/// built for, so the text names the counts of the network in place of the matrix the kernel does not
/// read.
pub(crate) fn cbit_doc_text(k: &Kernel, n: &CbitNet, f: &CbitFamily, s: &CbitSpec) -> String {
    let betas = &s.betas;
    let codes = if k.masked {
        format!("The kernel codes {}. ", crate::kernels::TAIL_BYTES_TEXT)
    } else {
        String::new()
    };
    let left = if k.masked {
        crate::kernels::MASKED_LEFT_TEXT.to_string()
    } else {
        crate::kernels::left_text(k)
    };
    format!(
        "{} takes {} inputs and produces {} {} of the default encode matrix of the shape. {}One \
         pass of the block loop covers {} bytes, and the kernel multiplies {}. The coefficients are \
         those of {}. {} A level XORs the inputs whose coefficient holds the {} of that level. A \
         level's sum goes through {}. The levels fold into one another by XOR, from the top level \
         down. The network of the shape needs {} {} and {} XORs per data vector. A table kernel of \
         the same shape needs {} {} per data vector. No kernel of the family reads matrix. Every \
         kernel of the package takes matrix, so the glue of a coefficient-bit kernel takes matrix \
         too. {}",
        k.name,
        k.inputs,
        k.outputs,
        plural(k.outputs as i64, "output"),
        codes,
        k.bytes(),
        f.phrase,
        s.coef,
        betas_levels(betas),
        betas_unit(betas),
        f.step_text(betas),
        n.muls,
        f.mul_noun,
        n.xors + n.horners,
        k.inputs * k.outputs,
        f.table_noun,
        left,
    )
}

/// The Go declaration of the coefficient table the network of the shape was built for, so that a
/// dispatch can compare it with the matrix of an encoder.
fn cbit_table(coef: &[Vec<u8>]) -> String {
    let outputs = coef.len();
    let inputs = coef[0].len();
    let name = format!("cbitMatrix{inputs}x{outputs}");
    let noun = plural(outputs as i64, "output");
    let mut b = format!(
        "// {name} holds the parity rows of the default encode matrix of\n\
         // {inputs} inputs and {outputs} {noun}.\n\
         // {name}[i][j] is the coefficient of input j of output i. The kernels of the\n\
         // coefficient-bit family were built for these coefficients and no others.\n\
         var {name} = [{outputs}][{inputs}]byte{{\n"
    );
    for row in coef {
        b.push('\t');
        b.push('{');
        for (j, c) in row.iter().enumerate() {
            if j > 0 {
                b.push_str(", ");
            }
            b.push_str(&format!("0x{c:02x}"));
        }
        b.push_str("},\n");
    }
    b.push_str("}\n");
    b
}

/// Names a shape of the family by its counts of inputs and outputs, which is what one coefficient
/// table of the generated file covers.
#[derive(PartialEq, Eq)]
struct CbitTableKey {
    inputs: usize,
    outputs: usize,
}

/// The coefficient tables of the architecture. The tool writes one table for every shape that a target
/// of that architecture writes a kernel for. A table stands once, ahead of the declarations of the
/// kernels that were built for it. The function `gf256CbitTable` follows the tables, so that the
/// package finds the table of a shape without a list of its own.
pub(crate) fn cbit_tables(goarch: &str) -> String {
    let mut tables: Vec<String> = Vec::new();
    let mut done: Vec<CbitTableKey> = Vec::new();
    for sh in CBIT_SHAPES {
        let key = CbitTableKey {
            inputs: sh.inputs as usize,
            outputs: sh.outputs as usize,
        };
        if done.contains(&key) {
            continue;
        }
        if CBIT_FAMILIES
            .iter()
            .any(|f| f.t.goarch == goarch && !sh.knob_list(f.knobs).is_empty())
        {
            done.push(key);
            tables.push(cbit_table(&sh.coef().expect("the matrix of a shape")));
        }
    }
    tables.push(cbit_lookup(&done));
    tables.join("\n")
}

/// The Go function that gives the parity rows of the shapes with a table. Where one parity count serves
/// every shape of the family, the guard on that count stands ahead of the switch over the count of
/// data shards. Where the family holds more than one parity count, each case of the switch narrows the
/// count of data shards first and the count of parity shards after it.
fn cbit_lookup(keys: &[CbitTableKey]) -> String {
    let mut b = String::new();
    b.push_str(
        "// gf256CbitTable returns the parity rows of the default encode matrix of inputs data shards \
         and\n\
         // outputs parity shards. The coefficient-bit kernels of a shape were built for these rows. \
         The\n\
         // function returns nil for a shape without such kernels.\n\
         func gf256CbitTable(inputs, outputs int) [][]byte {\n",
    );
    let shared = !keys.is_empty() && keys.iter().all(|k| k.outputs == keys[0].outputs);
    if shared {
        b.push_str(&format!(
            "\tif outputs != {} {{\n\t\treturn nil\n\t}}\n",
            keys[0].outputs
        ));
    }
    // The switch holds one case per count of data shards, which the shapes of the family can share.
    // The rows of a shape follow the name of its table.
    let rows_of = |k: &CbitTableKey| {
        let rows: Vec<String> = (0..k.outputs)
            .map(|i| format!("cbitMatrix{}x{}[{i}][:]", k.inputs, k.outputs))
            .collect();
        format!("[][]byte{{{}}}", rows.join(", "))
    };
    let mut by_inputs: Vec<usize> = Vec::new();
    for k in keys {
        if !by_inputs.contains(&k.inputs) {
            by_inputs.push(k.inputs);
        }
    }
    b.push_str("\tswitch inputs {\n");
    for &in_count in &by_inputs {
        let group: Vec<&CbitTableKey> = keys.iter().filter(|k| k.inputs == in_count).collect();
        b.push_str(&format!("\tcase {in_count}:\n"));
        if shared {
            b.push_str(&format!("\t\treturn {}\n", rows_of(group[0])));
            continue;
        }
        if group.len() == 1 {
            b.push_str(&format!(
                "\t\tif outputs != {} {{\n\t\t\treturn nil\n\t\t}}\n",
                group[0].outputs
            ));
            b.push_str(&format!("\t\treturn {}\n", rows_of(group[0])));
            continue;
        }
        for k in &group {
            b.push_str(&format!(
                "\t\tif outputs == {} {{\n\t\t\treturn {}\n\t\t}}\n",
                k.outputs,
                rows_of(k)
            ));
        }
        b.push_str("\t\treturn nil\n");
    }
    b.push_str("\t}\n\treturn nil\n}\n");
    b
}

/// The MLIR of the coefficient-bit kernel of the network on the target `f`. The body holds the block
/// loop of the shared body, the loads and stores of that target, and the network of the shape. The
/// emitter runs the network once per data vector, one level of the rule at a time, from the top down.
/// A masked body reads and writes its data vectors through the masked hooks of the target. The masked
/// hooks reach no byte at or above the end of the call.
fn cbit_body(n: &CbitNet, f: &CbitFamily, name: &str, vectors: i32, masked: bool) -> String {
    let width = f.t.width;
    let vec = format!("vector<{width} x i8>");
    let mut e = CbitEmit {
        f,
        vec,
        pre: String::new(),
        val: vec![String::new(); n.inputs as usize + n.ops.len()],
        load: vec![String::new(); n.inputs as usize],
        input: vec![String::new(); n.inputs as usize],
        out_ptr: vec![String::new(); n.outputs as usize],
        consts: HashMap::new(),
        zero_v: String::new(),
        mats: HashMap::new(),
        masked,
        next: 0,
    };
    let c0 = e.konst(0);
    let c1 = e.konst(1);
    let c_b = e.konst(width * vectors);

    // The matrix operand of the affine transform. The operand holds the 8x8 bit matrix of the beta of
    // an output in each of the 64-bit words the instruction reads. The target of the family spreads
    // one coefficient of the coding matrix over its operand words the same way. A target whose hook
    // needs no operand has no matrix vector, because its multiply is arithmetic, and the betas of such
    // a shape are the powers of two.
    if !f.mul_arg.is_empty() {
        let lane_type = format!("vector<{} x i64>", f.t.lanes);
        for &b in &n.beta {
            if e.mats.contains_key(&b) {
                continue;
            }
            let w = e.new_name();
            e.pre.push_str(&format!(
                "  {w} = arith.constant 0x{:016x} : i64\n",
                gf_affine(b)
            ));
            let v = e.new_name();
            e.pre.push_str(&format!(
                "  {v} = vector.broadcast {w} : i64 to {lane_type}\n"
            ));
            let name = format!("{}{}", f.mul_arg, b);
            e.pre.push_str(&format!(
                "  {name} = vector.bitcast {v} : {lane_type} to {}\n",
                e.vec
            ));
            e.mats.insert(b, name);
        }
    }

    // The data pointers of the inputs and the outputs, moved to start, outside the block loop.
    for j in 0..n.inputs as usize {
        let p = data_pointer(&mut e, "%in", j);
        e.input[j] = p;
    }
    for i in 0..n.outputs as usize {
        let p = data_pointer(&mut e, "%out", i);
        e.out_ptr[i] = p;
    }

    let mut b = String::new();
    let blocks = e.new_name();
    if masked {
        // The last data vector of a masked kernel holds only the bytes the call leaves, so its loop
        // runs over every data vector those bytes reach into.
        e.pre.push_str(&format!(
            "{}\n",
            masked_hook_call(
                MaskedHook::Tailblocks,
                &format!("  {blocks} = "),
                &[c_b.as_str()],
                &["index"],
                "index",
            )
        ));
    } else {
        e.pre
            .push_str(&format!("  {blocks} = arith.divui %n, {c_b} : index\n"));
    }
    // One iteration covers the bytes of every input the kernel writes, and the tail those bytes do not
    // fill stays as it was, as in the avo kernels.
    b.push_str(&format!("  scf.for %b = {c0} to {blocks} step {c1} {{\n"));
    b.push_str(&format!("    %o = arith.muli %b, {c_b} : index\n"));
    for u in 0..vectors {
        e.reset();
        // The bytes of the data vector of the block: the first at the offset of the block itself.
        let mut off = "%o".to_string();
        if u > 0 {
            let o = e.new_name();
            let k = e.konst(u * width);
            b.push_str(&format!("    {o} = arith.addi %o, {k} : index\n"));
            off = o;
        }
        for k in (0..8).rev() {
            for i in 0..n.outputs as usize {
                e.signal(n.y[i][k], &mut b, &off, n);
            }
            for g in &n.groups[k] {
                if g.dbl != ZERO_SIGNAL {
                    e.signal(g.dbl, &mut b, &off, n);
                }
                if g.h != ZERO_SIGNAL {
                    e.signal(g.h, &mut b, &off, n);
                }
            }
        }
        for i in 0..n.outputs as usize {
            let mut v = e.signal(n.out[i], &mut b, &off, n);
            if v.is_empty() {
                v = e.zero();
            }
            b.push_str(&e.store_call(&e.out_ptr[i].clone(), &off, &v));
        }
    }
    b.push_str("  }\n");

    let mut text =
        format!("func.func @{name}(%matrix: !p, %in: !p, %out: !p, %start: index, %n: index) {{\n");
    text.push_str(&e.pre);
    text.push_str(&b);
    text.push_str("  func.return\n}\n");
    text
}

/// The lines that name the data pointer of shard `i` of the slice `slice`, moved to the start of the
/// call, and the name of the result. The headers of the slices stay as they are while the kernel runs,
/// which is what puts the two lines of a pointer outside the block loop.
fn data_pointer(e: &mut CbitEmit<'_>, slice: &str, i: usize) -> String {
    let a = e.new_name();
    let k = e.konst(i as i32);
    e.pre.push_str(&format!(
        "  {a} = func.call @slice({slice}, {k}) : (!p, index) -> !p\n"
    ));
    let s = e.new_name();
    e.pre.push_str(&format!(
        "  {s} = func.call @at({a}, %start) : (!p, index) -> !p\n"
    ));
    s
}

/// One of the masked hooks of the target file, as `mlir/gfni512.mlir` defines them. A masked hook reads
/// or writes the bytes a call leaves below its last whole iteration. The hook takes those bytes as one
/// operand beside the operands of the access the hook stands for.
pub(crate) enum MaskedHook {
    /// Reads the data vector at an offset of a pointer, in place of the `@loadv` of the target.
    Load,
    /// Writes a data vector at an offset of a pointer, in place of the `@storev` of the target.
    Store,
    /// Counts the data vectors that hold the bytes a call leaves, which no plain hook answers.
    Tailblocks,
}

impl MaskedHook {
    /// The name the file of the target gives the hook.
    fn name(&self) -> &'static str {
        match self {
            MaskedHook::Load => "loadvm",
            MaskedHook::Store => "storevm",
            MaskedHook::Tailblocks => "tailblocks",
        }
    }

    /// The name the body of the table kernels gives the access that the hook masks, which the line the
    /// string rewriter of the lowering reads has to call. The hook that counts the data vectors of the
    /// tail masks no access of the body.
    pub(crate) fn plain_name(&self) -> Option<&'static str> {
        match self {
            MaskedHook::Load => Some("loadv"),
            MaskedHook::Store => Some("storev"),
            MaskedHook::Tailblocks => None,
        }
    }

    /// Whether the definition of the hook in the file of the target takes the operand of the bytes of
    /// the call first. The alternative is that the definition takes that operand after the operands of
    /// the access.
    fn bytes_first(&self) -> bool {
        matches!(self, MaskedHook::Tailblocks)
    }
}

/// The text of one call of a masked hook of the target file. The builder is the one place in the tool
/// that writes the operand of the bytes of the call, `%n`, and its type `index`. The `tailblocks` hook
/// takes `%n` before the width of one data vector. The two access hooks take `%n` after the pointer,
/// the offset and the value of their access. `head` is the text that stands before `func.call`. The
/// `head` names the answer of the call and is empty for the hook that answers nothing. `operands` and
/// `types` are the operands beside those bytes, with their types, in the order the hook defines them.
/// `answer` is the text after the arrow, the types the hook answers with. The emitter of the
/// coefficient-bit family and the string rewriter of the lowering both build their masked kernels with
/// this call. Both build on the definitions of the hooks in the file of the target.
pub(crate) fn masked_hook_call(
    hook: MaskedHook,
    head: &str,
    operands: &[&str],
    types: &[&str],
    answer: &str,
) -> String {
    let (bytes, bytes_type) = ("%n", "index");
    let (operands, types) = if hook.bytes_first() {
        (
            [&[bytes], operands].concat(),
            &[&[bytes_type], types].concat(),
        )
    } else {
        (
            [operands, &[bytes]].concat(),
            &[types, &[bytes_type]].concat(),
        )
    };
    format!(
        "{head}func.call @{}({}) : ({}) -> {answer}",
        hook.name(),
        operands.join(", "),
        types.join(", ")
    )
}

/// Writes the MLIR of one network of the coefficient-bit family.
struct CbitEmit<'a> {
    f: &'a CbitFamily,
    vec: String,
    pre: String,
    val: Vec<String>,
    load: Vec<String>,
    input: Vec<String>,
    out_ptr: Vec<String>,
    consts: HashMap<i32, String>,
    /// The name of the vector of the target that holds the constant zero. The emitter defines the
    /// vector once before the block loop, when a line of the network has no value to name.
    zero_v: String,
    /// The name of the vector of a target that holds the 8x8 bit matrix of a beta, which the affine
    /// transform of that beta reads. One per beta of the shape.
    mats: HashMap<u8, String>,
    /// Marks the kernel of the bytes a call leaves, whose data vectors the emitter reads and writes
    /// through the masked hooks of the target.
    masked: bool,
    next: i32,
}

impl CbitEmit<'_> {
    /// The line that reads the data vector at the offset `off` of the pointer `p` into the value named
    /// `name`. A masked kernel reads it through the masked hook of the target, which leaves every byte
    /// at or above the end of the call unread.
    fn load_call(&self, name: &str, p: &str, off: &str) -> String {
        let off = off.trim();
        if self.masked {
            return format!(
                "{}\n",
                masked_hook_call(
                    MaskedHook::Load,
                    &format!("    {name} = "),
                    &[p, off],
                    &["!p", "index"],
                    &self.vec,
                )
            );
        }
        format!(
            "    {name} = func.call @loadv({p}, {off}) : (!p, index) -> {}\n",
            self.vec
        )
    }

    /// The line that writes the data vector `v` at the offset `off` of the pointer `p`. A masked
    /// kernel writes it through the masked hook of the target, which leaves every byte at or above the
    /// end of the call as it was.
    fn store_call(&self, p: &str, off: &str, v: &str) -> String {
        let off = off.trim();
        if self.masked {
            return format!(
                "{}\n",
                masked_hook_call(
                    MaskedHook::Store,
                    "    ",
                    &[p, off, v],
                    &["!p", "index", self.vec.as_str()],
                    "()",
                )
            );
        }
        format!(
            "    func.call @storev({p}, {off}, {v}) : (!p, index, {}) -> ()\n",
            self.vec
        )
    }

    /// Forgets the values of the data vector before the one the emitter writes next.
    fn reset(&mut self) {
        for s in self.val.iter_mut() {
            s.clear();
        }
        for s in self.load.iter_mut() {
            s.clear();
        }
    }

    /// The next name of an SSA value of the emitted body.
    fn new_name(&mut self) -> String {
        self.next += 1;
        format!("%v{}", self.next)
    }

    /// The name of the index constant `v`, defining it once before the block loop.
    fn konst(&mut self, v: i32) -> String {
        if let Some(s) = self.consts.get(&v) {
            return s.clone();
        }
        let s = self.new_name();
        self.pre
            .push_str(&format!("  {s} = arith.constant {v} : index\n"));
        self.consts.insert(v, s.clone());
        s
    }

    /// The name of the vector of the target that holds the constant zero, defining it once before the
    /// block loop.
    fn zero(&mut self) -> String {
        if !self.zero_v.is_empty() {
            return self.zero_v.clone();
        }
        self.zero_v = self.new_name();
        self.pre.push_str(&format!(
            "  {} = arith.constant dense<0> : {}\n",
            self.zero_v, self.vec
        ));
        self.zero_v.clone()
    }

    /// The name that holds the signal of the network, writing what produces it before the line that
    /// uses it. The offsets of the emitted lines are those of the data vector the emitter is at, which
    /// the loads and the stores of that vector share. The empty string is the signal of the constant
    /// zero, which no line of the network produces.
    fn signal(&mut self, s: i32, b: &mut String, off: &str, n: &CbitNet) -> String {
        if s == ZERO_SIGNAL {
            return String::new();
        }
        if s < n.inputs {
            let j = s as usize;
            if self.load[j].is_empty() {
                let name = self.new_name();
                let line = self.load_call(&name, &self.input[j].clone(), off);
                b.push_str(&line);
                self.load[j] = name;
            }
            return self.load[j].clone();
        }
        if !self.val[s as usize].is_empty() {
            return self.val[s as usize].clone();
        }
        let op = n.ops[(s - n.inputs) as usize];
        let a = self.signal(op.src[0], b, off, n);
        let name = self.new_name();
        if op.mul {
            // A target whose hook reads no operand names no matrix vector, so the map holds none.
            let mats = self.mats.get(&op.cst).cloned().unwrap_or_default();
            let vec = self.vec.clone();
            let line = self.f.mul_call(&name, &a, &vec, &mats);
            b.push_str(&line);
            self.val[s as usize] = name.clone();
            return name;
        }
        let c = self.signal(op.src[1], b, off, n);
        if !op.three {
            b.push_str(&format!(
                "    {name} = arith.xori {a}, {c} : {}\n",
                self.vec
            ));
            self.val[s as usize] = name;
            return self.val[s as usize].clone();
        }
        // A ternary gate is two lines of the body, which the target folds into one ternary XOR when
        // the value of the first line has no other use.
        let d = self.signal(op.src[2], b, off, n);
        let inner = self.new_name();
        b.push_str(&format!(
            "    {inner} = arith.xori {a}, {c} : {}\n",
            self.vec
        ));
        b.push_str(&format!(
            "    {name} = arith.xori {inner}, {d} : {}\n",
            self.vec
        ));
        self.val[s as usize] = name;
        self.val[s as usize].clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cost of the greedy network of the shape folded with `betas`. The result holds the XORs of
    /// the row sums and of the Horner steps, the multiplies of the Horner steps, and the count of all
    /// of them.
    fn cost(inputs: i32, outputs: i32, betas: &[u8]) -> (usize, usize, usize) {
        cbit_net_cost(inputs, outputs, betas).expect("the beta of a shape is a basis")
    }

    /// Reports whether the target of the family writes kernels of the shape.
    fn writes(s: &CbitShape, f: &CbitFamily) -> bool {
        !s.knob_list(f.knobs).is_empty()
    }

    /// The least count of operations of a greedy network of the shape over every beta whose eight
    /// powers are independent. The scan hands one beta to every output of the shape. The count is the
    /// count of the beta `cheapest_beta` names, so that the check below holds of the beta the search
    /// picks.
    fn cheapest(inputs: i32, outputs: i32) -> usize {
        let beta =
            cheapest_beta(inputs, outputs).expect("a beta whose eight powers are independent");
        cbit_net_cost(inputs, outputs, &vec![beta; outputs as usize])
            .expect("a beta whose eight powers are independent")
            .2
    }

    /// The invariant `docs/kernels.md` states of the betas of `CBIT_SHAPES`. An entry whose targets all
    /// have GFNI carries a beta the greedy builder charges the fewest operations for. An entry that a
    /// target without GFNI runs carries beta 2, the only beta such a target multiplies with cheaply.
    /// The scan hands one beta to every output. An entry that gives its outputs betas of their own is
    /// only asked not to cost more than the cheapest of those betas.
    #[test]
    fn cbit_beta_is_the_cheap_one() {
        for s in CBIT_SHAPES {
            let shape = format!("{}x{}", s.inputs, s.outputs);
            let plain = CBIT_FAMILIES
                .iter()
                .any(|f| f.mul_arg.is_empty() && writes(s, f));
            let affine = CBIT_FAMILIES
                .iter()
                .any(|f| !f.mul_arg.is_empty() && writes(s, f));
            assert!(plain || affine, "{shape} names no target");
            if plain {
                assert!(
                    betas_powers_of2(s.betas),
                    "{shape} needs a beta of powers of two"
                );
                continue;
            }
            let (_, _, total) = cost(s.inputs, s.outputs, s.betas);
            let best = cheapest(s.inputs, s.outputs);
            match s.single_beta() {
                Some(b) => assert_eq!(total, best, "beta {b} of {shape} is no cheapest beta"),
                None => assert!(total <= best, "the scan finds a cheaper set for {shape}"),
            }
        }
        // The counts that docs/kernels.md gives for the two shapes of two and three outputs.
        let (xors, muls, total) = cost(14, 2, &[3, 3]);
        assert_eq!((xors, muls), (28, 3), "the gates of beta 3 of 14x2");
        assert_eq!(total, 31, "the operations of beta 3 of 14x2");
        assert_eq!(
            cost(14, 2, &[2, 2]).2,
            34,
            "the operations of beta 2 of 14x2"
        );
        assert_eq!(
            cost(13, 3, &[2, 2, 2]).2,
            47,
            "the operations of beta 2 of 13x3"
        );
    }
}
