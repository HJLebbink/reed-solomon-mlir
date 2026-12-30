//! The dispatch tables of the package: which kernel codes which shape on which target.
//!
//! The files of the `rows` directory at the root of the repository hold the tables, one file per
//! target. The lowering writes the kernels that a table names and no others. It writes the tables of
//! the Go package and of the Rust crate from the same lines.
//!
//! A line of a file is one of these:
//!
//! - `12x1 u2h xor` is a row: 12 inputs, 1 output, and the setting of the kernel.
//! - `pair 10x4 u1h` names the setting of a kernel pair of the grid, where the rule of [`pair_knob`]
//!   gives another one.
//!
//! A setting is `u`, the data vectors per input of one pass, and then `h` or `l`. At `h` the kernel reads
//! its coefficients before the block loop, and at `l` inside it. A coefficient-bit kernel is written
//! `cbit145_u2`, with the tag of its shape and the data vectors. A setting may end in the short name of
//! a scheduling model, as `u2l_spr`. `xor` gives the row a kernel that XORs into its outputs, and `tail`
//! gives it a masked kernel for the last bytes of a call.

use std::collections::HashMap;
use std::sync::LazyLock;

use crate::cbit::cbit_kernel_name;
use crate::kernels::{
    CORTEX_A725, GRID_BLOCK, KERNEL_TARGETS, Kernel, Knob, Model, SPR, Shape, Target, ZNVER4, knob,
    knob_h, search_knobs, shape,
};

/// The scheduling models a line may name.
const MODELS: [&Model; 3] = [&SPR, &ZNVER4, &CORTEX_A725];

/// What codes the shape of a row.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Setting {
    /// A table kernel with this setting of the two knobs.
    Table(Knob),
    /// A coefficient-bit kernel: the tag of the shape and the data vectors per input.
    Cbit(&'static str, i32),
}

/// One row of a dispatch table.
pub(crate) struct Row {
    pub shape: Shape,
    pub setting: Setting,
    pub model: Option<&'static Model>,
    pub xor: bool,
    pub tail: bool,
}

/// The lines of one file.
struct Table {
    rows: Vec<Row>,
    pairs: HashMap<(i32, i32), (Knob, Option<&'static Model>)>,
}

/// The files of all targets, in the order of `KERNEL_TARGETS`.
static TABLES: LazyLock<Vec<Table>> = LazyLock::new(|| {
    KERNEL_TARGETS
        .iter()
        .map(|t| parse(t.rows, t.models).unwrap_or_else(|e| panic!("the rows of {}: {e}", t.name)))
        .collect()
});

/// The table of one target.
fn table_of(t: &Target) -> &'static Table {
    let at = KERNEL_TARGETS.iter().position(|k| k.name == t.name);
    &TABLES[at.expect("every target stands in KERNEL_TARGETS")]
}

/// The rows of the file of a target, in the order of its lines.
pub(crate) fn rows_of(t: &Target) -> &'static [Row] {
    &table_of(t).rows
}

/// Reads the text of a file. Without `models`, the scheduling models of the lines are left out.
fn parse(text: &'static str, models: bool) -> Result<Table, String> {
    let mut table = Table {
        rows: Vec::new(),
        pairs: HashMap::new(),
    };
    for line in text.lines() {
        let bad = || format!("the line {line:?} is no row");
        let mut words = line.split_whitespace().peekable();
        let pair = words.next_if_eq(&"pair").is_some();
        let (inputs, outputs) = words
            .next()
            .and_then(|w| w.split_once('x'))
            .ok_or_else(bad)?;
        let sh = shape(
            inputs.parse().map_err(|_| bad())?,
            outputs.parse().map_err(|_| bad())?,
        );
        let (setting, model) = words.next().and_then(parse_setting).ok_or_else(bad)?;
        let model = model.filter(|_| models);
        let flags: Vec<&str> = words.collect();
        if flags.iter().any(|f| !["xor", "tail"].contains(f)) {
            return Err(bad());
        }
        if !pair {
            table.rows.push(Row {
                shape: sh,
                setting,
                model,
                xor: flags.contains(&"xor"),
                tail: flags.contains(&"tail"),
            });
        } else if let (Setting::Table(kn), []) = (setting, &flags[..]) {
            table.pairs.insert((sh.inputs, sh.outputs), (kn, model));
        } else {
            return Err(bad());
        }
    }
    Ok(table)
}

/// Reads one setting with the scheduling model it may end in.
fn parse_setting(word: &'static str) -> Option<(Setting, Option<&'static Model>)> {
    if let Some(cbit) = word.strip_prefix("cbit") {
        let (tag, vectors) = cbit.split_once("_u")?;
        return Some((Setting::Cbit(tag, vectors.parse().ok()?), None));
    }
    let (knobs, model) = match word.split_once('_') {
        None => (word, None),
        Some((knobs, short)) => (knobs, Some(*MODELS.iter().find(|m| m.short == short)?)),
    };
    let kn = match knobs.strip_prefix('u')?.split_at_checked(1)? {
        (vectors, "h") => knob(vectors.parse().ok()?, true),
        (vectors, "l") => knob(vectors.parse().ok()?, false),
        _ => return None,
    };
    Some((Setting::Table(kn), model))
}

/// The setting and the scheduling model of the kernel pair of a shape of the grid. A `pair` line decides
/// first, then the row of the shape. A shape with neither takes the first setting that `search_knobs`
/// allows. A setting may cover more than `GRID_BLOCK` bytes per pass; see [`narrow`].
fn pair_knob(t: &Target, sh: Shape) -> (Knob, Option<&'static Model>) {
    let table = table_of(t);
    if let Some(&pinned) = table.pairs.get(&(sh.inputs, sh.outputs)) {
        return pinned;
    }
    for r in table.rows.iter().filter(|r| r.shape == sh) {
        if let Setting::Table(kn) = r.setting {
            return (kn, r.model);
        }
    }
    (search_knobs(t, sh.inputs, sh.outputs)[0], None)
}

/// The setting `kn` with a pass of at most `GRID_BLOCK` bytes. That bounds the bytes a group leaves to
/// the portable kernel.
fn narrow(t: &Target, kn: Knob) -> Knob {
    knob_h(kn.vectors.min(GRID_BLOCK / t.width), kn.hoist)
}

/// The two kernels of a kernel pair: the one that writes its outputs and the one that XORs into them.
pub(crate) type Pair = (Kernel, Kernel);

/// The kernel pair of one shape of the grid, and its wide pair where the target keeps one. A coding runs
/// the wide pair over the largest multiple of its pass and the narrow pair over the rest.
pub(crate) fn grid_pair(t: &'static Target, sh: Shape) -> (Pair, Option<Pair>) {
    let (kn, model) = pair_knob(t, sh);
    let pair = |kn| {
        (
            table_kernel(t, sh, kn, model, false),
            table_kernel(t, sh, kn, model, true),
        )
    };
    let slim = narrow(t, kn);
    (pair(slim), (t.wide_pairs && slim != kn).then(|| pair(kn)))
}

/// One table kernel, ordered for `model` or for the model of its target.
pub(crate) fn table_kernel(
    t: &'static Target,
    sh: Shape,
    kn: Knob,
    model: Option<&'static Model>,
    add: bool,
) -> Kernel {
    let short = model.map_or("", |m| m.short);
    let mut k = Kernel::new_form(t, sh.inputs, sh.outputs, kn.vectors, kn.hoist, short, add);
    k.mcpu = model.map(|m| m.mcpu);
    k
}

/// A row of a dispatch table as the package holds it, by the names of its kernels.
#[derive(Debug)]
pub(crate) struct DispatchRow {
    pub inputs: i32,
    pub outputs: i32,
    /// The bytes one pass of the block loop of the kernel covers.
    pub bytes: i32,
    pub cbit: bool,
    pub kernel: String,
    pub add: Option<String>,
    pub tail: Option<String>,
}

/// The dispatch table of a target. The coefficient-bit rows stand first, because the lookup takes the
/// first row that fits. A target without coefficient-bit kernels may borrow those of another target.
pub(crate) fn dispatch_rows(t: &'static Target) -> Vec<DispatchRow> {
    let cbit = |r: &&Row| matches!(r.setting, Setting::Cbit(..));
    let lender = t.cbit_of.unwrap_or(t);
    rows_of(lender)
        .iter()
        .filter(cbit)
        .map(|r| dispatch_row(lender, r))
        .chain(
            rows_of(t)
                .iter()
                .filter(|r| !cbit(r))
                .map(|r| dispatch_row(t, r)),
        )
        .collect()
}

fn dispatch_row(t: &'static Target, r: &Row) -> DispatchRow {
    let (inputs, outputs) = (r.shape.inputs, r.shape.outputs);
    let (vectors, cbit, kernel, tail) = match r.setting {
        Setting::Cbit(tag, vectors) => {
            let name = |tail| cbit_kernel_name(t, inputs, outputs, tag, vectors, tail, None);
            (vectors, true, name(false), name(true))
        }
        Setting::Table(kn) => {
            let k = table_kernel(t, r.shape, kn, r.model, false);
            let tail = Kernel::tail_kernel(&k, r.model).name;
            (kn.vectors, false, k.name, tail)
        }
    };
    DispatchRow {
        inputs,
        outputs,
        bytes: vectors * t.width,
        cbit,
        add: r.xor.then(|| format!("{kernel}_xor")),
        tail: r.tail.then_some(tail),
        kernel,
    }
}

/// The Go file that holds the dispatch tables of one architecture.
pub(crate) fn rows_file(goarch: &str) -> String {
    format!("galois_gf256_dispatch_rows_{goarch}.go")
}

/// The text of that file behind its head.
pub(crate) fn go_tables(goarch: &str) -> String {
    let mut s = String::new();
    for t in KERNEL_TARGETS.iter().filter(|t| t.goarch == goarch) {
        s.push_str(&format!(
            "\n// {} are the rows of the dispatch table of the target {}, which the files of rows/ list.\n\
             var {} = []gf256Row{{\n",
            t.go_rows, t.name, t.go_rows
        ));
        for r in dispatch_rows(t) {
            let mut line = format!(
                "\t{{name: \"{}\", inputs: {}, outputs: {}, bytes: {}, ",
                r.kernel, r.inputs, r.outputs, r.bytes
            );
            if r.cbit {
                line.push_str("cbit: true, ");
            }
            line.push_str(&format!("kernel: {}", r.kernel));
            for (field, name) in [("addKernel", &r.add), ("tail", &r.tail)] {
                if let Some(name) = name {
                    line.push_str(&format!(", {field}: {name}"));
                }
            }
            s.push_str(&line);
            s.push_str("},\n");
        }
        s.push_str("}\n");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{AVX2, GFNI512, Hoist, NEON, NEON_NOSHA3, SVE256};

    #[test]
    fn a_line_gives_its_shape_setting_model_and_flags() {
        let text = "12x4 cbit145_u2 tail\n8x1 u2l_spr xor tail\npair 10x4 u1h\n";
        let table = parse(text, true).unwrap();
        assert_eq!(table.rows[0].setting, Setting::Cbit("145", 2));
        assert!(table.rows[0].tail && !table.rows[0].xor);
        assert_eq!(table.rows[1].shape, shape(8, 1));
        assert_eq!(table.rows[1].setting, Setting::Table(knob(2, false)));
        assert_eq!(table.rows[1].model.unwrap().short, "spr");
        assert_eq!(table.pairs[&(10, 4)].0, knob(1, true));
        assert!(parse(text, false).unwrap().rows[1].model.is_none());
    }

    #[test]
    fn a_wrong_line_is_refused() {
        for line in [
            "",
            "4x4",
            "4 u1h",
            "4x4 u1x",
            "4x4 v1h",
            "4x4 u1h_nope",
            "4x4 u1h fast",
            "pair 4x4 cbit_u2",
            "pair 4x4 u1h xor",
        ] {
            assert!(
                parse(line, true).is_err() || line.is_empty(),
                "{line:?} was read as a row"
            );
        }
    }

    /// Two table rows of one shape would leave one of them without a call. A second coefficient-bit row
    /// of a shape would do the same.
    #[test]
    fn a_table_holds_one_row_of_a_kind_per_shape() {
        for t in KERNEL_TARGETS {
            let mut seen = std::collections::HashSet::new();
            for r in dispatch_rows(t) {
                assert!(
                    seen.insert((r.inputs, r.outputs, r.cbit)),
                    "{} has two rows of {}x{}",
                    t.name,
                    r.inputs,
                    r.outputs
                );
            }
        }
    }

    #[test]
    fn the_pair_of_a_shape_follows_its_row_within_the_block() {
        // The row of 9x1 runs four vectors of 32 bytes. The AVX2 target keeps them as a wide pair.
        let (slim, wide) = grid_pair(&AVX2, shape(9, 1));
        assert!(slim.0.bytes() <= GRID_BLOCK && slim.1.bytes() == slim.0.bytes());
        assert!(wide.is_none() || wide.unwrap().0.bytes() > GRID_BLOCK);
        // A pair line wins over the row.
        let (slim, wide) = grid_pair(&GFNI512, shape(10, 4));
        assert_eq!((slim.0.vectors, slim.0.hoist), (1, Hoist::All));
        assert!(wide.is_none());
    }

    #[test]
    fn the_sve_table_borrows_the_coefficient_bit_rows_of_neon() {
        let borrowed: Vec<String> = dispatch_rows(&SVE256)
            .into_iter()
            .filter(|r| r.cbit)
            .map(|r| r.kernel)
            .collect();
        let own: Vec<String> = dispatch_rows(&NEON)
            .into_iter()
            .filter(|r| r.cbit)
            .map(|r| r.kernel)
            .collect();
        assert_eq!(borrowed, own);
        assert_eq!(
            dispatch_rows(&NEON).len(),
            dispatch_rows(&NEON_NOSHA3).len()
        );
    }
}
