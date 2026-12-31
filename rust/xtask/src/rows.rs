//! The dispatch tables: which kernel codes which shape on which target.
//!
//! The files of `kernels/rows/` hold the tables, one file per target. The lowering writes the kernels that a table
//! names and no others, and it writes the tables of the Go package and of the Rust crate from the same lines.
//!
//! A line of a file is one of these. A `#` starts a comment.
//!
//! - `12x1 u2h xor` is a row: 12 inputs, 1 output, and the setting of the kernel.
//! - `pair 10x4 u1h` names the setting of a kernel pair of the grid, where the rule of [`dispatch_pairs`] gives
//!   another one.
//!
//! A setting is the one of [`Knob`], such as `u2l`. It may end in the short name of a scheduling model, as `u2l_spr`.
//! That is the text behind the name of the target in the name of a search variant. A coefficient-bit kernel is
//! written `cbit145_u2`: the tag of its shape and the data vectors per input. `xor` gives the row a kernel that XORs
//! into its outputs, and `tail` gives it a masked kernel for the last bytes of a call. `plain` lowers the kernels of a
//! row or of a pair without the `llc` flags of the target.

use std::collections::HashMap;
use std::sync::LazyLock;

use crate::cbit::cbit_kernel_name;
use crate::kernels::{
    Form, KERNEL_TARGETS, Knob, Model, Shape, Target, settings, shape, table_kernel,
};

/// The widest shape of the grid. The dispatch cuts a wider shape into groups of at most this many inputs and outputs.
const GRID: i32 = 10;

/// The most bytes that one pass of a kernel pair codes. Upstream hands a kernel a multiple of 64 bytes, and the
/// portable kernel codes what a wider pass would leave.
const GRID_BLOCK: i32 = 64;

/// What codes the shape of a row.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Setting {
    Table(Knob),
    /// A coefficient-bit kernel: the tag of the shape and the data vectors per input.
    Cbit(&'static str, i32),
}

/// One row of a file.
pub(crate) struct Row {
    pub shape: Shape,
    pub setting: Setting,
    pub model: Option<&'static Model>,
    pub xor: bool,
    pub tail: bool,
    pub plain: bool,
}

/// The lines of one file.
#[derive(Default)]
struct Table {
    rows: Vec<Row>,
    pairs: HashMap<Shape, (Knob, Option<&'static Model>, bool)>,
}

/// The files of all targets, in the order of `KERNEL_TARGETS`.
static TABLES: LazyLock<Vec<Table>> = LazyLock::new(|| {
    KERNEL_TARGETS
        .iter()
        .map(|t| parse(t, t.rows).unwrap_or_else(|e| panic!("kernels/rows/ of {}: {e}", t.name)))
        .collect()
});

fn table_of(t: &Target) -> &'static Table {
    let at = KERNEL_TARGETS.iter().position(|k| k.name == t.name);
    &TABLES[at.expect("every target stands in KERNEL_TARGETS")]
}

/// The rows of a target, in the order of its file.
pub(crate) fn rows_of(t: &Target) -> &'static [Row] {
    &table_of(t).rows
}

fn parse(t: &Target, text: &'static str) -> Result<Table, String> {
    let mut table = Table::default();
    for line in text.lines() {
        let code = line.split('#').next().unwrap_or_default();
        if !code.trim().is_empty() {
            parse_line(t, code, &mut table)
                .ok_or_else(|| format!("the line {line:?} is no row"))?;
        }
    }
    Ok(table)
}

fn parse_line(t: &Target, line: &'static str, table: &mut Table) -> Option<()> {
    let mut words = line.split_whitespace().peekable();
    let pair = words.next_if_eq(&"pair").is_some();
    let shape = Shape::parse(words.next()?)?;
    let (setting, model) = parse_setting(t, words.next()?)?;
    let model = model.filter(|_| t.row_models);
    let mut flags: Vec<&str> = words.collect();
    let mut take = |flag| {
        let count = flags.len();
        flags.retain(|f| *f != flag);
        flags.len() < count
    };
    let plain = take("plain");
    if pair {
        let Setting::Table(kn) = setting else {
            return None;
        };
        table.pairs.insert(shape, (kn, model, plain));
        return flags.is_empty().then_some(());
    }
    table.rows.push(Row {
        shape,
        setting,
        model,
        xor: take("xor"),
        tail: take("tail"),
        plain,
    });
    flags.is_empty().then_some(())
}

/// Reads one setting with the scheduling model it may end in.
fn parse_setting(t: &Target, word: &'static str) -> Option<(Setting, Option<&'static Model>)> {
    if let Some(cbit) = word.strip_prefix("cbit") {
        let (tag, vectors) = cbit.split_once("_u")?;
        return Some((Setting::Cbit(tag, vectors.parse().ok()?), None));
    }
    let (knob, model) = match word.split_once('_') {
        None => (word, None),
        Some((knob, short)) => (knob, Some(t.arch.models.iter().find(|m| m.short == short)?)),
    };
    Some((Setting::Table(Knob::parse(knob)?), model))
}

/// A row of a dispatch table with the names of its kernels.
pub(crate) struct DispatchRow {
    pub shape: Shape,
    /// The bytes that one pass of the kernel codes.
    pub bytes: i32,
    pub cbit: bool,
    pub kernel: String,
    pub add: Option<String>,
    pub tail: Option<String>,
}

/// The rows of the dispatch table of a target. The coefficient-bit rows stand first, because the lookup takes the
/// first row that fits. A target may borrow those of another target.
pub(crate) fn dispatch_rows(t: &'static Target) -> Vec<DispatchRow> {
    let of = |t, cbit| {
        let rows = rows_of(t).iter();
        rows.filter(move |r| matches!(r.setting, Setting::Cbit(..)) == cbit)
            .map(move |r| dispatch_row(t, r))
    };
    of(t.cbit_of.unwrap_or(t), true)
        .chain(of(t, false))
        .collect()
}

fn dispatch_row(t: &'static Target, r: &Row) -> DispatchRow {
    let (vectors, name): (i32, Box<dyn Fn(Form) -> String>) = match r.setting {
        Setting::Cbit(tag, vectors) => {
            let name = move |form| cbit_kernel_name(t, r.shape, tag, vectors, form, None);
            (vectors, Box::new(name))
        }
        Setting::Table(kn) => {
            let name = move |form| table_kernel(t, r.shape, kn, r.model, form).name;
            (kn.vectors, Box::new(name))
        }
    };
    DispatchRow {
        shape: r.shape,
        bytes: vectors * t.width,
        cbit: matches!(r.setting, Setting::Cbit(..)),
        kernel: name(Form::Overwrite),
        add: r.xor.then(|| name(Form::Xor)),
        tail: r.tail.then(|| name(Form::Masked)),
    }
}

/// The kernel pair of one shape of the grid: a kernel that overwrites its outputs and one that XORs into them.
pub(crate) struct DispatchPair {
    pub shape: Shape,
    pub model: Option<&'static Model>,
    /// The setting of the pair, narrowed to a pass of at most `GRID_BLOCK` bytes.
    pub slim: Knob,
    /// The setting itself, where it is wider and the target keeps a build of it. A coding runs the wide pair over
    /// the largest multiple of its pass and the slim pair over the rest.
    pub wide: Option<Knob>,
    pub plain: bool,
}

/// The kernel pairs of a target, by the count of outputs and then of inputs.
///
/// A `pair` line decides the setting of a shape first, and then the row of the shape. A shape with neither takes the
/// first setting that the target allows.
pub(crate) fn dispatch_pairs(t: &Target) -> Vec<DispatchPair> {
    if !t.pairs {
        return Vec::new();
    }
    let table = table_of(t);
    let row = |sh| {
        table.rows.iter().find_map(|r| match r.setting {
            Setting::Table(kn) if r.shape == sh => Some((kn, r.model, r.plain)),
            _ => None,
        })
    };
    let grid = (1..=GRID).flat_map(|outputs| (1..=GRID).map(move |inputs| shape(inputs, outputs)));
    grid.map(|sh| {
        let pinned = table.pairs.get(&sh).copied().or_else(|| row(sh));
        let (kn, model, plain) = pinned.unwrap_or_else(|| (settings(t, sh, false)[0], None, false));
        let slim = Knob {
            vectors: kn.vectors.min(GRID_BLOCK / t.width),
            hoist: kn.hoist,
        };
        DispatchPair {
            shape: sh,
            model,
            slim,
            wide: (t.wide_pairs && slim != kn).then_some(kn),
            plain,
        }
    })
    .collect()
}

impl DispatchPair {
    /// The bytes of one pass of the pair at the setting `kn` and the names of its two kernels.
    pub(crate) fn kernels(&self, t: &'static Target, kn: Knob) -> (i32, String, String) {
        let name = |form| table_kernel(t, self.shape, kn, self.model, form).name;
        (kn.vectors * t.width, name(Form::Overwrite), name(Form::Xor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{AVX2, AVX512BW, Hoist, NEON, NEON_NOSHA3, SVE256};

    fn knob(text: &str) -> Knob {
        Knob::parse(text).unwrap()
    }

    #[test]
    fn a_line_gives_its_shape_setting_model_and_flags() {
        let text = "# a comment\n12x4 cbit145_u2 tail\n\n8x1 u2l_spr xor tail # why\npair 10x4 u1h plain\n";
        let table = parse(&AVX2, text).unwrap();
        assert_eq!(table.rows[0].setting, Setting::Cbit("145", 2));
        assert!(table.rows[0].tail && !table.rows[0].xor);
        assert_eq!(table.rows[1].shape, shape(8, 1));
        assert_eq!(table.rows[1].setting, Setting::Table(knob("u2l")));
        assert_eq!(table.rows[1].model.unwrap().short, "spr");
        assert!(!table.rows[1].plain);
        assert_eq!(table.pairs[&shape(10, 4)], (knob("u1h"), None, true));
    }

    #[test]
    fn a_wrong_line_is_refused() {
        for line in [
            "4x4",
            "4 u1h",
            "4x4 u1x",
            "4x4 v1h",
            "4x4 u1h_nope",
            "4x4 u1h_x925",
            "4x4 u1h fast",
            "pair 4x4 cbit_u2",
            "pair 4x4 u1h xor",
        ] {
            assert!(parse(&AVX2, line).is_err(), "{line:?} was read as a row");
        }
    }

    /// `search pick` names a winner by its target, its setting and its model, and a row must take every such setting.
    #[test]
    fn a_row_takes_the_setting_of_every_search_variant() {
        for t in KERNEL_TARGETS {
            for m in t.arch.models {
                for kn in settings(t, shape(4, 4), true) {
                    let word: &'static str = format!("{kn}_{}", m.short).leak();
                    assert_eq!(parse_setting(t, word), Some((Setting::Table(kn), Some(m))));
                }
            }
        }
    }

    /// The lookup takes the first row of a shape, so a second row of the same kind would never run.
    #[test]
    fn a_table_holds_one_row_of_a_kind_per_shape() {
        for t in KERNEL_TARGETS {
            let mut seen = std::collections::HashSet::new();
            for r in dispatch_rows(t) {
                assert!(seen.insert((r.shape, r.cbit)), "{} {}", t.name, r.shape);
            }
        }
    }

    #[test]
    fn a_pair_codes_at_most_one_block_per_pass() {
        for t in KERNEL_TARGETS {
            for p in dispatch_pairs(t) {
                assert!(p.slim.vectors * t.width <= GRID_BLOCK);
                assert!(
                    p.wide
                        .is_none_or(|kn| kn.vectors * t.width > GRID_BLOCK && t.wide_pairs)
                );
            }
        }
        assert!(dispatch_pairs(&AVX512BW).is_empty());
    }

    #[test]
    fn a_pair_line_wins_over_the_row_of_its_shape() {
        let text = |t, sh| {
            let pair = dispatch_pairs(t).into_iter().find(|p| p.shape == sh);
            pair.unwrap().slim.hoist
        };
        assert_eq!(text(&crate::kernels::GFNI512, shape(10, 4)), Hoist::All);
        assert_eq!(text(&crate::kernels::GFNI512, shape(6, 4)), Hoist::None);
    }

    #[test]
    fn the_sve_table_borrows_the_coefficient_bit_rows_of_neon() {
        let cbit = |t| {
            let rows = dispatch_rows(t).into_iter().filter(|r| r.cbit);
            rows.map(|r| r.kernel).collect::<Vec<_>>()
        };
        assert_eq!(cbit(&SVE256), cbit(&NEON));
        assert_eq!(
            dispatch_rows(&NEON).len(),
            dispatch_rows(&NEON_NOSHA3).len()
        );
    }
}
