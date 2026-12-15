// The graph command draws the network of the coefficient-bit family as a Graphviz document. A reader
// then sees which work the network shares and which work the network does twice.
//
// The command writes one document for each sharing level that --reuse names. At none, every row and
// every Horner step is built again for the output that asks for it. At naive, identical rows are
// built once as plain chains. At full, the network is the one the generator ships. The row phase of
// the 12x4 network with beta 2 takes 148 XORs at none, 78 at naive and 43 at full.
//
// Render a document with Graphviz, for example:
//
//	dot -Tsvg cbit-12x4-2-full.dot -o cbit-12x4-2-full.svg

use std::collections::HashMap;

use crate::cbit::{
    build_cbit_net_level, cbit_shape, CbitLevel, CbitNet, CbitShape, CbitXor, CBIT_SHAPES,
};
use crate::cli::Out;
use crate::gf::cbit_coords;
use crate::lower::tool_dir;
use crate::netfile::{base_name, cbit_net_of_shape, parse_shape_name};
use crate::searchnet::parse_cbit_xor;

/// The graph command of the tool.
pub(crate) struct GraphCmd {
    pub shape: String,
    pub beta: i64,
    pub xor: String,
    pub reuse: Vec<String>,
    pub dir: String,
}

impl GraphCmd {
    /// The line the help lists beside the name of the command.
    pub(crate) fn summary() -> &'static str {
        "draw the coefficient-bit network as a Graphviz document, one per sharing level"
    }

    /// The detail of the help of the command.
    pub(crate) fn detail() -> &'static str {
        "The document holds the inputs, one node per XOR gate and per multiply, and the outputs. A\n\
         node names its signal and the row sums (y) and Horner steps (h) that the signal serves. A\n\
         signal with several names is work that the network shares.\n\
         \n\
         The sharing levels differ in how much work the network does once for many outputs:\n\
         \x20 none   every row and every Horner step is built again for each output that asks for it\n\
         \x20 naive  identical rows are built once as plain chains, and Paar's pair elimination is\n\
         \x20        left out\n\
         \x20 full   the network the generator ships for the kind of XOR --xor names: the committed\n\
         \x20        file of the nets directory when the shape has one, and the greedy network\n\
         \x20        otherwise\n\
         \n\
         Render a document with Graphviz: dot -Tsvg cbit-12x4-2-full.dot -o cbit-12x4-2-full.svg"
    }

    /// Runs the command over the sharing levels that --reuse names.
    pub(crate) fn run(&self, x: &Out) -> Result<(), String> {
        let s = graph_shape(&self.shape, self.beta)?;
        let levels = graph_levels(&self.reuse)?;
        let kind = parse_cbit_xor(&self.xor).expect("--xor names one of the two kinds of XOR");
        if self.dir == "-" && levels.len() != 1 {
            return Err(
                r#"--dir "-" prints one document, so ask for exactly one level with --reuse"#
                    .into(),
            );
        }
        if self.dir != "-" {
            std::fs::create_dir_all(&self.dir).map_err(|e| format!("{}: {e}", self.dir))?;
        }

        // A directory of networks that cannot be found leaves every shape to the greedy network, and
        // the line of each document says which network it holds.
        let nets = tool_dir("nets").unwrap_or_default();
        for l in &levels {
            let (n, source) = graph_net(s, *l, &nets, kind)?;
            let title = format!(
                "{}x{} beta {}, level {}, {}",
                s.inputs,
                s.outputs,
                self.beta,
                level_name(*l),
                source
            );
            let doc = cbit_dot(&n, &title);
            if self.dir == "-" {
                x.plain(doc.trim_end_matches('\n'));
                continue;
            }
            let path = format!(
                "{}/cbit-{}x{}-{}-{}.dot",
                self.dir,
                s.inputs,
                s.outputs,
                self.beta,
                level_name(*l)
            );
            std::fs::write(&path, &doc).map_err(|e| format!("{path}: {e}"))?;
            x.step(&format!(
                "{}: {} XORs ({} ternary), {} multiplies, {} -> {}",
                level_name(*l),
                n.xor2 + n.xor3,
                n.xor3,
                n.mul_live,
                source,
                path
            ));
        }
        Ok(())
    }
}

/// The shape the command draws. When the table holds a shape of those counts and that beta on every
/// output, the answer is the shape of the table. The command then finds the committed network of that
/// shape. Otherwise the answer is a shape of the same beta on every output.
fn graph_shape(name: &str, beta: i64) -> Result<&'static CbitShape, String> {
    let (inputs, outputs) = parse_shape_name(name.trim())
        .ok_or_else(|| format!("--shape wants inputs and outputs as 12x4, not {name:?}"))?;
    if outputs < 1 {
        return Err(format!(
            "--shape {name}: the family has no shape with {outputs} outputs"
        ));
    }
    if inputs < 1 || inputs + outputs > 256 {
        return Err(format!(
            "--shape {name}: the field holds at most 256 shards"
        ));
    }
    if !(2..=255).contains(&beta) {
        return Err(format!("--beta {beta} is not a field element above 1"));
    }
    let beta = beta as u8;
    cbit_coords(beta).map_err(|e| format!("--beta {beta}: {e}"))?;
    let betas = vec![beta; outputs as usize];
    if let Some(s) = CBIT_SHAPES
        .iter()
        .find(|s| s.inputs == inputs && s.outputs == outputs && s.betas == betas.as_slice())
    {
        return Ok(s);
    }
    // A shape outside the table lives for the rest of the run, which is the run of one command.
    let betas: &'static [u8] = Vec::leak(betas);
    Ok(Box::leak(Box::new(cbit_shape(inputs, outputs, betas))))
}

/// The name of a sharing level, which is what --reuse takes and the document is named with.
fn level_name(level: CbitLevel) -> &'static str {
    match level {
        CbitLevel::None => "none",
        CbitLevel::Naive => "naive",
        CbitLevel::Full => "full",
    }
}

/// The sharing level `name` names.
fn parse_cbit_level(name: &str) -> Option<CbitLevel> {
    [CbitLevel::None, CbitLevel::Naive, CbitLevel::Full]
        .into_iter()
        .find(|l| level_name(*l) == name)
}

/// The levels of the --reuse list.
fn graph_levels<S: AsRef<str>>(list: &[S]) -> Result<Vec<CbitLevel>, String> {
    let mut levels: Vec<CbitLevel> = Vec::new();
    for name in list {
        let name = name.as_ref();
        match parse_cbit_level(name) {
            Some(l) => levels.push(l),
            None => {
                return Err(format!(
                    "unknown sharing level {name:?}, want none, naive or full"
                ))
            }
        }
    }
    if levels.is_empty() {
        return Err("--reuse names no sharing level".to_string());
    }
    Ok(levels)
}

/// The network the command draws for a shape at a level, and a few words that say where it came
/// from. Only the full level reads a committed network of the kind of XOR, because the other two
/// levels exist to show what the greedy builder saves.
fn graph_net(
    s: &CbitShape,
    level: CbitLevel,
    nets: &str,
    kind: CbitXor,
) -> Result<(CbitNet, String), String> {
    if level != CbitLevel::Full {
        let n = build_cbit_net_level(s.coef()?, s.beta_vec(), level)?;
        return Ok((n, "greedy builder".to_string()));
    }
    let (n, from_file) = cbit_net_of_shape(nets, s, kind)?;
    if from_file {
        let source = format!("committed network {}", base_name(&n.path));
        return Ok((n, source));
    }
    Ok((n, "greedy builder".to_string()))
}

/// The Graphviz document of a network. The network flows from left to right: the inputs, then one
/// node per operation with its operands feeding it, then the outputs. An XOR node is an ellipse and
/// a multiply node a box. The name of a node lists the row sums y and the Horner steps h that its
/// signal serves. Shared work then shows as a node with more than one name. The document leaves out
/// the gates that no output reaches, because they cost nothing.
fn cbit_dot(n: &CbitNet, title: &str) -> String {
    // Labels hold only names and operators. A line break in a label is a backslash and an n in the
    // document, so the label is not run through a quoting formatter, which would escape the
    // backslash.
    fn label(lines: &[String]) -> String {
        format!("\"{}\"", lines.join(r"\n"))
    }
    let mut tags: HashMap<i32, Vec<String>> = HashMap::new();
    let mut add = |signal: i32, tag: String| {
        if signal < 0 {
            return;
        }
        let here = tags.entry(signal).or_default();
        if !here.contains(&tag) {
            here.push(tag);
        }
    };
    for i in 0..n.outputs {
        for (k, &signal) in n.y[i as usize].iter().enumerate() {
            add(signal, format!("y{i}[{k}]"));
        }
    }
    for (k, horner) in n.groups.iter().enumerate() {
        for g in horner {
            add(g.h, format!("h{k}"));
        }
    }

    let mut b = String::new();
    b.push_str(&format!("// cbit network {title}\n"));
    b.push_str(&format!(
        "// {} XORs ({} ternary), {} multiplies\n",
        n.xor2 + n.xor3,
        n.xor3,
        n.mul_live
    ));
    b.push_str("digraph cbit {\n");
    b.push_str("\trankdir=LR;\n");
    b.push_str("\tgraph [nodesep=0.20 ranksep=0.55 concentrate=true];\n");
    b.push_str("\tnode [fontsize=10];\n");
    b.push_str("\tedge [fontsize=8];\n");

    // The inputs stand in one column. A row of one input is that signal itself, so an input node
    // carries the names of the rows it is.
    b.push_str("\t{ rank=same;\n");
    for j in 0..n.inputs {
        let mut lines: Vec<String> = vec![format!("in{j}")];
        lines.extend(tags.get(&j).cloned().unwrap_or_default());
        b.push_str(&format!(
            "\t\tin{j} [shape=ellipse, style=filled, fillcolor=\"#cfe3f7\", label={}];\n",
            label(&lines)
        ));
    }
    b.push_str("\t}\n");

    // The operations come in the order that produces their signals. Every edge therefore runs from a
    // lower signal to a higher one, and the layout never works against the flow.
    let node = |signal: i32| {
        if signal < n.inputs {
            format!("in{signal}")
        } else {
            format!("s{signal}")
        }
    };
    for (idx, op) in n.ops.iter().enumerate() {
        if !n.live[idx] {
            continue;
        }
        let s = n.inputs + idx as i32;
        let kind: &str;
        let mut shape = "ellipse";
        let mut fill = "#fdf6b2";
        let operands: &[i32];
        if op.mul {
            kind = "multiply by";
            shape = "box";
            fill = "#f6d3d3";
            operands = &op.src[..1];
        } else if op.three {
            kind = "ternary xor";
            operands = &op.src[..3];
        } else {
            kind = "xor";
            operands = &op.src[..2];
        }
        let mut lines: Vec<String> = vec![if op.mul {
            format!("{kind} {}", op.cst)
        } else {
            kind.to_string()
        }];
        lines.push(format!("signal {s}"));
        lines.extend(tags.get(&s).cloned().unwrap_or_default());
        b.push_str(&format!(
            "\ts{s} [shape={shape}, style=filled, fillcolor=\"{fill}\", label={}];\n",
            label(&lines)
        ));
        for from in operands {
            b.push_str(&format!("\t{} -> s{s};\n", node(*from)));
        }
    }

    // The outputs stand in one column on the right. Each one is driven by the Horner step of level 0.
    b.push_str("\t{ rank=sink;\n");
    for i in 0..n.outputs {
        b.push_str(&format!(
            "\t\tout{i} [shape=ellipse, style=filled, fillcolor=\"#cde7cd\"];\n"
        ));
        let s = n.out[i as usize];
        if s < 0 {
            b.push_str(&format!(
                "\t\tzero{i} [shape=ellipse, label=\"0\"] -> out{i};\n"
            ));
        } else {
            b.push_str(&format!("\t\t{} -> out{i};\n", node(s)));
        }
    }
    b.push_str("\t}\n");
    b.push_str("}\n");
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sharing levels a list names, and the word that refuses a name that is no level.
    #[test]
    fn the_reuse_list_names_the_sharing_levels() {
        assert_eq!(
            graph_levels(&["none", "naive", "full"]).unwrap(),
            vec![CbitLevel::None, CbitLevel::Naive, CbitLevel::Full]
        );
        assert_eq!(graph_levels(&["full"]).unwrap(), vec![CbitLevel::Full]);
        assert_eq!(graph_levels(&["full", "full"]).unwrap().len(), 2);
        assert!(graph_levels(&["full", "pair"]).is_err());
        assert!(graph_levels::<&str>(&[]).is_err());
        assert_eq!(level_name(CbitLevel::Naive), "naive");
        assert_eq!(parse_cbit_level("none"), Some(CbitLevel::None));
        assert_eq!(parse_cbit_level("None"), None);
    }

    /// The shape of the table is the one the command draws when its beta matches, and a shape of the
    /// table with another beta is built outside it.
    #[test]
    fn the_shape_of_a_beta_outside_the_table_is_built() {
        let s = graph_shape("12x4", 2).unwrap();
        assert_eq!((s.inputs, s.outputs), (12, 4));
        assert_eq!(s.betas, [2, 2, 2, 2]);
        let s = graph_shape(" 12x4 ", 7).unwrap();
        assert_eq!(s.betas, [7, 7, 7, 7]);
        // A shape of the table keeps its tag, which says that it is a shape the generator knows.
        assert_eq!(graph_shape("12x4", 145).unwrap().tag, "145");
        assert!(graph_shape("12x", 2).is_err());
        assert!(graph_shape("12x0", 2).is_err());
        assert!(graph_shape("255x2", 2).is_err());
        assert!(graph_shape("12x4", 1).is_err());
        assert!(graph_shape("12x4", 256).is_err());
    }

    /// The document of the network the greedy builder holds.
    ///
    /// - The header names the counts.
    /// - The inputs stand in one rank.
    /// - The gates follow the order of their signals.
    /// - The gates that no output reaches are left out.
    #[test]
    fn the_document_holds_the_network_of_a_level() {
        let s = graph_shape("6x2", 2).unwrap();
        let n = build_cbit_net_level(s.coef().unwrap(), s.beta_vec(), CbitLevel::Full).unwrap();
        let doc = cbit_dot(&n, "6x2 beta 2, level full, greedy builder");
        assert!(doc.starts_with("// cbit network 6x2 beta 2, level full, greedy builder\n"));
        assert!(doc.contains(&format!(
            "// {} XORs ({} ternary), {} multiplies\n",
            n.xor2 + n.xor3,
            n.xor3,
            n.mul_live
        )));
        assert!(doc.contains("digraph cbit {\n\trankdir=LR;\n"));
        assert!(doc.contains("\t{ rank=same;\n\t\tin0 ["));
        assert!(doc.contains("\t{ rank=sink;\n\t\tout0 ["));
        assert!(doc.contains(" -> out0;"));
        assert!(doc.ends_with("}\n"));
        // A dead gate costs nothing and is not drawn.
        for (idx, _) in n.ops.iter().enumerate() {
            if !n.live[idx] {
                assert!(!doc.contains(&format!("signal {}\n", n.inputs + idx as i32)));
            }
        }
    }
}
