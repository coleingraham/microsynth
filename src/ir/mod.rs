//! A versioned, serializable SynthDef intermediate representation.
//!
//! A compiled [`SynthDef`](crate::synthdef::SynthDef) hides its node kinds
//! inside factory closures (`synthdef.rs`) — it can render, but it cannot be
//! inspected, serialized, hashed, or programmatically edited. The IR is the
//! inspectable, serializable form of the same graph, and the intended
//! interchange contract described in `haskell/COEXISTENCE.md` ("one format,
//! many producers, one consumer").
//!
//! **Caveat: that goal is not yet met.** The Haskell engine ships its own
//! "version 1" IR (`Microsynth.SynthDef.IR`) with a different node model —
//! inline per-node `inputs` instead of an edge list, spec-style kind tags
//! (`"Saw"`) instead of registry names (`"saw"`), one `BinOp` kind instead of
//! four, and no `class`/`output_channels`. The two are mutually unparseable
//! despite sharing a version number. Unifying them is an open design decision;
//! see COEXISTENCE.md's "Current state — two IRs, one version number".
//!
//! ```text
//!   DSL text  ──parse──►  AST  ──[from_decl]──►  IrSynthDef  ──[compile]──►  SynthDef
//! ```
//!
//! [`from_decl`] decompiles a parsed DSL declaration into an `IrSynthDef` as a
//! faithful 1:1 mirror of the graph the DSL compiler builds (same nodes, same
//! order, same edges). [`IrSynthDef::compile`] rebuilds a `SynthDef` from the
//! IR via the same [`SynthDefBuilder`](crate::synthdef::SynthDefBuilder) path
//! the DSL compiler uses, so `DSL → SynthDef` and `DSL → IR → SynthDef` render
//! byte-identically by construction.

use crate::coeff_table::{CoeffTable, CoeffTableBank};
use crate::dsl::ast::{BinOp, Expr, SynthDefDecl};
use crate::dsl::compiler::UGenRegistry;
use crate::sampler::{BoundProgram, ProgramId, SampleProgramBank};
use crate::synthdef::{SynthDef, SynthDefBuilder};
use crate::ugens::{self, BinOpKind};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

mod container;
#[cfg(feature = "std")]
mod render;
mod serialize;

pub use container::{IrBus, IrRoute, IrRoutingContainer, IrRoutingError, MAIN_BUS};
#[cfg(feature = "std")]
pub use render::{RenderSpec, build_routed_engine, render_ir};
pub use serialize::IrCodecError;

/// Current on-disk / on-wire format version. Bump on any semantic change to the
/// byte layout or node model.
///
/// **Version 2** (bumped from 1) added [`IrRoutingContainer`] — buses, routes,
/// and effect SynthDefs as one serializable unit, the wire-expressible form
/// of [`crate::routing::RoutingGraph`]. `IrSynthDef`'s own byte layout is
/// unchanged by this bump: the version marks the IR crate's on-wire
/// vocabulary as a whole gaining a second artifact type, not a change to the
/// single-def format. Back-compat holds because `from_bytes`/`from_json`
/// reject only a stored version *greater than* the reader's `FORMAT_VERSION`
/// — pre-existing version-1 single-def files decode unchanged. See the
/// `ir::container` module's doc comment (source: `src/ir/container.rs`) for
/// the container's format and the `busId` identity it defines.
///
/// **Version 3** (bumped from 2) added [`IrTableBinding`]/`IrSynthDef::table_bindings`
/// — the coefficient-table-bank id-reference mechanism (MOT-634; see that
/// field's doc for what it does and why it lives here rather than as a new
/// `IrNode` variant). Same back-compat shape as the version-2 bump: a
/// version-2 (or 1) document has no trailing table-bindings section, and
/// `from_bytes`/`from_json` default it to empty rather than erroring, so
/// pre-existing documents still decode. `IrNode`'s own byte layout is again
/// unchanged.
pub const FORMAT_VERSION: u16 = 3;

/// The structural class of a SynthDef — a discriminant carried in the wire
/// format from day one so adding classes later is not a breaking bump. Only
/// the engine-general structural rules are validated here; a consumer may
/// layer its own policy on top.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SynthDefClass {
    /// A tone generator: no audio input, mono output. The only class produced
    /// by the DSL today.
    Source,
    /// An insert effect: one or more audio inputs. Reserved — validated
    /// structurally but not otherwise exercised in this crate.
    Effect,
}

/// A node in the IR graph. Index-addressed by position in `IrSynthDef::nodes`.
#[derive(Debug, Clone, PartialEq)]
pub enum IrNode {
    /// A UGen instance. `kind` is the registry name (e.g. `"sinOsc"`) or a core
    /// arithmetic kind (`"Add"`/`"Sub"`/`"Mul"`/`"Div"`/`"Neg"`). `consts` are
    /// literal values baked into the given input ports (empty for
    /// DSL-decompiled IR, where literals are separate `Const` nodes); `compile`
    /// materializes them as `Const` nodes wired to those inputs.
    UGen {
        kind: String,
        consts: Vec<(u32, f32)>,
    },
    /// A constant-value node (0 inputs, 1 output).
    Const(f32),
    /// A named, controllable parameter node (0 inputs, 1 output).
    Param { name: String, default: f32 },
}

/// A connection: `from`'s output feeds `to`'s input port `to_input`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrEdge {
    pub from: usize,
    pub to: usize,
    pub to_input: usize,
}

/// A named parameter binding: `name` addresses input `input` of node `node`.
#[derive(Debug, Clone, PartialEq)]
pub struct IrParam {
    pub name: String,
    pub node: usize,
    pub input: usize,
    pub default: f32,
}

/// Binds node `node` (a table-bound [`IrNode::UGen`] kind — one registered
/// via [`crate::dsl::compiler::UGenRegistry::register_table_bound`], not the
/// ordinary bare-factory registry) to coefficient table `table_id` in a
/// [`crate::coeff_table::CoeffTableBank`], resolved at
/// [`IrSynthDef::compile_with_tables`] time.
///
/// A side table alongside `nodes`/`edges`/`params` — the same shape as
/// [`IrParam`] — rather than a new [`IrNode`] variant, because a table
/// reference is not a value flowing through the signal graph the way a
/// `Const`/`Param` output is: it identifies which data a node's *construction*
/// should be bound to, not a port any edge could carry. This is the "IR
/// extension" arm of the id-reference mechanism this ticket owns; see
/// `docs/coeff-table-bank-format.md` for the full design note, including why
/// the DSL text surface does not (yet) expose an equivalent — that document
/// covers the deliberate scope boundary of what this bump does and does not
/// wire up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrTableBinding {
    /// Index into `IrSynthDef::nodes` of the table-bound UGen node.
    pub node: usize,
    /// The table id to resolve against the bank passed to `compile_with_tables`.
    pub table_id: u32,
}

/// The inspectable, serializable form of a synthesis graph.
#[derive(Debug, Clone, PartialEq)]
pub struct IrSynthDef {
    pub format_version: u16,
    pub name: String,
    pub class: SynthDefClass,
    /// Declared output channel count (1 = mono). A shell constraint; `1` for
    /// everything the DSL produces today.
    pub output_channels: u16,
    pub nodes: Vec<IrNode>,
    pub edges: Vec<IrEdge>,
    pub params: Vec<IrParam>,
    /// Audio input nodes `(name, node_index)` — non-empty only for effects.
    pub audio_inputs: Vec<(String, usize)>,
    /// Coefficient-table id references (MOT-634; format version 3+). Empty
    /// for every document produced before this field existed, and for any
    /// document that simply doesn't use table-bound UGen kinds.
    pub table_bindings: Vec<IrTableBinding>,
    /// The node whose output is the def's output. It also anchors the done
    /// action: a live synth is freed when a done-reporting node's silence
    /// reaches this node (through a `Mul`, the numerator of a `Div`, both
    /// terms of an `Add`/`Sub`, or a pass-through processor's `in` port),
    /// not when any node at all reports done. See
    /// [`Engine::free_done_synths`](crate::engine::Engine::free_done_synths).
    pub output_node: usize,
}

/// Errors from IR validation.
#[derive(Debug, Clone, PartialEq)]
pub enum IrError {
    /// A UGen node references a kind that is neither a core kind nor registered.
    UnknownKind(String),
    /// An edge or param references a node index outside `nodes`.
    NodeOutOfRange { at: &'static str, index: usize },
    /// An edge (or inline const) targets an input port outside the kind's arity.
    InputOutOfRange {
        node: usize,
        input: usize,
        arity: usize,
    },
    /// The output node index is outside `nodes`.
    OutputOutOfRange(usize),
    /// The graph contains a cycle (not a DAG).
    Cycle,
    /// A param entry does not reference a `Param` node.
    ParamNotAParamNode { param: String, node: usize },
    /// A `Source` has an audio input, or an `Effect` has none.
    ShellViolation(String),
    /// A `table_bindings` entry references a node that is not an
    /// `IrNode::UGen` (a `Const`/`Param` has nothing to bind a table to).
    TableBindingNotAUGenNode { node: usize },
    /// A node whose kind is registered *only* as table-bound (no bare-factory
    /// entry) has no `table_bindings` entry naming it — it can never be
    /// constructed. This is the check that turns "forgot to bind a table"
    /// into a validation error instead of a silently-unfilled node — see
    /// `IrTableBinding`'s doc.
    MissingTableBinding { node: usize, kind: String },
    /// `compile_with_banks` could not resolve a program-bound node's
    /// `table_bindings` id against the sample-program bank (or was given no
    /// program bank).
    ProgramNotFound(u32),
    /// `compile_with_tables` could not resolve a `table_bindings` entry's id
    /// against the bank it was given.
    TableNotFound(u32),
    /// A UGen node leaves a `required` input port (per
    /// [`InputSpec::required`](crate::node::InputSpec::required)) with
    /// neither a connected edge nor an inline const value. Compiling this
    /// document would build a graph `AudioGraph::prepare` refuses to render
    /// (it panics on exactly this condition) — `validate` catches it first,
    /// so a malformed/untrusted document is rejected as a `Result::Err`
    /// rather than reaching that panic.
    RequiredInputUnconnected { node: usize, input: usize },
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrError::UnknownKind(k) => write!(f, "unknown UGen kind: {k}"),
            IrError::NodeOutOfRange { at, index } => {
                write!(f, "{at} references out-of-range node index {index}")
            }
            IrError::InputOutOfRange { node, input, arity } => write!(
                f,
                "node {node}: input port {input} out of range (arity {arity})"
            ),
            IrError::OutputOutOfRange(i) => write!(f, "output node index {i} out of range"),
            IrError::Cycle => write!(f, "graph contains a cycle (not a DAG)"),
            IrError::ParamNotAParamNode { param, node } => {
                write!(
                    f,
                    "param {param:?} references node {node}, which is not a Param"
                )
            }
            IrError::ShellViolation(msg) => write!(f, "shell violation: {msg}"),
            IrError::TableBindingNotAUGenNode { node } => {
                write!(
                    f,
                    "table binding references node {node}, which is not a UGen"
                )
            }
            IrError::MissingTableBinding { node, kind } => write!(
                f,
                "node {node} (kind {kind:?}) is table-bound-only but has no table_bindings entry"
            ),
            IrError::TableNotFound(id) => write!(f, "table id {id} not found in bank"),
            IrError::ProgramNotFound(id) => {
                write!(f, "sample program id {id} not found in the program bank")
            }
            IrError::RequiredInputUnconnected { node, input } => write!(
                f,
                "node {node}: required input port {input} has no connected edge or inline const"
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Kind classification
// ---------------------------------------------------------------------------

/// The DSL's core arithmetic kinds: canonical IR kind name paired with the AST
/// [`BinOp`]. Single source of truth for the name↔op mapping the decompiler,
/// compiler, and validator share — so the four names live in exactly one place.
///
/// The op→engine-[`BinOpKind`] half of the mapping is *not* restated here; it
/// lives on [`BinOp::kind`], which the DSL compiler uses too.
const BINOPS: [(&str, BinOp); 4] = [
    ("Add", BinOp::Add),
    ("Sub", BinOp::Sub),
    ("Mul", BinOp::Mul),
    ("Div", BinOp::Div),
];

/// The unary-negation core kind (1 input).
const NEG_KIND: &str = "Neg";
/// The audio-input pass-through core kind.
const AUDIO_IN_KIND: &str = "audioIn";
/// The DSL name of the sidechain input: an `audioIn` node whose audio input is
/// named [`SIDECHAIN_INPUT_NAME`] instead of `"in"`.
const SIDECHAIN_IN_NAME: &str = "sidechainIn";
/// The audio-input name a `sidechainIn` node is registered under.
const SIDECHAIN_INPUT_NAME: &str = "sidechain";

/// The engine [`BinOpKind`] for a kind name, if it is one of the core binops.
fn binop_kind(name: &str) -> Option<BinOpKind> {
    BINOPS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, op)| op.kind())
}

/// The canonical kind name for an AST [`BinOp`].
fn binop_name(op: BinOp) -> &'static str {
    BINOPS
        .iter()
        .find(|(_, o)| *o == op)
        .map(|&(n, _)| n)
        .expect("BINOPS covers every BinOp variant")
}

/// Input arity of a core kind (binops = 2, `Neg` = 1), or `None` if not core.
fn core_kind_arity(kind: &str) -> Option<usize> {
    if binop_kind(kind).is_some() {
        Some(2)
    } else if kind == NEG_KIND {
        Some(1)
    } else {
        None
    }
}

/// Input arity of a UGen kind, matching exactly which factory
/// [`build_base`](IrSynthDef::build_base) will use for *this* node: core
/// arithmetic always wins; otherwise `table_bound` (whether this node has a
/// `table_bindings` entry, i.e. whether `build_base` will route it through
/// `add_table_bound_ugen_node` instead of [`add_ugen_node`]) selects which
/// registry to consult, mirroring those two functions' lookups one-for-one:
///
/// - `table_bound = true`: only `reg.table_bound_entry(kind)` — same as
///   `add_table_bound_ugen_node`, which never falls back to a bare entry
///   even if one exists under the same name.
/// - `table_bound = false`: `reg.entry(kind)` first — same as `add_ugen_node`,
///   which never falls back to a table-bound entry even if one exists — but
///   with *one* deliberate extra fallback to `reg.table_bound_entry(kind)`
///   when no bare entry exists at all. That fallback is not about matching
///   construction (an unbound node whose kind is table-bound-only can never
///   be built by `add_ugen_node`); it exists purely so `validate`'s
///   arity/port-range checks don't fail early with a generic `UnknownKind`
///   for a table-bound-only kind that's simply missing its binding —
///   [`MissingTableBinding`](IrError::MissingTableBinding) is the separate,
///   more specific check that catches that case.
///
/// A name registered in *both* registries (see `UGenRegistry::register_table_bound`'s
/// doc for how that arises) is exactly the case this per-node awareness
/// exists for: without it, an arity check here could disagree with which
/// factory `build_base` actually calls for a given node (MOT-652).
fn kind_arity(reg: &UGenRegistry, kind: &str, table_bound: bool) -> Option<usize> {
    core_kind_arity(kind).or_else(|| {
        if table_bound {
            reg.bound_ports(kind).map(|(n, _)| n.len())
        } else {
            reg.entry(kind)
                .map(|e| e.input_names.len())
                .or_else(|| reg.bound_ports(kind).map(|(n, _)| n.len()))
        }
    })
}

/// Per-port `required` flags of a core kind (binops: both required; `Neg`:
/// its one port required — matching `BINOP_INPUTS`/`NegUGen`'s own spec in
/// `src/ugens/math.rs`), or `None` if not core.
fn core_kind_required(kind: &str) -> Option<&'static [bool]> {
    if binop_kind(kind).is_some() {
        Some(&[true, true])
    } else if kind == NEG_KIND {
        Some(&[true])
    } else {
        None
    }
}

/// Per-port `required` flags of a UGen kind (same order as [`kind_arity`]'s
/// arity, and resolved by the identical bare-vs-table-bound rule — see that
/// function's doc for why the rule has to match `build_base`'s factory choice
/// node-for-node). `None` only when `kind` is unknown, which `validate`'s
/// earlier `UnknownKind` check has already rejected by the time this runs.
fn kind_required<'a>(reg: &'a UGenRegistry, kind: &str, table_bound: bool) -> Option<&'a [bool]> {
    core_kind_required(kind).or_else(|| {
        if table_bound {
            reg.bound_ports(kind).map(|(_, r)| r)
        } else {
            reg.entry(kind)
                .map(|e| e.required.as_slice())
                .or_else(|| reg.bound_ports(kind).map(|(_, r)| r))
        }
    })
}

/// Whether `kind` is registered *only* as table-bound (no bare-factory
/// entry and not a core arithmetic kind) — the condition
/// [`IrError::MissingTableBinding`] guards against when unaccompanied by a
/// `table_bindings` entry.
fn is_table_bound_only(reg: &UGenRegistry, kind: &str) -> bool {
    core_kind_arity(kind).is_none() && reg.entry(kind).is_none() && reg.bound_ports(kind).is_some()
}

/// What a `table_bindings` entry resolved to for its node.
#[derive(Clone)]
enum Resolved {
    /// A coefficient table (a table-bound kind).
    Table(Arc<CoeffTable>),
    /// A sample program (a program-bound kind).
    Program(Arc<BoundProgram>),
}

/// Bounds-check a referenced node index, labelling the referrer for the error.
fn require_node(node_count: usize, index: usize, at: &'static str) -> Result<(), IrError> {
    if index >= node_count {
        Err(IrError::NodeOutOfRange { at, index })
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

impl IrSynthDef {
    /// Structural validation against a registry. Checks: every kind is known;
    /// edge/param node indices and input ports are in range; the output node
    /// exists; the graph is a DAG; params reference `Param` nodes; and the
    /// engine-general half of the class shell (`Source` has no audio input,
    /// `Effect` has at least one).
    pub fn validate(&self, reg: &UGenRegistry) -> Result<(), IrError> {
        let n = self.nodes.len();

        // Node kinds and inline-const ports.
        for (i, node) in self.nodes.iter().enumerate() {
            if let IrNode::UGen { kind, consts } = node {
                let table_bound = self.table_bindings.iter().any(|tb| tb.node == i);
                let arity = kind_arity(reg, kind, table_bound)
                    .ok_or_else(|| IrError::UnknownKind(kind.clone()))?;
                for &(input, _) in consts {
                    if input as usize >= arity {
                        return Err(IrError::InputOutOfRange {
                            node: i,
                            input: input as usize,
                            arity,
                        });
                    }
                }
            }
        }

        // Edges: endpoints in range, target port within destination arity.
        for e in &self.edges {
            require_node(n, e.from, "edge.from")?;
            require_node(n, e.to, "edge.to")?;
            let arity = self.node_arity(reg, e.to)?;
            if e.to_input >= arity {
                return Err(IrError::InputOutOfRange {
                    node: e.to,
                    input: e.to_input,
                    arity,
                });
            }
        }

        // Required input ports: every `required` port (InputSpec::required)
        // must be satisfied by either a connected edge or an inline const —
        // both become a real `AudioGraph` edge once `compile`/`build_base`
        // materializes inline consts as `Const` nodes, so either one counts
        // as "connected" from `AudioGraph::prepare`'s perspective. Rejecting
        // the gap here, as a `Result::Err`, is the compile-time counterpart
        // to `AudioGraph::prepare`'s panic on the same condition for a
        // graph built directly (not through IR) — this is the layer meant
        // for untrusted/external documents, so it must not panic.
        for (i, node) in self.nodes.iter().enumerate() {
            if let IrNode::UGen { kind, consts } = node {
                let table_bound = self.table_bindings.iter().any(|tb| tb.node == i);
                let required = kind_required(reg, kind, table_bound)
                    .ok_or_else(|| IrError::UnknownKind(kind.clone()))?;
                for (input, &is_required) in required.iter().enumerate() {
                    if !is_required {
                        continue;
                    }
                    let has_edge = self.edges.iter().any(|e| e.to == i && e.to_input == input);
                    let has_const = consts.iter().any(|&(c_input, _)| c_input as usize == input);
                    if !has_edge && !has_const {
                        return Err(IrError::RequiredInputUnconnected { node: i, input });
                    }
                }
            }
        }

        // Output node.
        if self.output_node >= n {
            return Err(IrError::OutputOutOfRange(self.output_node));
        }

        // Params reference Param nodes.
        for p in &self.params {
            require_node(n, p.node, "param.node")?;
            if !matches!(self.nodes[p.node], IrNode::Param { .. }) {
                return Err(IrError::ParamNotAParamNode {
                    param: p.name.clone(),
                    node: p.node,
                });
            }
        }

        // Audio inputs reference nodes in range.
        for (_, node) in &self.audio_inputs {
            require_node(n, *node, "audio_input")?;
        }

        // Table bindings: node in range and a UGen node.
        for tb in &self.table_bindings {
            require_node(n, tb.node, "table_binding.node")?;
            if !matches!(self.nodes[tb.node], IrNode::UGen { .. }) {
                return Err(IrError::TableBindingNotAUGenNode { node: tb.node });
            }
        }

        // Every table-bound-only kind must have a binding — otherwise it can
        // never be constructed by either compile path.
        for (i, node) in self.nodes.iter().enumerate() {
            if let IrNode::UGen { kind, .. } = node
                && is_table_bound_only(reg, kind)
                && !self.table_bindings.iter().any(|tb| tb.node == i)
            {
                return Err(IrError::MissingTableBinding {
                    node: i,
                    kind: kind.clone(),
                });
            }
        }

        self.check_acyclic()?;
        self.check_shell()?;
        Ok(())
    }

    /// Input arity of node `i` (Const/Param = 0).
    fn node_arity(&self, reg: &UGenRegistry, i: usize) -> Result<usize, IrError> {
        match &self.nodes[i] {
            IrNode::Const(_) | IrNode::Param { .. } => Ok(0),
            IrNode::UGen { kind, .. } => {
                let table_bound = self.table_bindings.iter().any(|tb| tb.node == i);
                kind_arity(reg, kind, table_bound).ok_or_else(|| IrError::UnknownKind(kind.clone()))
            }
        }
    }

    /// Kahn's algorithm over the edge dependencies; a leftover node means a cycle.
    fn check_acyclic(&self) -> Result<(), IrError> {
        let n = self.nodes.len();
        let mut in_degree = alloc::vec![0usize; n];
        for e in &self.edges {
            in_degree[e.to] += 1;
        }
        let mut queue: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
        let mut visited = 0usize;
        while let Some(node) = queue.pop() {
            visited += 1;
            for e in self.edges.iter().filter(|e| e.from == node) {
                in_degree[e.to] -= 1;
                if in_degree[e.to] == 0 {
                    queue.push(e.to);
                }
            }
        }
        if visited == n {
            Ok(())
        } else {
            Err(IrError::Cycle)
        }
    }

    /// The engine-general half of the class shell.
    fn check_shell(&self) -> Result<(), IrError> {
        match self.class {
            SynthDefClass::Source => {
                if !self.audio_inputs.is_empty() {
                    return Err(IrError::ShellViolation(
                        "Source must have no audio inputs".to_string(),
                    ));
                }
            }
            SynthDefClass::Effect => {
                if self.audio_inputs.is_empty() {
                    return Err(IrError::ShellViolation(
                        "Effect must have at least one audio input".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Compile: IR -> SynthDef
// ---------------------------------------------------------------------------

impl IrSynthDef {
    /// Rebuild a renderable [`SynthDef`] from this IR, via the same
    /// [`SynthDefBuilder`] path the DSL compiler uses. The base nodes keep their
    /// IR indices (so edges stay valid); inline `consts` are materialized as
    /// extra `Const` nodes appended afterwards.
    ///
    /// A document whose `table_bindings` is non-empty cannot be compiled this
    /// way: the node(s) it names are table-bound-only kinds with no bare
    /// factory, so building them here fails with [`IrError::UnknownKind`].
    /// Use [`compile_with_tables`](Self::compile_with_tables) for those.
    ///
    /// Assumes the IR is valid; call [`validate`](Self::validate) first if the
    /// IR comes from an untrusted source.
    pub fn compile(&self, reg: &UGenRegistry) -> Result<SynthDef, IrError> {
        let resolved: BTreeMap<usize, Resolved> = BTreeMap::new();
        let mut builder = self.build_base(reg, &resolved)?;
        builder.set_output(self.output_node);
        Ok(builder.build())
    }

    /// Like [`compile`](Self::compile), but also resolves every entry in
    /// `table_bindings` against `bank` and binds the resulting table to its
    /// node — the compile-time half of the coefficient-table-bank
    /// id-reference mechanism (see [`IrTableBinding`]'s doc).
    ///
    /// Resolution is a snapshot: each bound node's factory closes over an
    /// `Arc<CoeffTable>` cloned from the bank at this call, not a live
    /// handle to the bank. A synth compiled this way does not observe a
    /// later [`CoeffTableBank::replace`]/[`CoeffTableBank::free`] on the same
    /// id — proving that a *later* `compile_with_tables` call sees updated
    /// or removed content is how the replace/free paths are covered (see
    /// `tests/coeff_table_bank.rs`), not live in-synth updates. Whether a
    /// future consuming UGen wants live re-resolution per block (which would
    /// need a bank handle reachable from `process()`, not just `compile`) is
    /// left to whichever ticket adds that UGen.
    ///
    /// Errors with [`IrError::UnknownKind`] if a bound node's kind is not a
    /// registered table-bound kind, and with [`IrError::TableNotFound`] if
    /// its `table_id` is not currently registered in `bank`.
    pub fn compile_with_tables(
        &self,
        reg: &UGenRegistry,
        bank: &CoeffTableBank,
    ) -> Result<SynthDef, IrError> {
        self.compile_with_banks(reg, bank, None)
    }

    /// Like [`compile_with_tables`](Self::compile_with_tables), with a
    /// sample-program bank as well: a `table_bindings` entry whose node is a
    /// program-bound kind (registered with
    /// [`UGenRegistry::register_program_bound`], and not table-bound) names a
    /// program in `programs` instead of a table in `tables`. Every voice
    /// built from the compiled def shares the one bound program (and with it
    /// the state the program's voices share), unlike a table, which is
    /// cloned at this call. Errors with [`IrError::ProgramNotFound`] when the
    /// id is not registered, or when `programs` is `None`.
    pub fn compile_with_banks(
        &self,
        reg: &UGenRegistry,
        tables: &CoeffTableBank,
        programs: Option<&SampleProgramBank>,
    ) -> Result<SynthDef, IrError> {
        let mut resolved: BTreeMap<usize, Resolved> = BTreeMap::new();
        for binding in &self.table_bindings {
            let kind = match self.nodes.get(binding.node) {
                Some(IrNode::UGen { kind, .. }) => kind.as_str(),
                _ => "",
            };
            let program_bound =
                reg.table_bound_entry(kind).is_none() && reg.program_bound_entry(kind).is_some();
            let r = if program_bound {
                let program = programs
                    .and_then(|b| b.get(ProgramId(binding.table_id)))
                    .ok_or(IrError::ProgramNotFound(binding.table_id))?;
                Resolved::Program(program.clone())
            } else {
                let table = tables
                    .get(crate::coeff_table::TableId(binding.table_id))
                    .ok_or(IrError::TableNotFound(binding.table_id))?;
                Resolved::Table(Arc::new(table.clone()))
            };
            resolved.insert(binding.node, r);
        }
        let mut builder = self.build_base(reg, &resolved)?;
        builder.set_output(self.output_node);
        Ok(builder.build())
    }

    /// Shared node/edge/param/audio-input construction for
    /// [`compile`](Self::compile) and
    /// [`compile_with_tables`](Self::compile_with_tables). `resolved` maps a
    /// node index to an already-resolved table for that node (empty for
    /// plain `compile`); every other node is built exactly as `compile`
    /// always has.
    fn build_base(
        &self,
        reg: &UGenRegistry,
        resolved: &BTreeMap<usize, Resolved>,
    ) -> Result<SynthDefBuilder, IrError> {
        let mut builder = SynthDefBuilder::new(self.name.clone());

        // Base nodes, in IR index order.
        for (i, node) in self.nodes.iter().enumerate() {
            match node {
                IrNode::Const(v) => {
                    let v = *v;
                    builder.add_node(move || Box::new(ugens::Const::new(v)));
                }
                IrNode::Param { default, .. } => {
                    let v = *default;
                    builder.add_node(move || Box::new(ugens::Param::new(v)));
                }
                IrNode::UGen { kind, .. } => {
                    if let Some(Resolved::Table(table)) = resolved.get(&i) {
                        add_table_bound_ugen_node(&mut builder, reg, kind, table.clone())?;
                    } else if let Some(Resolved::Program(program)) = resolved.get(&i) {
                        add_program_bound_ugen_node(&mut builder, reg, kind, program.clone())?;
                    } else {
                        add_ugen_node(&mut builder, reg, kind)?;
                    }
                }
            }
        }

        // Wired edges (reference base-node IR indices).
        for e in &self.edges {
            builder.connect(e.from, e.to, e.to_input);
        }

        // Inline consts → appended Const nodes wired to their input ports.
        for (i, node) in self.nodes.iter().enumerate() {
            if let IrNode::UGen { consts, .. } = node {
                for &(input, value) in consts {
                    let const_idx = builder.add_node(move || Box::new(ugens::Const::new(value)));
                    builder.connect(const_idx, i, input as usize);
                }
            }
        }

        // Params and audio inputs.
        for p in &self.params {
            builder.param(p.name.clone(), p.node, p.input);
        }
        for (name, node) in &self.audio_inputs {
            builder.audio_input(name.clone(), *node);
        }

        Ok(builder)
    }
}

/// Add a UGen node for `kind`, resolving core arithmetic kinds directly and
/// everything else through the bare-factory registry.
fn add_ugen_node(
    builder: &mut SynthDefBuilder,
    reg: &UGenRegistry,
    kind: &str,
) -> Result<usize, IrError> {
    if let Some(bk) = binop_kind(kind) {
        return Ok(builder.add_node(move || Box::new(ugens::BinOpUGen::new(bk))));
    }
    if kind == NEG_KIND {
        return Ok(builder.add_node(|| Box::new(ugens::NegUGen)));
    }
    let factory = reg
        .entry(kind)
        .ok_or_else(|| IrError::UnknownKind(kind.to_string()))?
        .factory;
    Ok(builder.add_node(move || factory()))
}

/// Add a table-bound UGen node for `kind`, closing over `table` so every
/// instance this factory produces (one per voice spawn) is bound to the same
/// resolved table.
fn add_table_bound_ugen_node(
    builder: &mut SynthDefBuilder,
    reg: &UGenRegistry,
    kind: &str,
    table: Arc<CoeffTable>,
) -> Result<usize, IrError> {
    let factory = reg
        .table_bound_entry(kind)
        .ok_or_else(|| IrError::UnknownKind(kind.to_string()))?
        .factory
        .clone();
    Ok(builder.add_node(move || factory(table.clone())))
}

/// Add a program-bound UGen node for `kind`, closing over `program` so every
/// instance (one per voice spawn) shares the one bound program.
fn add_program_bound_ugen_node(
    builder: &mut SynthDefBuilder,
    reg: &UGenRegistry,
    kind: &str,
    program: Arc<BoundProgram>,
) -> Result<usize, IrError> {
    let factory = reg
        .program_bound_entry(kind)
        .ok_or_else(|| IrError::UnknownKind(kind.to_string()))?
        .factory
        .clone();
    Ok(builder.add_node(move || factory(program.clone())))
}

// ---------------------------------------------------------------------------
// Decompile: AST -> IR
// ---------------------------------------------------------------------------

/// Decompile a parsed DSL declaration into an `IrSynthDef`, mirroring the DSL
/// compiler's node/edge construction exactly (same order, same topology).
///
/// `reg` is consulted only to resolve zero-argument UGen variables (e.g.
/// `whiteNoise` used bare), matching the compiler.
pub fn from_decl(decl: &SynthDefDecl, reg: &UGenRegistry) -> IrSynthDef {
    let mut b = IrBuilder::new(reg);

    // Param nodes first, exactly as the compiler does.
    for param in &decl.params {
        let idx = b.push(IrNode::Param {
            name: param.name.clone(),
            default: param.default,
        });
        b.params.push(IrParam {
            name: param.name.clone(),
            node: idx,
            input: 0,
            default: param.default,
        });
        b.scope.insert(param.name.clone(), idx);
    }

    let output_node = b.compile_expr(&decl.body);

    let class = if b.audio_inputs.is_empty() {
        SynthDefClass::Source
    } else {
        SynthDefClass::Effect
    };

    IrSynthDef {
        format_version: FORMAT_VERSION,
        name: decl.name.clone(),
        class,
        output_channels: 1,
        nodes: b.nodes,
        edges: b.edges,
        params: b.params,
        audio_inputs: b.audio_inputs,
        // The DSL cannot author a table binding today — see `IrTableBinding`'s
        // doc for that scope boundary — so every decompiled document has none.
        table_bindings: Vec::new(),
        output_node,
    }
}

/// Mirrors `dsl::compiler::Compiler`, emitting IR nodes instead of factories.
struct IrBuilder<'a> {
    reg: &'a UGenRegistry,
    nodes: Vec<IrNode>,
    edges: Vec<IrEdge>,
    params: Vec<IrParam>,
    audio_inputs: Vec<(String, usize)>,
    scope: BTreeMap<String, usize>,
    /// The `sidechainIn` node once created; later references reuse it (as
    /// `dsl::compiler::Compiler` does).
    sidechain_in: Option<usize>,
}

impl<'a> IrBuilder<'a> {
    fn new(reg: &'a UGenRegistry) -> Self {
        IrBuilder {
            reg,
            nodes: Vec::new(),
            edges: Vec::new(),
            params: Vec::new(),
            audio_inputs: Vec::new(),
            scope: BTreeMap::new(),
            sidechain_in: None,
        }
    }

    fn push(&mut self, node: IrNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    fn connect(&mut self, from: usize, to: usize, to_input: usize) {
        self.edges.push(IrEdge { from, to, to_input });
    }

    /// Push a UGen node with no inline consts (the only shape decompile emits).
    fn push_ugen(&mut self, kind: impl Into<String>) -> usize {
        self.push(IrNode::UGen {
            kind: kind.into(),
            consts: Vec::new(),
        })
    }

    /// Mirror of `Compiler::compile_expr` — the same AST traversal, emitting IR
    /// nodes instead of graph nodes. The two must stay in lockstep; the check
    /// that enforces it is the byte-identical render test in `tests/ir.rs`
    /// (`DSL → SynthDef` vs `DSL → IR → SynthDef`). Touch one, run that test.
    ///
    /// **This duplication is deliberate.** The obvious dedup — routing the DSL
    /// compiler through the IR so this traversal exists once — would make `dsl`
    /// depend on `ir`, and `ir` is an optional feature that both WASM builds
    /// turn off (`web/build.sh` passes `--no-default-features`). Unifying them
    /// would force the IR into every WASM bundle, which the crate's
    /// `opt-level = "s"` + LTO profile exists to avoid. The duplicate traversal
    /// is the cheaper of the two costs.
    fn compile_expr(&mut self, expr: &Expr) -> usize {
        match expr {
            Expr::Lit(v) => self.push(IrNode::Const(*v)),

            Expr::Var(name) => {
                if let Some(&idx) = self.scope.get(name) {
                    idx
                } else if name == AUDIO_IN_KIND {
                    let idx = self.push_ugen(AUDIO_IN_KIND);
                    self.audio_inputs.push(("in".to_string(), idx));
                    idx
                } else if name == SIDECHAIN_IN_NAME {
                    match self.sidechain_in {
                        Some(idx) => idx,
                        None => {
                            let idx = self.push_ugen(AUDIO_IN_KIND);
                            self.audio_inputs
                                .push((SIDECHAIN_INPUT_NAME.to_string(), idx));
                            self.sidechain_in = Some(idx);
                            idx
                        }
                    }
                } else {
                    // Zero-argument UGen (e.g. whiteNoise). The declaration
                    // already compiled successfully, so this is registered;
                    // consult the registry to mirror the compiler's check.
                    debug_assert!(
                        self.reg.entry(name).is_some(),
                        "unknown bare identifier in decompile: {name}"
                    );
                    self.push_ugen(name.clone())
                }
            }

            Expr::App(func_name, args) => {
                let node_idx = self.push_ugen(func_name.clone());
                for (i, arg) in args.iter().enumerate() {
                    let arg_idx = self.compile_expr(arg);
                    self.connect(arg_idx, node_idx, i);
                }
                node_idx
            }

            Expr::BinOp(op, lhs, rhs) => {
                let lhs_idx = self.compile_expr(lhs);
                let rhs_idx = self.compile_expr(rhs);
                let node_idx = self.push_ugen(binop_name(*op));
                self.connect(lhs_idx, node_idx, 0);
                self.connect(rhs_idx, node_idx, 1);
                node_idx
            }

            Expr::Neg(inner) => {
                let inner_idx = self.compile_expr(inner);
                let node_idx = self.push_ugen(NEG_KIND);
                self.connect(inner_idx, node_idx, 0);
                node_idx
            }

            Expr::Let(bindings, body) => {
                for binding in bindings {
                    let idx = self.compile_expr(&binding.value);
                    self.scope.insert(binding.name.clone(), idx);
                }
                self.compile_expr(body)
            }
        }
    }
}

#[cfg(test)]
mod required_consistency_tests {
    use super::*;
    use crate::node::UGen;

    /// `core_kind_required`'s hardcoded per-port flags for the core
    /// arithmetic kinds (`Add`/`Sub`/`Mul`/`Div`/`Neg`, which bypass
    /// `UGenRegistry` entirely — see `kind_required`'s doc) are a second,
    /// independent statement of the same fact `src/ugens/math.rs`'s
    /// `BINOP_INPUTS`/`NegUGen`'s `ugen_spec!` already declare. Nothing
    /// forces the two to move together; this probes the real `BinOpUGen`/
    /// `NegUGen` instances and checks `core_kind_required` against their
    /// own `spec()`, the same way `tests/registry_required_consistency.rs`
    /// does for every registry-backed kind (which these five are not).
    #[test]
    fn core_kind_required_matches_the_ugens_it_constructs() {
        for (name, op) in BINOPS {
            let probe = ugens::BinOpUGen::new(op.kind());
            let actual: Vec<bool> = probe.spec().inputs.iter().map(|i| i.required).collect();
            let declared =
                core_kind_required(name).unwrap_or_else(|| panic!("{name} should be a core kind"));
            assert_eq!(
                declared,
                actual.as_slice(),
                "{name}: core_kind_required disagrees with BinOpUGen::spec()"
            );
        }

        let probe = ugens::NegUGen;
        let actual: Vec<bool> = probe.spec().inputs.iter().map(|i| i.required).collect();
        let declared = core_kind_required(NEG_KIND).expect("Neg should be a core kind");
        assert_eq!(
            declared,
            actual.as_slice(),
            "Neg: core_kind_required disagrees with NegUGen::spec()"
        );
    }
}
