//! What a 16-bit x86 function's direct callees do to the stack, recorded on
//! its graph.
//!
//! Each callee is judged from its own code: the returns it has, and whether
//! the stack walk of the lift (`x86_16_stack`) proves them, with its own
//! calls judged the same way to a depth of [`SUMMARY_DEPTH`]. The
//! graph gets one warning under [`CALLEE_STACK_WARNING_PREFIX`] per chunk of
//! callees. It is evidence, not a gap: it makes no graph partial and is no
//! part of a function's text.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use iced_x86::{
    Code, Decoder, DecoderOptions, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind,
    Register,
};

use crate::analysis::{
    AnalysisProfile, AnalysisStatus, FunctionGraph, InstructionRecord, Limits,
    analyze_function_with_profile,
};
use crate::decompile::summary::MAX_STACK_PARAMETERS;
use crate::image::Image;
use crate::ir::{
    ControlTarget, Effect, RegisterSlice, StackEvidence, X86_16_ROOT_PREFIX, X86_16Callee,
    X86_16OwnStack, x86_16_effects, x86_16_own_stack,
};
use crate::ne::NeRelocation;
use crate::x86_16_flow::{self as flow, Flow};

pub const CALLEE_STACK_WARNING_PREFIX: &str = "x86-16 callee stack: ";

/// Most direct callees of one function that are judged.
const MAX_SUMMARIZED_CALLEES: usize = 128;
/// Most jumps followed from one callee to the code that answers for it.
const MAX_SLOT_JUMPS: usize = 4;
/// Levels of callees judged below a direct callee. The calls of the last
/// level are not known, so a recursion ends there.
const SUMMARY_DEPTH: u8 = 2;
/// Bounds of one callee's traversal.
const SUMMARY_LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};
const MAX_CACHED: usize = 1 << 16;

/// What a call of one function does to the stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CalleeStack {
    /// Its returns agree: each takes `return_bytes` of return address, 2 for
    /// `ret` and 4 for `retf`, and `pops` more (`ret N`). `proven` when the
    /// stack walk also finds `sp` at its entry value and the return address
    /// unwritten at every one, no way out besides them, and every call it
    /// makes is to a callee proven in the same way or to the stack probe,
    /// and every register the custom preserves is known to be back or to
    /// differ.
    Returns {
        return_bytes: u8,
        pops: u16,
        proven: bool,
    },
    /// The compiler runtime's stack probe: after the call, returned from
    /// near or `far`, `sp` is `ax` lower than before it. `bx` and `cx` are
    /// clobbered, and by the far form `dx`.
    StackProbe { far: bool, proven: bool },
    /// Its code says that no one convention holds for it, with how in one
    /// word: nothing is concluded from the call site either.
    Contradicts(String),
    /// It jumps to a function of another module, by an instruction or
    /// through a far jump stored in data.
    Import,
    /// Not known, with why in one word.
    Unknown(String),
}

/// What a graph records of one direct callee.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalleeSummary {
    pub stack: CalleeStack,
    /// The code `stack` was read from, when the callee only jumps there, by an
    /// instruction or by a far jump stored in data. The latter is the image's
    /// static content, which the program may rewrite: what is read through it
    /// is never `proven`.
    pub slot: Option<u64>,
    /// The registers the custom preserves that its code changes, as bits of
    /// [`crate::ir::X86_16_CHANGEABLE`], at a return with `sp` back at its
    /// entry value. It holds for the caller whatever `stack` says.
    pub changes: u8,
    /// Its code uses the `bp` it is entered with for more than saving it.
    pub uses_frame: bool,
    /// The words above its return address that its code is seen to access,
    /// and whether it writes there.
    pub reach: u16,
    pub reach_writes: bool,
    /// It returns, and `reach` is all it accesses there.
    pub listed: bool,
    /// The registers that can pass an argument and that its code may read
    /// before writing them. `None` where that was not looked at.
    pub register_arguments: Option<RegisterReads>,
    /// Its code, or a callee it judged, has a software interrupt.
    pub interrupts: bool,
}

/// Bits of [`ARGUMENT_REGISTERS`] that a function may read before writing
/// them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegisterReads {
    /// Read by its own instructions or a known DOS service, or, of
    /// [`UNPRESERVED`], by a callee.
    pub read: u16,
    /// What it may read, which is not shown: what an unknown software
    /// interrupt of it may take, and what a `pop` from a slot that is not
    /// known may have given back. It is not passed up to a caller.
    pub maybe: u16,
}

impl CalleeSummary {
    /// What its code does to a caller.
    pub(crate) fn effects(&self) -> X86_16Callee {
        X86_16Callee {
            changes: self.changes,
            uses_frame: self.uses_frame,
            reach: self.reach,
            reach_writes: self.reach_writes,
            listed: self.listed,
            // A callee whose returns are known and whose registers were not
            // looked at may take some.
            register_arguments: self
                .register_arguments
                .map_or(matches!(self.stack, CalleeStack::Returns { .. }), |reads| {
                    reads.read | reads.maybe != 0
                }),
            interrupts: self.interrupts,
        }
    }

    fn words(&self) -> Vec<String> {
        let mut words = match &self.stack {
            CalleeStack::Returns {
                return_bytes,
                pops,
                proven,
            } => vec![
                format!("ret={return_bytes}"),
                format!("pops={pops}"),
                if *proven { "proven" } else { "returns-agree" }.to_owned(),
            ],
            CalleeStack::StackProbe { far, proven } => vec![
                format!("probe={}", if *far { "far" } else { "near" }),
                if *proven { "proven" } else { "stored" }.to_owned(),
            ],
            CalleeStack::Contradicts(how) => vec![format!("contradicts={how}")],
            CalleeStack::Import => vec!["import".to_owned()],
            CalleeStack::Unknown(reason) => vec![format!("unknown={reason}")],
        };
        if self.changes > 0 {
            words.push(format!("changes={}", self.changes));
        }
        if self.reach > 0 {
            words.push(format!("reach={}", self.reach));
        }
        if self.reach_writes {
            words.push("writes".to_owned());
        }
        if self.uses_frame {
            words.push("uses-frame".to_owned());
        }
        if self.interrupts {
            words.push("interrupts".to_owned());
        }
        if self.listed {
            words.push("listed".to_owned());
        }
        if let Some(RegisterReads { read, maybe }) = self.register_arguments {
            words.push(format!("register-arguments={read},{maybe}"));
        }
        if let Some(slot) = self.slot {
            words.push(format!("slot=0x{slot:x}"));
        }
        words
    }

    fn parse(words: &[String]) -> Option<Self> {
        let mut words: Vec<&str> = words.iter().map(String::as_str).collect();
        let slot = match words.last()?.strip_prefix("slot=0x") {
            Some(slot) => {
                words.pop();
                Some(u64::from_str_radix(slot, 16).ok()?)
            }
            None => None,
        };
        let register_arguments = match words.last()?.strip_prefix("register-arguments=") {
            Some(reads) => {
                let (read, maybe) = reads.split_once(',')?;
                words.pop();
                Some(RegisterReads {
                    read: read.parse().ok()?,
                    maybe: maybe.parse().ok()?,
                })
            }
            None => None,
        };
        let mut marked = |mark: &str| {
            let marked = words.last() == Some(&mark);
            if marked {
                words.pop();
            }
            marked
        };
        let listed = marked("listed");
        let interrupts = marked("interrupts");
        let uses_frame = marked("uses-frame");
        let reach_writes = marked("writes");
        let reach = match words.last()?.strip_prefix("reach=") {
            Some(reach) => {
                words.pop();
                reach.parse().ok()?
            }
            None => 0,
        };
        let changes = match words.last()?.strip_prefix("changes=") {
            Some(changes) => {
                words.pop();
                changes.parse().ok()?
            }
            None => 0,
        };
        let named = |word: &str, key: &str| {
            word.strip_prefix(key)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        };
        let proven = |word, unproven: &str| match word {
            "proven" => Some(true),
            _ if word == unproven => Some(false),
            _ => None,
        };
        let stack = match words[..] {
            [probe @ ("probe=near" | "probe=far"), basis] => CalleeStack::StackProbe {
                far: probe == "probe=far",
                proven: proven(basis, "stored")?,
            },
            ["import"] => CalleeStack::Import,
            [word] => match named(word, "contradicts=") {
                Some(how) => CalleeStack::Contradicts(how),
                None => CalleeStack::Unknown(named(word, "unknown=")?),
            },
            [bytes, pops, basis] => CalleeStack::Returns {
                return_bytes: match bytes {
                    "ret=2" => 2,
                    "ret=4" => 4,
                    _ => return None,
                },
                pops: pops.strip_prefix("pops=")?.parse().ok()?,
                proven: proven(basis, "returns-agree")?,
            },
            _ => return None,
        };
        Some(Self {
            stack,
            slot,
            changes,
            uses_frame,
            reach,
            reach_writes,
            listed,
            register_arguments,
            interrupts,
        })
    }
}

/// The direct callees `graph` records, by the address called.
pub fn callee_summaries(graph: &FunctionGraph) -> HashMap<u64, CalleeSummary> {
    graph
        .warnings
        .iter()
        .flat_map(|warning| {
            crate::callee_effects::parse_warning(CALLEE_STACK_WARNING_PREFIX, warning)
        })
        .filter_map(|(target, words)| Some((target, CalleeSummary::parse(&words)?)))
        .collect()
}

/// The direct callees of `graph`, each judged to `depth`.
fn callees(image: &Image, graph: &FunctionGraph, depth: u8) -> BTreeMap<u64, CalleeSummary> {
    let targets: BTreeSet<u64> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(direct_callee)
        .collect();
    targets
        .into_iter()
        .take(MAX_SUMMARIZED_CALLEES)
        .map(|target| (target, summarize(image, target, depth)))
        .collect()
}

pub(crate) fn annotate(image: &Image, graph: &mut FunctionGraph) {
    let summaries: BTreeMap<u64, Vec<String>> = callees(image, graph, SUMMARY_DEPTH)
        .into_iter()
        .map(|(target, summary)| (target, summary.words()))
        .collect();
    for warning in crate::callee_effects::warnings(CALLEE_STACK_WARNING_PREFIX, &summaries) {
        if !graph.warnings.contains(&warning) {
            graph.warnings.push(warning);
        }
    }
}

/// The offset after `record` in its segment.
pub(crate) fn next_address(record: &InstructionRecord) -> u64 {
    (record.address & !0xffff) | (record.address.wrapping_add(u64::from(record.size)) & 0xffff)
}

/// The address `record` calls, near or far, as the lift reads it. A call of
/// the next instruction only takes its address and is none.
fn direct_callee(record: &InstructionRecord) -> Option<u64> {
    if record.flow != "call" {
        return None;
    }
    x86_16_effects(record)
        .into_iter()
        .find_map(|effect| match effect {
            Effect::Call {
                target: ControlTarget::Direct { address },
            } => Some(address),
            _ => None,
        })
        .filter(|&target| target != next_address(record))
}

fn summarize(image: &Image, target: u64, depth: u8) -> CalleeSummary {
    let mut passed = vec![target];
    let mut at = target;
    let mut rewritable = false;
    loop {
        let mut summary = match judge(image, at, depth) {
            Judged::Stack(summary) => summary,
            Judged::Jump { to, .. } if passed.contains(&to) => {
                return unknown_callee("recursive");
            }
            Judged::Jump { .. } if passed.len() > MAX_SLOT_JUMPS => return unknown_callee("depth"),
            Judged::Jump { to, stored } => {
                rewritable |= stored;
                passed.push(to);
                at = to;
                continue;
            }
        };
        if let CalleeStack::Returns { proven, .. } | CalleeStack::StackProbe { proven, .. } =
            &mut summary.stack
        {
            *proven &= !rewritable;
        }
        summary.slot = (at != target).then_some(at);
        return summary;
    }
}

/// A summary of what `stack` says alone.
fn summary_of(stack: CalleeStack) -> CalleeSummary {
    CalleeSummary {
        stack,
        slot: None,
        changes: 0,
        uses_frame: false,
        reach: 0,
        reach_writes: false,
        listed: false,
        register_arguments: None,
        interrupts: false,
    }
}

fn unknown_callee(reason: &str) -> CalleeSummary {
    summary_of(CalleeStack::Unknown(reason.to_owned()))
}

/// What the code at one address says by itself.
#[derive(Clone)]
enum Judged {
    /// It starts with a direct jump `to` there, an instruction or one
    /// `stored` in data.
    Jump {
        to: u64,
        stored: bool,
    },
    Stack(CalleeSummary),
}

#[derive(Default)]
struct Cache {
    image: u64,
    judged: HashMap<(u64, u8), Judged>,
}

thread_local! {
    static CACHE: RefCell<Cache> = RefCell::default();
}

/// [`judge_uncached`], remembered per image. What it asks of other
/// addresses is bounded by `depth` alone, which is part of the key, so what
/// is cached does not depend on the order of the questions.
fn judge(image: &Image, at: u64, depth: u8) -> Judged {
    let key = image.pe32_evidence_id();
    let cached = CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.image != key {
            cache.image = key;
            cache.judged.clear();
        }
        cache.judged.get(&(at, depth)).cloned()
    });
    if let Some(judged) = cached {
        return judged;
    }
    let judged = judge_uncached(image, at, depth);
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.judged.len() >= MAX_CACHED {
            cache.judged.clear();
        }
        cache.judged.insert((at, depth), judged.clone());
    });
    judged
}

fn judge_uncached(image: &Image, at: u64, depth: u8) -> Judged {
    // Not the profile that annotates: the callees are asked here, a level
    // less deep.
    let Ok(graph) = analyze_function_with_profile(
        image,
        at,
        SUMMARY_LIMITS,
        AnalysisProfile::PreXbeKernelImports,
        None,
    ) else {
        return data_slot(image, at);
    };
    let Some(first) = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .find(|record| record.address == at)
    else {
        return data_slot(image, at);
    };
    // A thunk to another module: the transfer through the pointer the
    // loader patches.
    if first
        .pe_import
        .as_deref()
        .is_some_and(|transfer| !transfer.target.library.text.is_empty())
        && matches!(
            x86_16_effects(first)[..],
            [Effect::Branch {
                condition: None,
                ..
            }]
        )
    {
        return Judged::Stack(summary_of(CalleeStack::Import));
    }
    if let [
        Effect::Branch {
            target: ControlTarget::Direct { address },
            condition: None,
        },
    ] = x86_16_effects(first)[..]
    {
        return Judged::Jump {
            to: address,
            stored: false,
        };
    }
    let facts = match depth.checked_sub(1) {
        Some(below) => callees(image, &graph, below).into_iter().collect(),
        None => HashMap::new(),
    };
    Judged::Stack(classify(&graph, &facts))
}

/// What an address that is no code says: a far jump stored in data, as
/// overlay managers call through, leads where the image's relocation says.
fn data_slot(image: &Image, at: u64) -> Judged {
    let unknown = |reason: &str| Judged::Stack(unknown_callee(reason));
    if image.is_executable_address(at) {
        return unknown("unanalyzed");
    }
    let Ok(read) = image.read_mapped_bytes(at, 5) else {
        return unknown("not-in-file");
    };
    match read.bytes[..] {
        [0xea, _, _, _, _] => {
            // The relocation is keyed by the pointer, after the opcode.
            let pointer = (at & !0xffff) | (at.wrapping_add(1) & 0xffff);
            let relocations = image.far_relocation_index().ok().flatten();
            match relocations.and_then(|relocations| relocations.get(&pointer)) {
                Some(&NeRelocation::Internal { address }) => Judged::Jump {
                    to: address,
                    stored: true,
                },
                Some(NeRelocation::Import { .. }) => Judged::Stack(summary_of(CalleeStack::Import)),
                None => unknown("runtime-slot"),
            }
        }
        // Room for a jump the program fills in.
        [0, 0, ..] => unknown("runtime-slot"),
        _ => unknown("unanalyzed"),
    }
}

fn classify(graph: &FunctionGraph, facts: &HashMap<u64, CalleeSummary>) -> CalleeSummary {
    // Before the returns: the probe's far form returns through a pushed
    // address and the near one jumps to it.
    if let Some(far) = stack_probe(graph) {
        return summary_of(CalleeStack::StackProbe { far, proven: true });
    }
    if graph.warnings.iter().any(|warning| {
        warning.starts_with("instruction limit ") || warning.starts_with("block limit ")
    }) {
        return unknown_callee("limit");
    }
    let X86_16OwnStack {
        evidence,
        returns,
        calls_proven,
        service_inputs,
    } = x86_16_own_stack(graph, facts);
    let uses_frame = evidence.uses_frame
        || graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|record| evidence.opaque_with_frame.contains(&record.address))
            .filter_map(decode)
            .any(|instruction| names_frame(&instruction));
    // What lies above the return address, where the returns say its size.
    let above = returns.map_or(0, |(return_bytes, _)| i16::from(return_bytes));
    let words = returns.map_or(0, |(return_bytes, _)| evidence.words_above(return_bytes));
    let reach = u16::try_from(words).unwrap_or(u16::MAX);
    let reach_writes = above > 0 && evidence.written_to > above;
    let contradicts = |how: &str| CalleeStack::Contradicts(how.to_owned());
    // Code the traversal did not reach could hold another return. What an
    // indirect call goes on to is reached.
    let traversed = graph.status == AnalysisStatus::Complete
        || graph
            .warnings
            .iter()
            .all(|warning| warning.starts_with("unresolved indirect call at"));
    let stack = match returns {
        Err("no-return") => CalleeStack::Unknown("no-return".to_owned()),
        Err(how) => contradicts(how),
        Ok(_) if evidence.contradicts_a_return() => contradicts("computed-return"),
        Ok(_) if !evidence.computed.is_empty() => CalleeStack::Unknown("unknown-sp".to_owned()),
        Ok((return_bytes, pops)) => CalleeStack::Returns {
            return_bytes,
            pops,
            proven: traversed
                && calls_proven
                && evidence.unproven.is_empty()
                && !evidence.open
                && !evidence.unsure,
        },
    };
    let listed = traversed
        && evidence.unknown.is_none()
        && usize::from(reach) <= MAX_STACK_PARAMETERS
        && matches!(stack, CalleeStack::Returns { .. });
    CalleeSummary {
        changes: evidence.changes,
        uses_frame,
        reach,
        reach_writes,
        listed,
        register_arguments: Some(argument_reads(graph, facts, &evidence, &service_inputs)),
        interrupts: evidence.interrupts,
        ..summary_of(stack)
    }
}

/// The registers that can pass an argument, by their bytes where they have
/// two: `ax`, `bx`, `cx`, `dx`, `si`, `di` and `es`.
const ARGUMENT_REGISTERS: [(Register, u16); 15] = [
    (Register::AL, 1),
    (Register::AH, 2),
    (Register::AX, 3),
    (Register::BL, 4),
    (Register::BH, 8),
    (Register::BX, 12),
    (Register::CL, 16),
    (Register::CH, 32),
    (Register::CX, 48),
    (Register::DL, 64),
    (Register::DH, 128),
    (Register::DX, 192),
    (Register::SI, 256),
    (Register::DI, 512),
    (Register::ES, 1024),
];

/// The bits of [`ARGUMENT_REGISTERS`] a call does not keep, `ax`, `bx`, `cx`,
/// `dx` and `es`.
const UNPRESERVED: u16 = 0x4ff;

pub(crate) fn register_bits(register: Register) -> u16 {
    let register = match register {
        Register::EAX => Register::AX,
        Register::EBX => Register::BX,
        Register::ECX => Register::CX,
        Register::EDX => Register::DX,
        Register::ESI => Register::SI,
        Register::EDI => Register::DI,
        other => other,
    };
    ARGUMENT_REGISTERS
        .iter()
        .find(|(candidate, _)| *candidate == register)
        .map_or(0, |&(_, bits)| bits)
}

/// The bits of [`ARGUMENT_REGISTERS`] of a slice of a register, none for one
/// that passes no argument.
fn slice_bits(slice: &RegisterSlice) -> u16 {
    let bytes = match (slice.low_bit, slice.bits) {
        (0, 8) => 1,
        (8, 8) => 2,
        _ => 3,
    };
    match slice.root.strip_prefix(X86_16_ROOT_PREFIX) {
        Some("ax") => bytes,
        Some("bx") => bytes << 2,
        Some("cx") => bytes << 4,
        Some("dx") => bytes << 6,
        Some("si") => 256,
        Some("di") => 512,
        Some("es") => 1024,
        _ => 0,
    }
}

/// The registers of [`ARGUMENT_REGISTERS`] that may still hold what the
/// function was entered with, where [`argument_reads`] is.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Unwritten {
    /// Some path here has not written them.
    proven: u16,
    /// A `pop` from a slot that is not known may have given them one again.
    maybe: u16,
    /// Of those that may, the ones some path here has pushed.
    pushed: u16,
}

impl Flow for Unwritten {
    const UNREACHED: Self = Self {
        proven: 0,
        maybe: 0,
        pushed: 0,
    };

    fn join(self, other: Self) -> Self {
        Self {
            proven: self.proven | other.proven,
            maybe: self.maybe | other.maybe,
            pushed: self.pushed | other.pushed,
        }
    }

    // It holds what it held at the push: the `pop` wrote it, so it is not
    // set here.
    fn restore(&mut self, root: &str, saved: Self) {
        let register = slice_bits(&RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits: 16,
        });
        self.proven |= saved.proven & register;
        self.maybe |= saved.maybe & register;
    }
}

impl Unwritten {
    fn write(&mut self, bits: u16) {
        self.proven &= !bits;
        self.maybe &= !bits;
    }
}

impl RegisterReads {
    /// `bits` are read where `state` is.
    fn add(&mut self, state: Unwritten, bits: u16) {
        self.read |= state.proven & bits;
        self.maybe |= state.maybe & bits;
    }
}

/// `xor ax, ax` and its kin write their register without reading it.
fn clears(instruction: &Instruction) -> bool {
    instruction.op_count() == 2
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register() == instruction.op1_register()
        && matches!(
            instruction.mnemonic(),
            Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Sbb
        )
}

/// Whether `instruction` writes its register operand without reading it:
/// what [`clears`] knows, `and r, 0` and `or r, -1`.
pub(crate) fn sets_unread(instruction: &Instruction) -> bool {
    if clears(instruction) {
        return true;
    }
    if instruction.op_count() != 2
        || instruction.op0_kind() != OpKind::Register
        || !matches!(
            instruction.op1_kind(),
            OpKind::Immediate8 | OpKind::Immediate16 | OpKind::Immediate8to16
        )
    {
        return false;
    }
    let all = if instruction.op0_register().size() == 1 {
        0xff
    } else {
        0xffff
    };
    let constant = instruction.immediate(1) as u16 & all;
    match instruction.mnemonic() {
        Mnemonic::And => constant == 0,
        Mnemonic::Or => constant == all,
        _ => false,
    }
}

/// What some path from the entry of `graph` may read of
/// [`ARGUMENT_REGISTERS`] before writing it. Pushing one is no read, as it
/// saves the register or makes room, unless the push is one of
/// `read_pushes`, whose word is read, and the register one of
/// [`UNPRESERVED`], or one of `moved_pushes`, whose word goes to another
/// register. A call reads what `facts` show its callee reads of those.
/// At an address of `service_inputs` a software interrupt reads the inputs of
/// the DOS service it calls; any other may take every one. A pop that
/// `restored` shows to give a register back what a push saved leaves it as
/// unwritten as it was at that push. One of `unknown_pops` may give back any
/// word pushed before it, so where one of those was not written, what it
/// writes may be that: read from there on, it is not proven to be.
fn argument_reads(
    graph: &FunctionGraph,
    facts: &HashMap<u64, CalleeSummary>,
    evidence: &StackEvidence,
    service_inputs: &BTreeMap<u64, Vec<RegisterSlice>>,
) -> RegisterReads {
    let StackEvidence {
        read_pushes,
        moved_pushes,
        restored,
        unknown_pops,
        ..
    } = evidence;
    let blocks: Vec<flow::Block> = graph
        .blocks
        .iter()
        .map(|block| flow::Block {
            start: block.start,
            successors: &block.successors,
            addresses: block.instructions.iter().map(|at| at.address).collect(),
        })
        .collect();
    let mut info = InstructionInfoFactory::new();
    let mut found = RegisterReads::default();
    let entry = Unwritten {
        proven: 0x7ff,
        ..Unwritten::default()
    };
    flow::fixpoint(&blocks, graph.entry, entry, restored, |state, block, at| {
        let record = &graph.blocks[block].instructions[at];
        let Some(instruction) = decode(record) else {
            return;
        };
        let clears = clears(&instruction);
        let pushes =
            instruction.mnemonic() == Mnemonic::Push && instruction.op0_kind() == OpKind::Register;
        let used = info.info(&instruction);
        let reads = used.used_registers().iter().filter(|used| {
            matches!(
                used.access(),
                OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
            )
        });
        let mask = match pushes {
            false => 0x7ff,
            true if moved_pushes.contains(&record.address) => 0x7ff,
            true if read_pushes.contains(&record.address) => UNPRESERVED,
            true => 0,
        };
        if !clears {
            for used in reads {
                found.add(*state, mask & register_bits(used.register()));
            }
        }
        if pushes {
            let bits = register_bits(instruction.op0_register());
            state.pushed |= (state.proven | state.maybe) & bits;
        }
        for used in used.used_registers() {
            if clears || matches!(used.access(), OpAccess::Write | OpAccess::ReadWrite) {
                state.write(register_bits(used.register()));
            }
        }
        if unknown_pops.contains(&record.address) && state.pushed != 0 {
            if instruction.op0_kind() == OpKind::Register {
                state.maybe |= register_bits(instruction.op0_register());
            } else {
                found.maybe |= state.pushed;
            }
        }
        if instruction.mnemonic() == Mnemonic::Int {
            // The documented inputs of a known service are read as an
            // instruction reads them.
            match service_inputs.get(&record.address) {
                Some(inputs) => {
                    let taken = inputs
                        .iter()
                        .fold(0, |bits, input| bits | slice_bits(input));
                    found.add(*state, taken);
                }
                None => found.maybe |= state.proven | state.maybe,
            }
        }
        if let Some(reads) = direct_callee(record)
            .and_then(|target| facts.get(&target))
            .and_then(|callee| callee.register_arguments)
        {
            found.add(*state, reads.read & UNPRESERVED);
        }
        // What a call or an interrupt leaves is its result.
        if matches!(
            instruction.mnemonic(),
            Mnemonic::Call | Mnemonic::Int | Mnemonic::Int3
        ) {
            state.write(UNPRESERVED);
        }
    });
    found
}

/// Whether `instruction` has `bp` as an operand or in an address.
fn names_frame(instruction: &Instruction) -> bool {
    instruction.memory_base() == Register::BP
        || (0..instruction.op_count()).any(|operand| {
            instruction.op_kind(operand) == OpKind::Register
                && matches!(
                    instruction.op_register(operand),
                    Register::BP | Register::EBP
                )
        })
}

/// Whether the code at `graph`'s entry is the stack probe, and then whether
/// it is the far one: `pop cx` (far: `pop dx` too), `mov bx,sp`,
/// `sub bx,ax`, `jc fail`, `cmp bx,[limit]`, `jc fail`, `mov sp,bx`, then
/// `jmp cx` (far: `push dx`, `push cx`, `retf`). Both `jc` go to the same
/// place outside these instructions. The failure path is not looked at.
fn stack_probe(graph: &FunctionGraph) -> Option<bool> {
    let records: HashMap<u64, &InstructionRecord> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .map(|record| (record.address, record))
        .collect();
    let mut at = graph.entry;
    let mut next = || {
        let record = records.get(&at)?;
        at = next_address(record);
        decode(record)
    };
    let is = |instruction: Instruction, mnemonic: Mnemonic, registers: &[Register]| {
        (instruction.mnemonic() == mnemonic
            && instruction.op_count() as usize == registers.len()
            && registers.iter().zip(0..).all(|(&register, operand)| {
                instruction.op_kind(operand) == OpKind::Register
                    && instruction.op_register(operand) == register
            }))
        .then_some(())
    };
    let fails_to = |instruction: Instruction| {
        (instruction.mnemonic() == Mnemonic::Jb && instruction.op0_kind() == OpKind::NearBranch16)
            .then(|| instruction.near_branch_target() as u16)
    };

    is(next()?, Mnemonic::Pop, &[Register::CX])?;
    let mut instruction = next()?;
    let far = is(instruction, Mnemonic::Pop, &[Register::DX]).is_some();
    if far {
        instruction = next()?;
    }
    is(instruction, Mnemonic::Mov, &[Register::BX, Register::SP])?;
    is(next()?, Mnemonic::Sub, &[Register::BX, Register::AX])?;
    let fail = fails_to(next()?)?;
    let compare = next()?;
    if compare.mnemonic() != Mnemonic::Cmp
        || compare.op0_kind() != OpKind::Register
        || compare.op0_register() != Register::BX
        || compare.op1_kind() != OpKind::Memory
        || compare.memory_base() != Register::None
        || compare.memory_index() != Register::None
    {
        return None;
    }
    if fails_to(next()?)? != fail {
        return None;
    }
    is(next()?, Mnemonic::Mov, &[Register::SP, Register::BX])?;
    if far {
        is(next()?, Mnemonic::Push, &[Register::DX])?;
        is(next()?, Mnemonic::Push, &[Register::CX])?;
        (next()?.code() == Code::Retfw).then_some(())?;
    } else {
        is(next()?, Mnemonic::Jmp, &[Register::CX])?;
    }
    let matched = (graph.entry as u16)..(at as u16);
    (!matched.contains(&fail)).then_some(far)
}

pub(crate) fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let mut bytes = [0; 15];
    let length = crate::ir::decode_hex_into(&record.bytes, &mut bytes)?;
    let bytes = bytes.get(..length)?;
    let instruction = Decoder::with_ip(16, bytes, record.address, DecoderOptions::NONE).decode();
    (!instruction.is_invalid()).then_some(instruction)
}

#[cfg(test)]
#[path = "x86_16_calls_tests.rs"]
mod tests;
