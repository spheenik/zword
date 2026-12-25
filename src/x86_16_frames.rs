//! 16-bit x86 under profile bit 89: the blocks of a graph lifted with their
//! stack frames and judged by the stack walk (`x86_16_stack`). The lift of a
//! function and the summary of a callee are both this.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};

use super::x86_16_interrupts;
use super::x86_16_ir::{self, OwnReturns};
use super::x86_16_stack::{self, PoppedRead, StackEvidence};
use super::{
    BinaryOp, CallConvention, ControlTarget, Effect, I386Basis, InstructionIr, IrBlock, LiftStatus,
    Location, RegisterSlice, Value, X86_16_STACK_POINTER, X86_16Call, X86_16Callee,
    X86_16EffectKind, X86_16Opaque, X86_16Segment, X86_16Site, X86_16Words, X86_16WordsSource,
    dos_input_bits, x86_16_ah_after, x86_16_arguments_at,
};
use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::x86_16_calls::{
    CalleeStack, CalleeSummary, decode, next_address, register_bits, sets_unread,
};

/// Whether `graph` is 16-bit x86 code.
pub(super) fn applies(graph: &FunctionGraph) -> bool {
    graph.architecture == crate::ne::ARCHITECTURE
        && matches!(graph.format.as_str(), crate::ne::FORMAT | crate::mz::FORMAT)
}

/// One function, lifted and judged, before the walk's findings are applied to
/// its effects.
pub(super) struct Judged {
    blocks: Vec<IrBlock>,
    returns: OwnReturns,
    evidence: StackEvidence,
    opaque_calls: BTreeMap<u64, X86_16Opaque>,
}

impl Judged {
    /// The blocks with what the walk found applied to them, and the
    /// function's own convention.
    ///
    /// A return `sp` is not back at its entry value at, or whose return
    /// address was replaced, is a computed transfer: unresolved, and no
    /// evidence of the return address.
    pub(super) fn apply(
        mut self,
    ) -> (
        Vec<IrBlock>,
        Option<X86_16Call>,
        BTreeMap<u64, X86_16Opaque>,
    ) {
        let computed = &self.evidence.computed;
        for instruction in self
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.instructions)
        {
            if self.evidence.same_ds.contains(&instruction.address) {
                let changed = X86_16EffectKind::SegmentLoaded {
                    segment: X86_16Segment::Ds,
                };
                instruction.effects.retain(|effect| {
                    !matches!(
                        effect,
                        Effect::BoundedOpaque { x86_16: Some(x86_16), .. } if x86_16.kind == changed
                    )
                });
            }
            for &(at, segment) in &self.evidence.defaults {
                if at == instruction.address {
                    x86_16_stack::name_segment(&mut instruction.effects, segment);
                }
            }
            if let Some(&(_, reason)) = computed.iter().find(|&&(at, _)| at == instruction.address)
            {
                instruction.status = LiftStatus::Opaque;
                instruction.effects = vec![Effect::Opaque {
                    reason: reason.to_owned(),
                }];
            }
        }
        let computed: Vec<u64> = computed.iter().map(|&(at, _)| at).collect();
        self.returns.forget(&computed);
        (self.blocks, self.returns.call(), self.opaque_calls)
    }
}

/// Lift the blocks of `graph` with frames, model the calls `facts` and the
/// code around them decide, and judge the result.
///
/// The model is of all calls or none: where the walk finds with it that the
/// depth disagrees at a join, or that a return is a computed transfer that
/// was none without it, every call of the function stays opaque.
pub(super) fn judge(graph: &FunctionGraph, facts: &HashMap<u64, CalleeSummary>) -> Judged {
    let mut returns = OwnReturns::default();
    let mut blocks: Vec<IrBlock> = graph
        .blocks
        .iter()
        .map(|block| IrBlock {
            start: block.start,
            successors: block.successors.to_vec(),
            instructions: block
                .instructions
                .iter()
                .map(|record| lift(record, &mut returns))
                .collect(),
        })
        .collect();
    let mut opaque_calls = BTreeMap::new();
    let mut modelled = blocks.clone();
    let mut decided = Vec::new();
    for (block_index, block) in graph.blocks.iter().enumerate() {
        for (index, record) in block.instructions.iter().enumerate() {
            let lifted = &blocks[block_index].instructions;
            let [Effect::Call { target }, Effect::Opaque { .. }] = lifted[index].effects.as_slice()
            else {
                continue;
            };
            if matches!(target, ControlTarget::Direct { address } if *address == next_address(record))
            {
                // It pushes its address: no call, and stays as it is.
                continue;
            }
            let target = target.clone();
            // Also for a modelled call: it may yet stay opaque.
            if let Some(known) = known_callee(record, &target, facts) {
                opaque_calls.insert(record.address, known);
            }
            match decide(graph, &blocks, block_index, index, &target, facts) {
                Ok((call, saves)) => {
                    modelled[block_index].instructions[index].effects =
                        modelled_effects(target, call);
                    decided.push((block_index, index, saves));
                }
                Err(why) => {
                    for blocks in [&mut blocks, &mut modelled] {
                        opaque_call(&mut blocks[block_index].instructions[index], &why);
                    }
                }
            }
        }
    }
    for blocks in [&mut blocks, &mut modelled] {
        x86_16_interrupts::mark_inputs(blocks, graph.entry, &BTreeMap::new());
    }
    let walk = |blocks: &[IrBlock]| {
        let mut evidence =
            x86_16_stack::evidence(blocks, graph.entry, &|at| returns.is_far(at), &opaque_calls);
        evidence.judge_saves(|pop| popped_read(graph, pop));
        evidence
    };
    // A call may rest on a register that the convention does not preserve
    // being saved under its words, which the walk has to show.
    let mut evidence = loop {
        let evidence = walk(&modelled);
        let calls = decided.len();
        decided.retain(|(block_index, index, saves)| {
            let saved = saves.iter().all(|&push| evidence.comes_back(push));
            if !saved {
                let lifted = &mut blocks[*block_index].instructions[*index];
                opaque_call(lifted, NOT_WHAT_WAS_PUSHED);
                modelled[*block_index].instructions[*index] = lifted.clone();
            }
            saved
        });
        if decided.len() == calls {
            break evidence;
        }
    };
    let mut failure = None;
    if !decided.is_empty() && (evidence.conflict || !evidence.computed.is_empty()) {
        let plain = walk(&blocks);
        failure = if evidence.conflict {
            Some(if plain.conflict {
                "the stack depth disagrees where paths join"
            } else {
                "the stack depth disagrees where paths join under the modeled calls"
            })
        } else {
            let mut new = evidence
                .computed
                .iter()
                .filter(|(at, _)| plain.computed.iter().all(|(known, _)| known != at))
                .peekable();
            if new.peek().is_none() {
                None
            } else if new.any(|&(_, why)| StackEvidence::contradicts(why)) {
                Some("a return is a computed transfer under the modeled calls")
            } else {
                Some("sp at a return is not known under the modeled calls")
            }
        };
        if failure.is_some() {
            evidence = plain;
        }
    }
    if failure.is_none() {
        for &(block_index, index, _) in &decided {
            keep_pushed_words(
                &mut modelled[block_index].instructions[index],
                &mut evidence,
            );
        }
    }
    match failure {
        Some(why) => {
            for (block_index, index, _) in decided {
                opaque_call(&mut blocks[block_index].instructions[index], why);
            }
        }
        None => blocks = modelled,
    }
    // The walk says which registers a `pop` gave back.
    if !evidence.restored.is_empty() {
        x86_16_interrupts::mark_inputs(&mut blocks, graph.entry, &evidence.restored);
    }
    Judged {
        blocks,
        returns,
        evidence,
        opaque_calls,
    }
}

/// What the frame of a function says of the words it pushes and of its
/// returns.
#[derive(Debug, Default)]
pub(crate) struct FrameUse {
    /// The pushes whose word a `pop` puts back into the register it was read
    /// from, each with those pops.
    pub saves: BTreeMap<u64, Vec<u64>>,
    /// The pushes whose word is shown to be read: those loaded into another
    /// register ([`StackEvidence::moved_pushes`]), and those of
    /// [`StackEvidence::read_pushes`] that are none of `saves` (after a call
    /// of unknown stack effect, the `pop` that gives a register back counts
    /// there as a load). Any other may only save the register or make room.
    pub read_pushes: BTreeSet<u64>,
    /// Some return of it is not proven to leave through its return address
    /// with `sp` back where it was.
    pub unbalanced: bool,
}

pub(crate) fn frame_use(graph: &FunctionGraph) -> FrameUse {
    let evidence = judge(graph, &crate::x86_16_calls::callee_summaries(graph)).evidence;
    let mut saves = BTreeMap::<u64, Vec<u64>>::new();
    for (&pop, registers) in &evidence.restored {
        for &(_, push) in registers {
            saves.entry(push).or_default().push(pop);
        }
    }
    FrameUse {
        read_pushes: evidence
            .read_pushes
            .iter()
            .filter(|push| !saves.contains_key(push))
            .chain(&evidence.moved_pushes)
            .copied()
            .collect(),
        saves,
        unbalanced: evidence.contradicts_a_return() || !evidence.unproven.is_empty(),
    }
}

/// Whether what the `pop` at `pop` wrote to its register is read before that
/// is written again. A call reads nothing here but its operands; a DOS service
/// takes its documented inputs, and any other interrupt may take anything.
fn popped_read(graph: &FunctionGraph, pop: u64) -> PoppedRead {
    let popped = graph.blocks.iter().enumerate().find_map(|(block, found)| {
        let mut records = found.instructions.iter();
        let index = records.position(|record| record.address == pop)?;
        let register = decode(&found.instructions[index])?.op0_register();
        Some((block, index + 1, register_bits(register)))
    });
    let Some(popped) = popped.filter(|&(_, _, bytes)| bytes != 0) else {
        return PoppedRead::Read;
    };
    let mut factory = InstructionInfoFactory::new();
    // Each path on: the block, where in it to go on, the bytes of the
    // register that still hold what was popped, and the constant in AH.
    let mut paths = vec![(popped.0, popped.1, popped.2, None)];
    let mut seen = HashSet::new();
    let mut read = PoppedRead::Never;
    'path: while let Some((block, index, mut bytes, mut ah)) = paths.pop() {
        for record in &graph.blocks[block].instructions[index..] {
            let Some(instruction) = decode(record) else {
                read = PoppedRead::Left;
                continue 'path;
            };
            let mut written = 0;
            let mut ah_written = false;
            let sets = sets_unread(&instruction);
            for used in factory.info(&instruction).used_registers() {
                let used_bytes = register_bits(used.register()) & bytes;
                ah_written |= register_bits(Register::AH) & register_bits(used.register()) != 0
                    && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead);
                match used.access() {
                    OpAccess::Write => written |= used_bytes,
                    OpAccess::CondWrite => {}
                    _ if sets => written |= used_bytes,
                    _ if used_bytes != 0 => return PoppedRead::Read,
                    _ => {}
                }
            }
            bytes &= !written;
            if ah_written {
                ah = x86_16_ah_after(&instruction);
            }
            if instruction.flow_control() == FlowControl::Interrupt {
                let service = ah.filter(|_| {
                    instruction.mnemonic() == Mnemonic::Int && instruction.immediate8() == 0x21
                });
                let taken = dos_input_bits(service);
                // AH is the number of every service.
                let number = register_bits(Register::AH);
                if taken.is_none_or(|taken| (taken | number) & bytes != 0) {
                    return PoppedRead::Read;
                }
                // The program ends, or AH is the service's from here.
                if ah == Some(0x4c) {
                    continue 'path;
                }
                ah = None;
            }
            if bytes == 0
                || matches!(
                    instruction.flow_control(),
                    FlowControl::Call | FlowControl::IndirectCall
                )
            {
                continue 'path;
            }
        }
        let successors = &graph.blocks[block].successors;
        if successors.is_empty() {
            read = PoppedRead::Left;
        }
        for next in successors {
            match graph.blocks.iter().position(|other| other.start == *next) {
                Some(next) if seen.insert((next, bytes, ah)) => paths.push((next, 0, bytes, ah)),
                Some(_) => {}
                None => read = PoppedRead::Left,
            }
        }
    }
    read
}

/// Keep the argument words of the modelled call `lifted` only where the walk
/// shows the caller pushed every one of them. Words counted from what the
/// callee reads are the arguments only where nothing else is pushed for a
/// call. The pushes of the words kept are recorded in `evidence`.
fn keep_pushed_words(lifted: &mut InstructionIr, evidence: &mut StackEvidence) {
    let address = lifted.address;
    for effect in &mut lifted.effects {
        if let Effect::AbiCall {
            convention: CallConvention::X86_16(call),
            ..
        } = effect
            && let Some(mut site) = call.site
            && let Some(words) = site.words
        {
            let at = call.arguments_at();
            let alone = words.source == X86_16WordsSource::CalleeList;
            if evidence.pushed_arguments(address, at, words.count, alone) {
                let pushes: Vec<u64> = evidence.pushes_of(address, at, words.count).collect();
                evidence.read_pushes.extend(pushes);
            } else {
                site.words = None;
                call.site = Some(site);
            }
        }
    }
}

/// What the code of a callee says of itself.
pub(crate) struct OwnStack {
    pub evidence: StackEvidence,
    /// What its returns agree on, or why they do not.
    pub returns: Result<(u8, u16), &'static str>,
    /// Every call in it is modeled from the callee's code.
    pub calls_proven: bool,
    /// The documented inputs of the software interrupts whose DOS service is
    /// known, by address.
    pub service_inputs: BTreeMap<u64, Vec<RegisterSlice>>,
}

/// What the 16-bit x86 function `graph` says of its own stack, as its lift
/// judges it before it rewrites a return the walk rejects: the walk's
/// evidence, the return-address bytes and popped bytes its returns agree on,
/// or why they do not, and whether every call it makes is modelled from the
/// callee's proven code.
pub(crate) fn own_stack(graph: &FunctionGraph, facts: &HashMap<u64, CalleeSummary>) -> OwnStack {
    let judged = judge(graph, facts);
    let agreed = judged.returns.agreed();
    let calls_proven = graph
        .blocks
        .iter()
        .zip(&judged.blocks)
        .flat_map(|(block, lifted)| block.instructions.iter().zip(&lifted.instructions))
        .all(|(record, lifted)| {
            let call = decode(record).is_some_and(|instruction| {
                matches!(
                    instruction.flow_control(),
                    FlowControl::Call | FlowControl::IndirectCall
                ) && !(instruction.op0_kind() == OpKind::NearBranch16
                    && instruction.near_branch_target() as u16 == next_address(record) as u16)
            });
            !call
                || matches!(
                    lifted.effects.first(),
                    Some(Effect::AbiCall {
                        convention: CallConvention::X86_16(X86_16Call {
                            site: Some(X86_16Site {
                                basis: I386Basis::CalleeCode,
                                ..
                            }),
                            ..
                        }),
                        ..
                    })
                )
        });
    let service_inputs = graph
        .blocks
        .iter()
        .zip(&judged.blocks)
        .flat_map(|(block, lifted)| block.instructions.iter().zip(&lifted.instructions))
        .filter_map(|(record, lifted)| {
            lifted.effects.iter().find_map(|effect| match effect {
                Effect::BoundedOpaque {
                    x86_16: Some(x86_16),
                    ..
                } if x86_16.documented => Some((record.address, x86_16.reads.clone())),
                _ => None,
            })
        })
        .collect();
    OwnStack {
        evidence: judged.evidence,
        returns: agreed,
        calls_proven,
        service_inputs,
    }
}

/// What `facts` know of the callee of the call `record` to `target`.
fn known_callee(
    record: &InstructionRecord,
    target: &ControlTarget,
    facts: &HashMap<u64, CalleeSummary>,
) -> Option<X86_16Opaque> {
    let ControlTarget::Direct { address } = target else {
        return None;
    };
    let callee = facts.get(address)?;
    let call_bytes = decode(record).map(|call| call_bytes(call.code()))??;
    let return_bytes = match callee.stack {
        CalleeStack::Returns { return_bytes, .. } => return_bytes,
        _ => call_bytes,
    };
    Some(X86_16Opaque {
        arguments_at: x86_16_arguments_at(return_bytes, call_bytes),
        callee: callee.effects(),
    })
}

/// The bytes the call instruction `code` pushes.
fn call_bytes(code: Code) -> Option<u8> {
    match code {
        Code::Call_rel16 | Code::Call_rm16 => Some(2),
        Code::Call_ptr1616 | Code::Call_m1616 => Some(4),
        _ => None,
    }
}

/// The convention of the call at `index` of `block`, or why it is not fixed.
/// `before` is what the block does ahead of it.
fn decide(
    graph: &FunctionGraph,
    lifted: &[IrBlock],
    block_index: usize,
    index: usize,
    target: &ControlTarget,
    facts: &HashMap<u64, CalleeSummary>,
) -> Result<(X86_16Call, Vec<u64>), String> {
    let block = &graph.blocks[block_index];
    let before = &lifted[block_index].instructions[..index];
    let Some(call_bytes) =
        decode(&block.instructions[index]).and_then(|call| call_bytes(call.code()))
    else {
        return Err("the call form is not known".to_owned());
    };
    // `push cs; call near` leaves what a far return takes.
    let pushed_cs = call_bytes == 2
        && before
            .last()
            .and_then(|_| decode(&block.instructions[index - 1]))
            .is_some_and(|previous| previous.code() == Code::Pushw_CS);
    let cleanup = caller_cleanup(graph, block, index);
    let removes = cleanup.as_ref().map(|cleanup| cleanup.bytes);
    // A `pop` whose value is read restores a saved register.
    let restores = cleanup.as_ref().and_then(|cleanup| cleanup.popped) == Some(false);
    let callee = match target {
        ControlTarget::Direct { address } => facts.get(address).map(|callee| (*address, callee)),
        ControlTarget::Indirect { .. } => None,
    };
    let effects = callee.map_or_else(X86_16Callee::default, |(_, callee)| callee.effects());
    let fixed = |return_address_bytes: u8, callee_pops, basis, allocates, probe: bool| X86_16Call {
        return_address_bytes,
        site: Some(X86_16Site {
            call_bytes,
            callee_pops,
            caller_removes: removes.filter(|_| !probe),
            probe,
            allocates,
            basis,
            callee: effects,
            words: passed(callee_pops, removes, restores, effects)
                .filter(|words| !probe && u16::from(words.count) >= effects.reach),
        }),
    };
    let basis = |proven: bool| {
        if proven {
            I386Basis::CalleeCode
        } else {
            I386Basis::CalleeReturns
        }
    };
    let mismatch =
        |address: u64| format!("the call does not push what the returns of 0x{address:x} take");
    // An import, called here or through a thunk.
    let mut imported = block.instructions[index].pe_import.is_some();
    let unknown = match callee.map(|(address, callee)| (address, &callee.stack)) {
        Some((
            address,
            &CalleeStack::Returns {
                return_bytes,
                pops,
                proven,
            },
        )) => {
            if return_bytes != call_bytes && !(pushed_cs && return_bytes == 4) {
                return Err(mismatch(address));
            }
            let call = fixed(return_bytes, pops, basis(proven), None, false);
            return Ok((call, Vec::new()));
        }
        Some((address, &CalleeStack::StackProbe { far, proven })) => {
            let return_bytes = if far { 4 } else { 2 };
            if return_bytes != call_bytes {
                return Err(mismatch(address));
            }
            let allocates = constant_ax(before);
            let call = fixed(return_bytes, 0, basis(proven), allocates, true);
            return Ok((call, Vec::new()));
        }
        Some((address, CalleeStack::Contradicts(how))) => {
            return Err(format!(
                "the code of 0x{address:x} contradicts a call ({how})"
            ));
        }
        Some((address, CalleeStack::Import)) => {
            imported = true;
            format!("the callee 0x{address:x} is not known (import)")
        }
        Some((address, CalleeStack::Unknown(why))) => {
            format!("the callee 0x{address:x} is not known ({why})")
        }
        None => match target {
            ControlTarget::Direct { address } => format!("no evidence about 0x{address:x}"),
            ControlTarget::Indirect { .. } => "the target is imported or indirect".to_owned(),
        },
    };
    match cleanup {
        _ if pushed_cs => Err(format!("{unknown}, and `cs` is pushed for a near call")),
        Some(cleanup) => {
            let saves = cleanup
                .words(imported)
                .and_then(|words| takes(graph, lifted, block_index, index, words));
            match saves {
                Some(saves) => {
                    let call = fixed(call_bytes, 0, I386Basis::CallerCleanup, None, false);
                    Ok((call, saves))
                }
                None => Err(format!("{unknown}, and {NOT_WHAT_WAS_PUSHED}")),
            }
        }
        None => Err(format!(
            "{unknown}, and the caller removes nothing right after the call"
        )),
    }
}

/// Why a call stays opaque whose caller's cleanup does not match its pushes.
const NOT_WHAT_WAS_PUSHED: &str =
    "what the caller removes after the call is not what was pushed for it";

/// What the caller removes from the stack right after a call.
struct Cleanup {
    bytes: u16,
    /// It removes by `pop`s, and whether the value of each is read by
    /// nothing.
    popped: Option<bool>,
}

impl Cleanup {
    /// How many words this removes, where it can be taken to remove those
    /// pushed for the call. A `pop` shows that only where its value goes
    /// unread, and never for an `imported` callee, which may remove its
    /// arguments itself.
    fn words(&self, imported: bool) -> Option<usize> {
        self.popped
            .is_none_or(|dead| dead && !imported)
            .then(|| usize::from(self.bytes / 2))
    }
}

/// `add sp, N`, or `pop`s into registers the convention does not preserve.
/// The next instruction is the one after the call in its block, or the first
/// of its only successor.
fn caller_cleanup(graph: &FunctionGraph, block: &Block, index: usize) -> Option<Cleanup> {
    let following: &[InstructionRecord] = if index + 1 < block.instructions.len() {
        &block.instructions[index + 1..]
    } else {
        match block.successors.as_slice() {
            [next] => graph
                .blocks
                .iter()
                .find(|other| other.start == *next)
                .map_or(&[], |other| &other.instructions[..]),
            _ => &[],
        }
    };
    let following: Vec<Instruction> = following.iter().map_while(decode).collect();
    let first = following.first()?;
    if first.mnemonic() == Mnemonic::Add
        && first.op0_kind() == OpKind::Register
        && first.op0_register() == Register::SP
        && matches!(
            first.op1_kind(),
            OpKind::Immediate8to16 | OpKind::Immediate16
        )
    {
        let bytes = first.immediate(1) as u16 as i16;
        return (bytes > 0 && bytes % 2 == 0).then_some(Cleanup {
            bytes: bytes as u16,
            popped: None,
        });
    }
    let popped: Vec<Register> = following
        .iter()
        .map_while(|instruction| {
            (instruction.mnemonic() == Mnemonic::Pop
                && instruction.stack_pointer_increment() == 2
                && instruction.op0_kind() == OpKind::Register
                && matches!(
                    instruction.op0_register(),
                    Register::AX | Register::BX | Register::CX | Register::DX | Register::ES
                ))
            .then(|| instruction.op0_register())
        })
        .collect();
    let dead = popped
        .iter()
        .enumerate()
        .all(|(at, &register)| overwritten_unread(register, &following[at + 1..]));
    (!popped.is_empty()).then(|| Cleanup {
        bytes: 2 * popped.len() as u16,
        popped: Some(dead),
    })
}

/// Whether `code` writes the whole of `register` before anything may read
/// it. Where control leaves first, it may be read.
fn overwritten_unread(register: Register, code: &[Instruction]) -> bool {
    let mut factory = InstructionInfoFactory::new();
    for instruction in code {
        if instruction.flow_control() != FlowControl::Next {
            return false;
        }
        let mut written = false;
        for used in factory.info(instruction).used_registers() {
            if used.register().full_register32() != register.full_register32()
                && !(register == Register::ES && used.register() == Register::ES)
            {
                continue;
            }
            match used.access() {
                OpAccess::Write if used.register().size() >= 2 => written = true,
                OpAccess::Write => {}
                _ => return false,
            }
        }
        if written {
            return true;
        }
    }
    false
}

fn is_register(slice: &RegisterSlice, root: &str) -> bool {
    slice.root == root && slice.low_bit == 0 && slice.bits == 16
}

fn writes_register(effect: &Effect, root: &str) -> bool {
    x86_16_interrupts::register_writes(effect)
        .iter()
        .any(|(slice, _)| slice.root == root)
}

/// The argument words a modelled call may pass: what its callee removes,
/// else what the caller removes right after it, else what the callee
/// accesses. [`keep_pushed_words`] says whether the caller pushed them.
fn passed(
    callee_pops: u16,
    removes: Option<u16>,
    restores: bool,
    callee: X86_16Callee,
) -> Option<X86_16Words> {
    let words = |count: u16, source| {
        u8::try_from(count)
            .ok()
            .map(|count| X86_16Words { count, source })
    };
    if callee_pops > 0 {
        return words(callee_pops / 2, X86_16WordsSource::Popped);
    }
    if let Some(removes) = removes {
        return words(removes / 2, X86_16WordsSource::CallerRemoves).filter(|_| !restores);
    }
    words(callee.accessed_words()?, X86_16WordsSource::CalleeList)
}

/// Whether on every path to instruction `index` of block `block` the pushes
/// since the last call or other change of `sp` are `words` for a call and
/// nothing but registers below them, and then the addresses of the pushes of
/// those the convention does not preserve.
fn takes(
    graph: &FunctionGraph,
    lifted: &[IrBlock],
    block: usize,
    index: usize,
    words: usize,
) -> Option<Vec<u64>> {
    // Each path back: the block, where in it to go on, and how many of the
    // words are still to be found.
    let mut paths = vec![(block, index, words)];
    let mut entered = HashSet::new();
    let mut saves = Vec::new();
    'path: while let Some((block, index, mut needed)) = paths.pop() {
        for instruction in lifted[block].instructions[..index].iter().rev() {
            let effects = &instruction.effects;
            if effects.iter().any(|effect| {
                matches!(
                    effect,
                    Effect::Call { .. } | Effect::AbiCall { .. } | Effect::Opaque { .. }
                )
            }) {
                if needed > 0 {
                    return None;
                }
                continue 'path;
            }
            if !effects
                .iter()
                .any(|effect| writes_register(effect, X86_16_STACK_POINTER))
            {
                continue;
            }
            let [
                Effect::Write {
                    destination: Location::Memory { bits: 16, .. },
                    value,
                    ..
                },
                Effect::Write {
                    value:
                        Value::Binary {
                            op: BinaryOp::Subtract,
                            ..
                        },
                    ..
                },
            ] = effects.as_slice()
            else {
                if needed > 0 {
                    return None;
                }
                continue 'path;
            };
            let register = match value {
                Value::Read { location } => match location.as_ref() {
                    Location::Register { slice } => Some(slice),
                    _ => None,
                },
                _ => None,
            };
            if needed > 0 {
                needed -= 1;
            } else if !x86_16_stack::saved_register(&register?.root) {
                saves.push(instruction.address);
            }
        }
        let start = graph.blocks[block].start;
        let mut entered_from = 0;
        for (from, _) in graph
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, from)| from.successors.contains(&start))
        {
            entered_from += 1;
            if entered.insert((from, needed)) {
                paths.push((from, lifted[from].instructions.len(), needed));
            }
        }
        if (start == graph.entry || entered_from == 0) && needed > 0 {
            return None;
        }
    }
    Some(saves)
}

/// The constant `ax` holds at the end of `before`, if the block shows it.
fn constant_ax(before: &[InstructionIr]) -> Option<u16> {
    for instruction in before.iter().rev() {
        for effect in &instruction.effects {
            match effect {
                Effect::Write {
                    destination: Location::Register { slice },
                    value,
                    ..
                } if slice.root == "x86_16_ax" => {
                    return x86_16_interrupts::constant(value)
                        .filter(|_| is_register(slice, "x86_16_ax"))
                        .map(|value| value as u16);
                }
                Effect::Call { .. } | Effect::AbiCall { .. } | Effect::Opaque { .. } => {
                    return None;
                }
                effect if writes_register(effect, "x86_16_ax") => return None,
                _ => {}
            }
        }
    }
    None
}

fn register(root: &str) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits: 16,
        },
    }
}

fn read(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

/// The effects of a modelled call: the call, then `sp` where it is not where
/// it was before the instruction.
fn modelled_effects(target: ControlTarget, call: X86_16Call) -> Vec<Effect> {
    let mut effects = vec![Effect::AbiCall {
        target,
        convention: CallConvention::X86_16(call),
        link_address: None,
        go_evidence: None,
    }];
    let change = call.sp_change();
    let probe = call.site.is_some_and(|site| site.probe);
    let by = if probe {
        Some((BinaryOp::Subtract, read(register("x86_16_ax"))))
    } else {
        (change != 0).then_some((
            BinaryOp::Add,
            Value::Constant {
                value: u64::from(change as u16),
                bits: 16,
            },
        ))
    };
    if let Some((op, right)) = by {
        effects.push(Effect::Write {
            destination: register(X86_16_STACK_POINTER),
            value: Value::Binary {
                op,
                left: Box::new(read(register(X86_16_STACK_POINTER))),
                right: Box::new(right),
                bits: 16,
            },
            zero_extend_upper: false,
        });
    }
    effects
}

/// Whether an effect is the one [`modelled_effects`] adds after a call.
pub(super) fn is_stack_adjustment(effect: &Effect) -> bool {
    let Effect::Write {
        destination: Location::Register { slice },
        value:
            Value::Binary {
                op,
                left,
                right,
                bits: 16,
            },
        zero_extend_upper: false,
    } = effect
    else {
        return false;
    };
    let is = |value: &Value, root: &str| {
        matches!(value, Value::Read { location } if matches!(location.as_ref(),
            Location::Register { slice } if is_register(slice, root)))
    };
    is_register(slice, X86_16_STACK_POINTER)
        && is(left, X86_16_STACK_POINTER)
        && match op {
            BinaryOp::Add => matches!(right.as_ref(), Value::Constant { bits: 16, .. }),
            BinaryOp::Subtract => is(right, "x86_16_ax"),
            _ => false,
        }
}

/// Say why a call's effect on the stack is not used.
fn opaque_call(instruction: &mut InstructionIr, why: &str) {
    if let [_, Effect::Opaque { reason }] = instruction.effects.as_mut_slice() {
        *reason = format!("16-bit call stack effect is not known: {why}");
    }
}

/// What the header says of the modelled 16-bit calls among `conventions`,
/// each basis with its count.
pub(crate) fn header_conventions(
    conventions: impl Iterator<Item = Option<CallConvention>>,
) -> Option<String> {
    let mut bases: Vec<(I386Basis, usize)> = Vec::new();
    for convention in conventions {
        let Some(CallConvention::X86_16(X86_16Call {
            site: Some(site), ..
        })) = convention
        else {
            continue;
        };
        match bases.iter_mut().find(|(basis, _)| *basis == site.basis) {
            Some((_, count)) => *count += 1,
            None => bases.push((site.basis, 1)),
        }
    }
    let total: usize = bases.iter().map(|&(_, count)| count).sum();
    let bases: Vec<String> = bases
        .iter()
        .map(|(basis, count)| format!("{} {count}", basis.name()))
        .collect();
    (total > 0).then(|| format!("x86_16 {total} ({})", bases.join(", ")))
}

fn lift(record: &InstructionRecord, returns: &mut OwnReturns) -> InstructionIr {
    let mut lifted = x86_16_ir::lift_record(record, 0, true, returns);
    // A far-pointer relocation to a place inside the image is lifted as a
    // direct transfer; it is no import.
    lifted.pe_import = record
        .pe_import
        .clone()
        .filter(|transfer| !transfer.target.library.text.is_empty());
    lifted
}

#[cfg(test)]
#[path = "x86_16_frames_tests.rs"]
mod tests;
