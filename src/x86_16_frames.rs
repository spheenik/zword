//! 16-bit x86 under profile bit 89: the blocks of a graph lifted with their
//! stack frames and judged by the stack walk (`x86_16_stack`). The lift of a
//! function and the summary of a callee are both this.

use std::collections::{BTreeMap, HashMap};

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};

use super::x86_16_interrupts;
use super::x86_16_ir::{self, OwnReturns};
use super::x86_16_stack::{self, StackEvidence};
use super::{
    BinaryOp, CallConvention, ControlTarget, Effect, I386Basis, InstructionIr, IrBlock, LiftStatus,
    Location, RegisterSlice, Value, X86_16_STACK_POINTER, X86_16Call, X86_16Callee,
    X86_16EffectKind, X86_16Opaque, X86_16Segment, X86_16Site, X86_16Words, X86_16WordsSource,
    x86_16_arguments_at,
};
use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::x86_16_calls::{CalleeStack, CalleeSummary, decode, next_address};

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
            match decide(graph, block, index, &lifted[..index], &target, facts) {
                Ok(call) => {
                    modelled[block_index].instructions[index].effects =
                        modelled_effects(target, call);
                    decided.push((block_index, index));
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
        x86_16_interrupts::mark_inputs(blocks, graph.entry);
    }
    let walk = |blocks: &[IrBlock]| {
        x86_16_stack::evidence(blocks, graph.entry, &|at| returns.is_far(at), &opaque_calls)
    };
    let mut evidence = walk(&modelled);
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
        for &(block_index, index) in &decided {
            keep_pushed_words(
                &mut modelled[block_index].instructions[index],
                &mut evidence,
            );
        }
    }
    match failure {
        Some(why) => {
            for (block_index, index) in decided {
                opaque_call(&mut blocks[block_index].instructions[index], why);
            }
        }
        None => blocks = modelled,
    }
    Judged {
        blocks,
        returns,
        evidence,
        opaque_calls,
    }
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
                evidence.passed.extend(pushes);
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
    block: &Block,
    index: usize,
    before: &[InstructionIr],
    target: &ControlTarget,
    facts: &HashMap<u64, CalleeSummary>,
) -> Result<X86_16Call, String> {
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
            return Ok(fixed(return_bytes, pops, basis(proven), None, false));
        }
        Some((address, &CalleeStack::StackProbe { far, proven })) => {
            let return_bytes = if far { 4 } else { 2 };
            if return_bytes != call_bytes {
                return Err(mismatch(address));
            }
            let allocates = constant_ax(before);
            return Ok(fixed(return_bytes, 0, basis(proven), allocates, true));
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
        Some(cleanup) if cleanup.matches(&pushed_words(before), imported) => {
            Ok(fixed(call_bytes, 0, I386Basis::CallerCleanup, None, false))
        }
        Some(_) => Err(format!(
            "{unknown}, and what the caller removes after the call is not what its block pushed for it"
        )),
        None => Err(format!(
            "{unknown}, and the caller removes nothing right after the call"
        )),
    }
}

/// What the caller removes from the stack right after a call.
struct Cleanup {
    bytes: u16,
    /// It removes by `pop`s, and whether the value of each is read by
    /// nothing.
    popped: Option<bool>,
}

impl Cleanup {
    /// Whether this removes the words `pushed` for the call and no others:
    /// what it leaves of them are saved registers. A `pop` shows that only
    /// where its value goes unread, and never for an `imported` callee,
    /// which may remove its arguments itself.
    fn matches(&self, pushed: &[Option<String>], imported: bool) -> bool {
        let words = usize::from(self.bytes / 2);
        self.popped.is_none_or(|dead| dead && !imported) && takes(pushed, words)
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
    match effect {
        Effect::Write {
            destination: Location::Register { slice },
            ..
        }
        | Effect::X86RotateCarry {
            destination: Location::Register { slice },
            ..
        }
        | Effect::X86BitCount {
            destination: slice, ..
        } => slice.root == root,
        Effect::BoundedOpaque { registers, .. } => registers.iter().any(|name| name == root),
        Effect::X86WideMultiply {
            bits, registers, ..
        }
        | Effect::X86Divide {
            bits, registers, ..
        } => root == registers.accumulator() || *bits != 8 && root == registers.data(),
        _ => false,
    }
}

/// Whether the `pushed` words, the last first, are `words` for a call and
/// nothing but saved registers below them.
fn takes(pushed: &[Option<String>], words: usize) -> bool {
    let saved = |word: &Option<String>| {
        matches!(
            word.as_deref(),
            Some("x86_16_bp" | "x86_16_si" | "x86_16_di" | "x86_16_ds")
        )
    };
    words <= pushed.len() && pushed[words..].iter().all(saved)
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

/// The words pushed at the end of `before`, the last one first, each with the
/// register it was read from if it was: back to the last call or the last
/// other change of `sp`.
fn pushed_words(before: &[InstructionIr]) -> Vec<Option<String>> {
    let mut words = Vec::new();
    for instruction in before.iter().rev() {
        let effects = &instruction.effects;
        if effects.iter().any(|effect| {
            matches!(
                effect,
                Effect::Call { .. } | Effect::AbiCall { .. } | Effect::Opaque { .. }
            )
        }) {
            break;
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
            break;
        };
        words.push(match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => Some(slice.root.to_string()),
                Location::Memory { .. } => None,
            },
            _ => None,
        });
    }
    words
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
                    return match value {
                        Value::Constant { value, .. } if is_register(slice, "x86_16_ax") => {
                            Some(*value as u16)
                        }
                        // `xor ax,ax` and `sub ax,ax`.
                        Value::Binary {
                            op: BinaryOp::Xor | BinaryOp::Subtract,
                            left,
                            right,
                            ..
                        } if is_register(slice, "x86_16_ax") && left == right => Some(0),
                        _ => None,
                    };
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
