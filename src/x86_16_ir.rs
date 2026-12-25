//! Scalar effects for 16-bit x86, the code of a 16-bit NE module.
//!
//! The module mirrors [`super::x86_32_ir`] for the real-addressed 16-bit
//! decoder: the same operand model over iced-x86's `Instruction`, with
//! 16-bit register roots (`ax`, `sp`, `bp`, ...), a 16-bit stack pointer,
//! and near branches that wrap within the instruction's 64 KiB segment
//! window exactly as the analysis traversal does.

use iced_x86::{
    Code, ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind,
    Register,
};

use super::{
    BinaryOp, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts, FlagRule,
    InstructionIr, LiftStatus, Location, RegisterSlice, SelectCondition, Value, X86_16Call,
    X86_16Effect, X86_16EffectKind, X86_16Segment, X86BitCountOp, X86Registers, X86StringOp,
    binary, binary_constant, decode_hex_into, location_bits, opaque, operand_immediate, read,
    unsupported, x86_core,
};
use crate::analysis::InstructionRecord;

pub(super) fn lift_record(
    record: &InstructionRecord,
    _schema_version: u32,
    frames: bool,
    returns: &mut OwnReturns,
) -> InstructionIr {
    let mut bytes = [0; 15];
    let Some(length) = decode_hex_into(&record.bytes, &mut bytes) else {
        return opaque(record, "invalid source byte encoding");
    };
    if length == 0 || length > bytes.len() || length != record.size as usize {
        return opaque(
            record,
            "source byte length does not match instruction record",
        );
    }
    let instruction =
        Decoder::with_ip(16, &bytes[..length], record.address, DecoderOptions::NONE).decode();
    if instruction.is_invalid() || instruction.len() != length {
        return opaque(
            record,
            "source bytes do not decode to the recorded 16-bit instruction",
        );
    }
    if instruction.flow_control() == FlowControl::Return {
        returns.add(
            record.address,
            match instruction.code() {
                Code::Retnw => Some((2, 0)),
                Code::Retnw_imm16 => Some((2, instruction.immediate16())),
                Code::Retfw => Some((4, 0)),
                Code::Retfw_imm16 => Some((4, instruction.immediate16())),
                _ => None,
            },
        );
    }
    let (status, effects) = lift(record, &instruction, Roots { frames });
    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status,
        effects,
        pe_import: None,
    }
}

/// What the returns of one function say of its return address.
#[derive(Default)]
pub(super) struct OwnReturns {
    /// Each return with its return-address bytes and the bytes it pops
    /// besides them, `None` for an `iret`.
    returns: Vec<(u64, Option<(u8, u16)>)>,
}

impl OwnReturns {
    fn add(&mut self, address: u64, bytes: Option<(u8, u16)>) {
        self.returns.push((address, bytes));
    }

    /// Whether the return at `address` is `retf`.
    pub(super) fn is_far(&self, address: u64) -> bool {
        self.returns
            .iter()
            .any(|&(at, bytes)| at == address && matches!(bytes, Some((4, _))))
    }

    /// The instructions at `addresses` are not returns after all.
    pub(super) fn forget(&mut self, addresses: &[u64]) {
        self.returns
            .retain(|(address, _)| !addresses.contains(address));
    }

    /// The return-address bytes every return takes, or why there is no
    /// such number.
    fn return_address_bytes(&self) -> Result<u8, &'static str> {
        let &(_, first) = self.returns.first().ok_or("no-return")?;
        let (first, _) = first.ok_or("iret")?;
        for &(_, bytes) in &self.returns {
            if bytes.ok_or("iret")?.0 != first {
                return Err("mixed-returns");
            }
        }
        Ok(first)
    }

    /// The return-address bytes and the popped bytes every return agrees on,
    /// or why they do not.
    pub(super) fn agreed(&self) -> Result<(u8, u16), &'static str> {
        let bytes = self.return_address_bytes()?;
        let mut pops = self.returns.iter().filter_map(|&(_, bytes)| Some(bytes?.1));
        let first = pops.next().ok_or("no-return")?;
        if pops.any(|pops| pops != first) {
            return Err("pops-differ");
        }
        Ok((bytes, first))
    }

    /// `None` without a return, once two disagree, or with an `iret`.
    pub(super) fn call(&self) -> Option<X86_16Call> {
        Some(X86_16Call {
            return_address_bytes: self.return_address_bytes().ok()?,
            site: None,
        })
    }
}

/// Which register roots the lift names, and with them whether it models the
/// stack frame (profile bit 89).
#[derive(Clone, Copy)]
struct Roots {
    frames: bool,
}

impl Roots {
    /// The root of the 16-bit register `name`.
    fn name(self, name: &'static str) -> &'static str {
        if !self.frames {
            return name;
        }
        match name {
            "ax" => "x86_16_ax",
            "cx" => "x86_16_cx",
            "dx" => "x86_16_dx",
            "bx" => "x86_16_bx",
            "sp" => crate::ir::X86_16_STACK_POINTER,
            "bp" => "x86_16_bp",
            "si" => "x86_16_si",
            "di" => "x86_16_di",
            "ds" => "x86_16_ds",
            "es" => "x86_16_es",
            "ss" => "x86_16_ss",
            "cs" => "x86_16_cs",
            other => other,
        }
    }

    fn full(self, name: &'static str) -> RegisterSlice {
        RegisterSlice {
            root: self.name(name).into(),
            low_bit: 0,
            bits: 16,
        }
    }
}

fn lift(
    record: &InstructionRecord,
    instruction: &Instruction,
    roots: Roots,
) -> (LiftStatus, Vec<Effect>) {
    if roots.frames
        && let Some(effect) = string(instruction, roots)
    {
        return (LiftStatus::Partial, vec![effect]);
    }
    if instruction.has_lock_prefix()
        || instruction.has_rep_prefix()
        || instruction.has_repne_prefix()
    {
        return unsupported("atomic or repeat prefix semantics are not modeled");
    }
    let operands = Operands { instruction, roots };
    match instruction.flow_control() {
        // A far call or far jump whose inline 4-byte pointer a relocation
        // record patches: the transfer names the target — an internal
        // address, or an import the decompiler names.
        FlowControl::Call | FlowControl::UnconditionalBranch
            if matches!(instruction.code(), Code::Call_ptr1616 | Code::Jmp_ptr1616) =>
        {
            let Some(transfer) = record.pe_import.as_deref() else {
                return unsupported("far call or jump target is not modeled for 16-bit x86");
            };
            // The analysis attaches the record only to a 5-byte far transfer
            // whose inline pointer (one byte in) a relocation patches.
            let pointer = record.address + 1;
            if transfer.use_site.slot_address != pointer {
                return unsupported("far call or jump target is not modeled for 16-bit x86");
            }
            let target = if transfer.target.library.text.is_empty() {
                // An internal target: the linearized address the loader
                // writes into the pointer.
                ControlTarget::Direct {
                    address: transfer.target.slot_address,
                }
            } else {
                // An import: the transfer goes through the far pointer the
                // loader patches, as a PE call goes through its IAT slot.
                ControlTarget::Indirect {
                    value: read(patched_far_pointer(pointer)),
                }
            };
            if matches!(instruction.code(), Code::Call_ptr1616) {
                return (
                    LiftStatus::Partial,
                    vec![
                        Effect::Call { target },
                        Effect::Opaque {
                            reason: "16-bit call stack and ABI effects are not modeled".to_owned(),
                        },
                    ],
                );
            }
            return (
                LiftStatus::Exact,
                vec![Effect::Branch {
                    target,
                    condition: None,
                }],
            );
        }
        // LOOPE and LOOPNE have a condition code of their own, so these
        // come before the conditional jumps.
        FlowControl::ConditionalBranch if roots.frames && counted_branch(instruction).is_some() => {
            let (decrement, zero_flag) = counted_branch(instruction).expect("a counted branch");
            return (
                LiftStatus::Exact,
                x86_core::count_branch(
                    roots.full("cx"),
                    decrement,
                    zero_flag,
                    direct_address(record.address, instruction),
                ),
            );
        }
        FlowControl::ConditionalBranch
            if instruction.condition_code() != ConditionCode::None
                && instruction.op0_kind() == OpKind::NearBranch16
                // LOOPE and LOOPNE that count in ECX have the condition
                // code of a conditional jump, but are not one.
                && !(roots.frames && instruction.is_loopcc()) =>
        {
            return (
                LiftStatus::Exact,
                vec![Effect::Branch {
                    target: direct_target(record, instruction),
                    condition: Some(format!("{:?}", instruction.condition_code())),
                }],
            );
        }
        FlowControl::UnconditionalBranch | FlowControl::IndirectBranch => {
            let target = match (instruction.code(), instruction.op0_kind()) {
                (_, OpKind::NearBranch16) => Some(direct_target(record, instruction)),
                (Code::Jmp_rm16, OpKind::Register | OpKind::Memory) => operands
                    .value(0, 16)
                    .map(|value| ControlTarget::Indirect { value }),
                _ => None,
            };
            return match target {
                Some(target) => (
                    LiftStatus::Exact,
                    vec![Effect::Branch {
                        target,
                        condition: None,
                    }],
                ),
                None => unsupported("branch target is not modeled"),
            };
        }
        FlowControl::Call if instruction.op0_kind() == OpKind::NearBranch16 => {
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: direct_target(record, instruction),
                    },
                    Effect::Opaque {
                        reason: "16-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        FlowControl::IndirectCall if instruction.code() == Code::Call_rm16 => {
            let Some(value) = operands.value(0, 16) else {
                return unsupported("call target operand is not modeled for 16-bit x86");
            };
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: ControlTarget::Indirect { value },
                    },
                    Effect::Opaque {
                        reason: "16-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        FlowControl::IndirectCall if roots.frames && instruction.code() == Code::Call_m1616 => {
            let Some(value) = operands.value(0, 32) else {
                return unsupported("call target operand is not modeled for 16-bit x86");
            };
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: ControlTarget::Indirect { value },
                    },
                    Effect::Opaque {
                        reason: "16-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        FlowControl::Interrupt if roots.frames && instruction.code() == Code::Int_imm8 => {
            let number = instruction.immediate8();
            // INT 25h and 26h return with the flags still on the stack, and
            // 34h to 3Fh stand for x87 instructions, whose bytes follow.
            if matches!(number, 0x25 | 0x26 | 0x34..=0x3f) {
                return unsupported("control flow form is not modeled for 16-bit x86");
            }
            return (LiftStatus::Partial, vec![interrupt(number, roots)]);
        }
        FlowControl::Return => {
            let stack_pop_bytes = match instruction.code() {
                Code::Retnw => 0,
                Code::Retnw_imm16 => instruction.immediate16(),
                // A far return also pops CS: two bytes beyond the return
                // address.
                Code::Retfw if roots.frames => 2,
                Code::Retfw_imm16 if roots.frames => {
                    match instruction.immediate16().checked_add(2) {
                        Some(bytes) => bytes,
                        None => return unsupported("return form is not modeled for 16-bit x86"),
                    }
                }
                // IRET pops CS and FLAGS, which the return effect has no
                // form for.
                _ => return unsupported("return form is not modeled for 16-bit x86"),
            };
            return (LiftStatus::Exact, vec![Effect::Return { stack_pop_bytes }]);
        }
        FlowControl::Next => {}
        _ => return unsupported("control flow form is not modeled for 16-bit x86"),
    }

    if roots.frames
        && let Some(effect) = device(instruction, roots)
    {
        return (LiftStatus::Partial, vec![effect]);
    }

    let effects = match instruction.mnemonic() {
        Mnemonic::Nop => Some(vec![Effect::Nop]),
        Mnemonic::Mov => lift_mov(operands),
        Mnemonic::Movsx | Mnemonic::Movzx => lift_extend(operands),
        Mnemonic::Lea => lift_lea(operands),
        Mnemonic::Push => lift_push(operands),
        Mnemonic::Pop => lift_pop(operands),
        Mnemonic::Leave if instruction.code() == Code::Leavew => Some(lift_leave(roots)),
        Mnemonic::Add => lift_binary(operands, BinaryOp::Add, FlagRule::X86Add, true),
        Mnemonic::Sub => lift_binary(operands, BinaryOp::Subtract, FlagRule::X86Subtract, true),
        Mnemonic::Cmp => lift_binary(operands, BinaryOp::Subtract, FlagRule::X86Subtract, false),
        Mnemonic::Test => lift_binary(operands, BinaryOp::And, FlagRule::X86Logic, false),
        Mnemonic::And => lift_binary(operands, BinaryOp::And, FlagRule::X86Logic, true),
        Mnemonic::Or => lift_binary(operands, BinaryOp::Or, FlagRule::X86Logic, true),
        Mnemonic::Xor => lift_binary(operands, BinaryOp::Xor, FlagRule::X86Logic, true),
        _ => lift_integer(operands),
    };
    match effects {
        Some(mut effects) => {
            if roots.frames {
                load_segment_bases(&mut effects, roots);
            }
            (LiftStatus::Exact, effects)
        }
        None => unsupported("instruction or operand form is not modeled for 16-bit x86"),
    }
}

/// What INT `number` may change. The code it runs is not analysed; DOS and
/// BIOS services hand the stack and `bp` back as they found them, which is
/// assumed.
fn interrupt(number: u8, roots: Roots) -> Effect {
    // The video services hand back pointers in `es:bp`.
    let frame = (number == 0x10).then_some("bp");
    Effect::BoundedOpaque {
        reason: crate::ir::x86_16_interrupt(number),
        registers: ["ax", "bx", "cx", "dx", "si", "di", "ds", "es"]
            .into_iter()
            .chain(frame)
            .map(|name| roots.name(name).to_owned())
            .collect(),
        segment_bases: vec!["ds".to_owned(), "es".to_owned()],
        flags: true,
        direction_flag: true,
        memory: true,
        x86_16: Some(Box::new(X86_16Effect {
            kind: X86_16EffectKind::Interrupt { number },
            reads: Vec::new(),
            reads_direction_flag: false,
            downwards: false,
            documented: false,
            keeps_ah: false,
        })),
    }
}

/// What IN, OUT, STI and CLI may change. What a device or an interrupt
/// handler does is outside the model: memory is unknown after each, and IN
/// hands back an unknown value in `ax`.
fn device(instruction: &Instruction, roots: Roots) -> Option<Effect> {
    let port = |operand| {
        if instruction.op_kind(operand) == OpKind::Immediate8 {
            format!("port {:#04x}", instruction.immediate8())
        } else {
            "port dx".to_owned()
        }
    };
    // The port number in `dx`, where it is not an immediate.
    let dx = |operand| (instruction.op_kind(operand) == OpKind::Register).then(|| roots.full("dx"));
    let data = |operand| register_slice(roots, instruction.op_register(operand));
    let (kind, reason, written, reads) = match instruction.mnemonic() {
        Mnemonic::In => (
            X86_16EffectKind::Port,
            format!("{} is read", port(1)),
            Some("ax"),
            dx(1).into_iter().collect(),
        ),
        Mnemonic::Out => (
            X86_16EffectKind::Port,
            format!("{} is written", port(0)),
            None,
            dx(0).into_iter().chain(data(1)).collect(),
        ),
        Mnemonic::Sti => (
            X86_16EffectKind::InterruptFlag,
            "interrupts are enabled".to_owned(),
            None,
            Vec::new(),
        ),
        Mnemonic::Cli => (
            X86_16EffectKind::InterruptFlag,
            "interrupts are disabled".to_owned(),
            None,
            Vec::new(),
        ),
        _ => return None,
    };
    Some(Effect::BoundedOpaque {
        reason,
        registers: written
            .map(|name| roots.name(name).to_owned())
            .into_iter()
            .collect(),
        segment_bases: Vec::new(),
        flags: false,
        direction_flag: false,
        memory: true,
        x86_16: Some(Box::new(X86_16Effect {
            kind,
            reads,
            reads_direction_flag: false,
            downwards: false,
            documented: false,
            keeps_ah: instruction.mnemonic() == Mnemonic::In
                && instruction.op0_register() == Register::AL,
        })),
    })
}

/// What MOVS, STOS, LODS, SCAS and CMPS may change, with or without a
/// repeat prefix. `X86String` addresses flat memory with 64-bit registers,
/// so these are bounded: the registers named move on or are loaded, MOVS and
/// STOS write memory through `es:di`, and CMPS and SCAS set the flags.
fn string(instruction: &Instruction, roots: Roots) -> Option<Effect> {
    let (op, element_bits) = x86_core::string_operation(instruction.code())?;
    let sixteen_bit = (0..instruction.op_count()).all(|operand| {
        matches!(
            instruction.op_kind(operand),
            OpKind::Register | OpKind::MemorySegSI | OpKind::MemoryESDI
        )
    });
    if element_bits > 16 || !sixteen_bit || instruction.has_lock_prefix() {
        return None;
    }
    let repeated = instruction.has_rep_prefix() || instruction.has_repne_prefix();
    let prefix = match (instruction.has_rep_prefix(), instruction.has_repne_prefix()) {
        (false, false) => "",
        (true, false) if op.compares() => "repe ",
        (true, false) => "rep ",
        (false, true) if op.compares() => "repne ",
        // REPNE is reserved for moves, stores and loads.
        _ => return None,
    };
    let source = match instruction.segment_prefix() {
        Register::CS => X86_16Segment::Cs,
        Register::ES => X86_16Segment::Es,
        // A source in the stack segment may be a word of the frame.
        Register::SS => return None,
        Register::FS => X86_16Segment::Fs,
        Register::GS => X86_16Segment::Gs,
        _ => X86_16Segment::Ds,
    };
    let from = source.name();
    // The registers that move on or are loaded, and those only read.
    let (access, names, only_read): (_, &[_], &[_]) = match op {
        X86StringOp::Move => (
            format!("copies {from}:si to es:di"),
            &["si", "di"],
            &[from, "es"],
        ),
        X86StringOp::Store => ("stores at es:di".to_owned(), &["di"], &["es"]),
        X86StringOp::Load => (format!("loads from {from}:si"), &["ax", "si"], &[from]),
        X86StringOp::Scan => ("compares with es:di".to_owned(), &["di"], &["es"]),
        X86StringOp::Compare => (
            format!("compares {from}:si with es:di"),
            &["si", "di"],
            &[from, "es"],
        ),
    };
    // STOS and SCAS read the accumulator, at the element's width; LODS only
    // loads it.
    let accumulator = matches!(op, X86StringOp::Store | X86StringOp::Scan).then(|| RegisterSlice {
        root: roots.name("ax").into(),
        low_bit: 0,
        bits: element_bits as u8,
    });
    let reads = accumulator
        .into_iter()
        .chain(
            names
                .iter()
                .filter(|&&name| name != "ax")
                .chain(only_read)
                .chain(repeated.then_some(&"cx"))
                .map(|&name| roots.full(name)),
        )
        .collect();
    let has_source = matches!(
        op,
        X86StringOp::Move | X86StringOp::Load | X86StringOp::Compare
    );
    let mnemonic = format!("{:?}", instruction.mnemonic()).to_lowercase();
    Some(Effect::BoundedOpaque {
        reason: format!("string instruction {prefix}{mnemonic} {access}"),
        registers: names
            .iter()
            .chain(repeated.then_some(&"cx"))
            .map(|name| roots.name(name).to_owned())
            .collect(),
        segment_bases: Vec::new(),
        flags: op.compares(),
        direction_flag: false,
        memory: matches!(op, X86StringOp::Move | X86StringOp::Store),
        x86_16: Some(Box::new(X86_16Effect {
            kind: X86_16EffectKind::String {
                op,
                source: has_source.then_some(source),
                repeat: repeated,
            },
            reads,
            reads_direction_flag: true,
            downwards: false,
            documented: false,
            keeps_ah: op == X86StringOp::Load && element_bits == 8,
        })),
    })
}

/// A write to a segment register changes its segment's base to one the IR
/// does not determine. No base follows from the selector: two segment:offset
/// pairs may name one byte, and a protected-mode selector is no segment
/// number. `ds` and `ss` are also the segments of accesses whose address
/// names none, so after a write to one of them memory is unknown too.
fn load_segment_bases(effects: &mut Vec<Effect>, roots: Roots) {
    let loaded: Vec<X86_16Segment> = [X86_16Segment::Es, X86_16Segment::Ds, X86_16Segment::Ss]
        .into_iter()
        .filter(|segment| {
            effects.iter().any(|effect| {
                matches!(
                    effect,
                    Effect::Write { destination: Location::Register { slice }, .. }
                        if slice.root == roots.name(segment.name())
                )
            })
        })
        .collect();
    effects.extend(loaded.into_iter().map(|segment| Effect::BoundedOpaque {
        reason: crate::ir::x86_16_segment_loaded(segment).to_owned(),
        registers: Vec::new(),
        segment_bases: vec![segment.name().to_owned()],
        flags: false,
        direction_flag: false,
        memory: segment != X86_16Segment::Es,
        x86_16: Some(Box::new(X86_16Effect {
            kind: X86_16EffectKind::SegmentLoaded { segment },
            reads: Vec::new(),
            reads_direction_flag: false,
            downwards: false,
            documented: false,
            keeps_ah: false,
        })),
    }));
}

fn lift_integer(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    use Mnemonic::*;
    match instruction.mnemonic() {
        Adc => lift_with_carry(operands, BinaryOp::Add, FlagRule::X86AddCarry),
        Sbb => lift_with_carry(operands, BinaryOp::Subtract, FlagRule::X86SubtractBorrow),
        Rol if operands.roots.frames => lift_rotate(operands, BinaryOp::RotateLeft),
        Ror if operands.roots.frames => lift_rotate(operands, BinaryOp::RotateRight),
        Rcl if operands.roots.frames => lift_rotate_carry(operands, true),
        Rcr if operands.roots.frames => lift_rotate_carry(operands, false),
        Clc | Stc | Cmc | Cld | Std if operands.roots.frames => {
            x86_core::flag_update(instruction.mnemonic())
        }
        Shl | Sal => lift_shift(operands, BinaryOp::X86ShiftLeft),
        Shr => lift_shift(operands, BinaryOp::X86ShiftRight),
        Sar => lift_shift(operands, BinaryOp::X86ShiftArithmeticRight),
        Inc | Dec | Neg | Not => lift_unary(operands),
        Imul if operands.roots.frames && instruction.op_count() == 1 => {
            lift_wide_arithmetic(operands)
        }
        Imul => lift_imul(operands),
        Mul | Div | Idiv if operands.roots.frames => lift_wide_arithmetic(operands),
        Les | Lds if operands.roots.frames => lift_far_load(operands),
        Xchg => lift_xchg(operands),
        Xlatb if operands.roots.frames => lift_table_lookup(operands),
        Bsf | Bsr => lift_bit_scan(operands),
        Cbw => lift_sign_extension(operands.roots, Register::AL, Register::AX),
        Cwd => lift_sign_extension(operands.roots, Register::AX, Register::DX),
        Seto | Setno | Setb | Setae | Sete | Setne | Setbe | Seta | Sets | Setns | Setp | Setnp
        | Setl | Setge | Setle | Setg => lift_conditional(operands, true),
        Cmovo | Cmovno | Cmovb | Cmovae | Cmove | Cmovne | Cmovbe | Cmova | Cmovs | Cmovns
        | Cmovp | Cmovnp | Cmovl | Cmovge | Cmovle | Cmovg => lift_conditional(operands, false),
        _ => None,
    }
}

fn lift_with_carry(operands: Operands<'_>, op: BinaryOp, rule: FlagRule) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let right = operands.value(1, location_bits(&destination))?;
    Some(x86_core::carry_arithmetic(destination, right, op, rule))
}

/// The destination of a shift or rotate, its count, and the count's value
/// where it is a constant, masked to 5 bits as from the 80186 on.
fn counted(operands: Operands<'_>) -> Option<(Location, Value, Option<u64>)> {
    let destination = operands.location(0)?;
    let count = operands.value(1, 8)?;
    let constant_count = match &count {
        Value::Constant { value, .. } => Some(value & 31),
        _ => None,
    };
    let is_memory = matches!(destination, Location::Memory { .. });
    // The IR has no way to express a memory write conditional on the masked count.
    if is_memory && constant_count.is_none_or(|count| count == 0) {
        return None;
    }
    Some((destination, count, constant_count))
}

fn lift_rotate(operands: Operands<'_>, op: BinaryOp) -> Option<Vec<Effect>> {
    let (destination, count, constant) = counted(operands)?;
    Some(x86_core::rotate(destination, op, count, constant))
}

fn lift_rotate_carry(operands: Operands<'_>, left: bool) -> Option<Vec<Effect>> {
    let (destination, count, _) = counted(operands)?;
    let bits = location_bits(&destination);
    Some(vec![Effect::X86RotateCarry {
        destination,
        count,
        left,
        bits,
    }])
}

fn lift_shift(operands: Operands<'_>, op: BinaryOp) -> Option<Vec<Effect>> {
    let (destination, count, constant_count) = counted(operands)?;
    if constant_count == Some(0) {
        return Some(vec![Effect::Nop]);
    }
    let value = read(destination.clone());
    Some(arithmetic_effects16(
        destination,
        op,
        value,
        count,
        Some(FlagRule::X86Shift),
    ))
}

fn lift_unary(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let value = read(destination.clone());
    let one = Value::Constant { value: 1, bits };
    let (op, left, right, rule) = match instruction.mnemonic() {
        Mnemonic::Inc => (BinaryOp::Add, value, one, Some(FlagRule::X86Increment)),
        Mnemonic::Dec => (BinaryOp::Subtract, value, one, Some(FlagRule::X86Decrement)),
        Mnemonic::Neg => (
            BinaryOp::Subtract,
            Value::Constant { value: 0, bits },
            value,
            Some(FlagRule::X86Subtract),
        ),
        Mnemonic::Not => (
            BinaryOp::Xor,
            value,
            Value::Constant {
                value: !0u64 >> (64 - bits),
                bits,
            },
            None,
        ),
        _ => return None,
    };
    Some(arithmetic_effects16(destination, op, left, right, rule))
}

fn lift_imul(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let operand_count = instruction.op_count();
    if !matches!(operand_count, 2 | 3) {
        return None;
    }
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let bits = location_bits(&destination);
    let left = operands.value(operand_count - 2, bits)?;
    let right = operands.value(operand_count - 1, bits)?;
    Some(arithmetic_effects16(
        destination,
        BinaryOp::Multiply,
        left,
        right,
        Some(FlagRule::X86SignedMultiply),
    ))
}

/// MUL, one-operand IMUL, DIV or IDIV, on AL, AX or DX:AX.
fn lift_wide_arithmetic(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let source = operands.location(0)?;
    let bits = location_bits(&source);
    if !matches!(bits, 8 | 16) {
        return None;
    }
    let value = read(source);
    let registers = X86Registers::X86_16;
    let mnemonic = operands.instruction.mnemonic();
    let signed = matches!(mnemonic, Mnemonic::Imul | Mnemonic::Idiv);
    Some(vec![
        if matches!(mnemonic, Mnemonic::Mul | Mnemonic::Imul) {
            Effect::X86WideMultiply {
                multiplier: value,
                bits,
                signed,
                registers,
            }
        } else {
            Effect::X86Divide {
                divisor: value,
                bits,
                signed,
                registers,
            }
        },
    ])
}

/// LES or LDS: the register is loaded from the word the operand names and
/// `es` or `ds` from the word after it, both as they were before the
/// instruction.
fn lift_far_load(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let Location::Memory { address, bits: 32 } = operands.location(1)? else {
        return None;
    };
    if location_bits(&destination) != 16 {
        return None;
    }
    let segment = if operands.instruction.mnemonic() == Mnemonic::Les {
        "es"
    } else {
        "ds"
    };
    let mut selector = address.clone();
    // The second word's offset wraps in the segment.
    match &mut selector.absolute {
        Some(offset) => *offset = (*offset + 2) & 0xffff,
        None => selector.displacement += 2,
    }
    let word = |address| read(Location::Memory { address, bits: 16 });
    Some(vec![
        write(destination, word(address)),
        write(
            Location::Register {
                slice: operands.roots.full(segment),
            },
            word(selector),
        ),
    ])
}

/// XLATB: AL becomes the byte at `bx + al`.
fn lift_table_lookup(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let destination = Location::Register {
        slice: register_slice(operands.roots, Register::AL)?,
    };
    Some(vec![write(destination, read(operands.location(0)?))])
}

fn lift_xchg(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let first = operands.location(0)?;
    let second = operands.location(1)?;
    // The memory form is outside the model without frames.
    if !operands.roots.frames
        && !matches!(
            (&first, &second),
            (Location::Register { .. }, Location::Register { .. })
        )
    {
        return None;
    }
    x86_core::exchange(first, second)
}

fn lift_bit_scan(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let Location::Register { slice: destination } = operands.location(0)? else {
        return None;
    };
    let source = operands.value(1, u16::from(destination.bits))?;
    let op = if instruction.mnemonic() == Mnemonic::Bsf {
        X86BitCountOp::ForwardScan
    } else {
        X86BitCountOp::ReverseScan
    };
    Some(vec![Effect::X86BitCount {
        op,
        destination,
        source,
    }])
}

fn lift_sign_extension(roots: Roots, low: Register, high: Register) -> Option<Vec<Effect>> {
    Some(x86_core::sign_extend_register(
        register_slice(roots, low)?,
        register_slice(roots, high)?,
    ))
}

fn lift_conditional(operands: Operands<'_>, set_byte: bool) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let (when_true, when_false) = if set_byte {
        (
            Value::Constant { value: 1, bits },
            Value::Constant { value: 0, bits },
        )
    } else {
        (operands.value(1, bits)?, read(destination.clone()))
    };
    let condition = SelectCondition::X86 {
        code: format!("{:?}", operands.instruction.condition_code()),
    };
    Some(vec![write(
        destination,
        Value::Select {
            condition,
            when_true: Box::new(when_true),
            when_false: Box::new(when_false),
            bits,
        },
    )])
}

fn lift_mov(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let value = operands.value(1, location_bits(&destination))?;
    Some(vec![write(destination, value)])
}

fn lift_extend(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let source = operands.location(1)?;
    let bits = location_bits(&destination);
    let value = Value::Extend {
        value: Box::new(read(source)),
        bits,
        signed: instruction.mnemonic() == Mnemonic::Movsx,
    };
    Some(vec![write(destination, value)])
}

fn lift_lea(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination = operands.location(0)?;
    let address = effective_address(operands.roots, instruction, None)?;
    let bits = location_bits(&destination);
    Some(vec![write(destination, Value::Address { address, bits })])
}

fn lift_binary(
    operands: Operands<'_>,
    op: BinaryOp,
    rule: FlagRule,
    writes_result: bool,
) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let left = read(destination.clone());
    let right = operands.value(1, bits)?;
    if writes_result {
        Some(arithmetic_effects16(
            destination,
            op,
            left,
            right,
            Some(rule),
        ))
    } else {
        Some(vec![Effect::Flags {
            op,
            rule,
            left,
            right,
            bits,
        }])
    }
}

fn arithmetic_effects16(
    destination: Location,
    op: BinaryOp,
    left: Value,
    right: Value,
    rule: Option<FlagRule>,
) -> Vec<Effect> {
    let bits = location_bits(&destination);
    match rule {
        Some(rule) => vec![
            write(destination, binary(op, left.clone(), right.clone(), bits)),
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits,
            },
        ],
        None => vec![write(destination, binary(op, left, right, bits))],
    }
}

fn lift_push(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let bytes = -instruction.stack_pointer_increment();
    if bytes != 2 {
        return None;
    }
    let bits = (bytes * 8) as u16;
    let value = operands.value(0, bits)?;
    Some(vec![
        write(
            stack_memory(operands.roots, "sp", bits, -i64::from(bytes)),
            value,
        ),
        adjust_stack_pointer(operands.roots, BinaryOp::Subtract, bytes as u64),
    ])
}

fn lift_pop(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let bytes = instruction.stack_pointer_increment();
    if bytes != 2 {
        return None;
    }
    let bits = (bytes * 8) as u16;
    let mut destination = operands.location(0)?;
    if location_bits(&destination) != bits {
        return None;
    }
    let mut effects = Vec::with_capacity(2);
    let stack_pointer = operands.roots.name("sp");
    match &mut destination {
        Location::Register { slice } if slice.root == stack_pointer => {
            if slice.bits != 16 {
                return None;
            }
            // The load replaces the incremented stack pointer.
        }
        Location::Memory { address, .. } => {
            // POP addresses its destination using the incremented SP.
            if address
                .base
                .as_ref()
                .is_some_and(|base| base.root == stack_pointer)
            {
                address.displacement += i64::from(bytes);
            }
            effects.push(adjust_stack_pointer(
                operands.roots,
                BinaryOp::Add,
                bytes as u64,
            ));
        }
        Location::Register { .. } => {
            effects.push(adjust_stack_pointer(
                operands.roots,
                BinaryOp::Add,
                bytes as u64,
            ));
        }
    }
    effects.push(write(
        destination,
        read(stack_memory(operands.roots, "sp", bits, 0)),
    ));
    Some(effects)
}

fn lift_leave(roots: Roots) -> Vec<Effect> {
    x86_core::leave(roots.full("bp"), roots.full("sp"))
}

fn adjust_stack_pointer(roots: Roots, op: BinaryOp, bytes: u64) -> Effect {
    let stack_pointer = Location::Register {
        slice: roots.full("sp"),
    };
    write(
        stack_pointer.clone(),
        binary_constant(op, read(stack_pointer), bytes, 16),
    )
}

fn stack_memory(roots: Roots, base: &'static str, bits: u16, displacement: i64) -> Location {
    Location::Memory {
        address: EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            base: Some(roots.full(base)),
            index: None,
            index_signed: false,
            scale: 1,
            displacement,
            address_bits: 16,
            linear_bits: None,
            absolute: None,
        }),
        bits,
    }
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

/// Whether a branch that counts in CX decrements it, and the ZF it also
/// needs: LOOP, LOOPE, LOOPNE and JCXZ.
fn counted_branch(instruction: &Instruction) -> Option<(bool, Option<bool>)> {
    match instruction.code() {
        Code::Jcxz_rel8_16 => Some((false, None)),
        Code::Loop_rel8_16_CX => Some((true, None)),
        Code::Loope_rel8_16_CX => Some((true, Some(true))),
        Code::Loopne_rel8_16_CX => Some((true, Some(false))),
        _ => None,
    }
}

/// The direct target of a 16-bit near branch. The analysis traversal wraps
/// the same target into the instruction's 64 KiB segment window, so the
/// graph and the IR agree on where the branch goes.
fn direct_target(record: &InstructionRecord, instruction: &Instruction) -> ControlTarget {
    ControlTarget::Direct {
        address: direct_address(record.address, instruction),
    }
}

/// The address a near branch of the instruction at `address` leads to, in
/// the segment window of `address`.
pub(crate) fn direct_address(address: u64, instruction: &Instruction) -> u64 {
    let base = address & !0xffff;
    let target = instruction.near_branch_target();
    base | (target.wrapping_sub(base) & 0xffff)
}

#[derive(Clone, Copy)]
struct Operands<'a> {
    instruction: &'a Instruction,
    roots: Roots,
}

impl Operands<'_> {
    fn value(self, operand: u32, bits: u16) -> Option<Value> {
        match self.location(operand) {
            Some(location) => (location_bits(&location) == bits).then(|| read(location)),
            None => operand_immediate(self.instruction, operand, bits),
        }
    }

    fn location(self, operand: u32) -> Option<Location> {
        let instruction = self.instruction;
        match instruction.op_kind(operand) {
            OpKind::Register => Some(Location::Register {
                slice: register_slice(self.roots, instruction.op_register(operand))?,
            }),
            OpKind::Memory => {
                // A segment override names the segment the access goes
                // through; the base is still unknown until the module is
                // loaded, so the address keeps the segment for the
                // decompiler's segment model.
                let segment = match instruction.segment_prefix() {
                    // DS is the default segment except through BP, whose
                    // default is SS: there the override is kept.
                    Register::DS
                        if matches!(instruction.memory_base(), Register::BP | Register::EBP) =>
                    {
                        Some("ds")
                    }
                    Register::ES => Some("es"),
                    Register::CS => Some("cs"),
                    Register::SS => Some("ss"),
                    Register::FS => Some("fs"),
                    Register::GS => Some("gs"),
                    _ => None,
                };
                let bits = instruction.memory_size().size().checked_mul(8)?;
                if !matches!(bits, 8 | 16 | 32) {
                    return None;
                }
                Some(Location::Memory {
                    address: effective_address(self.roots, instruction, segment)?,
                    bits: bits as u16,
                })
            }
            _ => None,
        }
    }
}

fn effective_address(
    roots: Roots,
    instruction: &Instruction,
    segment: Option<&str>,
) -> Option<EffectiveAddress> {
    let base = match instruction.memory_base() {
        Register::None => None,
        register => Some(register_slice(roots, register)?),
    };
    let index = match instruction.memory_index() {
        Register::None => None,
        register => Some(register_slice(roots, register)?),
    };
    let raw_displacement = instruction.memory_displacement32();
    let (address_bits, displacement, absolute) = match base.as_ref().or(index.as_ref()) {
        Some(register) if register.bits == 16 => (16, i64::from(raw_displacement as i16), None),
        Some(_) => return None,
        None => match instruction.memory_displ_size() {
            2 => (16, 0, Some(u64::from(raw_displacement as u16))),
            _ => return None,
        },
    };
    Some(EffectiveAddress::from(EffectiveAddressParts {
        segment: segment.map(str::to_owned),
        base,
        index,
        index_signed: false,
        scale: instruction.memory_index_scale(),
        displacement,
        address_bits,
        // The segment base is unknown and segment plus offset is a 24-bit
        // (286) or 32-bit (386) linear address, not a 16-bit one.
        linear_bits: segment.map(|_| 32),
        absolute,
    }))
}

/// The 4-byte far pointer inside a far call or far jump, which a relocation
/// record patches at load time. Its address is the linearized place.
fn patched_far_pointer(pointer: u64) -> Location {
    Location::Memory {
        address: EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            base: None,
            index: None,
            index_signed: false,
            scale: 1,
            displacement: 0,
            address_bits: 32,
            linear_bits: None,
            absolute: Some(pointer),
        }),
        bits: 32,
    }
}

fn register_slice(roots: Roots, register: Register) -> Option<RegisterSlice> {
    let (root, low_bit) = match register {
        Register::AX => ("ax", 0),
        Register::CX => ("cx", 0),
        Register::DX => ("dx", 0),
        Register::BX => ("bx", 0),
        Register::SP => ("sp", 0),
        Register::BP => ("bp", 0),
        Register::SI => ("si", 0),
        Register::DI => ("di", 0),
        Register::AL => ("ax", 0),
        Register::CL => ("cx", 0),
        Register::DL => ("dx", 0),
        Register::BL => ("bx", 0),
        Register::AH => ("ax", 8),
        Register::CH => ("cx", 8),
        Register::DH => ("dx", 8),
        Register::BH => ("bx", 8),
        // Segment registers move between a general-purpose register and the
        // segment itself (`mov ax,ds`, `push ds`, ...). They are 16-bit and
        // have no byte-level access.
        Register::DS => ("ds", 0),
        Register::ES => ("es", 0),
        Register::SS => ("ss", 0),
        Register::CS => ("cs", 0),
        _ => return None,
    };
    let bits = if matches!(
        register,
        Register::DS | Register::ES | Register::SS | Register::CS
    ) {
        16
    } else {
        (register.size() * 8) as u8
    };
    if !matches!(bits, 8 | 16) {
        return None;
    }
    Some(RegisterSlice {
        root: roots.name(root).into(),
        low_bit,
        bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence};
    use crate::decompile::eval::{Machine, run_ir};
    use crate::ir::{FunctionIr, IrBlock};
    use crate::pe_import_calls::PeImportTransfer;

    fn lift_hex(bytes: &str) -> InstructionIr {
        lift_under(bytes, false)
    }

    fn lift_under(bytes: &str, frames: bool) -> InstructionIr {
        lift_record(
            &InstructionRecord {
                address: 0x10010,
                size: (bytes.len() / 2) as u32,
                bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: None,
                xbe_kernel_import: None,
            },
            0,
            frames,
            &mut OwnReturns::default(),
        )
    }

    #[test]
    fn frames_name_sixteen_bit_roots_and_the_older_profile_does_not() {
        // mov ah, 1; push ds
        for (bytes, older, newer) in [("b401", "ax", "x86_16_ax"), ("1e", "sp", "x86_16_sp")] {
            let roots = |frames: bool| format!("{:?}", lift_under(bytes, frames).effects);
            assert!(roots(false).contains(&format!("\"{older}\"")));
            assert!(!roots(false).contains("x86_16_"));
            assert!(roots(true).contains(&format!("\"{newer}\"")));
            assert!(!roots(true).contains(&format!("\"{older}\"")));
        }
    }

    #[test]
    fn far_returns_pop_the_segment_with_their_bytes() {
        // ret; ret 4; retf; retf 4
        for (bytes, older, newer) in [
            ("c3", Some(0), Some(0)),
            ("c20400", Some(4), Some(4)),
            ("cb", None, Some(2)),
            ("ca0400", None, Some(6)),
            // iret, and a count the segment word does not fit beyond
            ("cf", None, None),
            ("cafeff", None, None),
        ] {
            for (frames, expected) in [(false, older), (true, newer)] {
                let effects = lift_under(bytes, frames).effects;
                let popped = match effects.as_slice() {
                    [Effect::Return { stack_pop_bytes }] => Some(*stack_pop_bytes),
                    _ => None,
                };
                assert_eq!(popped, expected, "{bytes} {frames}");
            }
        }
    }

    #[test]
    fn mov_immediate_writes_a_sixteen_bit_register_slice() {
        let instruction = lift_hex("b83412");
        assert_eq!(instruction.status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination: Location::Register { slice },
                value: Value::Constant { value, bits: 16 },
                ..
            },
        ] = instruction.effects.as_slice()
        else {
            panic!("unexpected effects: {:?}", instruction.effects);
        };
        assert_eq!((slice.root.as_str(), slice.bits), ("ax", 16));
        assert_eq!(*value, 0x1234);
    }

    #[test]
    fn memory_operands_use_sixteen_bit_addressing() {
        let instruction = lift_hex("8b07");
        assert_eq!(instruction.status, LiftStatus::Exact);
        let [
            Effect::Write {
                value: Value::Read { location },
                ..
            },
        ] = instruction.effects.as_slice()
        else {
            panic!("unexpected operand: {:?}", instruction.effects);
        };
        let Location::Memory { address, bits: 16 } = location.as_ref() else {
            panic!("unexpected operand: {location:?}");
        };
        assert_eq!(address.address_bits, 16);
        assert_eq!(
            address.base.as_ref().map(|reg| reg.root.as_str()),
            Some("bx")
        );
    }

    #[test]
    fn near_branch_targets_wrap_within_the_segment_window() {
        let branch = |address: u64, bytes: &str| -> InstructionIr {
            lift_record(
                &InstructionRecord {
                    address,
                    size: 2,
                    bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                    text: String::new(),
                    flow: Default::default(),
                    successors: smallvec::SmallVec::new(),
                    jump_table: None,
                    go_call: None,
                    thumb_it: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                },
                0,
                false,
                &mut OwnReturns::default(),
            )
        };
        let inside = branch(0x10010, "ebf2");
        assert_eq!(inside.status, LiftStatus::Exact);
        let [Effect::Branch { target, .. }] = inside.effects.as_slice() else {
            panic!("unexpected effects: {:?}", inside.effects);
        };
        // 0x10010 + 2 - 14 = 0x10004, inside the window.
        assert_eq!(target, &ControlTarget::Direct { address: 0x10004 });

        // A backward jump from near the segment base wraps inside the
        // window: 0x10002 + 2 - 14 = -10, which is 0x1fff6 within the
        // segment whose base is 0x10000.
        let wrapped = branch(0x10002, "ebf2");
        let [Effect::Branch { target, .. }] = wrapped.effects.as_slice() else {
            panic!("unexpected effects: {:?}", wrapped.effects);
        };
        assert_eq!(target, &ControlTarget::Direct { address: 0x1FFF6 });
    }

    #[test]
    fn returns_and_pushes_use_the_sixteen_bit_stack() {
        let ret = lift_hex("c3");
        assert_eq!(ret.status, LiftStatus::Exact);
        assert!(matches!(
            ret.effects.as_slice(),
            [Effect::Return { stack_pop_bytes: 0 }]
        ));

        let ret_imm = lift_hex("c20c00");
        assert!(matches!(
            ret_imm.effects.as_slice(),
            [Effect::Return {
                stack_pop_bytes: 12
            }]
        ));

        let push = lift_hex("50");
        assert_eq!(push.status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination: Location::Memory { address, .. },
                ..
            },
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
        ] = push.effects.as_slice()
        else {
            panic!("unexpected push effects: {:?}", push.effects);
        };
        assert_eq!(slice.root, "sp");
        assert_eq!(address.displacement, -2);
        assert_eq!(address.address_bits, 16);
    }

    #[test]
    fn keeps_unmodeled_control_explicit() {
        // The entry stub of a Windows 3.x module: a far call whose target
        // is patched by a relocation record.
        assert_eq!(lift_hex("9affff0000").status, LiftStatus::Opaque);
        // A 66-prefix is not valid in 16-bit mode, DOS interrupts are not
        // modeled, and a far jump leaves the segment's window.
        for bytes in ["66b83412", "cd21", "ea34120000"] {
            assert_eq!(lift_hex(bytes).status, LiftStatus::Opaque, "{bytes}");
        }
    }

    #[test]
    fn the_returns_fix_the_convention_only_where_they_agree() {
        let call = |widths: &[Option<u8>]| {
            let mut returns = OwnReturns::default();
            for &width in widths {
                returns.add(0, width.map(|width| (width, 0)));
            }
            returns.call().map(|call| call.return_address_bytes)
        };
        assert_eq!(call(&[Some(2), Some(2)]), Some(2));
        assert_eq!(call(&[Some(4)]), Some(4));
        assert_eq!(call(&[]), None);
        assert_eq!(call(&[Some(2), Some(4), Some(2)]), None);
        assert_eq!(call(&[None, Some(4)]), None);
    }

    fn lift_at(address: u64, bytes: &str, transfer: Option<PeImportTransfer>) -> InstructionIr {
        lift_record(
            &InstructionRecord {
                address,
                size: (bytes.len() / 2) as u32,
                bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: transfer.map(Box::new),
                xbe_kernel_import: None,
            },
            0,
            false,
            &mut OwnReturns::default(),
        )
    }

    #[test]
    fn unmodeled_sixteen_bit_forms_stay_opaque() {
        for bytes in [
            "cb",             // retf
            "ca0400",         // retf 4
            "cf",             // iret
            "66b878563412",   // mov eax, imm32 (operand-size prefix)
            "678b03",         // mov ax, [ebx] (address-size prefix)
            "678b0578563412", // mov ax, [disp32]
            "a4",             // movsb
            "f3a4",           // rep movsb
            "f0ff07",         // lock inc word [bx]
            "ad",             // lodsw
            "cd21",           // int 21h
            "e3fe",           // jcxz
            "e2fe",           // loop
            "c41e3412",       // les bx, [0x1234]
            "ff1f",           // call far [bx]
            "ff2f",           // jmp far [bx]
            "f7e3",           // mul bx
            "d1c0",           // rol ax, 1
            "e460",           // in al, 0x60
            "fa",             // cli
            "c8040000",       // enter 4, 0
            "6650",           // push eax
            "66e800000100",   // call rel32
        ] {
            let lifted = lift_hex(bytes);
            assert_eq!(
                lifted.status,
                LiftStatus::Opaque,
                "{bytes}: {:?}",
                lifted.effects
            );
        }
    }

    #[test]
    fn byte_halves_and_segment_overrides_keep_their_place() {
        let l_b412 = lift_hex("b412");
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
        ] = l_b412.effects.as_slice()
        else {
            panic!("mov ah, 0x12");
        };
        assert_eq!(
            (slice.root.as_str(), slice.low_bit, slice.bits),
            ("ax", 8, 8)
        );
        let l_b012 = lift_hex("b012");
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
        ] = l_b012.effects.as_slice()
        else {
            panic!("mov al, 0x12");
        };
        assert_eq!(
            (slice.root.as_str(), slice.low_bit, slice.bits),
            ("ax", 0, 8)
        );
        // es: mov ax, [bx]
        let lifted = lift_hex("268b07");
        let [
            Effect::Write {
                value: Value::Read { location },
                ..
            },
        ] = lifted.effects.as_slice()
        else {
            panic!("{:?}", lifted.effects);
        };
        let Location::Memory { address, .. } = location.as_ref() else {
            panic!("{location:?}");
        };
        assert_eq!(address.segment.as_deref(), Some("es"));
        assert_eq!(address.linear_bits, Some(32));
        // ds: mov ax, [bp+2] keeps DS (BP's default is SS); plain [bp+2]
        // and ds: [bx] keep the default.
        for (bytes, segment) in [("3e8b4602", Some("ds")), ("8b4602", None), ("3e8b07", None)] {
            let lifted = lift_hex(bytes);
            let [
                Effect::Write {
                    value: Value::Read { location },
                    ..
                },
            ] = lifted.effects.as_slice()
            else {
                panic!("{bytes}: {:?}", lifted.effects);
            };
            let Location::Memory { address, .. } = location.as_ref() else {
                panic!("{location:?}");
            };
            assert_eq!(address.segment.as_deref(), segment, "{bytes}");
        }
        // mov ds, ax writes the segment register.
        let l_8ed8 = lift_hex("8ed8");
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
        ] = l_8ed8.effects.as_slice()
        else {
            panic!("mov ds, ax");
        };
        assert_eq!((slice.root.as_str(), slice.bits), ("ds", 16));
    }

    #[test]
    fn relocated_far_transfers_name_their_target() {
        use crate::ne::NeRelocation;
        let pointer = 0x1_0011;
        let import = NeRelocation::Import {
            library: "KERNEL".to_owned(),
            name: None,
            ordinal: Some(91),
        };
        let internal = NeRelocation::Internal { address: 0x2_0040 };
        let transfer =
            |target: &NeRelocation| crate::analysis::ne_relocation_transfer(pointer, target);
        // A far call to an import goes through the patched pointer.
        let call = lift_at(0x1_0010, "9affff0000", Some(transfer(&import)));
        assert_eq!(call.status, LiftStatus::Partial);
        let Some(Effect::Call {
            target:
                ControlTarget::Indirect {
                    value: Value::Read { location },
                },
        }) = call.effects.first()
        else {
            panic!("{:?}", call.effects);
        };
        let Location::Memory { address, bits: 32 } = location.as_ref() else {
            panic!("{location:?}");
        };
        assert_eq!(address.absolute, Some(pointer));
        // An internal far call and far jump go to the resolved address.
        let call = lift_at(0x1_0010, "9affff0000", Some(transfer(&internal)));
        assert!(matches!(
            call.effects.first(),
            Some(Effect::Call {
                target: ControlTarget::Direct { address: 0x2_0040 }
            })
        ));
        let jump = lift_at(0x1_0010, "eaffff0000", Some(transfer(&internal)));
        assert!(matches!(
            jump.effects.as_slice(),
            [Effect::Branch {
                target: ControlTarget::Direct { address: 0x2_0040 },
                condition: None
            }]
        ));
        // A record that names another place is not used.
        let wrong = lift_at(0x1_0020, "9affff0000", Some(transfer(&import)));
        assert_eq!(wrong.status, LiftStatus::Opaque);
    }

    /// The state after the instructions `code` run in turn under the frames
    /// profile, each one exact.
    fn run(code: &[&str]) -> Machine {
        let instructions = code
            .iter()
            .enumerate()
            .map(|(index, bytes)| {
                let mut instruction = lift_under(bytes, true);
                assert_eq!(instruction.status, LiftStatus::Exact, "{bytes}");
                instruction.address = 0x10000 + 0x10 * index as u64;
                instruction
            })
            .collect();
        let ir = FunctionIr {
            schema_version: crate::ir::IR_SCHEMA_VERSION,
            source_schema_version: 0,
            entry: 0x10000,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Verified,
            blocks: vec![IrBlock {
                start: 0x10000,
                successors: Vec::new(),
                instructions,
            }],
            exact_count: code.len(),
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
            x86_16_call: None,
            x86_16_opaque_calls: Default::default(),
        };
        run_ir(&ir, 7, 4).unwrap().machine
    }

    /// The value of the 16-bit register `name`.
    fn word(machine: &Machine, name: &'static str) -> u128 {
        machine.register(Roots { frames: true }.name(name)).unwrap()
    }

    #[test]
    fn a_far_load_reads_both_words_before_it_writes() {
        // mov word [0x100], 0x200; mov word [0x102], 0x3000; mov bx, 0x100;
        // les bx, [bx]
        let machine = run(&["c70600010002", "c70602010030", "bb0001", "c41f"]);
        assert_eq!(word(&machine, "bx"), 0x200);
        assert_eq!(word(&machine, "es"), 0x3000);
        // The same words through lds si, [0x100].
        let machine = run(&["c70600010002", "c70602010030", "c5360001"]);
        assert_eq!(word(&machine, "si"), 0x200);
        assert_eq!(word(&machine, "ds"), 0x3000);
        // The offset of the second word wraps: les ax, [0xfffe]
        let machine = run(&["c706feff3412", "c70600007856", "c406feff"]);
        assert_eq!(word(&machine, "ax"), 0x1234);
        assert_eq!(word(&machine, "es"), 0x5678);
    }

    #[test]
    fn a_multiply_fills_ax_and_dx_and_a_divide_reads_them() {
        let registers = |code: &[&str]| {
            let machine = run(code);
            (word(&machine, "ax"), word(&machine, "dx"))
        };
        // mov ax, 0x1234; mov bx, 0x100; mul bx
        assert_eq!(registers(&["b83412", "bb0001", "f7e3"]), (0x3400, 0x12));
        // mov ax, -2; mov bx, 3; imul bx
        assert_eq!(registers(&["b8feff", "bb0300", "f7eb"]), (0xfffa, 0xffff));
        // mov dx, 9; mov ax, 0x1210; mov bl, 0x10; mul bl: AL alone by BL
        assert_eq!(registers(&["ba0900", "b81012", "b310", "f6e3"]), (0x100, 9));
        // mov ax, 0x12ff; mov bl, 2; imul bl
        assert_eq!(registers(&["b8ff12", "b302", "f6eb"]).0, 0xfffe);
        // mov dx, 1; mov ax, 5; mov bx, 0x10; div bx
        assert_eq!(
            registers(&["ba0100", "b80500", "bb1000", "f7f3"]),
            (0x1000, 5)
        );
        // mov ax, -7; cwd; mov bx, 2; idiv bx: toward zero
        assert_eq!(
            registers(&["b8f9ff", "99", "bb0200", "f7fb"]),
            (0xfffd, 0xffff)
        );
        // mov ax, 0x107; mov bl, 0x10; div bl: quotient AL, remainder AH
        assert_eq!(registers(&["b80701", "b310", "f6f3"]).0, 0x0710);
        // mov ax, -7; mov bl, 2; idiv bl
        assert_eq!(registers(&["b8f9ff", "b302", "f6fb"]).0, 0xfffd);
        // mov word [0x100], 3; mov ax, 7; mul word [0x100]
        assert_eq!(registers(&["c70600010300", "b80700", "f7260001"]), (21, 0));
    }

    #[test]
    fn rotates_the_carry_flag_and_a_memory_exchange_move_the_bits() {
        let ax = |code: &[&str]| word(&run(code), "ax");
        // mov ax, 0x8001; rol ax, 1
        assert_eq!(ax(&["b80180", "d1c0"]), 0x0003);
        // mov ax, 0x8001; ror ax, 4
        assert_eq!(ax(&["b80180", "c1c804"]), 0x1800);
        // mov ax, 0x1281; mov cl, 9; rol al, cl: AL alone, by 9 mod 8
        assert_eq!(ax(&["b88112", "b109", "d2c0"]), 0x1203);
        // stc; mov ax, 0x8000; rcl ax, 1
        assert_eq!(ax(&["f9", "b80080", "d1d0"]), 0x0001);
        // clc; mov ax, 1; rcr ax, 1; rcr ax, 1: the bit returns on top
        assert_eq!(ax(&["f8", "b80100", "d1d8", "d1d8"]), 0x8000);
        // clc; cmc; mov ax, 0; adc ax, 0
        assert_eq!(ax(&["f8", "f5", "b80000", "83d000"]), 1);
        // mov word [0x100], 0x1111; mov ax, 0x2222; xchg [0x100], ax
        let machine = run(&["c70600011111", "b82222", "87060001"]);
        assert_eq!(word(&machine, "ax"), 0x1111);
        let machine = run(&["c70600011111", "b82222", "87060001", "8b1e0001"]);
        assert_eq!(word(&machine, "bx"), 0x2222);
    }

    #[test]
    fn a_loop_counts_cx_down_and_jcxz_tests_it() {
        let taken = |code: &str, cx: &str| {
            let record = lift_under(code, true);
            assert_eq!(record.status, LiftStatus::Exact);
            let Some(Effect::X86CountBranch {
                target, counter, ..
            }) = record.effects.last()
            else {
                panic!("{:?}", record.effects);
            };
            assert_eq!(counter.root, "x86_16_cx");
            let count = run(&[cx, code]);
            (*target, word(&count, "cx"))
        };
        // mov cx, 3; loop $+0x12
        assert_eq!(taken("e210", "b90300"), (0x10022, 2));
        // mov cx, 0; loope: the count wraps
        assert_eq!(taken("e110", "b90000").1, 0xffff);
        // jcxz leaves cx alone
        assert_eq!(taken("e310", "b90500").1, 5);
    }

    #[test]
    fn xlatb_loads_through_bx_and_al() {
        // mov word [0x102], 0xabcd; mov bx, 0x100; mov ax, 0x1203; xlatb
        let machine = run(&["c7060201cdab", "bb0001", "b80312", "d7"]);
        assert_eq!(word(&machine, "ax"), 0x12ab);
        // AL is not sign-extended: mov word [0x182], 0xabcd; al = 0x83.
        let machine = run(&["c7068201cdab", "bb0001", "b88312", "d7"]);
        assert_eq!(word(&machine, "ax"), 0x12ab);
    }

    #[test]
    fn a_table_lookup_takes_a_segment_override() {
        let lifted = lift_under("26d7", true);
        assert!(
            format!("{:?}", lifted.effects).contains("\"es\""),
            "{:?}",
            lifted.effects
        );
    }

    #[test]
    fn ports_and_the_interrupt_flag_are_bounded() {
        for (bytes, reason, registers) in [
            ("e461", "port 0x61 is read", 1),
            ("ee", "port dx is written", 0),
            ("fa", "interrupts are disabled", 0),
            ("fb", "interrupts are enabled", 0),
        ] {
            let lifted = lift_under(bytes, true);
            assert_eq!(lifted.status, LiftStatus::Partial, "{bytes}");
            let [
                Effect::BoundedOpaque {
                    reason: given,
                    registers: written,
                    ..
                },
            ] = lifted.effects.as_slice()
            else {
                panic!("{:?}", lifted.effects);
            };
            assert_eq!((given.as_str(), written.len()), (reason, registers));
            assert_eq!(lift_hex(bytes).status, LiftStatus::Opaque, "{bytes}");
        }
    }

    #[test]
    fn string_instructions_name_what_they_change() {
        for (bytes, reason, registers, memory) in [
            (
                "f3a5",
                "string instruction rep movsw copies ds:si to es:di",
                &["x86_16_si", "x86_16_di", "x86_16_cx"][..],
                true,
            ),
            (
                "aa",
                "string instruction stosb stores at es:di",
                &["x86_16_di"],
                true,
            ),
            (
                "26ac",
                "string instruction lodsb loads from es:si",
                &["x86_16_ax", "x86_16_si"],
                false,
            ),
            (
                "f2ae",
                "string instruction repne scasb compares with es:di",
                &["x86_16_di", "x86_16_cx"],
                false,
            ),
            (
                "a6",
                "string instruction cmpsb compares ds:si with es:di",
                &["x86_16_si", "x86_16_di"],
                false,
            ),
        ] {
            let lifted = lift_under(bytes, true);
            assert_eq!(lifted.status, LiftStatus::Partial, "{bytes}");
            let [
                Effect::BoundedOpaque {
                    reason: given,
                    registers: written,
                    memory: writes,
                    ..
                },
            ] = lifted.effects.as_slice()
            else {
                panic!("{:?}", lifted.effects);
            };
            assert_eq!((given.as_str(), *writes), (reason, memory));
            assert_eq!(written, registers);
            assert_eq!(lift_hex(bytes).status, LiftStatus::Opaque, "{bytes}");
        }
        // LODSB from the stack segment.
        assert_eq!(lift_under("36ac", true).status, LiftStatus::Opaque);
    }
}
