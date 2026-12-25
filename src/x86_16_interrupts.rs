//! What a software interrupt of 16-bit x86 is shown to take (profile bit
//! 89). What a handler reads is not known. For a DOS service whose number is
//! known at the site, these are its documented inputs; otherwise the
//! registers the function itself set since its entry and since the last call
//! or interrupt, on every path there.

use std::collections::BTreeMap;

use iced_x86::{Instruction, Mnemonic, OpKind, Register};

use crate::ir::{
    BinaryOp, Effect, IrBlock, Location, RegisterSlice, Value, X86_16_ROOT_PREFIX,
    X86_16EffectKind, X86BitUpdate, X86Flag, X86StringOp,
};
use crate::x86_16_calls::register_bits;
use crate::x86_16_flow::{Block, Flow, fixpoint};

/// The registers that can be shown, two bits each in a mask of set bytes.
const SHOWN: [&str; 9] = ["ax", "bx", "cx", "dx", "si", "di", "ds", "es", "bp"];

/// The registers of [`SHOWN`] that calls and services hand back as they were,
/// one bit each: `si`, `di` and `bp`.
const HANDED_BACK: u16 = 1 << 4 | 1 << 5 | 1 << 8;

/// The services of INT 21h by their number in AH, with their documented
/// input registers. A service whose inputs depend on a subfunction is not
/// listed.
const DOS_SERVICES: [(u8, &str, &[&str]); 27] = [
    (0x02, "write a character", &["dl"]),
    (0x06, "direct console input or output", &["dl"]),
    (0x09, "write a string", &["ds", "dx"]),
    (0x0e, "select the default drive", &["dl"]),
    (0x19, "get the default drive", &[]),
    (0x1a, "set the disk transfer area", &["ds", "dx"]),
    (0x25, "set an interrupt vector", &["al", "ds", "dx"]),
    (0x2a, "get the date", &[]),
    (0x2c, "get the time", &[]),
    (0x35, "get an interrupt vector", &["al"]),
    (0x39, "create a directory", &["ds", "dx"]),
    (0x3a, "remove a directory", &["ds", "dx"]),
    (0x3b, "change the directory", &["ds", "dx"]),
    (0x3c, "create a file", &["cx", "ds", "dx"]),
    (0x3d, "open a file", &["al", "ds", "dx"]),
    (0x3e, "close a handle", &["bx"]),
    (0x3f, "read from a handle", &["bx", "cx", "ds", "dx"]),
    (0x40, "write to a handle", &["bx", "cx", "ds", "dx"]),
    (0x41, "delete a file", &["ds", "dx"]),
    (0x42, "move the file pointer", &["al", "bx", "cx", "dx"]),
    (0x47, "get the current directory", &["dl", "ds", "si"]),
    (0x48, "allocate memory", &["bx"]),
    (0x49, "free memory", &["es"]),
    (0x4a, "resize a memory block", &["bx", "es"]),
    (0x4c, "end the program", &["al"]),
    (0x4e, "find the first matching file", &["cx", "ds", "dx"]),
    (0x4f, "find the next matching file", &[]),
];

/// The documented input registers of service `ah` of INT 21h, when it is
/// listed. AH itself, the number, is read by every service.
pub(crate) fn dos_service_inputs(ah: u8) -> Option<&'static [&'static str]> {
    DOS_SERVICES
        .iter()
        .find(|&&(service, ..)| service == ah)
        .map(|&(_, _, inputs)| inputs)
}

/// The register a DOS service takes by `name`.
pub(crate) fn input_register(name: &str) -> Register {
    match name {
        "al" => Register::AL,
        "ax" => Register::AX,
        "bx" => Register::BX,
        "cx" => Register::CX,
        "dl" => Register::DL,
        "dh" => Register::DH,
        "dx" => Register::DX,
        "si" => Register::SI,
        "ds" => Register::DS,
        "es" => Register::ES,
        _ => Register::None,
    }
}

/// The inputs of DOS service `ah` as bits of
/// [`crate::x86_16_calls::register_bits`], when `ah` is known and listed.
pub(crate) fn dos_input_bits(ah: Option<u8>) -> Option<u16> {
    let inputs = dos_service_inputs(ah?)?;
    Some(
        inputs
            .iter()
            .fold(0, |bits, &name| bits | register_bits(input_register(name))),
    )
}

/// The constant AH holds behind `instruction`, which writes it.
pub(crate) fn ah_after(instruction: &Instruction) -> Option<u8> {
    match (instruction.mnemonic(), instruction.op0_register()) {
        (Mnemonic::Mov, Register::AH) if instruction.op1_kind() == OpKind::Immediate8 => {
            Some(instruction.immediate8())
        }
        (Mnemonic::Mov, Register::AX) if instruction.op1_kind() == OpKind::Immediate16 => {
            Some((instruction.immediate16() >> 8) as u8)
        }
        _ => None,
    }
}

/// What is known where the walk is.
#[derive(Clone, Copy, PartialEq, Eq)]
struct State {
    /// The bytes of [`SHOWN`] set since the entry, a call or an interrupt.
    set: u32,
    /// The constant in AH.
    ah: Option<u8>,
    /// STD set DF.
    downwards: bool,
    /// The registers of [`SHOWN`], one bit each, that may hold an address in
    /// the function's own frame.
    frames: u16,
}

const ENTRY: State = State {
    set: 0,
    ah: None,
    downwards: false,
    frames: 0,
};

/// Fill in what each software interrupt of `blocks` reads, and whether an
/// STD of the function set the direction of each string instruction.
/// `restored` has, by the instruction that pops them, the registers given back
/// what a push saved, each with that push: they are set as they were there.
pub(super) fn mark_inputs(
    blocks: &mut [IrBlock],
    entry: u64,
    restored: &BTreeMap<u64, Vec<(&str, u64)>>,
) {
    let walked: Vec<Block> = blocks
        .iter()
        .map(|block| Block {
            start: block.start,
            successors: &block.successors,
            addresses: block.instructions.iter().map(|at| at.address).collect(),
        })
        .collect();
    let found = fixpoint(&walked, entry, ENTRY, restored, |state, block, at| {
        for effect in &blocks[block].instructions[at].effects {
            step(state, effect);
        }
    });
    drop(walked);
    for (block, state) in blocks.iter_mut().zip(&found.entered) {
        let Some(mut state) = *state else {
            continue;
        };
        for instruction in &mut block.instructions {
            for effect in &mut instruction.effects {
                if let Effect::BoundedOpaque {
                    x86_16: Some(x86_16),
                    ..
                } = effect
                    && x86_16.reads_direction_flag
                {
                    x86_16.downwards = state.downwards;
                }
                if let Effect::BoundedOpaque {
                    x86_16: Some(x86_16),
                    ..
                } = effect
                    && let X86_16EffectKind::Interrupt { number } = x86_16.kind
                {
                    let inputs = state
                        .ah
                        .filter(|_| number == 0x21)
                        .and_then(dos_service_inputs);
                    x86_16.documented = inputs.is_some();
                    x86_16.reads = match inputs {
                        Some(inputs) => std::iter::once("ah")
                            .chain(inputs.iter().copied())
                            .map(named)
                            .collect(),
                        None => set_registers(&state, number),
                    };
                }
                step(&mut state, effect);
            }
            found.restore(&mut state, instruction.address);
        }
    }
}

/// `al`, `ah` or a whole register by its name.
fn named(name: &str) -> RegisterSlice {
    let (root, low_bit, bits) = match name {
        "al" => ("ax", 0, 8),
        "ah" => ("ax", 8, 8),
        "dl" => ("dx", 0, 8),
        whole => (whole, 0, 16),
    };
    slice(root, low_bit, bits)
}

fn slice(name: &str, low_bit: u8, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("{X86_16_ROOT_PREFIX}{name}").into(),
        low_bit,
        bits,
    }
}

/// The registers set in `state`, each whole or by the half that is set. Only
/// the video services take `bp`: those that write a string or load a font, and
/// where `ah` is not known, any handed something else than the frame.
fn set_registers(state: &State, number: u8) -> Vec<RegisterSlice> {
    let takes_frame = number == 0x10
        && state.ah.map_or(state.frames & frame_bit("bp") == 0, |ah| {
            matches!(ah, 0x10 | 0x11 | 0x13)
        });
    SHOWN
        .iter()
        .enumerate()
        .filter(|&(_, &name)| name != "bp" || takes_frame)
        .filter_map(|(index, name)| match state.set >> (2 * index) & 3 {
            0 => None,
            1 => Some(slice(name, 0, 8)),
            2 => Some(slice(name, 8, 8)),
            _ => Some(slice(name, 0, 16)),
        })
        .collect()
}

impl Flow for State {
    const UNREACHED: Self = Self {
        set: u32::MAX,
        ah: None,
        downwards: true,
        frames: 0,
    };

    fn join(self, other: Self) -> Self {
        Self {
            set: self.set & other.set,
            ah: self.ah.filter(|&ah| other.ah == Some(ah)),
            downwards: self.downwards && other.downwards,
            frames: self.frames | other.frames,
        }
    }

    fn restore(&mut self, root: &str, saved: Self) {
        let Some(index) = shown_index(root) else {
            return;
        };
        let bytes = 3 << (2 * index);
        self.set = self.set & !bytes | saved.set & bytes;
        self.frames = self.frames & !(1 << index) | saved.frames & 1 << index;
    }
}

fn shown_index(root: &str) -> Option<usize> {
    root.strip_prefix(X86_16_ROOT_PREFIX)
        .and_then(|name| SHOWN.iter().position(|&shown| shown == name))
}

/// The bit of [`State::frames`] of the register `name` of [`SHOWN`].
fn frame_bit(name: &str) -> u16 {
    SHOWN
        .iter()
        .position(|&shown| shown == name)
        .map_or(0, |index| 1 << index)
}

/// Whether `value` is computed from `sp`, or from a register that holds the
/// frame.
fn frame_address(value: &Value, frames: u16) -> bool {
    let stack = |slice: &RegisterSlice| {
        slice.root == crate::ir::X86_16_STACK_POINTER
            || shown_index(&slice.root).is_some_and(|index| frames & 1 << index != 0)
    };
    match value {
        Value::Read { location } => {
            matches!(location.as_ref(), Location::Register { slice } if stack(slice))
        }
        Value::Address { address, .. } => {
            address.base.as_ref().is_some_and(stack) || address.index.as_ref().is_some_and(stack)
        }
        Value::Binary { left, right, .. } => {
            frame_address(left, frames) || frame_address(right, frames)
        }
        _ => false,
    }
}

fn step(state: &mut State, effect: &Effect) {
    match effect {
        Effect::Call { .. } | Effect::AbiCall { .. } => forget(state),
        Effect::X86FlagUpdate {
            flag: X86Flag::Direction,
            update,
        } => state.downwards = *update == X86BitUpdate::Set,
        Effect::BoundedOpaque {
            registers,
            x86_16: Some(x86_16),
            ..
        } => match x86_16.kind {
            X86_16EffectKind::Interrupt { .. } => forget(state),
            // What a port or a load hands the function is its to pass on.
            X86_16EffectKind::Port
            | X86_16EffectKind::String {
                op: X86StringOp::Load,
                ..
            } => {
                if let Some(root) = registers.iter().find(|root| root.ends_with("ax")) {
                    let bits = if x86_16.keeps_ah { 8 } else { 16 };
                    write(
                        state,
                        &RegisterSlice {
                            root: root.as_str().into(),
                            low_bit: 0,
                            bits,
                        },
                        None,
                    );
                }
            }
            _ => {}
        },
        Effect::Write { .. }
        | Effect::X86RotateCarry { .. }
        | Effect::X86BitCount { .. }
        | Effect::X86WideMultiply { .. }
        | Effect::X86Divide { .. }
        | Effect::X86CountBranch { .. } => {
            for (slice, value) in register_writes(effect) {
                write(state, &slice, value);
            }
        }
        // These write no register.
        Effect::Flags { .. }
        | Effect::X86FlagUpdate { .. }
        | Effect::Branch { .. }
        | Effect::DiscardLoad { .. }
        | Effect::Return { .. }
        | Effect::Nop => {}
        // An instruction that is not modeled may have written any register
        // and the direction flag.
        _ => forget(state),
    }
}

/// Forget what was set. The registers of [`HANDED_BACK`] are taken to keep
/// what they hold.
fn forget(state: &mut State) {
    *state = State {
        frames: state.frames & HANDED_BACK,
        ..ENTRY
    };
}

/// The registers `effect` writes, each with what it writes where the effect
/// says so. A call and an instruction that is not modeled may write any, which
/// is not listed.
pub(super) fn register_writes(effect: &Effect) -> Vec<(RegisterSlice, Option<&Value>)> {
    match effect {
        Effect::Write {
            destination: Location::Register { slice },
            value,
            ..
        } => vec![(slice.clone(), Some(value))],
        Effect::X86RotateCarry {
            destination: Location::Register { slice },
            ..
        }
        | Effect::X86BitCount {
            destination: slice, ..
        } => vec![(slice.clone(), None)],
        Effect::X86CountBranch {
            counter,
            decrement: true,
            ..
        } => vec![(counter.clone(), None)],
        Effect::BoundedOpaque { registers, .. } => {
            registers.iter().map(|root| (whole(root), None)).collect()
        }
        Effect::X86WideMultiply {
            bits, registers, ..
        }
        | Effect::X86Divide {
            bits, registers, ..
        } => [registers.accumulator()]
            .into_iter()
            .chain((*bits != 8).then(|| registers.data()))
            .map(|root| (whole(root), None))
            .collect(),
        _ => Vec::new(),
    }
}

fn whole(root: &str) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits: 16,
    }
}

/// The function writes `value`, where it is known, to `into`.
fn write(state: &mut State, into: &RegisterSlice, value: Option<&Value>) {
    let Some(index) = shown_index(&into.root) else {
        return;
    };
    let bytes = match (into.low_bit, into.bits) {
        (0, 8) => 1,
        (8, 8) => 2,
        _ => 3,
    };
    state.set |= bytes << (2 * index);
    let held = value.is_some_and(|value| frame_address(value, state.frames));
    // A write of one half leaves what the other holds.
    if bytes == 3 {
        state.frames &= !(1 << index);
    }
    state.frames |= u16::from(held) << index;
    if index == 0 && bytes & 2 != 0 {
        let high = 8 - u32::from(into.low_bit);
        state.ah = value.and_then(constant).map(|value| (value >> high) as u8);
    }
}

/// The constant `value` is, also as XOR or SUB of a value with itself
/// clears.
pub(super) fn constant(value: &Value) -> Option<u128> {
    match value {
        Value::Constant { value, .. } => Some((*value).into()),
        Value::Binary {
            op: BinaryOp::Xor | BinaryOp::Subtract,
            left,
            right,
            ..
        } if left == right => Some(0),
        _ => None,
    }
}
