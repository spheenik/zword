//! What a software interrupt of 16-bit x86 is shown to take (profile bit
//! 89). What a handler reads is not known. For a DOS service whose number is
//! known at the site, these are its documented inputs; otherwise the
//! registers the function itself set since its entry and since the last call
//! or interrupt, on every path there.

use std::collections::HashMap;

use crate::ir::{
    BinaryOp, Effect, IrBlock, Location, RegisterSlice, Value, X86_16_ROOT_PREFIX,
    X86_16EffectKind, X86BitUpdate, X86Flag, X86StringOp,
};

/// The registers that can be shown, two bits each in a mask of set bytes.
const SHOWN: [&str; 9] = ["ax", "bx", "cx", "dx", "si", "di", "ds", "es", "bp"];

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

/// What is known where the walk is.
#[derive(Clone, Copy, PartialEq, Eq)]
struct State {
    /// The bytes of [`SHOWN`] set since the entry, a call or an interrupt.
    set: u32,
    /// The constant in AH.
    ah: Option<u8>,
    /// STD set DF.
    downwards: bool,
}

const ENTRY: State = State {
    set: 0,
    ah: None,
    downwards: false,
};

/// Fill in what each software interrupt of `blocks` reads, and whether an
/// STD of the function set the direction of each string instruction.
pub(super) fn mark_inputs(blocks: &mut [IrBlock], entry: u64) {
    let index: HashMap<u64, usize> = blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let Some(&first) = index.get(&entry) else {
        return;
    };
    let mut entered: Vec<Option<State>> = vec![None; blocks.len()];
    entered[first] = Some(ENTRY);
    let mut work = vec![first];
    while let Some(at) = work.pop() {
        let Some(mut state) = entered[at] else {
            continue;
        };
        for instruction in &blocks[at].instructions {
            for effect in &instruction.effects {
                step(&mut state, effect);
            }
        }
        for successor in &blocks[at].successors {
            let Some(&next) = index.get(successor) else {
                continue;
            };
            let joined = entered[next].map_or(state, |known| State {
                set: known.set & state.set,
                ah: known.ah.filter(|&ah| state.ah == Some(ah)),
                downwards: known.downwards && state.downwards,
            });
            if entered[next] != Some(joined) {
                entered[next] = Some(joined);
                work.push(next);
            }
        }
    }
    for (block, state) in blocks.iter_mut().zip(entered) {
        let Some(mut state) = state else {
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
                    let service = state
                        .ah
                        .filter(|_| number == 0x21)
                        .and_then(|ah| DOS_SERVICES.iter().find(|&&(service, ..)| service == ah));
                    x86_16.documented = service.is_some();
                    x86_16.reads = match service {
                        Some((_, _, inputs)) => std::iter::once("ah")
                            .chain(inputs.iter().copied())
                            .map(named)
                            .collect(),
                        None => set_registers(state.set, number),
                    };
                }
                step(&mut state, effect);
            }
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

/// The registers of `set`, each whole or by the half that is set. Only the
/// video services take `bp`.
fn set_registers(set: u32, number: u8) -> Vec<RegisterSlice> {
    SHOWN
        .iter()
        .enumerate()
        .filter(|&(_, &name)| name != "bp" || number == 0x10)
        .filter_map(|(index, name)| match set >> (2 * index) & 3 {
            0 => None,
            1 => Some(slice(name, 0, 8)),
            2 => Some(slice(name, 8, 8)),
            _ => Some(slice(name, 0, 16)),
        })
        .collect()
}

fn step(state: &mut State, effect: &Effect) {
    match effect {
        Effect::Call { .. } | Effect::AbiCall { .. } => *state = ENTRY,
        Effect::X86FlagUpdate {
            flag: X86Flag::Direction,
            update,
        } => state.downwards = *update == X86BitUpdate::Set,
        Effect::Write {
            destination: Location::Register { slice },
            value,
            ..
        } => write(state, slice, Some(value)),
        Effect::X86RotateCarry {
            destination: Location::Register { slice },
            ..
        }
        | Effect::X86BitCount {
            destination: slice, ..
        } => write(state, slice, None),
        Effect::X86LoadAh => write(state, &slice("ax", 8, 8), None),
        Effect::X86WideMultiply {
            bits, registers, ..
        }
        | Effect::X86Divide {
            bits, registers, ..
        } => {
            write(state, &whole(registers.accumulator()), None);
            if *bits != 8 {
                write(state, &whole(registers.data()), None);
            }
        }
        Effect::BoundedOpaque {
            registers,
            x86_16: Some(x86_16),
            ..
        } => match x86_16.kind {
            X86_16EffectKind::Interrupt { .. } => *state = ENTRY,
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
        // These write no register.
        Effect::Write { .. }
        | Effect::X86RotateCarry { .. }
        | Effect::Flags { .. }
        | Effect::X86FlagUpdate { .. }
        | Effect::Branch { .. }
        | Effect::DiscardLoad { .. } => {}
        // An instruction that is not modeled may have written AH.
        _ => state.ah = None,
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
    let Some(index) = into
        .root
        .strip_prefix(X86_16_ROOT_PREFIX)
        .and_then(|name| SHOWN.iter().position(|&shown| shown == name))
    else {
        return;
    };
    let bytes = match (into.low_bit, into.bits) {
        (0, 8) => 1,
        (8, 8) => 2,
        _ => 3,
    };
    state.set |= bytes << (2 * index);
    if index == 0 && bytes & 2 != 0 {
        let high = 8 - u32::from(into.low_bit);
        state.ah = value.and_then(constant).map(|value| (value >> high) as u8);
    }
}

/// The constant `value` is, also as XOR or SUB of a value with itself
/// clears.
fn constant(value: &Value) -> Option<u128> {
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
