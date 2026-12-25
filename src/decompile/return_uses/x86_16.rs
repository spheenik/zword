//! The return-types layer for a DOS program's 16-bit x86 code (profile bit
//! 89): whether any caller reads what a function leaves in AX, or in DX.
//!
//! There is no unwind table and no function list, so everything rests on the
//! image's own bytes ([`Callers`]):
//!
//! - call sites: a near call (`e8`) at any offset of any segment, and a far
//!   call (`9a`) whose segment word the loader relocates; a far call of a
//!   relocated far jump in a data segment (an overlay manager's slot) is a
//!   site of the jump's target. A byte sequence that only looks like a call
//!   adds a site to check, never removes one;
//! - the function's address may be taken, and it gets no answer, when a
//!   relocated word and the word before it, or a relocated word and an offset
//!   loaded near it, form its address; when its offset is the operand of an
//!   instruction of its segment that loads an address or a constant; or, for
//!   a segment with an indirect near call or jump, is a word of a data
//!   segment or of a table a `cs:` operand of the segment names. The
//!   program's entry point is taken too;
//! - a read is certain when the instruction reads AL and no callee on the way
//!   may have written AX. Only such a read says that the result is AX; after
//!   any other one, of AH alone, of what a callee may have replaced, or by a
//!   push whose word is not shown to be read ([`X86_16FrameUse`]), as it may
//!   only save the register around other work, it is not known;
//! - every jump to the entry must be one of the function's own instructions;
//! - after each call site the instructions are followed until both halves of
//!   AX are written. A further call ends the walk only as far as its callee
//!   is known to write them: each callee is summarised by whether it may read
//!   AX before writing it and what of it it may return without writing
//!   ([`Summary`]), a least fixpoint over the call graph. A return with AX
//!   still live hands it on to the callers of the functions that hold the
//!   call site, at most [`MAX_HANDED_ON_DEPTH`] up;
//! - what cannot be followed (an indirect call or jump, a slot the program
//!   may rewrite, a software interrupt other than a listed DOS service, an
//!   undecodable byte, the bound) is not an answer.
//!
//! A result is in AX or DX:AX. A function no caller reads AX of is not called
//! unread either where it may change DX and some caller certainly reads that,
//! by the same walk. Where DX merely cannot be followed, the answer stays: a
//! caller that uses only the upper half behind such code is not seen.
//!
//! The functions that hold an address are those that reach it from an entry:
//! a call target, the program's entry, or an address that may be taken and
//! lies in no function with a call site.
//!
//! Code the program loads at run time from outside the image is not seen.

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register,
};

use super::{MAX_CALL_SITES, MAX_HANDED_ON_DEPTH, MAX_JUMPS, MAX_STEPS, UnreadResult};
use crate::analysis::{
    AnalysisProfile, AnalysisStatus, Block, FunctionGraph, Limits, analyze_function_with_profile,
};
use crate::image::Image;
use crate::ir::{
    X86_16FrameUse, direct_address, dos_input_bits, x86_16_ah_after, x86_16_frame_use,
};
use crate::mz::linear_address;
use crate::mz::{Relocation, loaded_word};
use crate::x86_16_calls::{register_bits, sets_unread};

/// The most mapped bytes one read gives.
const READ_CHUNK: usize = 4096;
/// Bytes of an instruction.
const WINDOW: usize = 15;
/// States of one callee's walk.
const MAX_SUMMARY_STEPS: usize = 4096;
/// How far around a relocated segment word the offset that belongs to it is
/// looked for.
const PAIR_SPAN: u64 = 16;
/// Bounds of the traversal that says what a function holds.
const HOLDER_LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};

/// How far below its displacement a table may start, for an operand whose
/// register is biased, and how many bytes from there are taken for it.
const TABLE_BIAS: u16 = 4;
const TABLE_SPAN: u16 = 512;

/// The most bytes the functions of one segment hold, counted once for each
/// function that holds them.
const MAX_HELD: usize = 1 << 20;
/// The most callees a summary may reach and still be known.
const MAX_SUMMARY_CALLEES: usize = 4096;
/// The most functions asked about to answer one question.
const MAX_QUESTIONS: usize = 256;

/// What the callers of one function do with AX.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResultUse {
    /// No caller reads it.
    Unread(UnreadResult),
    /// The instruction at `at` reads what the call at `site` returned, or
    /// what a function holding `site` handed on.
    Read { site: u64, at: u64 },
    /// Not known, with why.
    Unknown(Reason),
    /// No caller reads AX, but one reads the DX the function may have set.
    Upper,
}

/// The bytes of which a read makes the whole register the value read.
fn certain_bits() -> u16 {
    register_bits(Register::AL) | register_bits(Register::DL) | register_bits(Register::DH)
}

/// Why what callers do with a result is not known. Where exposed code gives
/// several reasons, the first of them here is the one kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Reason {
    /// The address of the function or of a slot of it may be taken.
    AddressTaken,
    /// Code that takes an address jumps or calls into a holder.
    JumpedInto,
    /// A caller reads what need not be the result.
    MayRead,
    NoReturn,
    NoCallSite,
    CallSites,
    /// It is handed on through too many callers.
    Depth,
    /// Too much code is reached to look at.
    Bound,
    Undecodable,
    Interrupt,
    UnresolvedJump,
    UnresolvedCall,
    /// A callee cannot be followed.
    Callee,
    IndirectJump,
    IndirectCall,
    CannotFollow,
    /// Some of the callers of a holder read it and some do not.
    SharedCode,
    /// The function that falls into it reads it.
    FlowedInto,
    SiteInNoFunction,
    /// A holder does not reach every return the walk did.
    Partial,
    /// A holder has a return `sp` is not proven to be back at.
    Unbalanced,
}

impl Reason {
    /// What the note on an unknown return value says.
    pub fn note(self) -> &'static str {
        match self {
            Self::AddressTaken => "its address is taken",
            Self::MayRead => "what a caller reads after the call may not be its result",
            Self::NoReturn => "it does not return",
            Self::NoCallSite => "no caller is found",
            Self::CallSites => "it has too many call sites",
            Self::Depth => "it is handed on through too many callers",
            Self::Bound => "it is reached through too much code to follow",
            Self::JumpedInto | Self::SharedCode | Self::FlowedInto | Self::SiteInNoFunction => {
                "it is reached from code that cannot be followed"
            }
            _ => "a caller goes on into code that cannot be followed",
        }
    }
}

/// A live bit of no register, which no instruction writes: the walk carries
/// it to every return it can reach, so a summary of it survives exactly
/// where the function may return.
const ENTERED: u16 = 0x8000;

/// What a callee does with the live part of AX it is entered with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Summary {
    /// Where it certainly reads it, the lowest such address.
    reads: Option<u64>,
    /// Where it may read it, certainly or not.
    may_reads: Option<u64>,
    /// Some path of it cannot be followed.
    unknown: bool,
    /// What it may return without having written.
    survives: u16,
    /// What some path of it may write.
    writes: u16,
}

/// A summarised callee.
#[derive(Debug)]
struct Summarised {
    /// The least fixpoint, without the bound on what it reaches.
    summary: Summary,
    /// The callees the walk of it asks at that fixpoint.
    callees: Vec<(u64, u16)>,
    /// Whether it reaches more than the bound allows, once looked at.
    over: Option<bool>,
}

/// What the walk from one address found.
#[derive(Debug, Default)]
struct Found {
    /// The lowest address of a certain read.
    read: Option<u64>,
    /// The lowest address of a read, certain or not.
    may_read: Option<u64>,
    unknown: Option<Reason>,
    /// The returns reached with a live part, that part, and whether no callee
    /// may have written it on the way.
    returns: Vec<(u64, u16, bool)>,
    /// The parts some path may write.
    writes: u16,
}

#[derive(Debug)]
struct Segment {
    address: u64,
    executable: bool,
    bytes: Vec<u8>,
}

impl Segment {
    /// The address of offset 0 of the segment.
    fn base(&self) -> u64 {
        self.address & !0xffff
    }
}

/// What becomes of the word a push takes.
#[derive(Debug, Default)]
struct Pushed {
    /// The pops that give it back to its register.
    pops: Vec<u64>,
    /// It is read other than by those.
    read: bool,
}

/// The instructions functions of one segment reach.
#[derive(Debug, Default)]
struct Holders {
    /// Past [`MAX_HELD`] nothing is said of the segment's code.
    full: bool,
    /// By the address of every byte of one, the entries that reach it.
    entries: HashMap<u64, Vec<u64>>,
    /// By the address of an instruction of one, the entries that have it.
    starts: HashMap<u64, Vec<u64>>,
    /// The entries of those that are not followed whole.
    partial: HashSet<u64>,
    /// The instructions a function, by its entry, reaches from an address
    /// inside it that code it does not hold may go to: one that may be taken
    /// and is no label of its own switches, or one jumped to from another
    /// segment; each with which.
    exposed: HashMap<(u64, u64), Reason>,
}

/// Whether an indirect near call or jump may start at `at`: `call r/m16`,
/// `jmp r/m16`, or a pushed register or memory word that the `ret` right
/// behind it goes to.
fn dispatches(bytes: &[u8], at: usize) -> bool {
    let reg = || bytes.get(at + 1).map(|modrm| modrm >> 3 & 7);
    let returns = |at: usize| matches!(bytes.get(at), Some(0xc2 | 0xc3));
    match bytes[at] {
        0x50..=0x57 => returns(at + 1),
        0xff => match reg() {
            Some(2 | 4) => true,
            Some(6) => decode(&bytes[at..], 0).is_some_and(|push| returns(at + push.len())),
            _ => false,
        },
        _ => false,
    }
}

/// The offsets of the segment's bytes that its `cs:` operands may take for
/// entries of a table: the words from a little before each displacement on,
/// where one that is no offset there is passed over; and for a near call or
/// jump through the operand, the words from the table it names on, while each
/// is an offset, or without a two-byte displacement, any word of the segment.
fn cs_tables(segment: &Segment) -> Vec<u16> {
    let bytes = &segment.bytes;
    let first = (segment.address - segment.base()) as usize;
    let index = |offset: u16| {
        usize::from(offset)
            .checked_sub(first)
            .filter(|&at| at < bytes.len())
    };
    let entry = |at: usize| word_at(bytes, at).filter(|&word| index(word).is_some());
    let mut words = Vec::new();
    let mut covered = vec![false; bytes.len()];
    let mut any_word = false;
    for at in 0..bytes.len() {
        if bytes[at] != 0x2e {
            continue;
        }
        let Some(instruction) = decode(&bytes[at..], 0) else {
            continue;
        };
        if instruction.segment_prefix() != Register::CS
            || !instruction.op_kinds().any(|kind| kind == OpKind::Memory)
        {
            continue;
        }
        let size = instruction.memory_displ_size();
        let table = instruction.memory_displacement64() as u16;
        if size != 0 {
            let start = table.wrapping_sub(TABLE_BIAS);
            for offset in (0..TABLE_SPAN).map(|at| start.wrapping_add(at)) {
                if let Some(at) = index(offset) {
                    covered[at] = true;
                }
            }
        }
        if !(instruction.is_call_near_indirect() || instruction.is_jmp_near_indirect()) {
            continue;
        }
        if size == 2 {
            let start = index(table).unwrap_or(bytes.len());
            words.extend((start..bytes.len()).step_by(2).map_while(entry));
        } else {
            // Only the register says where the table is.
            any_word = true;
        }
    }
    words.extend(
        (0..bytes.len())
            .filter(|&at| any_word || covered[at])
            .filter_map(entry),
    );
    words
}

/// The labels of the switches of `graph`, which are its own.
fn switch_labels(graph: &FunctionGraph) -> HashSet<u64> {
    graph
        .blocks
        .iter()
        .filter(|block| {
            block
                .instructions
                .last()
                .is_some_and(|last| last.flow == "indirect_branch")
        })
        .flat_map(|block| block.successors.iter().copied())
        .collect()
}

/// Values computed once each and shared between questions. No lock that a
/// question for another key waits on is held while one is computed.
#[derive(Debug)]
struct Memo<K, V>(Mutex<HashMap<K, Arc<OnceLock<Arc<V>>>>>);

impl<K, V> Default for Memo<K, V> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<K: Eq + Hash, V> Memo<K, V> {
    fn get(&self, key: K, compute: impl FnOnce() -> V) -> Arc<V> {
        let cell = self
            .0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .entry(key)
            .or_default()
            .clone();
        cell.get_or_init(|| Arc::new(compute())).clone()
    }
}

/// The calls, jumps and possible address references of one DOS program.
#[derive(Debug, Default)]
pub struct Callers {
    segments: Vec<Segment>,
    entry: u64,
    /// The addresses of the calls of each target.
    calls: HashMap<u64, Vec<u64>>,
    /// The addresses of the jumps to each target.
    jumps: HashMap<u64, Vec<u64>>,
    /// The called slots in data segments that jump to each target.
    slots: HashMap<u64, Vec<u64>>,
    taken: HashSet<u64>,
    /// The words of the data segments.
    data_words: HashSet<u16>,
    /// The bases of the segments that may have an indirect near call or jump.
    indirect: HashSet<u64>,
    /// The fixpoint values of the callees asked so far.
    summaries: Mutex<HashMap<(u64, u16), Summarised>>,
    holders: Memo<u64, Holders>,
    /// The frames of the functions asked so far.
    frames: Memo<u64, X86_16FrameUse>,
    /// The walks behind call sites. One depends on nothing but the program,
    /// so questions share them.
    after_sites: Memo<(u64, u16), Found>,
    /// [`MAX_SUMMARY_CALLEES`], but for tests.
    summary_cap: usize,
}

fn decode(bytes: &[u8], address: u64) -> Option<Instruction> {
    let bytes = &bytes[..bytes.len().min(WINDOW)];
    let instruction = Decoder::with_ip(16, bytes, address, DecoderOptions::NONE).decode();
    (!instruction.is_invalid()).then_some(instruction)
}

fn word_at(bytes: &[u8], at: usize) -> Option<u16> {
    let word = bytes.get(at..at + 2)?;
    Some(u16::from_le_bytes([word[0], word[1]]))
}

/// The functions asked about for one question: those whose callers are being
/// asked, and how many were.
#[derive(Default)]
struct Question {
    asking: Vec<u64>,
    asked: usize,
}

impl Callers {
    /// The index of a DOS program; `None` for any other image, or when its
    /// bytes or relocations cannot all be read.
    pub(crate) fn build(image: &Image) -> Option<Self> {
        let relocations = image.dos_relocations()?;
        let mut index = Self {
            entry: image.info.entry?,
            summary_cap: MAX_SUMMARY_CALLEES,
            ..Self::default()
        };
        for segment in &image.info.segments {
            let length = usize::try_from(segment.file_size).ok()?;
            let mut bytes = Vec::with_capacity(length);
            while bytes.len() < length {
                let at = segment.address + bytes.len() as u64;
                let read = image
                    .read_mapped_bytes(at, (length - bytes.len()).min(READ_CHUNK))
                    .ok()?;
                if read.bytes.is_empty() {
                    return None;
                }
                bytes.extend(read.bytes);
            }
            index.segments.push(Segment {
                address: segment.address,
                executable: segment.executable,
                bytes,
            });
        }
        index
            .segments
            .sort_unstable_by_key(|segment| segment.address);
        index.scan();
        index.scan_relocated(&relocations);
        index.taken.insert(index.entry);
        index.key_by_stored_addresses();
        for sites in [&mut index.calls, &mut index.jumps, &mut index.slots] {
            for list in sites.values_mut() {
                list.sort_unstable();
                list.dedup();
            }
        }
        Some(index)
    }

    /// Near calls and jumps, loaded offsets and data words.
    fn scan(&mut self) {
        for segment in &self.segments {
            let base = segment.base();
            let bytes = &segment.bytes;
            // Only where something dispatches does a table matter.
            if segment.executable && (0..bytes.len()).any(|at| dispatches(bytes, at)) {
                self.indirect.insert(base);
                self.taken.extend(
                    cs_tables(segment)
                        .into_iter()
                        .map(|word| base | u64::from(word)),
                );
            }
            for at in 0..bytes.len() {
                let address = segment.address + at as u64;
                if let Some(offset) = loaded_word(bytes, at).map(|(_, word)| word) {
                    self.taken.insert(base | u64::from(offset));
                }
                if !segment.executable
                    && let Some(word) = word_at(bytes, at)
                {
                    self.data_words.insert(word);
                }
                let branch = match bytes[at] {
                    0x70..=0x7f | 0xe0..=0xe3 | 0xe8 | 0xe9 | 0xeb => true,
                    0x0f => matches!(bytes.get(at + 1), Some(0x80..=0x8f)),
                    _ => false,
                };
                if !branch {
                    continue;
                }
                let Some(instruction) = decode(&bytes[at..], address) else {
                    continue;
                };
                let target = direct_address(address, &instruction);
                let sites = if instruction.flow_control() == FlowControl::Call {
                    &mut self.calls
                } else {
                    &mut self.jumps
                };
                sites.entry(target).or_default().push(address);
            }
        }
    }

    /// Far calls and jumps, and the far pointers the relocated words are of.
    fn scan_relocated(&mut self, relocations: &[Relocation]) {
        let far = |paragraph: u16, offset: u16| (u64::from(paragraph) << 16) | u64::from(offset);
        let mut slot_jumps = Vec::new();
        for &relocation in relocations {
            match relocation {
                Relocation::Call {
                    at,
                    paragraph,
                    offset,
                    code,
                } => {
                    let target = far(paragraph, offset);
                    self.calls.entry(target).or_default().push(at);
                    // In a data segment the opcode may be a coincidence.
                    if !code {
                        self.taken.insert(target);
                    }
                }
                Relocation::Jump {
                    at,
                    paragraph,
                    offset,
                } => self
                    .jumps
                    .entry(far(paragraph, offset))
                    .or_default()
                    .push(at),
                Relocation::Slot {
                    at,
                    paragraph,
                    offset,
                } => slot_jumps.push((far(paragraph, offset), at)),
                Relocation::Pointer {
                    at,
                    paragraph,
                    before,
                } => {
                    let mut pointers = Vec::from_iter(before);
                    if let Some((segment, at)) = self.locate(at) {
                        let start = at.saturating_sub(PAIR_SPAN as usize);
                        let end = at + PAIR_SPAN as usize - 2;
                        pointers.extend((start..end).filter_map(|from| {
                            loaded_word(&segment.bytes, from).map(|(_, word)| word)
                        }));
                    }
                    self.taken
                        .extend(pointers.into_iter().map(|offset| far(paragraph, offset)));
                }
            }
        }
        self.key_by_stored_addresses();
        // A slot the program calls stands for its target; a far jump in data
        // that nothing calls is taken for a jump. Two segments may hold one
        // slot, and it is called under either.
        let called: HashSet<u64> = slot_jumps
            .iter()
            .filter(|(_, slot)| self.calls.contains_key(slot))
            .map(|&(_, slot)| linear_address(slot))
            .collect();
        for (target, slot) in slot_jumps {
            if self.calls.contains_key(&slot) {
                self.slots.entry(target).or_default().push(slot);
            } else if !called.contains(&linear_address(slot)) {
                self.jumps.entry(target).or_default().push(slot);
            }
        }
    }

    /// Where the code at `target` is stored: in every segment that holds its
    /// linear address, as two windows share the bytes around a base. There is
    /// always one.
    fn stored(&self, target: u64) -> Vec<u64> {
        let linear = linear_address(target);
        let mut found: Vec<u64> = self
            .segments
            .iter()
            .filter_map(|segment| {
                let at = linear.checked_sub(linear_address(segment.address))?;
                (at < segment.bytes.len() as u64).then(|| segment.address + at)
            })
            .collect();
        if found.is_empty() {
            found.push(target);
        }
        found
    }

    /// Keys every target by where it is stored (see [`Callers::stored`]).
    fn key_by_stored_addresses(&mut self) {
        let keyed = |index: &Self, targets: HashMap<u64, Vec<u64>>| {
            let mut keyed: HashMap<u64, Vec<u64>> = HashMap::new();
            for (target, sites) in targets {
                for target in index.stored(target) {
                    keyed.entry(target).or_default().extend(&sites);
                }
            }
            keyed
        };
        let targets = std::mem::take(&mut self.calls);
        self.calls = keyed(self, targets);
        let targets = std::mem::take(&mut self.jumps);
        self.jumps = keyed(self, targets);
        let targets = std::mem::take(&mut self.slots);
        self.slots = keyed(self, targets);
        let taken = std::mem::take(&mut self.taken);
        self.taken = taken
            .into_iter()
            .flat_map(|target| self.stored(target))
            .collect();
    }

    /// The segment whose window holds `address`, and the index of its byte.
    fn locate(&self, address: u64) -> Option<(&Segment, usize)> {
        let next = self
            .segments
            .partition_point(|segment| segment.address <= address);
        let segment = &self.segments[next.checked_sub(1)?];
        let at = usize::try_from(address - segment.address).ok()?;
        (at < segment.bytes.len()).then_some((segment, at))
    }

    fn instruction(&self, address: u64) -> Option<(&Segment, Instruction)> {
        let (segment, at) = self.locate(address)?;
        Some((segment, decode(&segment.bytes[at..], address)?))
    }

    /// Follows the code from `start` while part of `live` is unwritten,
    /// asking `summary` about each callee. With `certain` unset no read is
    /// taken for certain, and none ends a path: what may be written and what
    /// survives then do not rest on what a callee may still turn out to do.
    fn walk(
        &self,
        image: &Image,
        start: u64,
        live: u16,
        bound: usize,
        certain: bool,
        summary: &mut dyn FnMut((u64, u16)) -> Summary,
    ) -> Found {
        let mut found = Found::default();
        let mut info = InstructionInfoFactory::new();
        let mut seen = HashSet::new();
        // The address, what is live, the constant in AH, whether an interrupt
        // has run, after which AX may hold its answer, and whether what is
        // live is certainly what it was at `start`.
        // Last, the push whose word every path from there gives back: what
        // is written below it is not left written.
        let mut work = vec![(start, live, None::<u8>, false, certain, None::<u64>)];
        // Such pushes, each with what it saves and the pops that restore it.
        let mut saves = HashMap::<u64, (u16, Vec<u64>)>::new();
        while let Some(state) = work.pop() {
            let (address, mut live, mut ah, after_interrupt, mut certain, under) = state;
            if live == 0 || !seen.insert(state) {
                continue;
            }
            let (saved, restoring) = under
                .and_then(|push| saves.get(&push))
                .map_or((0, false), |(bits, pops)| (*bits, pops.contains(&address)));
            // What is behind it goes on from the push, with all that was live.
            if restoring {
                continue;
            }
            if seen.len() > bound {
                found.unknown = Some(Reason::Bound);
                break;
            }
            let Some((_, instruction)) = self.instruction(address) else {
                found.unknown = Some(Reason::Undecodable);
                continue;
            };
            let next = (address & !0xffff) | (address + instruction.len() as u64) & 0xffff;
            let sets = sets_unread(&instruction);
            // A push of what is live only saves it, unless the word it takes
            // is shown to be read; `pusha` does not say which word holds what,
            // and an exchange of registers only moves it.
            let pushed = (instruction.mnemonic() == Mnemonic::Push
                && register_bits(instruction.op0_register()) & live != 0)
                .then(|| self.pushed(image, address));
            let exchange = instruction.mnemonic() == Mnemonic::Xchg
                && instruction.op0_kind() == OpKind::Register
                && instruction.op1_kind() == OpKind::Register;
            let need_not_read = exchange
                || matches!(instruction.mnemonic(), Mnemonic::Pusha | Mnemonic::Pushad)
                || pushed.as_ref().is_some_and(|pushed| !pushed.read);
            for &pop in pushed.iter().flat_map(|pushed| &pushed.pops) {
                if let Some((_, popped)) = self.instruction(pop) {
                    let behind = (pop & !0xffff) | (pop + popped.len() as u64) & 0xffff;
                    work.push((behind, live, None, after_interrupt, certain, under));
                }
            }
            let mut below = under;
            if let Some(pushed) = pushed.filter(|pushed| {
                under.is_none() && !pushed.pops.is_empty() && self.restored(address, &pushed.pops)
            }) {
                let bits = register_bits(instruction.op0_register()) & live;
                saves.insert(address, (bits, pushed.pops));
                below = Some(address);
            }
            let mut read = 0;
            let mut written = 0;
            let mut may_write = 0;
            let mut ah_written = false;
            for used in info.info(&instruction).used_registers() {
                let bits = register_bits(used.register());
                let access = used.access();
                if !sets
                    && bits & live != 0
                    && matches!(
                        access,
                        OpAccess::Read
                            | OpAccess::CondRead
                            | OpAccess::ReadWrite
                            | OpAccess::ReadCondWrite
                    )
                {
                    read |= bits & live;
                }
                if matches!(access, OpAccess::Write | OpAccess::ReadWrite) {
                    written |= bits;
                }
                if !matches!(
                    access,
                    OpAccess::None | OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess
                ) {
                    may_write |= bits;
                }
                ah_written |= register_bits(Register::AH) & bits != 0
                    && !matches!(access, OpAccess::Read | OpAccess::CondRead);
            }
            let read_at = |at: u64, certain: bool, after_interrupt: bool, found: &mut Found| {
                // Past an interrupt the read may be of its answer.
                if after_interrupt {
                    found.unknown = Some(Reason::Interrupt);
                    return;
                }
                let lowest = |known: Option<u64>| Some(known.map_or(at, |known| known.min(at)));
                found.may_read = lowest(found.may_read);
                if certain {
                    found.read = lowest(found.read);
                }
            };
            if read != 0 {
                // A saved register is read only if it is read after all.
                let sure = certain && !need_not_read && read & certain_bits() != 0;
                read_at(address, sure, after_interrupt, &mut found);
                if after_interrupt {
                    // What it writes from here on is not seen.
                    found.writes |= live & !saved;
                }
                // Behind what need not read the result it still may be read.
                if sure || after_interrupt {
                    continue;
                }
            }
            found.writes |= may_write & live & !saved;
            live &= !written;
            if ah_written {
                ah = x86_16_ah_after(&instruction);
            }
            let far = || image.dos_far_target(address);
            match instruction.flow_control() {
                FlowControl::Next => work.push((next, live, ah, after_interrupt, certain, below)),
                FlowControl::ConditionalBranch => {
                    let target = direct_address(address, &instruction);
                    work.push((target, live, ah, after_interrupt, certain, below));
                    work.push((next, live, ah, after_interrupt, certain, below));
                }
                FlowControl::UnconditionalBranch => {
                    let target = match instruction.op0_kind() {
                        OpKind::FarBranch16 => far(),
                        _ => Some(direct_address(address, &instruction)),
                    };
                    match target {
                        Some(target) => {
                            work.push((target, live, ah, after_interrupt, certain, below));
                        }
                        None => found.unknown = Some(Reason::UnresolvedJump),
                    }
                }
                FlowControl::Call if live != 0 => {
                    let target = match instruction.op0_kind() {
                        OpKind::FarBranch16 => far(),
                        _ => Some(direct_address(address, &instruction)),
                    };
                    // A slot in a data segment may be rewritten.
                    let Some(target) = target.filter(|&target| {
                        target != next
                            && self
                                .locate(target)
                                .is_some_and(|(segment, _)| segment.executable)
                    }) else {
                        found.unknown = Some(Reason::UnresolvedCall);
                        continue;
                    };
                    let callee = summary((target, live));
                    if let Some(at) = callee.may_reads {
                        read_at(at, false, after_interrupt, &mut found);
                    }
                    if let Some(at) = callee.reads {
                        read_at(at, certain, after_interrupt, &mut found);
                    }
                    if callee.unknown {
                        found.unknown = Some(Reason::Callee);
                    }
                    found.writes |= callee.writes & live & !saved;
                    // Behind a callee that may read or write it, what is
                    // live need not be what it was.
                    certain &=
                        callee.may_reads.is_none() && !callee.unknown && callee.writes & live == 0;
                    // What the callee set in AH is not known.
                    work.push((next, callee.survives, None, after_interrupt, certain, below));
                }
                FlowControl::Return if instruction.mnemonic() != Mnemonic::Iret => {
                    if live == 0 {
                    } else if after_interrupt {
                        // AX may be the interrupt's answer, which is what is
                        // returned.
                        found.unknown = Some(Reason::Interrupt);
                    } else {
                        found.returns.push((address, live, certain));
                    }
                }
                FlowControl::Interrupt
                    if instruction.mnemonic() == Mnemonic::Int
                        && instruction.immediate8() == 0x21 =>
                {
                    if live == 0 {
                        continue;
                    }
                    // The number is in AH: a live AH is read as the number.
                    if live & register_bits(Register::AH) != 0 {
                        read_at(address, false, after_interrupt, &mut found);
                        found.writes |= live & !saved;
                        continue;
                    }
                    let Some(taken) = dos_input_bits(ah) else {
                        found.unknown = Some(Reason::Interrupt);
                        continue;
                    };
                    if taken & live != 0 {
                        read_at(address, certain, after_interrupt, &mut found);
                        found.writes |= live & !saved;
                    } else if ah != Some(0x4c) {
                        work.push((next, live, None, true, certain, below));
                    }
                }
                // What an instruction before wrote is not read further.
                _ if live == 0 => {}
                FlowControl::Interrupt => found.unknown = Some(Reason::Interrupt),
                FlowControl::IndirectBranch => found.unknown = Some(Reason::IndirectJump),
                FlowControl::IndirectCall => found.unknown = Some(Reason::IndirectCall),
                _ => found.unknown = Some(Reason::CannotFollow),
            }
        }
        found
    }

    fn summaries(&self) -> MutexGuard<'_, HashMap<(u64, u16), Summarised>> {
        self.summaries
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    /// The summary of the callee at `key`. One that reaches more than
    /// [`MAX_SUMMARY_CALLEES`] callees, itself among them, is unknown: that
    /// is a property of the program, whatever was asked before.
    fn summary(&self, image: &Image, key: (u64, u16)) -> Summary {
        if !self.summaries().contains_key(&key) {
            self.summarise(image, key);
        }
        let mut known = self.summaries();
        let over = known[&key].over.unwrap_or_else(|| {
            let mut reached = HashSet::from([key]);
            let mut work = vec![key];
            while reached.len() <= self.summary_cap
                && let Some(next) = work.pop()
            {
                let callees = known[&next].callees.iter().copied();
                work.extend(callees.filter(|&callee| reached.insert(callee)));
            }
            reached.len() > self.summary_cap
        });
        let summarised = known.get_mut(&key).expect("summarised above");
        summarised.over = Some(over);
        if over {
            Summary {
                unknown: true,
                survives: key.1,
                ..Summary::default()
            }
        } else {
            summarised.summary
        }
    }

    /// Summarises `key` and every callee it reaches that is not yet: the
    /// least fixpoint over them, so that a cycle of calls is judged whole.
    fn summarise(&self, image: &Image, key: (u64, u16)) {
        let known = |key| self.summaries().get(&key).map(|known| known.summary);
        let mut open = HashMap::from([(key, Summary::default())]);
        // The callees each walk last asked, and those that asked for each.
        let mut asks: HashMap<(u64, u16), Vec<(u64, u16)>> = HashMap::new();
        let mut callers: HashMap<(u64, u16), BTreeSet<(u64, u16)>> = HashMap::new();
        // First what each callee may do, then what it certainly reads: a read
        // is certain only where no callee may write, so what they write has
        // to be settled before.
        for certain in [false, true] {
            let mut queued: HashSet<(u64, u16)> = open.keys().copied().collect();
            let mut queue: VecDeque<(u64, u16)> = queued.iter().copied().collect();
            queue.make_contiguous().sort_unstable();
            while let Some(next) = queue.pop_front() {
                queued.remove(&next);
                let mut asked = Vec::new();
                // Those with no summary when the walk asked: another
                // question may settle one meanwhile.
                let mut new_callees = Vec::new();
                // One that is open stays so, though another question may
                // have settled it meanwhile: only its change here asks its
                // callers again.
                let found = self.walk(
                    image,
                    next.0,
                    next.1,
                    MAX_SUMMARY_STEPS,
                    certain,
                    &mut |callee| {
                        asked.push(callee);
                        let summary = open.get(&callee).copied().or_else(|| known(callee));
                        summary.unwrap_or_else(|| {
                            new_callees.push(callee);
                            Summary::default()
                        })
                    },
                );
                asked.sort_unstable();
                asked.dedup();
                for &callee in &asked {
                    callers.entry(callee).or_default().insert(next);
                }
                asks.insert(next, asked);
                for callee in new_callees {
                    if let Entry::Vacant(new) = open.entry(callee) {
                        new.insert(Summary::default());
                        queued.insert(callee);
                        queue.push_back(callee);
                    }
                }
                let old = open[&next];
                let new = if certain {
                    Summary {
                        reads: found.read.into_iter().chain(old.reads).min(),
                        ..old
                    }
                } else {
                    Summary {
                        reads: None,
                        may_reads: found.may_read.into_iter().chain(old.may_reads).min(),
                        // A return that carries what is live somewhere else
                        // than behind the call is not followed.
                        unknown: old.unknown
                            || found.unknown.is_some()
                            || !found.returns.is_empty() && self.frame(image, next.0).unbalanced,
                        survives: found
                            .returns
                            .iter()
                            .fold(old.survives, |bits, &(_, live, _)| bits | live),
                        writes: old.writes | found.writes,
                    }
                };
                if new != old {
                    open.insert(next, new);
                    for &caller in callers.get(&next).into_iter().flatten() {
                        if queued.insert(caller) {
                            queue.push_back(caller);
                        }
                    }
                }
            }
        }
        let mut known = self.summaries();
        for (key, summary) in open {
            known.entry(key).or_insert_with(|| Summarised {
                summary,
                callees: asks.remove(&key).unwrap_or_default(),
                over: None,
            });
        }
    }

    /// The functions that hold each instruction of the segment at `base`.
    fn holders(&self, image: &Image, base: u64) -> Arc<Holders> {
        self.holders
            .get(base, || self.holders_of_segment(image, base))
    }

    fn holders_of_segment(&self, image: &Image, base: u64) -> Holders {
        let in_segment = |address: &u64| address & !0xffff == base;
        let mut holders = Holders::default();
        let mut held = 0;
        let mut add = |holders: &mut Holders, entry: u64| {
            if holders.full {
                return;
            }
            let Ok(graph) = analyze_function_with_profile(
                image,
                entry,
                HOLDER_LIMITS,
                AnalysisProfile::PreXbeKernelImports,
                None,
            ) else {
                return;
            };
            if graph.status != AnalysisStatus::Complete {
                holders.partial.insert(entry);
            }
            for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
                holders
                    .starts
                    .entry(record.address)
                    .or_default()
                    .push(entry);
                held += record.size as usize;
                for byte in 0..u64::from(record.size) {
                    holders
                        .entries
                        .entry(record.address + byte)
                        .or_default()
                        .push(entry);
                }
            }
            let labels = switch_labels(&graph);
            let taken = self.reached_from(&graph, |address| {
                !labels.contains(&address) && self.may_be_taken(address)
            });
            let jumped = self.reached_from(&graph, |address| self.entered_from_far(address));
            for (reached, why) in [(taken, Reason::AddressTaken), (jumped, Reason::JumpedInto)] {
                for address in reached {
                    holders.exposed.entry((entry, address)).or_insert(why);
                }
            }
            holders.full = held > MAX_HELD;
        };
        let mut called: Vec<u64> = self
            .calls
            .keys()
            .filter(|&address| in_segment(address))
            .copied()
            .collect();
        called.extend(Some(self.entry).filter(in_segment));
        called.sort_unstable();
        called.dedup();
        for &entry in &called {
            add(&mut holders, entry);
        }
        // A taken address where an instruction of a function with a call site
        // starts is a label of it, or no address at all. Inside one, it is
        // code of its own.
        let mut only_taken: Vec<u64> = self
            .taken
            .iter()
            .filter(|&address| {
                in_segment(address)
                    && !holders.starts.contains_key(address)
                    && self
                        .locate(*address)
                        .is_some_and(|(segment, _)| segment.executable)
            })
            .copied()
            .collect();
        only_taken.sort_unstable();
        for entry in only_taken {
            add(&mut holders, entry);
        }
        holders
    }

    /// Whether a far jump of another segment, or a slot, goes to `address`.
    fn entered_from_far(&self, address: u64) -> bool {
        self.slots.contains_key(&address)
            || self
                .jumps
                .get(&address)
                .is_some_and(|sites| sites.iter().any(|site| site & !0xffff != address & !0xffff))
    }

    /// The instructions of `graph` that code reaches from an address inside
    /// it, other than its entry, that `outside` says is entered from outside:
    /// whoever goes there is in the function.
    fn reached_from(&self, graph: &FunctionGraph, outside: impl Fn(u64) -> bool) -> HashSet<u64> {
        let blocks: HashMap<u64, &Block> = graph
            .blocks
            .iter()
            .map(|block| (block.start, block))
            .collect();
        let mut found = HashSet::new();
        let mut reached = Vec::new();
        for block in &graph.blocks {
            let first = block
                .instructions
                .iter()
                .position(|record| record.address != graph.entry && outside(record.address));
            if let Some(first) = first {
                found.extend(block.instructions[first..].iter().map(|at| at.address));
                reached.extend(block.successors.iter().copied());
            }
        }
        let mut seen = HashSet::new();
        while let Some(start) = reached.pop() {
            let Some(block) = blocks.get(&start).filter(|_| seen.insert(start)) else {
                continue;
            };
            found.extend(block.instructions.iter().map(|at| at.address));
            reached.extend(block.successors.iter().copied());
        }
        found
    }

    fn held_by(&self, image: &Image, address: u64) -> Vec<u64> {
        self.holders(image, address & !0xffff)
            .entries
            .get(&address)
            .cloned()
            .unwrap_or_default()
    }

    /// Whether every path on from the push at `push` comes to one of `pops`,
    /// and none leaves before: one that cannot be followed may.
    fn restored(&self, push: u64, pops: &[u64]) -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![push];
        while let Some(address) = work.pop() {
            if pops.contains(&address) || !seen.insert(address) {
                continue;
            }
            let Some((_, instruction)) = self.instruction(address) else {
                return false;
            };
            if seen.len() > MAX_STEPS {
                return false;
            }
            let next = (address & !0xffff) | (address + instruction.len() as u64) & 0xffff;
            let direct = matches!(instruction.op0_kind(), OpKind::NearBranch16)
                .then(|| direct_address(address, &instruction));
            match instruction.flow_control() {
                // A call is taken to come back to what follows it.
                FlowControl::Next
                | FlowControl::Call
                | FlowControl::IndirectCall
                | FlowControl::Interrupt => work.push(next),
                FlowControl::ConditionalBranch => {
                    work.push(next);
                    work.push(direct_address(address, &instruction));
                }
                FlowControl::UnconditionalBranch => match direct {
                    Some(target) => work.push(target),
                    None => return false,
                },
                _ => return false,
            }
        }
        true
    }

    /// What the frames of the functions that hold the push at `push` say of
    /// its word. It is read only where each of them shows a read: a byte
    /// sequence that only looks like a call adds a holder, which need not see
    /// what the others do. Where the holders are too many to look at, nothing
    /// is said.
    fn pushed(&self, image: &Image, push: u64) -> Pushed {
        let holders = self.holders(image, push & !0xffff);
        // One that only holds the byte in another instruction does not push.
        let holding = holders.starts.get(&push).map_or(&[][..], Vec::as_slice);
        let mut pushed = Pushed::default();
        if holders.full || holding.len() > MAX_CALL_SITES {
            return pushed;
        }
        pushed.read = !holding.is_empty();
        for &holder in holding {
            let frame = self.frame(image, holder);
            pushed.read &= frame.read_pushes.contains(&push);
            pushed
                .pops
                .extend(frame.saves.get(&push).into_iter().flatten());
        }
        pushed.pops.sort_unstable();
        pushed.pops.dedup();
        pushed
    }

    fn frame(&self, image: &Image, entry: u64) -> Arc<X86_16FrameUse> {
        self.frames.get(entry, || {
            // Of a function that is not analysed nothing is known.
            analyze_function_with_profile(
                image,
                entry,
                HOLDER_LIMITS,
                AnalysisProfile::X86_16Calls,
                None,
            )
            .map(|graph| x86_16_frame_use(&graph))
            .unwrap_or_else(|_| X86_16FrameUse {
                unbalanced: true,
                ..X86_16FrameUse::default()
            })
        })
    }

    fn may_be_taken(&self, address: u64) -> bool {
        self.taken.contains(&address)
            || self.indirect.contains(&(address & !0xffff))
                && self.data_words.contains(&(address as u16))
    }

    /// What of `bits` the function at `entry` may change, and so return.
    fn changed(&self, image: &Image, entry: u64, bits: u16) -> u16 {
        let summary = self.summary(image, (entry, bits));
        if summary.unknown || summary.writes != 0 {
            bits
        } else {
            0
        }
    }

    /// What the callers of the function at `entry` do with its result: AX
    /// and DX, each where the function may change it.
    pub fn result_use(&self, image: &Image, entry: u64) -> ResultUse {
        // What a caller reads of an AX the function leaves is not its result:
        // nothing is followed for it, only whether the callers are all known.
        let ax = self.changed(image, entry, register_bits(Register::AX));
        let answer = self.ask(image, entry, ax, &mut Question::default());
        let ResultUse::Unread(mut unread) = answer else {
            return answer;
        };
        let dx = self.changed(image, entry, register_bits(Register::DX));
        if dx == 0 {
            return ResultUse::Unread(unread);
        }
        match self.ask(image, entry, dx, &mut Question::default()) {
            ResultUse::Read { .. } => return ResultUse::Upper,
            ResultUse::Unread(upper) => {
                unread.handed_on.extend(upper.handed_on);
                unread.handed_on.sort_unstable();
                unread.handed_on.dedup();
            }
            ResultUse::Unknown(_) | ResultUse::Upper => {}
        }
        ResultUse::Unread(unread)
    }

    /// The walk from behind a call with `live` live.
    fn after_site(&self, image: &Image, next: u64, live: u16) -> Arc<Found> {
        self.after_sites.get((next, live), || {
            self.walk(image, next, live, MAX_STEPS, true, &mut |callee| {
                self.summary(image, callee)
            })
        })
    }

    fn ask(&self, image: &Image, entry: u64, live: u16, question: &mut Question) -> ResultUse {
        use ResultUse::{Read, Unknown, Unread, Upper};
        question.asked += 1;
        if question.asked > MAX_QUESTIONS || self.holders(image, entry & !0xffff).full {
            return Unknown(Reason::Bound);
        }
        // Code behind a call that does not return is not run after it, and
        // shows nothing of a result.
        let run = self.summary(image, (entry, ENTERED));
        if !run.unknown && run.survives == 0 {
            return Unknown(Reason::NoReturn);
        }
        let slots = self.slots.get(&entry).map_or(&[][..], Vec::as_slice);
        if std::iter::once(&entry)
            .chain(slots)
            .any(|&address| self.may_be_taken(address))
        {
            return Unknown(Reason::AddressTaken);
        }
        let mut jumps: Vec<u64> = std::iter::once(&entry)
            .chain(slots)
            .filter_map(|target| self.jumps.get(target))
            .flatten()
            .copied()
            .collect();
        jumps.sort_unstable();
        jumps.dedup();
        if jumps.len() > MAX_JUMPS
            || !jumps
                .iter()
                .all(|&jump| self.held_by(image, jump).contains(&entry))
        {
            return Unknown(Reason::JumpedInto);
        }
        let mut calls: Vec<u64> = std::iter::once(&entry)
            .chain(slots)
            .filter_map(|target| self.calls.get(target))
            .flatten()
            .copied()
            .collect();
        // Two windows may hold one slot.
        calls.sort_unstable();
        calls.dedup();
        if calls.is_empty() {
            return Unknown(Reason::NoCallSite);
        }
        if calls.len() > MAX_CALL_SITES {
            return Unknown(Reason::CallSites);
        }
        let mut unknown = None;
        // Some caller reads what need not be the result.
        let mut may = false;
        // For DX one reader is enough: nothing is returned by the answer.
        let upper = live & register_bits(Register::DX) != 0;
        // What flows into the entry from another function returns to that
        // function's callers.
        let mut fallen_into = self.held_by(image, entry);
        fallen_into.retain(|&holder| holder != entry);
        let around = self.holders(image, entry & !0xffff);
        unknown = self
            .doubt(image, &around, &fallen_into, &[entry])
            .or(unknown);
        for holder in fallen_into {
            if !question.asking.contains(&holder) {
                match self.ask_above(image, entry, holder, live, question) {
                    Unread(_) => {}
                    Read { site, at } if upper => return Read { site, at },
                    Read { .. } => unknown = Some(Reason::FlowedInto),
                    Unknown(why) => unknown = Some(why),
                    Upper => {}
                }
            }
        }
        let mut handed_on = Vec::new();
        for &site in &calls {
            let next = match self.instruction(site) {
                Some((_, instruction)) => {
                    (site & !0xffff) | (site + instruction.len() as u64) & 0xffff
                }
                None => {
                    unknown = Some(Reason::Undecodable);
                    continue;
                }
            };
            let around = self.holders(image, site & !0xffff);
            // A site held by too many is not looked at.
            if around.full
                || around
                    .entries
                    .get(&site)
                    .is_some_and(|holding| holding.len() > MAX_CALL_SITES)
            {
                unknown = Some(Reason::Bound);
                continue;
            }
            let found = self.after_site(image, next, live);
            may |= found.may_read.is_some();
            // A call that starts inside an instruction of some holder may
            // only look like one: nothing read after it is certain.
            let started = around.starts.get(&site).is_some_and(|having| {
                Some(having.len()) == around.entries.get(&site).map(Vec::len)
            });
            if let Some(at) = found.read {
                // A byte sequence that only looks like a call is no site.
                if self.held_by(image, site).is_empty() {
                    unknown = Some(Reason::SiteInNoFunction);
                    continue;
                }
                if started {
                    return Read { site, at };
                }
            }
            unknown = found.unknown.or(unknown);
            let Some(above) = found
                .returns
                .iter()
                .map(|&(_, live, _)| live)
                .reduce(|left, right| left | right)
            else {
                continue;
            };
            let mut holders = self.held_by(image, site);
            let count = holders.len();
            holders.retain(|holder| {
                found
                    .returns
                    .iter()
                    .all(|&(at, _, _)| self.held_by(image, at).contains(holder))
            });
            // Of a function that does not reach a return the walk did, the
            // callers asked need not be all.
            if holders.len() < count {
                unknown = Some(Reason::Partial);
            }
            if holders.is_empty() {
                unknown = Some(Reason::SiteInNoFunction);
            }
            let reached: Vec<u64> = std::iter::once(site)
                .chain(found.returns.iter().map(|&(at, _, _)| at))
                .collect();
            unknown = self.doubt(image, &around, &holders, &reached).or(unknown);
            let mut read = None;
            let mut reading = 0;
            let mut asked = 0;
            for &holder in &holders {
                if holder == entry || question.asking.contains(&holder) {
                    continue;
                }
                asked += 1;
                handed_on.push(holder);
                match self.ask_above(image, entry, holder, above, question) {
                    Unread(_) => {}
                    Read { at, .. } => {
                        read = Some(at);
                        reading += 1;
                    }
                    Unknown(Reason::MayRead) => may = true,
                    Unknown(why) => unknown = Some(why),
                    Upper => {}
                }
            }
            // What a callee may have written is not certainly handed on.
            let certain = started && found.returns.iter().any(|&(_, _, certain)| certain);
            match read {
                Some(at) if certain && (upper || reading == asked) => return Read { site, at },
                Some(_) if reading == asked => may = true,
                Some(_) => unknown = Some(Reason::SharedCode),
                None => {}
            }
        }
        if let Some(why) = may.then_some(Reason::MayRead).or(unknown) {
            return Unknown(why);
        }
        handed_on.sort_unstable();
        handed_on.dedup();
        Unread(UnreadResult {
            calls,
            jumps,
            handed_on,
            image_code_only: true,
            ..UnreadResult::default()
        })
    }

    /// Why the callers of `holders`, which `around` is of, need not be all
    /// that are returned to from code of theirs that runs through `reached`:
    /// one is not followed whole or may not return to its caller, or code
    /// that takes an address calls into it on the way.
    fn doubt(
        &self,
        image: &Image,
        around: &Holders,
        holders: &[u64],
        reached: &[u64],
    ) -> Option<Reason> {
        let exposed = holders
            .iter()
            .flat_map(|&holder| {
                let segment = self.holders(image, holder & !0xffff);
                reached
                    .iter()
                    .filter_map(|&at| segment.exposed.get(&(holder, at)).copied())
                    .collect::<Vec<_>>()
            })
            .min();
        if exposed.is_some() {
            exposed
        } else if holders
            .iter()
            .any(|&holder| self.frame(image, holder).unbalanced)
        {
            Some(Reason::Unbalanced)
        } else {
            holders
                .iter()
                .any(|holder| around.partial.contains(holder))
                .then_some(Reason::Partial)
        }
    }

    fn ask_above(
        &self,
        image: &Image,
        entry: u64,
        holder: u64,
        live: u16,
        question: &mut Question,
    ) -> ResultUse {
        if question.asking.len() >= MAX_HANDED_ON_DEPTH {
            return ResultUse::Unknown(Reason::Depth);
        }
        question.asking.push(entry);
        let answer = self.ask(image, holder, live, question);
        question.asking.pop();
        answer
    }
}

#[cfg(test)]
#[path = "x86_16_tests.rs"]
mod tests;
