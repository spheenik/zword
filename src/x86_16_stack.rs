//! What the lifted effects of one 16-bit x86 function do with its stack,
//! before anything is simplified away: the bytes it accesses relative to the
//! entry `sp`, whether those are all it can access, which of its returns are
//! proven to be returns, and whether a value left in `dx` is read by nothing.
//!
//! A forward dataflow over the blocks follows `sp`, every register holding a
//! stack address and the words whose identity is known, in 16-bit arithmetic.
//! The effects of one instruction all read the state before it.
//!
//! The walk is pessimistic: a value is [`Held::Other`] only where everything
//! it is computed from is, a return is proven only where `sp` is exactly at
//! its entry value and the return address cannot have been written, and a
//! form that is not recognised leaves the state unknown.
//!
//! An address without a segment means `ss` with `bp` or `sp` as its base and
//! `ds` otherwise. Where the base suggests the other one, a stack address
//! used through `ds` or a plain word in `bp`, the walk says so and the lifted
//! address is given its segment ([`name_segment`]): nothing downstream then
//! takes it for a stack slot or for a place in `ds`. Ordinary globals and
//! frame accesses stay as they are, so the text does not carry a base on
//! every access, and nothing states that the two segments differ.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, IrBlock, Location,
    RegisterSlice, Value, X86_16Call, X86_16Callee, X86_16EffectKind, X86_16Opaque, X86_16Segment,
    X86_16Site,
};

/// What [`evidence`] found.
#[derive(Debug, Default)]
pub(crate) struct StackEvidence {
    /// Accesses through the stack segment: the offset of the first byte from
    /// the entry `sp`, and the number of bytes.
    pub accesses: Vec<(i16, u16)>,
    /// The offset from the entry `sp` below which every known write to the
    /// stack ends, zero where none reaches above it.
    pub written_to: i16,
    /// Why `accesses` may not be all the function accesses, if it may not.
    pub unknown: Option<&'static str>,
    /// Control may leave the function other than by the returns seen here,
    /// or by another stack.
    pub open: bool,
    /// The instructions whose address without a segment has to be given its
    /// default one, each with that segment.
    pub defaults: BTreeSet<(u64, &'static str)>,
    /// Returns that are no returns, each with why: `sp` is not known to be
    /// back at its entry value, or the return address was replaced.
    pub computed: Vec<(u64, &'static str)>,
    /// Returns that may be returns but are not proven to be: `sp` is past a
    /// call or an instruction that is not lifted, or the return address may
    /// have been written.
    pub unproven: Vec<u64>,
    /// An access through the default segment of an address without one, at
    /// a point where that segment register may hold another selector than at
    /// entry, if there is one.
    pub loaded_access: Option<u64>,
    /// The instructions that write `ds` the value it holds already, the
    /// selector it was entered with: they change no base.
    pub same_ds: BTreeSet<u64>,
    /// A return that a value written to `dx` reaches and nothing reads, if
    /// there is one.
    pub unread_dx: Option<u64>,
    /// It has a software interrupt, or calls a callee that has one.
    pub interrupts: bool,
    /// The pushes whose word is read: those that put an argument word on the
    /// stack for a call whose words are counted, and those whose word is
    /// loaded other than by a `pop` into the register pushed.
    pub read_pushes: BTreeSet<u64>,
    /// The pushes of a register whose word is proven loaded into another.
    pub moved_pushes: BTreeSet<u64>,
    /// The `pop`s of a word that is not known: from no slot that is, and not
    /// one pushed where `sp` is.
    pub unknown_pops: BTreeSet<u64>,
    /// Two paths join with `sp` at different exact offsets.
    pub conflict: bool,
    /// The registers of [`X86_16_CHANGEABLE`] that some return with `sp`
    /// back at its entry value is reached with another value in.
    pub changes: u8,
    /// At some return one of them may or may not have its entry value.
    pub unsure: bool,
    /// The `bp` the function was entered with is used for more than saving
    /// it.
    pub uses_frame: bool,
    /// The instructions not lifted that are reached while `bp` is as
    /// entered: they may use it too.
    pub opaque_with_frame: Vec<u64>,
    /// What was pushed when each call was reached.
    pushed_at: BTreeMap<u64, Pushes>,
    /// Each push by its instruction: whether every way a word it pushed
    /// left the stack was a `pop` into the register it was read from.
    popped_back: BTreeMap<u64, bool>,
    /// Pushes of a register the convention does not preserve, where nothing
    /// in the function reads what was popped back.
    unread: BTreeSet<u64>,
    /// By an instruction that pops words back into the registers they were
    /// pushed from: each register, with a push that saved it.
    pub(crate) restored: BTreeMap<u64, Vec<(&'static str, u64)>>,
}

/// The words on the stack that pushes put there, at one point.
#[derive(Debug, Clone)]
struct Pushes {
    sp: Held,
    words: BTreeMap<WordAt, Pushed>,
    built: BTreeSet<i16>,
}

/// Where a pushed word lies: whether `sp` was relative when it was pushed,
/// and the offset, which counts as `sp` did then.
type WordAt = (bool, i16);

/// A stack word that the push that lowered `sp` onto it wrote last.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Pushed {
    /// The instructions that may have pushed it.
    by: BTreeSet<u64>,
    /// The register it was read from, where all of them read that one.
    register: Option<usize>,
    /// Whether it is such a word on every path.
    sure: bool,
}

impl Pushed {
    fn join(&self, other: &Self) -> Self {
        Self {
            by: &self.by | &other.by,
            register: self.register.filter(|_| self.register == other.register),
            sure: self.sure && other.sure,
        }
    }
}

/// The registers the convention preserves, which a function saves by pushing
/// them.
const SAVED: [usize; 4] = [BP, SI, DI, DS];

/// Whether `root` is one of them.
/// Whether what a `pop` wrote to its register is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PoppedRead {
    /// Something in the function reads it.
    Read,
    /// Nothing does before the function is left with it.
    Left,
    /// It is written again before anything may read it.
    Never,
}

pub(crate) fn saved_register(root: &str) -> bool {
    ROOTS
        .iter()
        .position(|&name| name == root)
        .is_some_and(|register| SAVED.contains(&register))
}

const ROOTS: [&str; 12] = [
    "x86_16_ax",
    "x86_16_cx",
    "x86_16_dx",
    "x86_16_bx",
    crate::ir::X86_16_STACK_POINTER,
    "x86_16_bp",
    "x86_16_si",
    "x86_16_di",
    "x86_16_ds",
    "x86_16_es",
    "x86_16_ss",
    "x86_16_cs",
];
const AX: usize = 0;
const SI: usize = 6;
const DI: usize = 7;
const DX: usize = 2;
const SP: usize = 4;
const BP: usize = 5;
const SS: usize = 10;
const DS: usize = 8;

const MOVED: &str = "sp is not at its entry value at this return: a computed transfer";
const UNKNOWN_SP: &str = "sp is not known to be at its entry value at this return";
const REPLACED: &str = "the return address may be replaced before this return: a computed transfer";

impl StackEvidence {
    /// Whether the `count` words from `arguments_at` above the `sp` of the
    /// call at `call` are words the caller pushed. With `alone`, also
    /// whether no other word is still pushed for a call: each word above
    /// them that a push put there is a saved register, one that only ever
    /// leaves the stack back into itself.
    pub(crate) fn pushed_arguments(
        &self,
        call: u64,
        arguments_at: i16,
        count: u8,
        alone: bool,
    ) -> bool {
        let Some(Pushes {
            sp: Held::Stack { at: sp, relative },
            words,
            built,
        }) = self.pushed_at.get(&call)
        else {
            return false;
        };
        let first = sp.wrapping_add(arguments_at);
        let end = first.saturating_add(2 * i16::from(count));
        let pushed = |at| words.get(&(*relative, at)).is_some_and(|word| word.sure);
        (0..i16::from(count)).all(|index| pushed(first.wrapping_add(2 * index)))
            && (!alone
                // Past a call that is not modelled, what lies below is not
                // known.
                || !relative
                    && built.range(end..).next().is_none()
                    && words.range((false, end)..(true, i16::MIN)).all(|(_, word)| {
                        word.register.is_some()
                            && word
                                .by
                                .iter()
                                .all(|&push| self.comes_back(push) && !self.unread.contains(&push))
                    }))
    }

    /// Whether every way a word pushed at `push` left the stack was a `pop`
    /// into the register it was read from, and one did.
    pub(crate) fn comes_back(&self, push: u64) -> bool {
        self.popped_back.get(&push) == Some(&true)
    }

    /// A register the convention does not preserve, popped back into itself,
    /// was saved only where something reads it: else the `pop` removes a word
    /// of a call. `read` tells that of the `pop` at an address.
    pub(crate) fn judge_saves(&mut self, read: impl Fn(u64) -> PoppedRead) {
        for (&pop, registers) in &self.restored {
            for &(root, push) in registers {
                if saved_register(root) {
                    continue;
                }
                let read = read(pop);
                if read != PoppedRead::Read {
                    self.unread.insert(push);
                }
                if read == PoppedRead::Never {
                    self.popped_back.insert(push, false);
                }
            }
        }
    }

    /// The pushes that put the `count` words from `arguments_at` above the
    /// `sp` of the call at `call` there.
    pub(crate) fn pushes_of(
        &self,
        call: u64,
        arguments_at: i16,
        count: u8,
    ) -> impl Iterator<Item = u64> + '_ {
        let found = match self.pushed_at.get(&call) {
            Some(Pushes {
                sp: Held::Stack { at, relative },
                words,
                ..
            }) => Some((at.wrapping_add(arguments_at), *relative, words)),
            _ => None,
        };
        found.into_iter().flat_map(move |(first, relative, words)| {
            (0..i16::from(count))
                .filter_map(move |index| words.get(&(relative, first.wrapping_add(2 * index))))
                .flat_map(|word| word.by.iter().copied())
        })
    }

    /// The words above a return address of `return_bytes` that `accesses`
    /// reach.
    pub(crate) fn words_above(&self, return_bytes: u8) -> usize {
        self.accesses
            .iter()
            .map(|&(at, bytes)| i32::from(at) + i32::from(bytes) - i32::from(return_bytes))
            .max()
            .map_or(0, |end| usize::try_from(end).unwrap_or(0).div_ceil(2))
    }

    /// Whether some return is known to take `sp` or the return address as it
    /// was not at entry, rather than only not known to have them back.
    pub(crate) fn contradicts_a_return(&self) -> bool {
        self.computed.iter().any(|&(_, why)| Self::contradicts(why))
    }

    /// The same of one of `computed`, by its reason.
    pub(crate) fn contradicts(why: &str) -> bool {
        why != UNKNOWN_SP
    }
}

/// A word the function was entered with, told apart from any other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Original {
    /// The first word of the return address, at the entry `sp`.
    ReturnLow,
    /// The word above it, which is part of a far return address.
    ReturnHigh,
    /// `dx`, which holds no result while it is back.
    Dx,
    /// `bp`, the caller's frame, as `bp` before the function sets it.
    Bp,
    /// The selector `ds` holds at entry.
    Ds,
    /// `si` and `di` as entered.
    Si,
    Di,
}

/// The registers of [`X86_16_CHANGEABLE`] that are told apart from their
/// entry value, each by its bit there and its index in [`ROOTS`]. `ss` is
/// changed once it is written.
const KEPT: [(u8, usize, Original); 4] = [
    (0, BP, Original::Bp),
    (1, SI, Original::Si),
    (2, DI, Original::Di),
    (3, DS, Original::Ds),
];
const SS_CHANGED: u8 = 1 << 4;

/// What a register or a stack word holds, as far as the stack is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    /// Nothing read from the stack and no stack address.
    Other,
    /// A word the function was entered with.
    Original(Original),
    /// The `bp` the function was entered with plus a constant that is not
    /// zero, as between `inc bp` and `dec bp` in a far frame of Windows.
    MovedBp(i16),
    /// The entry `sp` plus `at`. After a call or an instruction that is not
    /// lifted (`relative`), `sp` is no longer known and `at` counts from
    /// where that left it.
    Stack { at: i16, relative: bool },
    /// A stack address at an unknown offset.
    Derived,
    /// A word read back through the stack segment, or through an address
    /// that is one: a saved register, which may be the frame pointer, or a
    /// parameter.
    Reloaded,
    /// A word read from outside the stack through a word the above are:
    /// as `Reloaded`, except that `sp` set to it is another stack.
    Loaded,
    /// Anything: an instruction that is not lifted may have written it.
    Lost,
}

impl Held {
    /// This without its identity: what anything computed from it is.
    fn plain(self) -> Self {
        match self {
            Self::Original(Original::ReturnLow | Original::ReturnHigh) => Self::Reloaded,
            Self::Original(
                Original::Dx | Original::Bp | Original::Ds | Original::Si | Original::Di,
            )
            | Self::MovedBp(_) => Self::Other,
            other => other,
        }
    }

    fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        let (left, right) = (self.plain(), other.plain());
        let relative = |held| matches!(held, Self::Stack { relative: true, .. });
        let stack = |held: Self| held.is_stack_address();
        if left == right {
            left
        } else if left == Self::Lost || right == Self::Lost || relative(left) || relative(right) {
            Self::Lost
        } else if left == Self::Reloaded || right == Self::Reloaded {
            // A local's address and a reloaded frame pointer stay what a
            // return and a stack access treat a reloaded word as.
            let above = |held: Self| held == Self::Derived || held.reaches_parameters();
            if above(left) || above(right) {
                Self::Derived
            } else {
                Self::Reloaded
            }
        } else if stack(left) || stack(right) {
            Self::Derived
        } else if left == Self::Loaded || right == Self::Loaded {
            Self::Loaded
        } else {
            Self::Other
        }
    }

    /// [`Self::join`] of two values of `sp`. Once one path is past a call or
    /// an instruction that is not lifted, `sp` counts again from the join, so
    /// that words pushed afterwards still show.
    fn join_stack_pointer(self, other: Self) -> Self {
        let relative = |held| matches!(held, Self::Stack { relative: true, .. });
        if self != other && (relative(self) || relative(other)) {
            Self::PAST
        } else if self == Self::Loaded || other == Self::Loaded {
            Self::Loaded
        } else {
            self.join(other)
        }
    }

    /// `sp` where nothing but the pushes and pops from here on is known.
    const PAST: Self = Self::Stack {
        at: 0,
        relative: true,
    };

    /// Whether this is the caller's frame, or a fixed distance from it.
    fn is_caller_frame(self) -> bool {
        matches!(self, Self::Original(Original::Bp) | Self::MovedBp(_))
    }

    fn is_stack_address(self) -> bool {
        matches!(self, Self::Stack { .. } | Self::Derived)
    }

    /// Whether this may be the address of a parameter or of the return
    /// address, from which the parameters can be reached.
    fn reaches_parameters(self) -> bool {
        matches!(
            self,
            Self::Derived
                | Self::Stack {
                    at: 0..,
                    relative: false
                }
        )
    }

    fn offset(self, by: i16) -> Self {
        match self {
            Self::Stack { at, relative } => Self::Stack {
                at: at.wrapping_add(by),
                relative,
            },
            other if by == 0 => other,
            Self::Original(Original::Bp) => Self::MovedBp(by),
            Self::MovedBp(from) => match from.wrapping_add(by) {
                0 => Self::Original(Original::Bp),
                to => Self::MovedBp(to),
            },
            other => other.plain(),
        }
    }
}

/// Where an access goes, as far as the stack is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// The stack segment at this offset from the entry `sp`.
    Slot(i16),
    /// This offset from the entry `sp` through another segment, whose base
    /// may be the stack's.
    Alias(i16),
    /// The stack at an offset that is not known.
    Anywhere,
    /// Not the stack, as far as the address shows.
    Elsewhere,
}

/// Whether `address` reads or writes the stack segment, which `bp` and `sp`
/// address by default.
fn in_stack_segment(address: &EffectiveAddress) -> bool {
    match address.segment.as_deref() {
        Some(segment) => segment == "ss",
        None => address.base.as_ref().is_some_and(|base| {
            base.root == "x86_16_bp" || base.root == crate::ir::X86_16_STACK_POINTER
        }),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct State {
    registers: [Held; ROOTS.len()],
    /// The stack words known to hold an [`Original`] word or a stack address,
    /// by their offset from the entry `sp`.
    slots: BTreeMap<i16, Held>,
    /// Whether a write that may reach the return address has happened.
    overwritten: bool,
    /// Whether `ds` and whether `ss` may hold another selector than at
    /// entry.
    loaded: [bool; 2],
    /// The instructions whose write to `dx` is the last one here.
    dx: BTreeSet<u64>,
    /// Whether an address from which the parameters and the return address
    /// can be reached has been stored or handed to a callee.
    escaped: bool,
    /// The lowest address below the saved `bp` that has been stored or handed
    /// on: the words from there up to it may be written through it.
    exposed: Option<i16>,
    /// The slots pushed in this block since its last call.
    pushed: BTreeSet<i16>,
    /// The words that pushes put on the stack and nothing wrote since, by
    /// their offset from the entry `sp`.
    words: BTreeMap<WordAt, Pushed>,
    /// The slots below the frame stored through a register other than `sp`
    /// and `bp`: an argument may be built there without a push.
    built: BTreeSet<i16>,
    /// The last change of `sp` was a push, wherever `sp` is.
    on_push: bool,
}

impl State {
    fn entry() -> Self {
        let mut registers = [Held::Other; ROOTS.len()];
        registers[SP] = Held::Stack {
            at: 0,
            relative: false,
        };
        registers[DX] = Held::Original(Original::Dx);
        registers[BP] = Held::Original(Original::Bp);
        registers[DS] = Held::Original(Original::Ds);
        registers[SI] = Held::Original(Original::Si);
        registers[DI] = Held::Original(Original::Di);
        Self {
            registers,
            slots: BTreeMap::from([
                (0, Held::Original(Original::ReturnLow)),
                (2, Held::Original(Original::ReturnHigh)),
            ]),
            overwritten: false,
            loaded: [false; 2],
            dx: BTreeSet::new(),
            escaped: false,
            exposed: None,
            pushed: BTreeSet::new(),
            words: BTreeMap::new(),
            built: BTreeSet::new(),
            on_push: false,
        }
    }

    /// `sp` rises to `below`, counting as `relative` says: the pushed words
    /// under it leave the stack, those in `popped` into the register given
    /// there. `popped` also has the address of the instruction that does
    /// so, where one does.
    fn leave(
        &mut self,
        relative: bool,
        below: i16,
        popped: Option<(u64, &[(i16, usize)])>,
        found: &mut Findings,
    ) {
        if !relative {
            self.built.retain(|&at| at >= below);
        }
        self.words.retain(|&(counted, at), word| {
            if counted != relative || at >= below {
                return true;
            }
            let back = word
                .register
                .zip(popped)
                .filter(|&(register, (_, popped))| popped.contains(&(at, register)));
            for &push in &word.by {
                *found.popped_back.entry(push).or_insert(true) &= back.is_some();
                if let Some((register, (address, _))) = back {
                    let restored = found.restored.entry(address).or_default();
                    if !restored.contains(&(ROOTS[register], push)) {
                        restored.push((ROOTS[register], push));
                    }
                }
            }
            false
        });
    }

    /// The words pushed at relative offsets can no longer be placed.
    fn drop_relative(&mut self) {
        self.words.retain(|&(relative, _), _| !relative);
    }

    /// Where the function saved the `bp` it was entered with, else the
    /// entry `sp`: an address from here up reaches more than one local.
    fn frame(&self) -> i16 {
        self.slots
            .iter()
            .filter(|&(&at, &held)| at < 0 && held.is_caller_frame())
            .map(|(&at, _)| at)
            .max()
            .unwrap_or(0)
    }

    fn expose(&mut self, at: i16) {
        self.exposed = Some(self.exposed.map_or(at, |lowest| lowest.min(at)));
    }

    /// `held` leaves the registers: it is stored or handed on. A stack
    /// address below the frame exposes the words above it. From the frame
    /// base up it gives up the words it reaches, which from the base are
    /// the locals too, and so does one of an unknown place.
    fn hand_on(&mut self, held: Held, found: &mut Findings) {
        match held {
            Held::Stack {
                at,
                relative: false,
            } if at < self.frame() => self.expose(at),
            Held::Stack {
                at,
                relative: false,
            } => {
                self.escape(held, found);
                self.overwritten = true;
                let from = if at < 0 {
                    self.expose(i16::MIN);
                    i16::MIN
                } else {
                    at
                };
                self.lose(from..);
            }
            Held::Stack { relative: true, .. } => {
                found.unknown("a stack address escapes");
                self.expose(i16::MIN);
            }
            Held::Derived => self.escape(held, found),
            _ => {}
        }
    }

    /// Anything may have been written to the slots in `range`. The return
    /// address is told apart by whether a return is proven.
    fn lose(&mut self, range: impl std::ops::RangeBounds<i16>) {
        for (&at, held) in self.slots.range_mut(range) {
            if !matches!(at, 0 | 2) {
                *held = Held::Lost;
            }
        }
    }

    /// `held` is out of sight. What may be the address of a parameter or of
    /// the return address cannot be followed.
    fn escape(&mut self, held: Held, found: &mut Findings) {
        match held {
            Held::Stack {
                relative: false, ..
            }
            | Held::Derived => {
                found.unknown("a stack address escapes");
                self.escaped |= held.reaches_parameters();
            }
            _ => {}
        }
    }

    /// What is written through an exposed address is not known.
    fn forget_exposed(&mut self) {
        if let Some(lowest) = self.exposed {
            let exposed = lowest..self.frame();
            self.slots.retain(|at, _| !exposed.contains(at));
        }
    }

    /// Code that is not followed, a callee or what an interrupt runs, is
    /// given the registers `given` and, with `pushed`, the words still
    /// pushed. It may write through an address among them, or through one
    /// that was out of sight before.
    fn hand_out(&mut self, given: impl Fn(usize) -> bool, pushed: bool, found: &mut Findings) {
        for index in 0..ROOTS.len() {
            if given(index) {
                self.hand_on(self.registers[index], found);
            }
        }
        if pushed
            && let Held::Stack {
                at: top @ ..0,
                relative: false,
            } = self.registers[SP]
        {
            let words: Vec<Held> = self.slots.range(top..0).map(|(_, &held)| held).collect();
            for held in words {
                self.hand_on(held, found);
            }
        }
        self.overwritten |= self.escaped;
    }

    /// What a call does here: the arguments and the addresses handed on,
    /// the slots forgotten, the registers that survive and where `sp` is.
    /// A call that is not modelled is one of which nothing fixes how `sp`
    /// moves or how many words are arguments.
    /// `known` is what is known of the callee of one that is not.
    fn call(
        &mut self,
        modelled: Option<(X86_16Call, X86_16Site)>,
        known: Option<X86_16Opaque>,
        found: &mut Findings,
    ) {
        let site = modelled.map(|(_, site)| site);
        let (callee, arguments_at) = match (modelled, known) {
            (Some((call, site)), _) => (site.callee, call.arguments_at()),
            (None, Some(known)) => (known.callee, known.arguments_at),
            (None, None) => (Default::default(), 0),
        };
        let probe = site.is_some_and(|site| site.probe);
        found.interrupts |= callee.interrupts;
        found.pushed_at.insert(
            found.at,
            Pushes {
                sp: self.registers[SP],
                words: self.words.clone(),
                built: self.built.clone(),
            },
        );
        if callee.uses_frame {
            found.unknown("a callee uses the frame of its caller");
            found.uses_frame |= self.registers[BP].is_caller_frame();
        }
        // An address in a register or in a word still pushed may be an
        // argument. The stack probe takes neither.
        let given = |index| match index {
            SP => false,
            BP => callee.uses_frame,
            _ => !probe,
        };
        self.hand_out(given, !probe, found);
        let exact = |held| match held {
            Held::Stack {
                at,
                relative: false,
            } => Some(at),
            _ => None,
        };
        let before = self.registers[SP];
        let after = modelled.map_or(Held::PAST, |(call, site)| {
            match (site.probe, site.allocates) {
                (true, None) => Held::PAST,
                _ if before == Held::Lost => Held::PAST,
                (_, allocates) => {
                    before.offset(call.sp_change().wrapping_sub(allocates.unwrap_or(0) as i16))
                }
            }
        });
        // The return address pushed, or the arguments removed, lie in what
        // the caller owns.
        if exact(before).max(exact(after)) > Some(0) {
            found.unknown("a call is made with sp above its entry value");
            self.overwritten = true;
        }
        if let Held::Stack { at, relative } = before {
            self.reached(at.wrapping_add(arguments_at), relative, callee, found);
        }
        // What the callee removes is below `after`.
        if !probe {
            self.forget_exposed();
            self.forget_arguments(modelled, exact(before));
        }
        // The higher of the two: what a probe allocates holds nothing yet.
        if let Some(floor) = exact(before).max(exact(after)) {
            self.slots.retain(|&slot, _| slot >= floor);
        }
        let preserves = |root| match modelled {
            Some((call, _)) => call.preserves(root),
            None => callee.preserves(root),
        };
        for (held, root) in self.registers.iter_mut().zip(ROOTS) {
            if !preserves(root) {
                *held = Held::Other;
            }
        }
        if !preserves(ROOTS[DS]) {
            self.loaded[0] = true;
        }
        if !preserves(ROOTS[SS]) {
            self.loaded[1] = true;
            found.leaves("the stack segment is changed");
        }
        if !preserves(ROOTS[DX]) {
            self.dx.clear();
        }
        // What the callee removes, and what lies below, is gone. Where a
        // call is not modelled, what it removes is not known.
        if let Some(floor) = exact(before).max(exact(after)) {
            self.leave(false, floor, None, found);
        }
        match (modelled, after) {
            (
                Some(_),
                Held::Stack {
                    at, relative: true, ..
                },
            ) if before != Held::Lost => self.leave(true, at, None, found),
            _ => self.drop_relative(),
        }
        self.registers[SP] = after;
        self.pushed.clear();
        self.on_push = false;
    }

    /// What `callee` accesses from `first` up, the first word above its
    /// return address. What lies above the entry `sp` is the parameters and
    /// the return address of this function.
    fn reached(&mut self, first: i16, relative: bool, callee: X86_16Callee, found: &mut Findings) {
        if callee.reach == 0 {
            return;
        }
        let end = i32::from(first) + 2 * i32::from(callee.reach);
        let end = end.min(i32::from(i16::MAX)) as i16;
        if callee.reach_writes && !relative {
            self.lose(first..end.max(first));
        }
        if end <= 0 {
            return;
        }
        found.unknown("a callee accesses beyond what the caller owns");
        self.overwritten |= callee.reach_writes;
        if !relative {
            let start = first.max(0);
            found.accesses.push((start, (end - start) as u16));
            if callee.reach_writes {
                found.written_to = found.written_to.max(end);
            }
        }
    }

    /// The words a callee may take as arguments are its to change. `sp` is
    /// at `before` when it is called.
    fn forget_arguments(
        &mut self,
        modelled: Option<(X86_16Call, X86_16Site)>,
        before: Option<i16>,
    ) {
        if let Some((call, site)) = modelled {
            match (site.callee_pops, site.caller_removes, before) {
                (0, Some(removes), Some(at)) => {
                    let first = i32::from(at) + i32::from(call.arguments_at());
                    let arguments = first..first + i32::from(removes);
                    self.slots
                        .retain(|&slot, _| !arguments.contains(&i32::from(slot)));
                    return;
                }
                (1.., _, Some(_)) => return,
                _ => {}
            }
        }
        // Which of the pushed words are arguments is not known. A saved
        // register is taken to be none.
        let pushed = &self.pushed;
        self.slots.retain(|slot, held| {
            !pushed.contains(slot)
                || matches!(
                    held,
                    Held::Original(Original::Bp | Original::Si | Original::Di) | Held::MovedBp(_)
                )
        });
    }

    /// A write of `held`, `bits` wide, to `place`.
    fn store(&mut self, place: Place, bits: u16, held: Held) {
        let overlaps = |at, start| word_overlaps(at, start, bits.div_ceil(8));
        if let Place::Slot(start) | Place::Alias(start) = place {
            self.words.retain(|&(_, at), _| !overlaps(at, start));
            self.built.retain(|&at| !overlaps(at, start));
        }
        match place {
            Place::Slot(start) => {
                self.slots.retain(|&at, _| !overlaps(at, start));
                let followed =
                    matches!(held, Held::Original(_) | Held::MovedBp(_)) || held.is_stack_address();
                if bits == 16 && followed {
                    self.slots.insert(start, held);
                }
            }
            // The segment may be another: the return address is only not
            // proven to be kept, and a saved word is forgotten.
            Place::Alias(start) => {
                self.overwritten |= overlaps(0, start) || overlaps(2, start);
                self.slots
                    .retain(|&at, _| matches!(at, 0 | 2) || !overlaps(at, start));
            }
            Place::Anywhere => self.overwritten = true,
            Place::Elsewhere => {}
        }
    }

    fn join(&mut self, other: &Self) -> bool {
        let before = self.clone();
        // Relative offsets compare only where `sp` does not differ.
        let comparable = self.registers[SP] == other.registers[SP];
        let words = self
            .words
            .keys()
            .chain(other.words.keys())
            .filter(|&&(relative, _)| comparable || !relative)
            .filter_map(|&at| {
                let word = match (self.words.get(&at), other.words.get(&at)) {
                    (Some(left), Some(right)) => left.join(right),
                    (Some(one), None) | (None, Some(one)) => Pushed {
                        sure: false,
                        ..one.clone()
                    },
                    (None, None) => return None,
                };
                Some((at, word))
            })
            .collect();
        self.words = words;
        for (index, (held, &with)) in self.registers.iter_mut().zip(&other.registers).enumerate() {
            *held = if index == SP {
                held.join_stack_pointer(with)
            } else {
                held.join(with)
            };
        }
        // A word the paths differ in is unknown; one that may be a stack
        // address stays one.
        let slots = self
            .slots
            .keys()
            .chain(other.slots.keys())
            .filter_map(|&at| {
                let arms = [self.slots.get(&at), other.slots.get(&at)];
                if arms[0] == arms[1] {
                    arms[0].map(|&held| (at, held))
                } else {
                    arms.iter()
                        .any(|held| held.is_some_and(|held| held.is_stack_address()))
                        .then_some((at, Held::Derived))
                }
            })
            .collect();
        self.slots = slots;
        self.overwritten |= other.overwritten;
        for (loaded, with) in self.loaded.iter_mut().zip(other.loaded) {
            *loaded |= with;
        }
        self.dx.extend(&other.dx);
        self.escaped |= other.escaped;
        if let Some(at) = other.exposed {
            self.expose(at);
        }
        self.pushed.extend(&other.pushed);
        self.built.extend(&other.built);
        self.on_push &= other.on_push;
        *self != before
    }
}

/// Whether the word at `at` shares a byte with the `bytes` from `start`, both
/// offsets from the entry `sp`.
fn word_overlaps(at: i16, start: i16, bytes: u16) -> bool {
    i32::from(at) < i32::from(start) + i32::from(bytes) && i32::from(start) < i32::from(at) + 2
}

/// What one walk over the instructions records.
#[derive(Default)]
struct Findings {
    accesses: Vec<(i16, u16)>,
    unknown: Option<&'static str>,
    /// An access through `sp` at an unknown offset that may reach the
    /// return address. What left `sp` there is the better reason, where it
    /// gave one.
    past_access: bool,
    written_to: i16,
    computed: Vec<(u64, &'static str)>,
    unproven: Vec<u64>,
    dx_read: BTreeSet<u64>,
    /// The writes to `dx` that reach a return, each with one such return.
    dx_returned: BTreeMap<u64, u64>,
    open: bool,
    /// The instruction being walked.
    at: u64,
    defaults: BTreeSet<(u64, &'static str)>,
    loaded_access: Option<u64>,
    same_ds: BTreeSet<u64>,
    changes: u8,
    unsure: bool,
    uses_frame: bool,
    interrupts: bool,
    opaque_with_frame: Vec<u64>,
    pushed_at: BTreeMap<u64, Pushes>,
    popped_back: BTreeMap<u64, bool>,
    /// The pushes whose word is loaded other than by such a `pop`.
    loaded_back: BTreeSet<u64>,
    /// Those of them whose word goes to a register it was not read from.
    loaded_elsewhere: BTreeSet<u64>,
    unknown_pops: BTreeSet<u64>,
    restored: BTreeMap<u64, Vec<(&'static str, u64)>>,
}

impl Findings {
    fn unknown(&mut self, why: &'static str) {
        self.unknown.get_or_insert(why);
    }

    /// An unknown that also means the function may not end at its returns.
    fn leaves(&mut self, why: &'static str) {
        self.open = true;
        self.unknown(why);
    }
}

/// The evaluation of one instruction's operands.
struct Operands<'a> {
    before: &'a State,
    found: &'a mut Findings,
    /// The stack slot the last word loaded came from.
    loaded: Option<i16>,
    /// Every load from the stack: the slot and how many bytes of it.
    loads: Vec<(i16, u16)>,
}

impl Operands<'_> {
    fn register(&mut self, slice: &RegisterSlice) -> Held {
        let Some(index) = root(slice) else {
            self.found
                .unknown("a register that is not followed is read");
            return Held::Lost;
        };
        if index == DX {
            self.found.dx_read.extend(&self.before.dx);
        }
        let held = self.before.registers[index];
        self.found.uses_frame |= held.is_caller_frame();
        // A byte of an address is part of one.
        match held {
            Held::Stack { .. } if slice.bits != 16 => Held::Derived,
            held if slice.bits != 16 => held.plain(),
            held => held,
        }
    }

    /// The result of arithmetic on `operands` that is not followed.
    fn arithmetic(&mut self, operands: &[Held]) -> Held {
        let operands: Vec<Held> = operands.iter().map(|held| held.plain()).collect();
        if operands.iter().any(|held| {
            matches!(
                held,
                Held::Stack {
                    at: 0..,
                    relative: false
                }
            )
        }) {
            self.found
                .unknown("a stack address is used in arithmetic that is not followed");
        }
        if operands.iter().any(|held| held.is_stack_address()) {
            Held::Derived
        } else if operands.contains(&Held::Lost) {
            Held::Lost
        } else if operands.contains(&Held::Reloaded) {
            Held::Reloaded
        } else if operands.contains(&Held::Loaded) {
            Held::Loaded
        } else {
            Held::Other
        }
    }

    fn value(&mut self, value: &Value) -> Held {
        match value {
            Value::Constant { .. } => Held::Other,
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => self.register(slice),
                Location::Memory { address, bits } => self.load(address, *bits),
            },
            Value::Address { address, .. } => self.address(address),
            Value::Extend { value, .. } => {
                let held = self.value(value);
                self.arithmetic(&[held])
            }
            Value::Binary {
                op, left, right, ..
            } => self.binary(*op, left, right),
            Value::Select {
                when_true,
                when_false,
                ..
            } => {
                let arms = [self.value(when_true), self.value(when_false)];
                if arms[0] == arms[1] {
                    arms[0]
                } else {
                    self.arithmetic(&arms)
                }
            }
            _ => {
                self.found.unknown("an operand form is not followed");
                Held::Lost
            }
        }
    }

    fn binary(&mut self, op: BinaryOp, left: &Value, right: &Value) -> Held {
        // Zeroes, whatever the register held.
        if matches!(op, BinaryOp::Xor | BinaryOp::Subtract) && left == right {
            return Held::Other;
        }
        let constant = |value: &Value| match value {
            // Sixteen-bit arithmetic keeps the low word.
            Value::Constant { value, .. } => Some(*value as u16 as i16),
            _ => None,
        };
        let followed = match op {
            BinaryOp::Add => constant(right)
                .map(|by| (left, by))
                .or_else(|| constant(left).map(|by| (right, by))),
            BinaryOp::Subtract => constant(right).map(|by| (left, by.wrapping_neg())),
            _ => None,
        };
        match followed {
            Some((from, by)) => self.value(from).offset(by),
            None => {
                let operands = [self.value(left), self.value(right)];
                self.arithmetic(&operands)
            }
        }
    }

    /// The registers of `address`: the base, the index, and whether an index
    /// takes part in a stack address.
    fn parts(&mut self, address: &EffectiveAddress) -> (Held, Option<Held>, bool) {
        let base = address.base.as_ref().map(|slice| self.register(slice));
        let index = address.index.as_ref().map(|slice| self.register(slice));
        // A loaded word may be a frame pointer: in the stack segment an
        // index of one counts too.
        let stack = |held: Option<Held>| {
            held.is_some_and(|held| {
                held.is_stack_address()
                    || in_stack_segment(address)
                        && matches!(held.plain(), Held::Reloaded | Held::Loaded)
            })
        };
        let indexed = index.is_some() && (stack(base) || stack(index));
        (base.unwrap_or(Held::Other), index, indexed)
    }

    /// The value of `address` itself, as `lea` computes it.
    fn address(&mut self, address: &EffectiveAddress) -> Held {
        let (base, index, _) = self.parts(address);
        let moved = base.offset(address.displacement as u16 as i16);
        match index {
            Some(index) => self.arithmetic(&[moved, index]),
            None => moved,
        }
    }

    /// What a load from `address` gives.
    fn load(&mut self, address: &EffectiveAddress, bits: u16) -> Held {
        match self.access(address, bits) {
            Place::Slot(at) => {
                self.loaded = (bits == 16).then_some(at);
                self.loads.push((at, bits.div_ceil(8)));
                match self.before.slots.get(&at) {
                    Some(&held) if bits == 16 => held,
                    Some(&held) if held.is_stack_address() => Held::Derived,
                    _ => Held::Reloaded,
                }
            }
            Place::Alias(_) | Place::Anywhere => Held::Reloaded,
            Place::Elsewhere => {
                let (base, index, _) = self.parts(address);
                let parts = [base, index.unwrap_or(Held::Other)].map(Held::plain);
                if parts.contains(&Held::Lost) {
                    Held::Lost
                } else if parts == [Held::Other; 2] {
                    Held::Other
                } else {
                    Held::Loaded
                }
            }
        }
    }

    /// Record an access, and hand back where it goes.
    fn access(&mut self, address: &EffectiveAddress, bits: u16) -> Place {
        let (base, index, indexed) = self.parts(address);
        if address.segment.is_none() && self.before.loaded[usize::from(in_stack_segment(address))] {
            self.found.loaded_access.get_or_insert(self.found.at);
        }
        if address.segment.is_none()
            && let Some(register) = &address.base
        {
            if register.root == "x86_16_bp" {
                // The caller's frame, which a fragment reads, is stack.
                let followed = |held: Held| held.plain() != Held::Other;
                if !base.is_caller_frame() && !followed(base) && !index.is_some_and(followed) {
                    self.found.defaults.insert((self.found.at, "ss"));
                }
            } else if register.root != crate::ir::X86_16_STACK_POINTER
                && (base.is_stack_address() || index.is_some_and(Held::is_stack_address))
            {
                self.found.defaults.insert((self.found.at, "ds"));
            }
        }
        let stack = in_stack_segment(address);
        if indexed {
            self.found.unknown("a stack access is indexed");
            return Place::Anywhere;
        }
        let bytes = bits.div_ceil(8);
        let displaced = address.displacement as u16 as i16;
        match base.plain() {
            Held::Derived => {
                self.found
                    .unknown("an access goes through a stack address at an unknown offset");
                Place::Anywhere
            }
            Held::Stack {
                at,
                relative: false,
            } => {
                let at = at.wrapping_add(displaced);
                if stack {
                    self.found.accesses.push((at, bytes));
                    Place::Slot(at)
                } else {
                    if i32::from(at) + i32::from(bytes) > 0 {
                        self.found
                            .unknown("a stack address is used with another segment");
                    }
                    Place::Alias(at)
                }
            }
            // Past a call, an instruction that is not lifted or a probe of
            // an unknown size. Below where `sp` was left, nothing lawfully
            // reaches the return address.
            Held::Stack { at, relative: true } => {
                if i32::from(at.wrapping_add(displaced)) + i32::from(bytes) > 0 {
                    self.found.past_access = true;
                    Place::Anywhere
                } else {
                    Place::Elsewhere
                }
            }
            Held::Reloaded | Held::Loaded if stack => {
                self.found
                    .unknown("a stack access goes through a word read from the stack");
                Place::Anywhere
            }
            // An absolute address is no place in the frame.
            _ if stack && address.base.is_some() => Place::Anywhere,
            _ => Place::Elsewhere,
        }
    }

    /// Why the return at `address`, `far` or near, is none, if it is none.
    /// One that is not proven to be one is recorded as such.
    fn returns(&mut self, address: u64, far: bool) -> Option<&'static str> {
        let holds = |at, word| self.before.slots.get(&at) == Some(&Held::Original(word));
        let kept = holds(0, Original::ReturnLow) && (!far || holds(2, Original::ReturnHigh));
        let proven = match self.before.registers[SP] {
            Held::Stack {
                at: 0,
                relative: false,
            } => !self.before.overwritten,
            Held::Stack {
                relative: false, ..
            }
            | Held::Stack {
                at: ..0,
                relative: true,
            } => return Some(MOVED),
            // Words pushed since are not there.
            Held::Stack { .. } | Held::Lost => false,
            Held::Reloaded => {
                self.found
                    .unknown("sp at a return is a word read from the stack");
                false
            }
            Held::Other | Held::Derived | Held::Loaded | Held::Original(_) | Held::MovedBp(_) => {
                return Some(UNKNOWN_SP);
            }
        };
        if !kept {
            return Some(REPLACED);
        }
        if !proven {
            self.found.unproven.push(address);
        }
        // Only where `sp` is back is it known to be the function returning:
        // another may be code a call that does not come back is followed by.
        let entry_sp = Held::Stack {
            at: 0,
            relative: false,
        };
        if self.before.registers[SP] == entry_sp {
            for (bit, index, entry) in KEPT {
                match self.before.registers[index] {
                    Held::Original(held) if held == entry => {}
                    Held::Reloaded | Held::Lost => self.found.unsure = true,
                    _ => self.found.changes |= 1 << bit,
                }
            }
            if self.before.loaded[1] {
                self.found.changes |= SS_CHANGED;
            }
        }
        None
    }
}

fn root(slice: &RegisterSlice) -> Option<usize> {
    ROOTS.iter().position(|&name| slice.root == name)
}

/// The whole of the 16-bit register `root`.
fn word(root: &str) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits: 16,
    }
}

/// Give `destination` the word `held`.
fn assign(
    destination: &Location,
    held: Held,
    operands: &mut Operands<'_>,
    after: &mut State,
    writes: &mut Vec<(usize, Held)>,
    stores: &mut Vec<(Place, u16, Held, bool, bool)>,
) {
    match destination {
        Location::Register { slice } => match root(slice) {
            Some(index) if slice.bits == 16 => writes.push((index, held)),
            Some(index) => {
                let kept = operands.before.registers[index];
                writes.push((index, operands.arithmetic(&[kept, held])));
            }
            None => operands
                .found
                .unknown("a register that is not followed is written"),
        },
        Location::Memory { address, bits } => {
            let place = operands.access(address, *bits);
            if let Place::Slot(at) = place {
                let end = at.saturating_add(bits.div_ceil(8) as i16);
                operands.found.written_to = operands.found.written_to.max(end);
            }
            // A constant address is none that was handed on.
            let pointed = address.base.is_some() || address.index.is_some();
            let through = address.base.as_ref().is_some_and(|base| {
                base.root != crate::ir::X86_16_STACK_POINTER && base.root != "x86_16_bp"
            });
            stores.push((place, *bits, held, pointed, through));
            // A word pushed is handed on only by the call that finds it
            // there, which it does where its place is known.
            let pushed = address
                .base
                .as_ref()
                .is_some_and(|base| base.root == crate::ir::X86_16_STACK_POINTER);
            if pushed && matches!(place, Place::Slot(_)) {
                if held.reaches_parameters() {
                    after.escape(held, operands.found);
                }
            } else {
                after.hand_on(held, operands.found);
            }
        }
    }
}

fn step(
    state: &mut State,
    address: u64,
    effects: &[Effect],
    blocks: &BTreeMap<u64, usize>,
    far: &dyn Fn(u64) -> bool,
    known: Option<X86_16Opaque>,
    found: &mut Findings,
) {
    found.at = address;
    let calls = effects
        .iter()
        .any(|effect| matches!(effect, Effect::Call { .. }));
    let modelled = effects.iter().find_map(|effect| match effect {
        Effect::AbiCall {
            convention: CallConvention::X86_16(call),
            ..
        } => call.site.map(|site| (*call, site)),
        _ => None,
    });
    // Moving `bp` by a constant uses nothing of the frame.
    let moves_frame = effects.iter().any(|effect| {
        matches!(
            effect,
            Effect::Write {
                destination: Location::Register { slice },
                value: Value::Binary {
                    op: BinaryOp::Add | BinaryOp::Subtract,
                    left,
                    right,
                    ..
                },
                ..
            } if root(slice) == Some(BP)
                && slice.bits == 16
                && matches!(left.as_ref(), Value::Read { location }
                    if matches!(location.as_ref(), Location::Register { slice } if root(slice) == Some(BP)))
                && matches!(right.as_ref(), Value::Constant { .. })
        )
    });
    let used_frame = found.uses_frame;
    let mut after = state.clone();
    let mut operands = Operands {
        before: state,
        found,
        loaded: None,
        loads: Vec::new(),
    };
    // The words read from the stack into a register, and the register
    // whose value is pushed, where one is.
    let mut popped: Vec<(i16, usize)> = Vec::new();
    let mut source = None;
    let mut writes: Vec<(usize, Held)> = Vec::new();
    let mut opaque = false;
    // The stack writes: where, how wide and what.
    let mut stores: Vec<(Place, u16, Held, bool, bool)> = Vec::new();
    for effect in effects {
        match effect {
            // The stack pointer after a modelled call is the call's to say.
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } if modelled.is_some() && root(slice) == Some(SP) => {}
            Effect::Write {
                destination, value, ..
            } => {
                // Pushing `bp` saves it and uses nothing.
                let saves_frame = matches!(
                    (destination, value),
                    (Location::Memory { address, .. }, Value::Read { location })
                        if address.base.as_ref().is_some_and(|base| {
                            base.root == crate::ir::X86_16_STACK_POINTER
                        }) && matches!(
                            location.as_ref(),
                            Location::Register { slice } if root(slice) == Some(BP)
                        )
                );
                operands.loaded = None;
                let held = if saves_frame {
                    operands.before.registers[BP]
                } else {
                    operands.value(value)
                };
                let pushed_here = operands.before.on_push
                    || matches!(
                        operands.before.registers[SP],
                        Held::Stack { at, relative }
                            if operands.before.words.get(&(relative, at))
                                .is_some_and(|word| word.sure)
                    );
                if operands.loaded.is_none()
                    && !pushed_here
                    && matches!(value, Value::Read { location }
                    if matches!(location.as_ref(), Location::Memory { address, .. }
                        if address.base.as_ref().is_some_and(|base| {
                            base.root == crate::ir::X86_16_STACK_POINTER
                        })))
                {
                    operands.found.unknown_pops.insert(address);
                }
                let register = |location: &Location| match location {
                    Location::Register { slice } if slice.bits == 16 => root(slice),
                    _ => None,
                };
                if let (Some(into), Some(slot), Value::Read { location }) =
                    (register(destination), operands.loaded, value)
                    && matches!(location.as_ref(), Location::Memory { .. })
                {
                    popped.push((slot, into));
                }
                assign(
                    destination,
                    held,
                    &mut operands,
                    &mut after,
                    &mut writes,
                    &mut stores,
                );
                if let (Location::Memory { address, bits: 16 }, Value::Read { location }) =
                    (destination, value)
                    && address
                        .base
                        .as_ref()
                        .is_some_and(|base| base.root == crate::ir::X86_16_STACK_POINTER)
                {
                    source = register(location);
                }
            }
            Effect::X86RotateCarry {
                destination, count, ..
            } => {
                let held = [
                    operands.value(&Value::Read {
                        location: Box::new(destination.clone()),
                    }),
                    operands.value(count),
                ];
                let held = operands.arithmetic(&held);
                assign(
                    destination,
                    held,
                    &mut operands,
                    &mut after,
                    &mut writes,
                    &mut stores,
                );
            }
            Effect::X86CountBranch {
                target, counter, ..
            } => {
                operands.register(counter);
                if !blocks.contains_key(target) {
                    operands.found.leaves("control leaves the function");
                }
            }
            // A software interrupt may read any register it changes, so a
            // stack address in one escapes and may be written through.
            Effect::BoundedOpaque {
                registers,
                x86_16: Some(x86_16),
                ..
            } if matches!(x86_16.kind, X86_16EffectKind::Interrupt { .. }) => {
                for slice in &x86_16.reads {
                    operands.register(slice);
                }
                let named = |index: usize| registers.iter().any(|name| name == ROOTS[index]);
                operands.found.interrupts = true;
                // `int 10h` changes `bp` and writes nothing through it.
                after.hand_out(|index| index != BP && named(index), true, operands.found);
                for index in (0..ROOTS.len()).filter(|&index| named(index)) {
                    after.registers[index] = Held::Other;
                }
                after.forget_exposed();
                after.loaded[0] = true;
                after.dx.clear();
            }
            // A port or the interrupt flag: at most the register read
            // from the port changes.
            Effect::BoundedOpaque {
                registers,
                x86_16: Some(x86_16),
                ..
            } if matches!(
                x86_16.kind,
                X86_16EffectKind::Port | X86_16EffectKind::InterruptFlag
            ) =>
            {
                for slice in &x86_16.reads {
                    operands.register(slice);
                }
                for (index, root) in ROOTS.iter().enumerate() {
                    if registers.iter().any(|register| register == root) {
                        let held = operands.before.registers[index];
                        after.registers[index] = operands.arithmetic(&[held]);
                    }
                }
            }
            // A string instruction names the index registers it goes
            // through: `si` to read, `di` to read or, where the effect
            // writes memory, to store. How far it reaches is not known.
            Effect::BoundedOpaque {
                registers,
                memory,
                x86_16: Some(x86_16),
                ..
            } if matches!(x86_16.kind, X86_16EffectKind::String { .. }) => {
                let named = |index: usize| registers.iter().any(|name| name == ROOTS[index]);
                for slice in &x86_16.reads {
                    operands.register(slice);
                }
                for index in [SI, DI] {
                    let held = operands.before.registers[index];
                    if named(index) && held.is_stack_address() {
                        operands
                            .found
                            .unknown("a string instruction goes through a stack address");
                        after.overwritten |= *memory;
                    }
                }
                // A source in the default segment.
                let from_ds = matches!(
                    x86_16.kind,
                    X86_16EffectKind::String {
                        source: Some(X86_16Segment::Ds),
                        ..
                    }
                );
                if from_ds && operands.before.loaded[0] {
                    operands.found.loaded_access.get_or_insert(address);
                }
                if *memory {
                    // STOS names no source: what it stores is `ax`.
                    if !named(SI) {
                        let held = operands.before.registers[AX];
                        after.hand_on(held, operands.found);
                    }
                    after.forget_exposed();
                }
                for (index, root) in ROOTS.iter().enumerate() {
                    if registers.iter().any(|name| name == root) {
                        let held = operands.before.registers[index];
                        after.registers[index] = if index == AX {
                            Held::Loaded
                        } else {
                            operands.arithmetic(&[held])
                        };
                    }
                }
            }
            // Flags are not followed.
            Effect::X86FlagUpdate { .. } => {}
            Effect::Flags { left, right, .. } => {
                operands.value(left);
                operands.value(right);
            }
            Effect::X86WideMultiply {
                multiplier,
                bits,
                registers,
                ..
            } => {
                let held = [
                    operands.value(multiplier),
                    operands.register(&word(registers.accumulator())),
                ];
                let held = operands.arithmetic(&held);
                writes.push((AX, held));
                if *bits != 8 {
                    writes.push((DX, held));
                }
            }
            Effect::X86Divide {
                divisor,
                bits,
                registers,
                ..
            } => {
                let mut held = vec![
                    operands.value(divisor),
                    operands.register(&word(registers.accumulator())),
                ];
                if *bits != 8 {
                    held.push(operands.register(&word(registers.data())));
                }
                let held = operands.arithmetic(&held);
                writes.push((AX, held));
                if *bits != 8 {
                    writes.push((DX, held));
                }
            }
            Effect::X86BitCount {
                destination,
                source,
                ..
            } => {
                let held = operands.value(source);
                let held = operands.arithmetic(&[held]);
                match root(destination) {
                    Some(index) => writes.push((index, held)),
                    None => operands
                        .found
                        .unknown("a register that is not followed is written"),
                }
            }
            Effect::Branch { target, .. } => match target {
                ControlTarget::Direct { address } => {
                    if !blocks.contains_key(address) {
                        operands.found.leaves("control leaves the function");
                    }
                }
                ControlTarget::Indirect { value } => {
                    let held = operands.value(value);
                    after.hand_on(held, operands.found);
                }
            },
            Effect::Call { target } => {
                operands.found.unknown("the function has calls");
                if let ControlTarget::Indirect { value } = target {
                    operands.value(value);
                }
            }
            Effect::AbiCall { target, .. } if modelled.is_some() => {
                if let ControlTarget::Indirect { value } = target {
                    operands.value(value);
                }
            }
            Effect::Opaque { .. } => opaque = true,
            Effect::Return { .. } => {
                if let Some(why) = operands.returns(address, far(address)) {
                    operands.found.computed.push((address, why));
                } else {
                    for index in [AX, DX] {
                        let held = operands.before.registers[index];
                        after.hand_on(held, operands.found);
                    }
                    if operands.before.registers[DX] != Held::Original(Original::Dx) {
                        for &write in &operands.before.dx {
                            operands.found.dx_returned.entry(write).or_insert(address);
                        }
                    }
                }
            }
            Effect::Nop => {}
            // The base of a loaded segment register: the write beside it
            // says what the stack needs to know.
            Effect::BoundedOpaque {
                x86_16: Some(x86_16),
                ..
            } if matches!(x86_16.kind, X86_16EffectKind::SegmentLoaded { .. }) => {}
            _ => opaque = true,
        }
    }
    let loads = operands.loads;
    for &(place, bits, held, pointed, through) in &stores {
        if pointed && !matches!(place, Place::Slot(_)) {
            after.forget_exposed();
        }
        after.store(place, bits, held);
        if through
            && let Place::Slot(at) = place
            && at < state.frame()
        {
            after.built.insert(at);
        }
    }
    for &(index, held) in &writes {
        // Whatever `sp` was set to, words pushed from here on count.
        after.registers[index] = if index == SP && held == Held::Lost {
            Held::PAST
        } else {
            held
        };
        if index == DX {
            after.dx = BTreeSet::from([address]);
        }
        if index == DS {
            let entry = Held::Original(Original::Ds);
            after.loaded[0] = held != entry;
            if held == entry && state.registers[DS] == entry {
                found.same_ds.insert(address);
            }
        }
        if index == SS {
            after.loaded[1] = true;
            found.leaves("the stack segment is changed");
        }
    }
    // A push stores a word where it leaves `sp`.
    let (from, to) = (state.registers[SP], after.registers[SP]);
    // A pushed word is read wherever it is loaded, except by the `pop` that
    // gives it back to the register it was pushed from.
    let below = match to {
        Held::Stack {
            at,
            relative: false,
        } if from != to => Some(at),
        _ => None,
    };
    for (at, bytes) in loads {
        for (&(_, word_at), word) in state
            .words
            .iter()
            .filter(|&(&(relative, word_at), _)| !relative && word_overlaps(word_at, at, bytes))
        {
            let restored = below.is_some_and(|below| word_at < below)
                && word
                    .register
                    .is_some_and(|register| popped.contains(&(word_at, register)));
            if !restored {
                found.loaded_back.extend(&word.by);
            }
            if word.sure
                && word.register.is_some_and(|register| {
                    popped
                        .iter()
                        .any(|&(slot, into)| slot == word_at && into != register)
                })
            {
                found.loaded_elsewhere.extend(&word.by);
            }
        }
    }
    match to {
        Held::Stack { at, relative } if from != to => {
            after.leave(relative, at, Some((address, &popped)), found);
            if !relative {
                after.drop_relative();
            }
        }
        Held::Stack { .. } => {}
        _ => after.drop_relative(),
    }
    if let (
        Held::Stack {
            at: from,
            relative: left,
        },
        Held::Stack {
            at: to,
            relative: right,
        },
    ) = (from, to)
        && left == right
    {
        let mut pushed = |at| {
            let by = BTreeSet::from([address]);
            after.words.insert(
                (left, at),
                Pushed {
                    by,
                    register: source,
                    sure: true,
                },
            );
        };
        if left {
            // What lies at a relative offset has no place among `stores`.
            let writes = stores.iter().any(|&(.., pointed, _)| pointed);
            if from.wrapping_sub(to) == 2 && writes {
                pushed(to);
            }
        } else {
            for &(place, ..) in &stores {
                if let Place::Slot(at) = place
                    && (to..from).contains(&at)
                {
                    pushed(at);
                    after.pushed.insert(at);
                }
            }
        }
    }
    if effects
        .iter()
        .flat_map(super::x86_16_interrupts::register_writes)
        .any(|(slice, _)| slice.root == crate::ir::X86_16_STACK_POINTER)
    {
        after.on_push = matches!(
            effects,
            [
                Effect::Write {
                    destination: Location::Memory { .. },
                    ..
                },
                Effect::Write {
                    value: Value::Binary {
                        op: BinaryOp::Subtract,
                        ..
                    },
                    ..
                }
            ]
        );
    }
    if moves_frame {
        found.uses_frame = used_frame;
    }
    if calls || modelled.is_some() {
        after.call(modelled, known, found);
    } else if opaque {
        // A call's own opaque effect says only that the call is not
        // modelled, which the branch above stands for.
        found.unknown("an instruction is not lifted");
        if state.registers[BP].is_caller_frame() {
            found.opaque_with_frame.push(address);
        }
        after.registers = [Held::Lost; ROOTS.len()];
        after.dx.clear();
        after.registers[SP] = Held::PAST;
        after.drop_relative();
        after.on_push = false;
    }
    *state = after;
}

/// Read the stack evidence of the function entered at `entry`.
///
/// `far` says of the return at an address whether it pops a segment too.
pub(crate) fn evidence(
    blocks: &[IrBlock],
    entry: u64,
    far: &dyn Fn(u64) -> bool,
    opaque_calls: &BTreeMap<u64, X86_16Opaque>,
) -> StackEvidence {
    let starts: BTreeMap<u64, usize> = blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let mut entering: Vec<Option<State>> = vec![None; blocks.len()];
    let mut work = BTreeSet::new();
    if let Some(&first) = starts.get(&entry) {
        entering[first] = Some(State::entry());
        work.insert(first);
    }
    // Every register and set only climbs, so the states settle. What this
    // walk records of states that are not final yet is discarded.
    let mut discarded = Findings::default();
    let mut conflict = false;
    while let Some(index) = work.pop_first() {
        let Some(mut state) = entering[index].clone() else {
            continue;
        };
        for instruction in &blocks[index].instructions {
            step(
                &mut state,
                instruction.address,
                &instruction.effects,
                &starts,
                far,
                opaque_calls.get(&instruction.address).copied(),
                &mut discarded,
            );
        }
        state.pushed.clear();
        for successor in &blocks[index].successors {
            let Some(&next) = starts.get(successor) else {
                continue;
            };
            let changed = match &mut entering[next] {
                Some(known) => {
                    conflict |= matches!(
                        (known.registers[SP], state.registers[SP]),
                        (
                            Held::Stack {
                                at: left,
                                relative: false
                            },
                            Held::Stack {
                                at: right,
                                relative: false
                            }
                        ) if left != right
                    );
                    known.join(&state)
                }
                unknown => {
                    *unknown = Some(state.clone());
                    true
                }
            };
            if changed {
                work.insert(next);
            }
        }
    }
    let mut found = Findings::default();
    if !starts.contains_key(&entry) {
        found.leaves("the function has no code at its entry");
    }
    for (block, state) in blocks.iter().zip(entering) {
        let Some(mut state) = state else {
            continue;
        };
        for instruction in &block.instructions {
            step(
                &mut state,
                instruction.address,
                &instruction.effects,
                &starts,
                far,
                opaque_calls.get(&instruction.address).copied(),
                &mut found,
            );
        }
        // A rejected return, an unresolved jump and `iret` all end a block
        // that goes nowhere.
        if block.successors.is_empty()
            && !block.instructions.last().is_some_and(|last| {
                last.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::Return { .. } | Effect::Call { .. } | Effect::AbiCall { .. }
                    )
                })
            })
        {
            found.open = true;
        }
        if block
            .successors
            .iter()
            .any(|successor| !starts.contains_key(successor))
        {
            found.leaves("control leaves the function");
        }
    }
    StackEvidence {
        accesses: found.accesses,
        written_to: found.written_to,
        unknown: found.unknown.or_else(|| {
            found
                .past_access
                .then_some("an access goes through a stack address at an unknown offset")
        }),
        open: found.open || !found.computed.is_empty(),
        defaults: found.defaults,
        computed: found.computed,
        unproven: found.unproven,
        loaded_access: found.loaded_access,
        same_ds: found.same_ds,
        unread_dx: found
            .dx_returned
            .iter()
            .find(|(write, _)| !found.dx_read.contains(write))
            .map(|(_, &at)| at),
        interrupts: found.interrupts,
        conflict,
        changes: found.changes,
        unsure: found.unsure,
        uses_frame: found.uses_frame,
        opaque_with_frame: found.opaque_with_frame,
        pushed_at: found.pushed_at,
        read_pushes: found.loaded_back,
        moved_pushes: found.loaded_elsewhere,
        unknown_pops: found.unknown_pops,
        popped_back: found.popped_back,
        unread: BTreeSet::new(),
        restored: found.restored,
    }
}

/// Give the addresses without a segment in `effects` their default one,
/// `segment`: those based on `bp` for `ss`, those based on another register
/// than `sp` for `ds`.
pub(crate) fn name_segment(effects: &mut [Effect], segment: &str) {
    for effect in effects {
        match effect {
            Effect::Write {
                destination, value, ..
            } => {
                name_location(destination, segment);
                name_value(value, segment);
            }
            Effect::Flags { left, right, .. } => {
                name_value(left, segment);
                name_value(right, segment);
            }
            Effect::X86BitCount { source, .. } => name_value(source, segment),
            Effect::X86RotateCarry {
                destination, count, ..
            } => {
                name_location(destination, segment);
                name_value(count, segment);
            }
            Effect::X86Divide { divisor, .. } => name_value(divisor, segment),
            Effect::X86WideMultiply { multiplier, .. } => name_value(multiplier, segment),
            Effect::Branch {
                target: ControlTarget::Indirect { value },
                ..
            }
            | Effect::Call {
                target: ControlTarget::Indirect { value },
            }
            | Effect::AbiCall {
                target: ControlTarget::Indirect { value },
                ..
            } => name_value(value, segment),
            _ => {}
        }
    }
}

fn name_value(value: &mut Value, segment: &str) {
    match value {
        Value::Read { location } => name_location(location, segment),
        Value::Extend { value, .. } => name_value(value, segment),
        Value::Binary { left, right, .. } => {
            name_value(left, segment);
            name_value(right, segment);
        }
        Value::Select {
            when_true,
            when_false,
            ..
        } => {
            name_value(when_true, segment);
            name_value(when_false, segment);
        }
        _ => {}
    }
}

fn name_location(location: &mut Location, segment: &str) {
    let Location::Memory { address, .. } = location else {
        return;
    };
    let named = address.segment.is_none()
        && address.base.as_ref().is_some_and(|base| match segment {
            "ss" => base.root == "x86_16_bp",
            _ => base.root != "x86_16_bp" && base.root != crate::ir::X86_16_STACK_POINTER,
        });
    if named {
        address.segment = Some(segment.to_owned());
        // As the lifter records a segment override.
        address.linear_bits = Some(32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{InstructionIr, LiftStatus};

    #[test]
    fn what_is_computed_from_an_unknown_word_is_not_other() {
        let state = State::entry();
        let mut found = Findings::default();
        let mut operands = Operands {
            before: &state,
            found: &mut found,
            loaded: None,
            loads: Vec::new(),
        };
        for held in [
            Held::Derived,
            Held::Reloaded,
            Held::Loaded,
            Held::Lost,
            Held::Original(Original::ReturnLow),
        ] {
            assert_ne!(operands.arithmetic(&[Held::Other, held]), Held::Other);
            assert_ne!(held.offset(1), Held::Other);
            assert_ne!(held.join(Held::Other), Held::Other);
        }
        assert_eq!(operands.arithmetic(&[Held::Other; 2]), Held::Other);
    }

    #[test]
    fn an_effect_that_is_not_recognised_leaves_the_state_unknown() {
        let instruction = |address, effect| InstructionIr {
            address,
            size: 1,
            bytes: Default::default(),
            status: LiftStatus::Exact,
            effects: vec![effect],
            pe_import: None,
        };
        let load = Effect::X86LoadAh;
        let blocks = [IrBlock {
            start: 0,
            instructions: vec![
                instruction(0, load),
                instruction(1, Effect::Return { stack_pop_bytes: 0 }),
            ],
            successors: Vec::new(),
        }];
        let found = evidence(&blocks, 0, &|_| false, &BTreeMap::new());
        assert_eq!(found.unknown, Some("an instruction is not lifted"));
        assert_eq!(found.unproven, [1]);
        assert!(found.computed.is_empty());
    }
}
