//! The stack arguments of a call whose words lie at the stack pointer of
//! the call, one argument to a word: the values the last stores to those
//! words before the call wrote (the pushes that set the call up).

use super::super::hir::{CallSite, Function, Op, RetLoc, ValueId};
use super::{
    ArgPlace, Confidence, Frame, MAX_STORE_WALK, RecoveredArg, entry_stack_offset, sp_at_call,
};

/// How many argument words a call is looked at for.
#[derive(Debug, Clone, Copy)]
pub(super) enum WordCount {
    /// The call's evidence says it passes this many.
    Fixed(usize),
    /// Nothing says: at most this many are shown, from the first word up
    /// to the first one that is not found or that the function reads back.
    Guess(usize),
}

/// Where the argument words of one call lie and how many are looked for.
#[derive(Debug, Clone, Copy)]
pub(super) struct Words {
    /// The bytes of one word.
    pub bytes: u32,
    /// How far above the stack pointer at the call the first word starts.
    pub base: u32,
    pub count: WordCount,
    /// What each argument is shown with.
    pub confidence: Confidence,
}

/// How the walk goes on beyond an earlier call.
#[derive(Debug, Clone, Copy)]
pub(super) struct Passed {
    /// Memory before that call.
    pub memory: ValueId,
    /// The lowest entry-relative offset the call leaves as it was: its own
    /// argument words and what lies below are its to change.
    pub floor: i64,
}

/// The leading stack arguments of the call at `site` that are found: the
/// words `words` names, above the stack pointer at the call. None without a
/// `frame` or a known stack pointer at the call. `pass` says whether the
/// walk may go on beyond an earlier call, given the value of that call and
/// the last word not yet found.
pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    words: Words,
    pass: &dyn Fn(ValueId, usize) -> Option<Passed>,
) -> Vec<RecoveredArg> {
    let Words {
        bytes: word_bytes,
        base,
        count,
        confidence,
    } = words;
    let (wanted, fixed) = match count {
        WordCount::Fixed(words) => (words, true),
        WordCount::Guess(words) => (words, false),
    };
    if wanted == 0 {
        return Vec::new();
    }
    let Some(frame) = frame else {
        return Vec::new();
    };
    let Some(sp_at_call) = sp_at_call(function, site, frame.sp) else {
        return Vec::new();
    };
    let width = i64::from(word_bytes);
    let first = sp_at_call.wrapping_add(i64::from(base));
    // The last store to each word before the call. The walk ends at a
    // join, at an earlier call it may not pass, or at anything else that is
    // not a store. A store that writes part of a word not yet found leaves
    // that word unknown.
    // Each word found is the value and the store that wrote it.
    let mut slots: Vec<Option<Option<(ValueId, ValueId)>>> = vec![None; wanted];
    let mut memory = site.mem;
    let mut floor = i64::MIN;
    for _ in 0..MAX_STORE_WALK {
        let Some(missing) = slots.iter().rposition(Option::is_none) else {
            break;
        };
        match function.values.get(memory as usize).map(|value| &value.op) {
            Some(Op::Store { mem_in, addr, v }) => {
                if let Some(offset) = entry_stack_offset(function, *addr, frame.sp) {
                    let relative = offset.wrapping_sub(first);
                    let bytes = i64::from(function.value(*v).bits.div_ceil(8));
                    for (slot, found) in slots.iter_mut().enumerate() {
                        let start = width * slot as i64;
                        if found.is_some()
                            || first + start < floor
                            || relative >= start + width
                            || relative + bytes <= start
                        {
                            continue;
                        }
                        *found =
                            Some((relative == start && bytes == width).then_some((*v, memory)));
                    }
                } else if fixed {
                    // A store to an address not known to be outside the
                    // words may have changed one of them.
                    break;
                }
                memory = *mem_in;
            }
            Some(&Op::CallResult {
                call,
                loc: RetLoc::Memory(_),
            }) => {
                let Some(passed) = pass(call, missing) else {
                    break;
                };
                floor = floor.max(passed.floor);
                memory = passed.memory;
            }
            _ => break,
        }
    }
    let mut args = Vec::new();
    for (index, slot) in slots.iter().enumerate() {
        let &Some(Some((value, store))) = slot else {
            break;
        };
        // Without a fixed count only words no load reads back are shown.
        if !fixed && !frame.is_outgoing(first + width * index as i64, width) {
            break;
        }
        args.push(RecoveredArg {
            store: Some(store),
            place: ArgPlace::Stack {
                offset: base + word_bytes * index as u32,
            },
            value,
            confidence,
            float: None,
        });
    }
    args
}
