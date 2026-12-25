//! The stack arguments of a call whose words lie at the stack pointer of
//! the call, one argument to a word: the values the last stores to those
//! words before the call wrote (the pushes that set the call up).

use super::super::hir::{ArgLoc, CallSite, Function, Op, ValueId};
use super::{ArgPlace, Confidence, Frame, MAX_STORE_WALK, RecoveredArg, entry_stack_offset};

/// How many argument words a call is looked at for.
#[derive(Debug, Clone, Copy)]
pub(super) enum WordCount {
    /// The call's evidence says it passes this many.
    Fixed(usize),
    /// Nothing says: at most this many are shown, from the first word up
    /// to the first one that is not found or that the function reads back.
    Guess(usize),
}

/// The leading stack arguments of the call at `site` that are found: the
/// words of `word_bytes` bytes starting `base` bytes above the stack
/// pointer at the call, each shown with `confidence`. None without a
/// `frame` or a known stack pointer at the call.
pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    word_bytes: u32,
    base: u32,
    count: WordCount,
    confidence: Confidence,
) -> Vec<RecoveredArg> {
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
    let Some(sp_at_call) = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(frame.sp))
        .and_then(|arg| entry_stack_offset(function, arg.value, frame.sp))
    else {
        return Vec::new();
    };
    let width = i64::from(word_bytes);
    let first = sp_at_call.wrapping_add(i64::from(base));
    // The last store to each word before the call. The walk ends at the
    // previous call, at a join, or at anything else that is not a store.
    // A store that writes part of a word not yet found leaves that word
    // unknown.
    let mut slots: Vec<Option<Option<ValueId>>> = vec![None; wanted];
    let mut memory = site.mem;
    for _ in 0..MAX_STORE_WALK {
        let Some(Op::Store { mem_in, addr, v }) =
            function.values.get(memory as usize).map(|value| &value.op)
        else {
            break;
        };
        if let Some(offset) = entry_stack_offset(function, *addr, frame.sp) {
            let relative = offset.wrapping_sub(first);
            let bytes = i64::from(function.value(*v).bits.div_ceil(8));
            for (slot, found) in slots.iter_mut().enumerate() {
                let start = width * slot as i64;
                if found.is_some() || relative >= start + width || relative + bytes <= start {
                    continue;
                }
                *found = Some((relative == start && bytes == width).then_some(*v));
            }
        } else if fixed {
            // A store to an address not known to be outside the words may
            // have changed one of them.
            break;
        }
        memory = *mem_in;
    }
    let mut args = Vec::new();
    for (index, slot) in slots.iter().enumerate() {
        let Some(Some(value)) = slot else {
            break;
        };
        // Without a fixed count only words no load reads back are shown.
        if !fixed && !frame.is_outgoing(first + width * index as i64, width) {
            break;
        }
        args.push(RecoveredArg {
            place: ArgPlace::Stack {
                offset: base + word_bytes * index as u32,
            },
            value: *value,
            confidence,
            float: None,
        });
    }
    args
}
