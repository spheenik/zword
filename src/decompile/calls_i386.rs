//! Arguments of a 32-bit x86 Windows call (`CallConvention::I386`, IR
//! schema 49; see `crate::x86_32_abi`).
//!
//! The register arguments are the convention's (ECX for `__thiscall`, ECX
//! and EDX for `__fastcall`). The stack arguments are the words at the
//! stack pointer of the call (`super::stack_words`). When the call's
//! evidence fixes how many words it passes, a word whose store is not
//! found makes the argument list incomplete.

use std::collections::BTreeSet;

use crate::ir::{CallConvention, I386Basis, I386Call};

use super::super::hir::{ArgLoc, CallSite, Function};
use super::super::origin::InsnIx;
use super::stack_words::{self, WordCount, Words};
use super::{
    ArgPlace, Confidence, Frame, MAX_STACK_ARGUMENTS, RecoveredArg, Source, narrow_argument,
    register,
};

/// Most stack words one call with a fixed count shows.
const MAX_STACK_WORDS: usize = 64;

pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    call: I386Call,
    calls_at: &BTreeSet<InsnIx>,
) -> (Vec<RecoveredArg>, Source) {
    let source = match (call.basis, call.stack_words) {
        (I386Basis::ImportPrototype, Some(_)) => Source::Prototype,
        (_, Some(_)) => Source::Summary,
        (_, None) => Source::Heuristic,
    };
    let confidence = match call.basis {
        I386Basis::CallerCleanup | I386Basis::CalleeReturns => Confidence::Medium,
        _ => Confidence::High,
    };
    let mut args = Vec::new();
    for root in call.kind.argument_registers() {
        let Some(var) = register(function, root) else {
            return (args, source);
        };
        let Some(arg) = site
            .args
            .iter()
            .find(|arg| arg.loc == ArgLoc::Register(var))
        else {
            return (args, source);
        };
        args.push(RecoveredArg {
            store: None,
            place: ArgPlace::Register(var),
            value: narrow_argument(function, arg.value, calls_at),
            confidence,
            float: None,
        });
    }
    // A guess shows stores the call may not take as arguments.
    let (count, confidence) = match call.stack_words {
        Some(words) => (
            WordCount::Fixed(usize::from(words).min(MAX_STACK_WORDS)),
            confidence,
        ),
        None => (WordCount::Guess(MAX_STACK_ARGUMENTS), Confidence::Low),
    };
    args.extend(stack_words::arguments(
        function,
        site,
        frame,
        Words {
            bytes: 4,
            base: 0,
            count,
            confidence,
        },
        &|_, _| None,
    ));
    (args, source)
}

/// The calls of a recovered table whose fixed argument count is not all
/// shown, by instruction address, with the reason the function is partial
/// for it: an argument the call passes is not in the text.
pub(in crate::decompile) fn unlocated(
    function: &Function,
    table: &super::CallTable,
) -> Vec<(u64, String)> {
    table
        .calls
        .iter()
        .filter(|call| !call.tail && incomplete(call.convention, call.args.len()))
        .filter_map(|call| {
            let address = function.insns.get(call.instruction as usize)?.address;
            Some((
                address,
                "32-bit call arguments are not all located: a stack word the call passes is not shown"
                    .to_owned(),
            ))
        })
        .collect()
}

/// Whether a call with a fixed number of arguments shows fewer.
pub(super) fn incomplete(convention: Option<CallConvention>, shown: usize) -> bool {
    match convention {
        Some(CallConvention::I386(call)) => call.stack_words.is_some_and(|words| {
            shown < call.kind.argument_registers().len() + usize::from(words).min(MAX_STACK_WORDS)
        }),
        _ => false,
    }
}
