//! Arguments of a modelled 16-bit x86 call (`CallConvention::X86_16`, profile
//! bit 89). Its evidence says how many words it passes
//! (`ir::X86_16Words`); they are the words at the stack pointer of the call
//! (`super::stack_words`), one 16-bit argument each, and are shown only where
//! the stores of all of them are found.

use crate::ir::{CallConvention, I386Basis, X86_16Call, X86_16WordsSource};

use super::super::hir::{CallSite, Function, Op, ValueId};
use super::stack_words::{self, Passed, WordCount, Words};
use super::{Confidence, Frame, RecoveredArg, Source, sp_at_call};

/// Most words one call shows.
const MAX_WORDS: u8 = 64;

/// Most earlier calls the walk passes one inside another.
const MAX_DEPTH: u8 = 8;

pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    call: X86_16Call,
) -> (Vec<RecoveredArg>, Source) {
    match words(function, site, frame, call, 0) {
        // Nothing shown where nothing is passed is a list; where the callee
        // also takes registers, it is none.
        Some(args) => (args, Source::Summary),
        None => (Vec::new(), Source::Unknown),
    }
}

/// Whether the call passes more than the `shown` words.
pub(super) fn incomplete(convention: Option<CallConvention>, shown: usize) -> bool {
    let Some(CallConvention::X86_16(call)) = convention else {
        return false;
    };
    call.site.is_none_or(|site| {
        site.callee.register_arguments
            || site
                .words
                .is_none_or(|words| shown < usize::from(words.count))
    })
}

/// All the stack words the call passes, where each is found.
fn words(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    call: X86_16Call,
    depth: u8,
) -> Option<Vec<RecoveredArg>> {
    let modelled = call.site?;
    let passed = modelled.words.filter(|words| words.count <= MAX_WORDS)?;
    let confidence = match modelled.basis {
        I386Basis::CalleeCode => Confidence::High,
        _ => Confidence::Medium,
    };
    // Words a callee does not read, which the caller removes, may be an
    // earlier call's whose removal was left to this one.
    let read = modelled
        .callee
        .accessed_words()
        .filter(|_| passed.source == X86_16WordsSource::CallerRemoves)
        .map(usize::from);
    let pass = |value: ValueId, missing: usize| {
        if read.is_some_and(|read| missing >= read) {
            return None;
        }
        pass(function, frame?, value, depth)
    };
    let args = stack_words::arguments(
        function,
        site,
        frame,
        Words {
            bytes: 2,
            base: base(call)?,
            count: WordCount::Fixed(usize::from(passed.count)),
            confidence,
        },
        &pass,
    );
    (args.len() == usize::from(passed.count)).then_some(args)
}

/// Where the first word lies above `sp` at the call: a `push cs; call near`
/// to a far return leaves `cs` below it.
fn base(call: X86_16Call) -> Option<u32> {
    call.site?;
    u32::try_from(call.arguments_at()).ok()
}

/// How the walk goes on beyond the earlier call `value`: its own words are
/// known, all its callee accesses above the return address is known to lie
/// among them, and no frame address is about by which it could reach further.
fn pass(function: &Function, frame: &Frame, value: ValueId, depth: u8) -> Option<Passed> {
    let Op::Call(site) = &function.value(value).op else {
        return None;
    };
    let Some(CallConvention::X86_16(call)) = site.convention else {
        return None;
    };
    let modelled = call.site?;
    let count = modelled.words?.count;
    if depth >= MAX_DEPTH
        || !frame.escaped.is_empty()
        || modelled.probe
        || modelled.callee.uses_frame
        // Of an indirect or unlisted callee the accesses are not known.
        || modelled
            .callee
            .accessed_words()
            .is_none_or(|reach| reach > u16::from(count))
    {
        return None;
    }
    words(function, site, Some(frame), call, depth + 1)?;
    let sp = sp_at_call(function, site, frame.sp)?;
    Some(Passed {
        memory: site.mem,
        floor: sp + i64::from(base(call)?) + 2 * i64::from(count),
    })
}
