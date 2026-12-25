use super::*;
use crate::analysis::FunctionGraph;
use crate::analysis::{AnalysisProfile, Limits, analyze_function_with_profile};
use crate::ir::{
    FunctionIr, X86_16Effect, X86_16EffectKind, X86_16WordsSource, X86StringOp,
    x86_16_stack_evidence,
};
use crate::mz::tests::{open, program};

/// `ret`, `retf` and `ret 2`.
const RET: &[u8] = &[0xc3];
const RETF: &[u8] = &[0xcb];
const RET_2: &[u8] = &[0xc2, 2, 0];

/// The function `code` at offset 0x10 of a program that holds `callee` at
/// offset 0x100, lifted. A far call of `callee` is `9a 00 01 00 00`.
fn lifted(code: &[u8], callee: &[u8]) -> FunctionIr {
    lifted_graph(&graphed(code, callee))
}

fn lifted_graph(graph: &FunctionGraph) -> FunctionIr {
    let profile = crate::decompile::profile::for_graph(crate::decompile::profile::current(), graph);
    crate::ir::lift_function_for_profile(graph, profile)
}

/// The text of the function [`lifted`] lifts.
fn printed(code: &[u8], callee: &[u8]) -> String {
    text_of(&decompiled(code, callee))
}

fn decompiled(code: &[u8], callee: &[u8]) -> crate::decompile::Decompilation {
    let context =
        crate::decompile::pipeline::Context::for_profile(crate::decompile::profile::current());
    crate::decompile::pipeline::run(&graphed(code, callee), &context).decompilation
}

fn text_of(decompiled: &crate::decompile::Decompilation) -> String {
    decompiled
        .lines
        .iter()
        .map(|line| format!("{}\n", line.text))
        .collect()
}

fn graphed(code: &[u8], callee: &[u8]) -> FunctionGraph {
    let mut bytes = vec![0; 0x200];
    bytes[0x10..0x10 + code.len()].copy_from_slice(code);
    bytes[0x100..0x100 + callee.len()].copy_from_slice(callee);
    let relocations: Vec<(u16, u16)> = code
        .windows(5)
        .enumerate()
        .filter(|(_, bytes)| bytes == &[0x9a, 0, 1, 0, 0])
        .map(|(at, _)| (0, 0x10 + at as u16 + 3))
        .collect();
    let image = open(&program(&bytes, &relocations, (0, 0))).unwrap();
    let limits = Limits {
        max_instructions: 100,
        max_blocks: 20,
    };
    analyze_function_with_profile(
        &image,
        0x1000_0010,
        limits,
        AnalysisProfile::X86_16Calls,
        None,
    )
    .unwrap()
}

/// Each call of `ir`: how it is modelled, or why it is not.
fn calls(ir: &FunctionIr) -> Vec<Result<X86_16Call, String>> {
    ir.blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|instruction| match instruction.effects.first()? {
            Effect::AbiCall {
                convention: CallConvention::X86_16(call),
                ..
            } => Some(Ok(*call)),
            Effect::Call { .. } => match instruction.effects.get(1) {
                Some(Effect::Opaque { reason }) => Some(Err(reason.clone())),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn walk(ir: &FunctionIr) -> StackEvidence {
    let far = ir
        .x86_16_call
        .is_some_and(|call| call.return_address_bytes == 4);
    x86_16_stack_evidence(&ir.blocks, ir.entry, &|_| far, &ir.x86_16_opaque_calls)
}

/// The one call of `ir`, which is modelled.
fn modelled(ir: &FunctionIr) -> (u8, X86_16Site) {
    let call = calls(ir).remove(0).unwrap();
    (call.return_address_bytes, call.site.unwrap())
}

/// Why the one call of `ir` stays opaque.
fn refused(ir: &FunctionIr) -> String {
    calls(ir).remove(0).unwrap_err()
}

/// Every return of `ir` is proven and every access known.
fn assert_followed(ir: &FunctionIr) {
    let evidence = walk(ir);
    assert_eq!(evidence.unknown, None);
    assert!(evidence.unproven.is_empty() && evidence.computed.is_empty());
}

#[test]
fn near_and_far_calls() {
    // call 0x100; ret
    let near = lifted(&[0xe8, 0xed, 0, 0xc3], RET);
    let (bytes, site) = modelled(&near);
    assert_eq!((bytes, site.call_bytes, site.callee_pops), (2, 2, 0));
    assert_eq!(site.basis, I386Basis::CalleeCode);
    assert_followed(&near);
    // call far 0:0100; ret
    let far = lifted(&[0x9a, 0, 1, 0, 0, 0xc3], RETF);
    let (bytes, site) = modelled(&far);
    assert_eq!((bytes, site.call_bytes), (4, 4));
    assert_followed(&far);
}

#[test]
fn a_pushed_cs_makes_a_near_call_of_a_far_return() {
    // push cs; call 0x100; ret
    let paired = lifted(&[0x0e, 0xe8, 0xec, 0, 0xc3], RETF);
    let (bytes, site) = modelled(&paired);
    assert_eq!((bytes, site.call_bytes), (4, 2));
    assert_followed(&paired);
    // Without it the far return takes more than the call pushed.
    let alone = lifted(&[0xe8, 0xed, 0, 0xc3], RETF);
    assert!(refused(&alone).ends_with("take"), "{}", refused(&alone));
}

#[test]
fn a_callee_that_removes_words() {
    // push ax; call 0x100; ret
    let code = [0x50, 0xe8, 0xec, 0, 0xc3];
    let popped = lifted(&code, RET_2);
    assert_eq!(modelled(&popped).1.callee_pops, 2);
    assert_followed(&popped);
    // Nobody removes the word: the return would be a computed transfer.
    let left = lifted(&code, RET);
    assert!(refused(&left).contains("computed transfer"));
    assert!(walk(&left).computed.is_empty());
}

#[test]
fn a_caller_that_removes_words() {
    // push ax; call bx; add sp,2; ret
    let by_add = lifted(&[0x50, 0xff, 0xd3, 0x83, 0xc4, 2, 0xc3], RET);
    let (bytes, site) = modelled(&by_add);
    assert_eq!((bytes, site.caller_removes), (2, Some(2)));
    assert_eq!(site.basis, I386Basis::CallerCleanup);
    assert_followed(&by_add);
    // push ax; call bx; pop cx; mov cx,0; ret
    let by_pop = lifted(&[0x50, 0xff, 0xd3, 0x59, 0xb9, 0, 0, 0xc3], RET);
    assert_eq!(modelled(&by_pop).1.caller_removes, Some(2));
    assert_followed(&by_pop);
    // push ax; call bx; add sp,4; ret: more than was pushed.
    let more = lifted(&[0x50, 0xff, 0xd3, 0x83, 0xc4, 4, 0xc3], RET);
    assert!(refused(&more).contains("not what was pushed"));
    // push ax; call bx; mov sp,bp; ret
    let none = lifted(&[0x50, 0xff, 0xd3, 0x8b, 0xe5, 0xc3], RET);
    assert!(refused(&none).contains("removes nothing"));
    // push si; call bx; pop si: a preserved register is no cleanup.
    let saved = lifted(&[0x56, 0xff, 0xd3, 0x5e, 0xc3], RET);
    assert!(refused(&saved).contains("removes nothing"));
    // push ax; call far [bx]; pop cx; mov cx,0; ret
    let far = lifted(&[0x50, 0xff, 0x1f, 0x59, 0xb9, 0, 0, 0xc3], RET);
    assert_eq!(modelled(&far).1.call_bytes, 4);
}

/// The stack probes of [`crate::x86_16_calls`].
const NEAR_PROBE: &[u8] = &[
    0x59, 0x8b, 0xdc, 0x2b, 0xd8, 0x72, 0x0a, 0x3b, 0x1e, 0x60, 0x00, 0x72, 0x04, 0x8b, 0xe3, 0xff,
    0xe1, 0xf4,
];
const FAR_PROBE: &[u8] = &[
    0x59, 0x5a, 0x8b, 0xdc, 0x2b, 0xd8, 0x72, 0x0b, 0x3b, 0x1e, 0x60, 0x00, 0x72, 0x05, 0x8b, 0xe3,
    0x52, 0x51, 0xcb, 0xf4,
];

#[test]
fn the_stack_probe_lowers_sp_by_ax() {
    for (probe, call, ret) in [
        (NEAR_PROBE, &[0xe8, 0xe7, 0][..], 0xc3),
        (FAR_PROBE, &[0x9a, 0, 1, 0, 0][..], 0xcb),
    ] {
        // push bp; mov bp,sp; mov ax,6 (or mov ax,[0x60]); call probe;
        // push ax; mov [bp-2],ax; mov sp,bp; pop bp; ret
        for load in [&[0xb8, 6, 0][..], &[0xa1, 0x60, 0]] {
            let mut code = vec![0x55, 0x8b, 0xec];
            code.extend(load);
            code.extend(call);
            code.extend([0x50, 0x89, 0x46, 0xfe, 0x8b, 0xe5, 0x5d, ret]);
            let ir = lifted(&code, probe);
            let (_, site) = modelled(&ir);
            assert!(site.probe);
            let known = load[0] == 0xb8;
            assert_eq!(site.allocates, known.then_some(6));
            assert_followed(&ir);
            // The push lands below the six bytes, where they are known.
            let accesses = walk(&ir).accesses;
            assert!(accesses.contains(&(-4, 2)));
            assert_eq!(accesses.contains(&(-10, 2)), known, "{accesses:?}");
        }
    }
}

#[test]
fn a_frame_without_locals_probes_nothing() {
    // push bp; mov bp,sp; xor ax,ax; call 0x100; pop bp; ret
    let ir = lifted(
        &[0x55, 0x8b, 0xec, 0x31, 0xc0, 0xe8, 0xe8, 0, 0x5d, 0xc3],
        NEAR_PROBE,
    );
    assert_eq!(modelled(&ir).1.allocates, Some(0));
    assert_followed(&ir);
}

#[test]
fn an_access_past_a_probe_of_an_unknown_size_is_unknown() {
    // push bp; mov bp,sp; mov ax,[0x60]; call 0x100; mov bx,sp;
    // mov ax,ss:[bx+8]; mov sp,bp; pop bp; ret
    let code = [
        0x55, 0x8b, 0xec, 0xa1, 0x60, 0, 0xe8, 0xe7, 0, 0x8b, 0xdc, 0x36, 0x8b, 0x47, 8, 0x8b,
        0xe5, 0x5d, 0xc3,
    ];
    let ir = lifted(&code, NEAR_PROBE);
    assert_eq!(modelled(&ir).1.allocates, None);
    assert_eq!(
        walk(&ir).unknown,
        Some("an access goes through a stack address at an unknown offset")
    );
}

#[test]
fn a_frame_keeps_its_slots_across_a_call() {
    // push bp; mov bp,sp; push [bp+4]; call bx; pop cx; mov cx,0; mov ax,[bp+4];
    // pop bp; ret
    let ir = lifted(
        &[
            0x55, 0x8b, 0xec, 0xff, 0x76, 4, 0xff, 0xd3, 0x59, 0xb9, 0, 0, 0x8b, 0x46, 4, 0x5d,
            0xc3,
        ],
        RET,
    );
    assert_followed(&ir);
    assert_eq!(
        walk(&ir)
            .accesses
            .iter()
            .filter(|&&(at, _)| at == 2)
            .count(),
        2
    );
}

#[test]
fn saved_registers_are_back_after_a_call() {
    // push si; push di; call 0x100; pop di; pop si; ret
    let ir = lifted(&[0x56, 0x57, 0xe8, 0xeb, 0, 0x5f, 0x5e, 0xc3], RET);
    modelled(&ir);
    assert_followed(&ir);
    // The callee: push si; push di; xor si,si; xor di,di; pop di; pop si; ret
    let saves = [0x56, 0x57, 0x33, 0xf6, 0x33, 0xff, 0x5f, 0x5e, 0xc3];
    assert_proven(&[0xe8, 0xed, 0, 0xc3], &saves);
}

#[test]
fn a_call_keeps_the_bases_of_ds_and_ss_but_not_es() {
    let ir = lifted(&[0xe8, 0xed, 0, 0xc3], RET);
    let call = CallConvention::X86_16(calls(&ir).remove(0).unwrap());
    for segment in ["ds", "ss", "cs"] {
        assert!(call.preserves_segment_base(segment), "{segment}");
    }
    assert!(!call.preserves_segment_base("es"));
    for (root, kept) in [("x86_16_bp", true), ("x86_16_ax", false)] {
        assert_eq!(call.preserves_register(root), kept);
    }
}

#[test]
fn a_word_the_callee_may_take_is_not_trusted() {
    // push ds; call 0x100; pop ds; mov ax,[0x10]; ret
    let argument = lifted(&[0x1e, 0xe8, 0xec, 0, 0x1f, 0xa1, 0x10, 0, 0xc3], RET);
    assert!(walk(&argument).loaded_access.is_some());
    // push ds; push ax; call 0x100; add sp,2; pop ds; mov ax,[0x10]; ret
    let above = lifted(
        &[
            0x1e, 0x50, 0xe8, 0xeb, 0, 0x83, 0xc4, 2, 0x1f, 0xa1, 0x10, 0, 0xc3,
        ],
        RET,
    );
    assert_eq!(walk(&above).loaded_access, None);
}

#[test]
fn an_address_handed_to_a_callee_escapes() {
    // push bp; mov bp,sp; lea ax,[bp+4]; push ax; call 0x100; pop cx;
    // pop bp; ret
    let code = [
        0x55, 0x8b, 0xec, 0x8d, 0x46, 4, 0x50, 0xe8, 0xe6, 0, 0x59, 0x5d, 0xc3,
    ];
    let ir = lifted(&code, RET);
    assert_eq!(walk(&ir).unknown, Some("a stack address escapes"));
    assert_eq!(walk(&ir).unproven.len(), 1);
}

#[test]
fn a_join_the_model_does_not_fit_leaves_every_call_opaque() {
    // jz +3; call 0x100; ret
    let code = [0x74, 3, 0xe8, 0xeb, 0, 0xc3];
    let uneven = lifted(&code, RET_2);
    assert!(refused(&uneven).contains("depth disagrees"));
    let even = lifted(&code, RET);
    modelled(&even);
    assert_followed(&even);
}

/// The one call of `code`, whose callee is `callee`, is modelled and proven.
fn assert_proven(code: &[u8], callee: &[u8]) {
    let ir = lifted(code, callee);
    assert_eq!(modelled(&ir).1.basis, I386Basis::CalleeCode);
    assert_followed(&ir);
}

/// push bp; mov bp,sp; call 0x100; mov sp,bp; pop bp; ret
const FRAMED_CALL: &[u8] = &[0x55, 0x8b, 0xec, 0xe8, 0xea, 0, 0x8b, 0xe5, 0x5d, 0xc3];

#[test]
fn a_callee_that_reads_its_callers_frame() {
    // push bp; mov bp,sp; call 0x100; pop bp; ret
    let code = [0x55, 0x8b, 0xec, 0xe8, 0xea, 0, 0x5d, 0xc3];
    // mov ax,[bp+4]; ret
    let ir = lifted(&code, &[0x8b, 0x46, 4, 0xc3]);
    assert!(modelled(&ir).1.callee.uses_frame);
    assert!(walk(&ir).unknown.is_some());
    // push bp; pop bp; ret: saving it uses nothing.
    assert_proven(&code, &[0x55, 0x5d, 0xc3]);
}

#[test]
fn a_frame_pointer_handed_to_a_callee() {
    // push bp; mov bp,sp; push bp; call 0x100; pop bp; ret, where the
    // callee reads and writes through its argument
    let code = [0x55, 0x8b, 0xec, 0x55, 0xe8, 0xe9, 0, 0x5d, 0xc3];
    let callee = [
        0x55, 0x8b, 0xec, 0x8b, 0x7e, 4, 0x36, 0x8b, 0x45, 4, 0x5d, 0xc2, 2, 0,
    ];
    assert!(walk(&lifted(&code, &callee)).unknown.is_some());
    // push bp; mov bp,sp; mov ax,bp; call 0x100; pop bp; ret
    let code = [0x55, 0x8b, 0xec, 0x8b, 0xc5, 0xe8, 0xe8, 0, 0x5d, 0xc3];
    assert!(walk(&lifted(&code, RET)).unknown.is_some());
}

#[test]
fn a_callee_that_changes_a_preserved_register() {
    // xor bp,bp; ret: sp cannot be set from bp afterwards, with the call
    // modelled or not.
    let ir = lifted(FRAMED_CALL, &[0x33, 0xed, 0xc3]);
    assert!(!calls(&ir).remove(0).unwrap().preserves("x86_16_bp"));
    let ret = ir.blocks[0].instructions.last().unwrap();
    assert!(
        matches!(ret.effects.first(), Some(Effect::Opaque { reason }) if reason.contains("sp is not known")),
        "{ret:?}"
    );
    // mov si,5; call 0x100; mov ax,si; ret, around xor si,si; ret
    let code = [0xbe, 5, 0, 0xe8, 0xea, 0, 0x8b, 0xc6, 0xc3];
    let output = printed(&code, &[0x33, 0xf6, 0xc3]);
    assert!(!output.contains("return 5"), "{output}");
    // Each of the others: xor di,di / mov ds,ax
    for (callee, register) in [
        (&[0x33, 0xff, 0xc3][..], "x86_16_di"),
        (&[0x8e, 0xd8, 0xc3], "x86_16_ds"),
    ] {
        let ir = lifted(FRAMED_CALL, callee);
        let call = calls(&ir).remove(0).unwrap();
        assert!(!call.preserves(register), "{register}");
        assert!(call.preserves("x86_16_si"), "{register}");
    }
    // push si; push di; xor si,si; xor di,di; pop di; pop si; ret
    let saves = [0x56, 0x57, 0x33, 0xf6, 0x33, 0xff, 0x5f, 0x5e, 0xc3];
    let call = calls(&lifted(FRAMED_CALL, &saves)).remove(0).unwrap();
    assert!(call.preserves("x86_16_si") && call.preserves("x86_16_di"));
    assert_proven(FRAMED_CALL, &saves);
}

#[test]
fn a_preserved_register_that_is_not_known_leaves_the_callee_unproven() {
    // push si; mov bx,sp; mov ss:[bx],ax; pop si; ret
    let callee = [0x56, 0x8b, 0xdc, 0x36, 0x89, 0x07, 0x5e, 0xc3];
    let ir = lifted(&[0xe8, 0xed, 0, 0xc3], &callee);
    assert!(calls(&ir)[0].as_ref().unwrap().preserves("x86_16_si"));
    assert_eq!(modelled(&ir).1.basis, I386Basis::CalleeReturns);
}

#[test]
fn a_pop_is_a_cleanup_only_where_its_value_goes_unread() {
    // push bp; mov bp,sp; push es; push ax; call bx; pop es; mov sp,bp;
    // pop bp; ret
    let code = [
        0x55, 0x8b, 0xec, 0x06, 0x50, 0xff, 0xd3, 0x07, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    refused(&lifted(&code, RET_2));
    // push ax; call bx; pop cx; ret: cx may be read after the return.
    refused(&lifted(&[0x50, 0xff, 0xd3, 0x59, 0xc3], RET));
    // push ax; call bx; pop cx; mov cx,0; ret
    let dead = lifted(&[0x50, 0xff, 0xd3, 0x59, 0xb9, 0, 0, 0xc3], RET);
    assert_eq!(modelled(&dead).1.caller_removes, Some(2));
    // push ax; call bx; pop cx; mov ax,cx; mov cx,0; ret
    refused(&lifted(
        &[0x50, 0xff, 0xd3, 0x59, 0x8b, 0xc1, 0xb9, 0, 0, 0xc3],
        RET,
    ));
    // push ax; push ax; call bx; add sp,2; ret: an argument stays.
    refused(&lifted(&[0x50, 0x50, 0xff, 0xd3, 0x83, 0xc4, 2, 0xc3], RET));
}

#[test]
fn a_pop_after_an_imported_callee_is_no_cleanup() {
    // push cx; push ax; call far; pop cx; mov cx,0; retf
    let pop = [0x51, 0x50, 0x9a, 0, 1, 0, 0, 0x59, 0xb9, 0, 0, 0xcb];
    let add = [0x50, 0x9a, 0, 1, 0, 0, 0x83, 0xc4, 2, 0xcb];
    let imported = |code: &[u8]| {
        let mut graph = graphed(code, RET);
        for record in graph
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.instructions)
        {
            if let Some(transfer) = &mut record.pe_import {
                **transfer = crate::analysis::ne_relocation_transfer(
                    transfer.use_site.slot_address,
                    &crate::ne::NeRelocation::Import {
                        library: "KERNEL".to_owned(),
                        name: None,
                        ordinal: Some(91),
                    },
                );
            }
        }
        lifted_graph(&graph)
    };
    refused(&imported(&pop));
    assert_eq!(modelled(&imported(&add)).1.caller_removes, Some(2));
}

#[test]
fn slots_a_handed_on_address_reaches_are_not_trusted() {
    // push bp; mov bp,sp; sub sp,4; mov [bp-2],ds; mov word [bp-4],0x60;
    // lea ax,[bp-4]; push ax; call 0x100; add sp,2; mov si,[bp-4];
    // mov ds,[bp-2]; mov al,[si]; mov sp,bp; pop bp; ret
    let code = [
        0x55, 0x8b, 0xec, 0x83, 0xec, 4, 0x8c, 0x5e, 0xfe, 0xc7, 0x46, 0xfc, 0x60, 0, 0x8d, 0x46,
        0xfc, 0x50, 0xe8, 0xdb, 0, 0x83, 0xc4, 2, 0x8b, 0x76, 0xfc, 0x8e, 0x5e, 0xfe, 0x8a, 4,
        0x8b, 0xe5, 0x5d, 0xc3,
    ];
    let evidence = walk(&lifted(&code, RET));
    assert!(evidence.same_ds.is_empty() && evidence.loaded_access.is_some());
    // The saved bp and the return address are still where they were.
    assert!(evidence.unproven.is_empty() && evidence.computed.is_empty());
    // The same with the address stored, then a write through a pointer that
    // may be it: push bp; mov bp,sp; sub sp,4; mov [bp-2],ds; lea ax,[bp-4];
    // mov [0x100],ax; mov [si],ax; mov ds,[bp-2]; mov al,[0]; mov sp,bp;
    // pop bp; ret
    let code = [
        0x55, 0x8b, 0xec, 0x83, 0xec, 4, 0x8c, 0x5e, 0xfe, 0x8d, 0x46, 0xfc, 0xa3, 0, 1, 0x89, 4,
        0x8e, 0x5e, 0xfe, 0xa0, 0, 0, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    assert!(walk(&lifted(&code, RET)).loaded_access.is_some());
}

#[test]
fn a_call_with_sp_above_its_entry_value() {
    // pop si; call 0x100; push si; ret
    let thunk = lifted(&[0x5e, 0xe8, 0xec, 0, 0x56, 0xc3], RET);
    assert!(walk(&thunk).unknown.is_some());
    // call 0x100; ret: the callee removes a word that was not pushed.
    let above = lifted(&[0xe8, 0xed, 0, 0xc3], RET_2);
    assert!(walk(&above).unknown.is_some());
}

#[test]
fn contradicting_returns_are_not_overruled_by_the_call_site() {
    // push ax; call 0x100; add sp,2; ret
    let code = [0x50, 0xe8, 0xec, 0, 0x83, 0xc4, 2, 0xc3];
    for callee in [
        // jz +1; ret; ret 2
        &[0x74, 1, 0xc3, 0xc2, 2, 0][..],
        // jz +1; ret; retf
        &[0x74, 1, 0xc3, 0xcb],
        // iret
        &[0xcf],
        // push ax; ret
        &[0x50, 0xc3],
    ] {
        let why = refused(&lifted(&code, callee));
        assert!(why.contains("contradicts"), "{why}");
    }
}

#[test]
fn what_a_probe_allocates_holds_nothing() {
    // push bp; mov bp,sp; push ds; pop cx; mov ax,4; call probe;
    // mov ds,[bp-2]; mov al,[0]; mov sp,bp; pop bp; ret
    let code = [
        0x55, 0x8b, 0xec, 0x1e, 0x59, 0xb8, 4, 0, 0xe8, 0xe5, 0, 0x8e, 0x5e, 0xfe, 0xa0, 0, 0,
        0x8b, 0xe5, 0x5d, 0xc3,
    ];
    let ir = lifted(&code, NEAR_PROBE);
    assert_eq!(modelled(&ir).1.allocates, Some(4));
    assert!(walk(&ir).loaded_access.is_some());
}

#[test]
fn a_reverted_join_restores_the_returns() {
    // jz +3; call 0x100; ret
    let uneven = lifted(&[0x74, 3, 0xe8, 0xeb, 0, 0xc3], RET_2);
    refused(&uneven);
    assert_eq!(
        uneven.x86_16_call,
        Some(X86_16Call {
            return_address_bytes: 2,
            site: None
        })
    );
    assert!(
        walk(&uneven)
            .unknown
            .is_some_and(|why| why == "the function has calls")
    );
}

#[test]
fn a_function_with_an_unknown_argument_list_is_not_complete() {
    // call 0x100; ret, with no cleanup to say how many words it passes, of
    // a callee that moves bp: push bp; mov bp,sp; add bp,ax; mov ax,[bp+4];
    // pop bp; ret
    let callee = [0x55, 0x8b, 0xec, 0x03, 0xe8, 0x8b, 0x46, 4, 0x5d, 0xc3];
    let result = decompiled(&[0xe8, 0xed, 0x00, 0xc3], &callee);
    let output = text_of(&result);
    assert!(output.contains("/* unknown arguments */"), "{output}");
    assert_eq!(
        result.status,
        crate::decompile::DecompilationStatus::Partial,
        "{output}"
    );
}

#[test]
fn an_opaque_call_is_handed_addresses_like_a_modelled_one() {
    // push bp; mov bp,sp; sub sp,4; mov [bp-2],ds; lea ax,[bp-4]; push ax;
    // call bx; mov ds,[bp-2]; mov al,[0]; mov sp,bp; pop bp; ret
    let code = [
        0x55, 0x8b, 0xec, 0x83, 0xec, 4, 0x8c, 0x5e, 0xfe, 0x8d, 0x46, 0xfc, 0x50, 0xff, 0xd3,
        0x8e, 0x5e, 0xfe, 0xa0, 0, 0, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    let evidence = walk(&lifted(&code, RET));
    assert!(evidence.same_ds.is_empty() && evidence.loaded_access.is_some());
    // The same, pushed where an earlier call has left sp unknown: call bx;
    // lea ax,[bp-4]; push ax; xor ax,ax; call bx.
    let code = [
        0x55, 0x8b, 0xec, 0x83, 0xec, 4, 0x8c, 0x5e, 0xfe, 0xff, 0xd3, 0x8d, 0x46, 0xfc, 0x50,
        0x33, 0xc0, 0xff, 0xd3, 0x8e, 0x5e, 0xfe, 0xa0, 0, 0, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    let evidence = walk(&lifted(&code, RET));
    assert!(evidence.same_ds.is_empty() && evidence.loaded_access.is_some());
}

#[test]
fn an_opaque_call_above_the_entry_sp_writes_over_the_return_address() {
    // pop cx; call bx; ret
    let ir = lifted(&[0x59, 0xff, 0xd3, 0xc3], RET);
    let ret = ir.blocks[0].instructions.last().unwrap();
    assert!(matches!(
        ret.effects.first(),
        Some(Effect::Opaque { reason }) if reason.contains("computed transfer")
    ));
}

#[test]
fn a_frame_pointer_moved_and_moved_back_is_the_callers_again() {
    // The far prologue of Microsoft C for Windows: inc bp; push bp;
    // mov bp,sp; mov ax,[bp+6]; pop bp; dec bp; retf
    let code = [0x45, 0x55, 0x8b, 0xec, 0x8b, 0x46, 6, 0x5d, 0x4d, 0xcb];
    let evidence = walk(&lifted(&code, RET));
    assert!(
        !evidence.uses_frame && evidence.changes == 0,
        "{evidence:?}"
    );
    // With a call inside the frame: ...; call 0xf0; mov sp,bp; ...
    let code = [
        0x45, 0x55, 0x8b, 0xec, 0xe8, 0xe9, 0, 0x8b, 0xe5, 0x5d, 0x4d, 0xcb,
    ];
    assert_proven(&code, RET);
    let evidence = walk(&lifted(&code, RET));
    assert!(
        !evidence.uses_frame && evidence.changes == 0,
        "{evidence:?}"
    );
}

#[test]
fn a_copy_of_the_callers_bp_used_in_an_address_uses_the_frame() {
    // push bp; pop bx; mov ax,ss:[bx+4]; ret
    let evidence = walk(&lifted(&[0x55, 0x5b, 0x36, 0x8b, 0x47, 4, 0xc3], RET));
    assert!(evidence.uses_frame, "{evidence:?}");
    // mov bx,[bp]; mov ax,ss:[bx+4]; ret
    let evidence = walk(&lifted(&[0x8b, 0x5e, 0, 0x36, 0x8b, 0x47, 4, 0xc3], RET));
    assert!(evidence.uses_frame, "{evidence:?}");
    // inc bp; mov ax,[bp+4]; dec bp; ret
    let evidence = walk(&lifted(&[0x45, 0x8b, 0x46, 4, 0x4d, 0xc3], RET));
    assert!(evidence.uses_frame, "{evidence:?}");
}

#[test]
fn a_frame_base_handed_to_a_callee_gives_up_the_frame() {
    // push bp; mov bp,sp; push ds; call 0xf0; mov ds,[bp-2]; mov al,[0];
    // mov sp,bp; pop bp; ret
    // The callee writes its caller's frame: mov word [bp-2],0x40; ret
    let callee = [0xc7, 0x46, 0xfe, 0x40, 0, 0xc3];
    let code = [
        0x55, 0x8b, 0xec, 0x1e, 0xe8, 0xe9, 0, 0x8e, 0x5e, 0xfe, 0xa0, 0, 0, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    let evidence = walk(&lifted(&code, &callee));
    assert!(
        evidence.same_ds.is_empty() && !evidence.unproven.is_empty(),
        "{evidence:?}"
    );
    // The frame pushed for a nested procedure: ...; push ds; push bp;
    // call 0xf0; pop bp; mov ds,[bp-2]; ...
    let code = [
        0x55, 0x8b, 0xec, 0x1e, 0x55, 0xe8, 0xe8, 0, 0x5d, 0x8e, 0x5e, 0xfe, 0xa0, 0, 0, 0x8b,
        0xe5, 0x5d, 0xc3,
    ];
    let evidence = walk(&lifted(&code, RET));
    assert!(
        evidence.same_ds.is_empty() && !evidence.unproven.is_empty(),
        "{evidence:?}"
    );
}

#[test]
fn an_address_relative_to_an_unknown_sp_handed_on_escapes() {
    // push bp; mov bp,sp; sub sp,2; mov [bp-2],ds; call bx; mov ax,sp;
    // push ax; call bx; mov ds,[bp-2]; mov al,[0]; mov sp,bp; pop bp; ret
    let code = [
        0x55, 0x8b, 0xec, 0x83, 0xec, 2, 0x8c, 0x5e, 0xfe, 0xff, 0xd3, 0x8b, 0xc4, 0x50, 0xff,
        0xd3, 0x8e, 0x5e, 0xfe, 0xa0, 0, 0, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    let evidence = walk(&lifted(&code, RET));
    assert!(evidence.same_ds.is_empty(), "{evidence:?}");
}

#[test]
fn a_callee_left_opaque_still_changes_what_its_code_changes() {
    // push bp; mov bp,sp; call 0xf0; mov sp,bp; pop bp; ret 2
    let code = [
        0x55, 0x8b, 0xec, 0xe8, 0xea, 0, 0x8b, 0xe5, 0x5d, 0xc2, 2, 0,
    ];
    // xor bp,bp; then `ret`, or `retf`, which the near call does not fit.
    for callee in [[0x33, 0xed, 0xc3], [0x33, 0xed, 0xcb]] {
        let ir = lifted(&code, &callee);
        let ret = ir.blocks[0].instructions.last().unwrap();
        assert!(
            matches!(ret.effects.first(), Some(Effect::Opaque { .. })),
            "{ret:?}"
        );
    }
}

#[test]
fn a_callee_reached_by_a_jump_changes_what_the_code_there_changes() {
    // push bp; mov bp,sp; call 0xf0; mov sp,bp; pop bp; ret around
    // jmp $+2; xor bp,bp; ret
    let code = [0x55, 0x8b, 0xec, 0xe8, 0xea, 0, 0x8b, 0xe5, 0x5d, 0xc3];
    let ir = lifted(&code, &[0xeb, 0, 0x33, 0xed, 0xc3]);
    let ret = ir.blocks[0].instructions.last().unwrap();
    assert!(
        matches!(ret.effects.first(), Some(Effect::Opaque { .. })),
        "{ret:?}"
    );
}

#[test]
fn a_callee_that_accesses_above_its_arguments_reaches_the_callers_own() {
    // push bp; mov bp,sp; mov ax,[bp+6]; pop bp; ret
    let reads = [0x55, 0x8b, 0xec, 0x8b, 0x46, 6, 0x5d, 0xc3];
    // The same with mov word [bp+6],1
    let writes = [0x55, 0x8b, 0xec, 0xc7, 0x46, 6, 1, 0, 0x5d, 0xc3];
    let evidence = walk(&lifted(FRAMED_CALL, &reads));
    assert!(
        evidence.unknown.is_some() && evidence.unproven.is_empty(),
        "{evidence:?}"
    );
    let evidence = walk(&lifted(FRAMED_CALL, &writes));
    assert!(
        evidence.unknown.is_some() && !evidence.unproven.is_empty(),
        "{evidence:?}"
    );
}

#[test]
fn any_write_of_ax_ends_the_constant_a_probe_allocates() {
    // mul bx, then bsf ax,bx, after mov ax,6
    for (write, rel) in [(&[0xf7, 0xe3][..], 0xe5), (&[0x0f, 0xbc, 0xc3], 0xe4)] {
        // push bp; mov bp,sp; mov ax,6; ...; call probe; mov sp,bp; pop bp; ret
        let mut code = vec![0x55, 0x8b, 0xec, 0xb8, 6, 0];
        code.extend(write);
        code.extend([0xe8, rel, 0, 0x8b, 0xe5, 0x5d, 0xc3]);
        let (_, site) = modelled(&lifted(&code, NEAR_PROBE));
        assert!(
            site.probe && site.allocates.is_none(),
            "{write:02x?}: {site:?}"
        );
    }
}

#[test]
fn a_depth_that_differs_without_any_call_is_not_laid_on_the_calls() {
    // jz +1; push ax; call 0xf0; ret
    let why = refused(&lifted(&[0x74, 1, 0x50, 0xe8, 0xea, 0, 0xc3], RET));
    assert!(
        why.contains("disagrees where paths join") && !why.contains("modeled"),
        "{why}"
    );
}

#[test]
fn a_callee_that_is_not_known_to_return_changes_nothing_for_its_callers() {
    // push bp; mov bp,sp; call 0xf0; mov sp,bp; pop bp; ret
    // around call bx; xor bp,bp; ret
    let code = [0x55, 0x8b, 0xec, 0xe8, 0xea, 0, 0x8b, 0xe5, 0x5d, 0xc3];
    let ir = lifted(&code, &[0xff, 0xd3, 0x33, 0xed, 0xc3]);
    let ret = ir.blocks[0].instructions.last().unwrap();
    assert!(
        matches!(ret.effects.first(), Some(Effect::Return { .. })),
        "{ret:?}"
    );
}

#[test]
fn an_sp_the_modeled_calls_leave_unknown_is_not_called_a_computed_transfer() {
    // jz +5; call 0xf0; jmp +4; mov sp,[0x100]; ret
    let code = [0x74, 5, 0xe8, 0xeb, 0, 0xeb, 4, 0x8b, 0x26, 0, 1, 0xc3];
    let why = refused(&lifted(&code, RET));
    assert!(why.contains("sp at a return is not known"), "{why}");
}

/// The words of the one call of `code`, and what says so.
fn passed(code: &[u8], callee: &[u8]) -> Option<(u8, X86_16WordsSource)> {
    modelled(&lifted(code, callee))
        .1
        .words
        .map(|words| (words.count, words.source))
}

/// `push bp; mov bp,sp; mov ax,[bp+4]; pop bp; ret`: one word.
const READS_ONE: &[u8] = &[0x55, 0x8b, 0xec, 0x8b, 0x46, 4, 0x5d, 0xc3];

#[test]
fn a_call_passes_what_its_callee_removes() {
    // push ax; call 0x100; ret
    assert_eq!(
        passed(&[0x50, 0xe8, 0xec, 0, 0xc3], RET_2),
        Some((1, X86_16WordsSource::Popped))
    );
}

#[test]
fn a_pushed_cs_is_no_argument_word() {
    const PUSH_CS: &[u8] = &[0x0e];
    // Far returns: `retf`, and one that reads a word.
    let nothing: &[u8] = &[0xcb];
    let one: &[u8] = &[0x55, 0x8b, 0xec, 0x8b, 0x46, 6, 0x5d, 0xcb];
    let counted = |body: &[&[u8]], callee| passed(&framed(body), callee);
    assert_eq!(
        counted(&[PUSH_CS, CALL], nothing),
        Some((0, X86_16WordsSource::CalleeList))
    );
    assert_eq!(
        counted(&[PUSH_AX, PUSH_CS, CALL, RESTORE], one),
        Some((1, X86_16WordsSource::CalleeList))
    );
    // `cs` is not one of the words the callee reads.
    let two: &[u8] = &[0x55, 0x8b, 0xec, 0x8b, 0x46, 8, 0x5d, 0xcb];
    assert_eq!(counted(&[PUSH_CS, CALL], two), None);
}

#[test]
fn a_call_passes_what_its_caller_removes() {
    // push ax; push ax; call 0x100; add sp,4; ret
    let code = [0x50, 0x50, 0xe8, 0xeb, 0, 0x83, 0xc4, 4, 0xc3];
    assert_eq!(
        passed(&code, RET),
        Some((2, X86_16WordsSource::CallerRemoves))
    );
    // More is removed than the callee reads: a varargs callee.
    assert_eq!(
        passed(&code, READS_ONE),
        Some((2, X86_16WordsSource::CallerRemoves))
    );
    // The callee reads more than is removed.
    let reads_two = [0x55, 0x8b, 0xec, 0x8b, 0x46, 6, 0x5d, 0xc3];
    let code = [0x50, 0xe8, 0xec, 0, 0x83, 0xc4, 2, 0xc3];
    assert_eq!(passed(&code, &reads_two), None);
}

#[test]
fn a_call_without_a_cleanup_passes_what_its_callee_reads() {
    let listed = |count| Some((count, X86_16WordsSource::CalleeList));
    // call 0x100; ret
    assert_eq!(passed(&[0xe8, 0xed, 0, 0xc3], RET), listed(0));
    // push si; call 0x100; pop si; ret: a save is no argument.
    assert_eq!(passed(&[0x56, 0xe8, 0xec, 0, 0x5e, 0xc3], RET), listed(0));
    // push bp; mov bp,sp; push ax; call 0x100; mov sp,bp; pop bp; ret: a
    // word the callee does not read.
    let code = [
        0x55, 0x8b, 0xec, 0x50, 0xe8, 0xe9, 0, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    assert_eq!(passed(&code, RET), None);
    assert_eq!(passed(&code, READS_ONE), listed(1));
    // push bp; mov bp,sp; push ax; push ax; ...: two pushed for one word.
    let code = [
        0x55, 0x8b, 0xec, 0x50, 0x50, 0xe8, 0xe8, 0, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    assert_eq!(passed(&code, READS_ONE), None);
}

#[test]
fn a_register_popped_back_is_a_save_only_where_it_is_read() {
    let listed = Some((1, X86_16WordsSource::CalleeList));
    // push cx; push ax; call 0x100; mov si,ax; pop cx; pop cx; ...: the
    // second `pop cx` removes a second argument, unless cx is read.
    let code = |tail: &[u8]| {
        let mut code = vec![0x51, 0x50, 0xe8, 0xeb, 0, 0x8b, 0xf0, 0x59, 0x59];
        code.extend(tail);
        code
    };
    assert_eq!(passed(&code(RET), READS_ONE), None);
    // mov cx,0; ret
    assert_eq!(passed(&code(&[0xb9, 0, 0, 0xc3]), READS_ONE), None);
    // xor cx,cx; sbb cx,cx: they write it without reading it.
    assert_eq!(passed(&code(&[0x31, 0xc9, 0xc3]), READS_ONE), None);
    assert_eq!(passed(&code(&[0x19, 0xc9, 0xc3]), READS_ONE), None);
    // mov ax,cx; ret
    assert_eq!(passed(&code(&[0x8b, 0xc1, 0xc3]), READS_ONE), listed);
    // jz +1; ret; mov al,ch; ret: read on one path.
    assert_eq!(
        passed(&code(&[0x74, 1, 0xc3, 0x8a, 0xc5, 0xc3]), READS_ONE),
        listed
    );
    // push cx; push ax; call bx; add sp,2; pop cx; mov cx,0; ret: the same
    // under the caller's cleanup.
    let code = [
        0x51, 0x50, 0xff, 0xd3, 0x83, 0xc4, 2, 0x59, 0xb9, 0, 0, 0xc3,
    ];
    refused(&lifted(&code, RET));
}

#[test]
fn a_register_popped_back_for_an_interrupt_is_read() {
    let listed = Some((1, X86_16WordsSource::CalleeList));
    // push dx; push ax; call 0x100; mov si,ax; pop dx; pop dx; ...
    let code = |tail: &[u8]| {
        let mut code = vec![0x52, 0x50, 0xe8, 0xeb, 0, 0x8b, 0xf0, 0x5a, 0x5a];
        code.extend(tail);
        code
    };
    // mov ah,9; int 21h; ret: the string is at DX.
    let shown = code(&[0xb4, 9, 0xcd, 0x21, 0xc3]);
    assert_eq!(passed(&shown, READS_ONE), listed);
    // A service not known, and another interrupt, may read it.
    assert_eq!(passed(&code(&[0xcd, 0x21, 0xc3]), READS_ONE), listed);
    assert_eq!(passed(&code(&[0xcd, 0x10, 0xc3]), READS_ONE), listed);
    // mov ax,0x4c00; int 21h: it takes AL and does not return.
    let ended = code(&[0xb8, 0, 0x4c, 0xcd, 0x21]);
    assert_eq!(passed(&ended, READS_ONE), None);
    // mov ah,0x19; int 21h; mov dx,0; ret: the service takes nothing.
    let asked = code(&[0xb4, 0x19, 0xcd, 0x21, 0xba, 0, 0, 0xc3]);
    assert_eq!(passed(&asked, READS_ONE), None);
}

/// `push bp; mov bp,sp`, `body`, `pop bp; ret`, with the near calls of
/// `body` given as `call(offset)`.
fn framed(body: &[&[u8]]) -> Vec<u8> {
    let mut code = vec![0x55, 0x8b, 0xec];
    for part in body {
        match part {
            // A near call of an offset of the program.
            &[0xe8, low, high] => {
                let next = 0x10 + code.len() as u16 + 3;
                let target = u16::from_le_bytes([*low, *high]);
                code.push(0xe8);
                code.extend(target.wrapping_sub(next).to_le_bytes());
            }
            _ => code.extend_from_slice(part),
        }
    }
    code.extend([0x5d, 0xc3]);
    code
}

/// `mov ax,value; push ax`.
const PUSH_11: &[u8] = &[0xb8, 0x11, 0, 0x50];
const PUSH_22: &[u8] = &[0xb8, 0x22, 0, 0x50];
const CALL: &[u8] = &[0xe8, 0, 1];
const PUSH_AX: &[u8] = &[0x50];
const REMOVE_1: &[u8] = &[0x83, 0xc4, 2];
const REMOVE_2: &[u8] = &[0x83, 0xc4, 4];

/// The lines of the text that call something.
fn call_lines(text: &str) -> Vec<&str> {
    text.lines()
        .skip_while(|line| line.starts_with("//") || line.ends_with('{'))
        .filter(|line| line.contains("sub_") || line.contains("(*"))
        .collect()
}

#[test]
fn the_words_of_a_call_are_its_arguments() {
    // cdecl, near.
    let code = framed(&[PUSH_22, PUSH_11, CALL, REMOVE_2]);
    let text = printed(&code, RET);
    assert!(text.contains("(0x11, 0x22)"), "{text}");
    assert!(!text.contains("unknown arguments"), "{text}");
    assert!(!text.contains(" = 0x11;"), "{text}");
    // The same, far.
    let far = framed(&[PUSH_22, PUSH_11, &[0x9a, 0, 1, 0, 0], REMOVE_2]);
    let text = printed(&far, RETF);
    assert!(text.contains("(0x11, 0x22)"), "{text}");
    // `push cs; call near` of a far return: cs is no argument.
    let paired = framed(&[PUSH_11, &[0x0e], CALL, REMOVE_1]);
    let text = printed(&paired, RETF);
    assert!(text.contains("(0x11)"), "{text}");
    assert!(call_lines(&text).len() == 1, "{text}");
    assert!(!text.contains("local_"), "{text}");
    // The callee removes the word.
    let text = printed(&framed(&[PUSH_11, CALL]), RET_2);
    assert!(text.contains("(0x11)"), "{text}");
    // More is removed than the callee reads.
    let text = printed(&framed(&[PUSH_22, PUSH_11, CALL, REMOVE_2]), READS_ONE);
    assert!(text.contains("(0x11, 0x22)"), "{text}");
    // A saved register under the argument.
    let saved = framed(&[&[0x56], PUSH_11, CALL, REMOVE_1, &[0x5e]]);
    let text = printed(&saved, RET);
    assert!(text.contains("(0x11)"), "{text}");
}

/// [`READS_ONE`] at 0x100 and a callee of two words at 0x108.
const ONE_AND_TWO: &[u8] = &[
    0x55, 0x8b, 0xec, 0x8b, 0x46, 4, 0x5d, 0xc3, 0x55, 0x8b, 0xec, 0x8b, 0x46, 6, 0x5d, 0xc3,
];
const CALL_SECOND: &[u8] = &[0xe8, 8, 1];

#[test]
fn a_word_pushed_before_a_nested_call_is_passed_on() {
    // f(g(0x22), 0x11)
    let code = framed(&[
        PUSH_11,
        PUSH_22,
        CALL,
        REMOVE_1,
        PUSH_AX,
        CALL_SECOND,
        REMOVE_2,
    ]);
    let text = printed(&code, ONE_AND_TWO);
    let calls = call_lines(&text);
    assert!(calls.iter().any(|line| line.contains("(0x22)")), "{text}");
    assert!(calls.iter().any(|line| line.contains(", 0x11)")), "{text}");
    assert!(!text.contains("unknown arguments"), "{text}");
    assert!(!text.contains(" = 0x11;"), "{text}");
}

#[test]
fn a_nested_call_of_an_unknown_callee_ends_the_walk() {
    // f(0x11) with a call between the push and f that removes one word.
    // The jmp leaves the callee its one word to push in its own block.
    let code =
        |call: &[u8]| framed(&[PUSH_11, &[0xeb, 0], PUSH_22, call, REMOVE_1, CALL, REMOVE_1]);
    let text = printed(&code(&[0xe8, 0, 1]), READS_ONE);
    assert!(text.contains("(0x11)"), "{text}");
    // call bx
    assert!(last_call_is_unknown(&code(&[0xff, 0xd3]), READS_ONE));
}

#[test]
fn the_walk_passes_a_callee_that_removes_its_words() {
    // At 0x100 f reads two words; at 0x108 g removes its one and reads the
    // word at `bp + reads`.
    let callee = |reads: u8| {
        [
            0x55, 0x8b, 0xec, 0x8b, 0x46, 6, 0x5d, 0xc3, 0x55, 0x8b, 0xec, 0x8b, 0x46, reads, 0x5d,
            0xc2, 2, 0,
        ]
    };
    // f(g(0x22), 0x11)
    let code = framed(&[PUSH_11, PUSH_22, CALL_SECOND, PUSH_AX, CALL, REMOVE_2]);
    let text = printed(&code, &callee(4));
    let calls = call_lines(&text);
    assert!(calls.iter().any(|line| line.contains("(0x22)")), "{text}");
    assert!(calls.iter().any(|line| line.contains(", 0x11)")), "{text}");
    assert!(!text.contains("unknown arguments"), "{text}");
    // g reads one word more than it removes, so it has no words of its own.
    assert!(last_call_is_unknown(&code, &callee(6)));
}

#[test]
fn the_header_says_what_is_assumed_of_an_unknown_callee() {
    const ASSUMED: &str = "takes no argument in a register";
    let text = |call: &[u8]| printed(&framed(&[PUSH_11, call, REMOVE_1]), READS_ONE);
    assert!(!text(CALL).contains(ASSUMED), "{}", text(CALL));
    // call bx
    assert!(text(&[0xff, 0xd3]).contains(ASSUMED));
}

#[test]
fn words_of_an_earlier_call_are_not_taken_again() {
    // One removal for two calls: the second removes the first one's word.
    let code = framed(&[PUSH_11, CALL, PUSH_22, CALL, REMOVE_2]);
    let text = printed(&code, READS_ONE);
    assert!(text.contains("(0x11)"), "{text}");
    assert!(text.contains("unknown arguments"), "{text}");
    assert!(!text.contains("0x22, 0x11"), "{text}");
}

#[test]
fn a_nested_call_that_could_reach_the_word_ends_the_walk() {
    let code = |second: &[u8]| {
        framed(&[
            &[0x83, 0xec, 2],
            PUSH_11,
            second,
            CALL,
            REMOVE_1,
            PUSH_AX,
            CALL_SECOND,
            REMOVE_2,
            &[0x8b, 0xe5],
        ])
    };
    // mov ax,[bp-2]; push ax
    let text = printed(&code(&[0x8b, 0x46, 0xfe, 0x50]), ONE_AND_TWO);
    assert!(!text.contains("unknown arguments"), "{text}");
    // lea ax,[bp-2]; push ax: the callee may write through it.
    let text = printed(&code(&[0x8d, 0x46, 0xfe, 0x50]), ONE_AND_TWO);
    assert!(text.contains("unknown arguments"), "{text}");
}

#[test]
fn an_argument_stored_on_two_paths_is_unknown() {
    // jz +3; mov ax,0x11; push ax: one push of a value joined from two paths.
    let code = framed(&[&[0x74, 3, 0xb8, 0x11, 0], PUSH_AX, CALL, REMOVE_1]);
    let text = printed(&code, RET);
    assert!(!text.contains("unknown arguments"), "{text}");
    // jz +6; mov ax,0x11; push ax; jmp +4; mov ax,0x22; push ax
    let code = framed(&[&[0x74, 6], PUSH_11, &[0xeb, 4], PUSH_22, CALL, REMOVE_1]);
    let text = printed(&code, RET);
    assert!(text.contains("unknown arguments"), "{text}");
}

/// `mov sp,bp`.
const RESTORE: &[u8] = &[0x8b, 0xe5];

/// Whether the last call of the text states no argument list.
fn last_call_is_unknown(code: &[u8], callee: &[u8]) -> bool {
    let text = printed(code, callee);
    let calls = call_lines(&text);
    calls
        .last()
        .unwrap_or_else(|| panic!("{text}"))
        .contains("unknown arguments")
}

#[test]
fn a_word_still_pushed_makes_the_list_unknown() {
    // push 0x11; push 0x22; call g; add sp,2; push ax; call f: f is passed
    // 0x11 too, which it does not read.
    let code = framed(&[PUSH_11, PUSH_22, CALL, REMOVE_1, PUSH_AX, CALL, RESTORE]);
    assert!(last_call_is_unknown(&code, READS_ONE));
    // The push is in the block before.
    let code = framed(&[PUSH_11, &[0xeb, 0], CALL, RESTORE]);
    assert!(last_call_is_unknown(&code, RET));
    // Nothing but saved registers pushed, in a block before.
    let code = framed(&[&[0x56], &[0xeb, 0], CALL, &[0x5e]]);
    assert!(!last_call_is_unknown(&code, RET));
}

#[test]
fn a_word_built_without_a_push_makes_the_list_unknown() {
    // sub sp,2; mov bx,sp; mov word ss:[bx],5; push ax; call f; mov sp,bp
    let code = framed(&[
        &[0x83, 0xec, 2, 0x8b, 0xdc, 0x36, 0xc7, 0x07, 5, 0],
        PUSH_AX,
        CALL,
        RESTORE,
    ]);
    assert!(last_call_is_unknown(&code, READS_ONE));
    // Gone again before the call.
    let code = framed(&[
        &[0x83, 0xec, 2, 0x8b, 0xdc, 0x36, 0xc7, 0x07, 5, 0],
        &[0x83, 0xc4, 2],
        PUSH_AX,
        CALL,
        RESTORE,
    ]);
    assert!(!last_call_is_unknown(&code, READS_ONE));
}

#[test]
fn the_callers_cleanup_is_matched_across_blocks() {
    // call bx; add sp,2 with its push in the block before.
    const CALL_BX: &[u8] = &[0xff, 0xd3];
    const JMP: &[u8] = &[0xeb, 0];
    let code = framed(&[PUSH_11, JMP, CALL_BX, REMOVE_1]);
    assert!(!last_call_is_unknown(&code, RET));
    // A word that is no saved register lies under the one removed.
    let code = framed(&[PUSH_AX, JMP, PUSH_11, CALL_BX, REMOVE_1, RESTORE]);
    assert!(last_call_is_unknown(&code, RET));
}

#[test]
fn a_local_is_no_argument() {
    // sub sp,2; mov word [bp-2],5; push ax; call f; add sp,4
    const STORE_LOCAL: &[u8] = &[0xc7, 0x46, 0xfe, 5, 0];
    for allocate in [&[0x83, 0xec, 2][..], &[0x51]] {
        let code = framed(&[allocate, STORE_LOCAL, PUSH_AX, CALL, REMOVE_2]);
        assert!(last_call_is_unknown(&code, RET), "{allocate:x?}");
    }
    // The same with two pushes.
    let code = framed(&[PUSH_11, PUSH_AX, CALL, REMOVE_2]);
    assert!(!last_call_is_unknown(&code, RET));
}

#[test]
fn a_register_not_popped_back_is_an_argument_word() {
    // push si; push ax; call f, which reads one word
    let code = framed(&[&[0x56], PUSH_AX, CALL, RESTORE]);
    assert_eq!(passed(&code, READS_ONE), None);
    // Popped back into another register, and into its own.
    let code = framed(&[&[0x56], CALL, &[0x5f]]);
    assert!(last_call_is_unknown(&code, RET));
    let code = framed(&[&[0x56], PUSH_AX, CALL, REMOVE_1, &[0x5e]]);
    assert!(!last_call_is_unknown(&code, READS_ONE));
}

#[test]
fn a_pushed_cs_of_a_near_return_is_a_word() {
    // push cs; call near, of a callee that returns near
    let code = framed(&[&[0x0e], CALL, RESTORE]);
    assert!(last_call_is_unknown(&code, RET));
}

/// The stores to locals the text prints.
fn printed_stores(text: &str) -> usize {
    text.lines()
        .filter(|line| line.trim_start().starts_with("local_") && line.contains(" = "))
        .count()
}

#[test]
fn a_store_only_one_call_shows_stays() {
    // push si; call g, which reads two words; add sp,2; push si; call f,
    // which reads one; add sp,2. g states no list, so its push is what
    // says the word is there.
    const PUSH_SI: &[u8] = &[0x56];
    let code = framed(&[PUSH_SI, CALL_SECOND, REMOVE_1, PUSH_SI, CALL, REMOVE_1]);
    let text = printed(&code, ONE_AND_TWO);
    assert_eq!(call_lines(&text).len(), 2, "{text}");
    assert_eq!(text.matches("unknown arguments").count(), 1, "{text}");
    assert_eq!(printed_stores(&text), 1, "{text}");
}

#[test]
fn a_word_a_later_call_may_still_see_stays_stored() {
    // push si; call f, which reads it and leaves it; call bx; mov sp,bp
    const PUSH_SI: &[u8] = &[0x56];
    const CALL_BX: &[u8] = &[0xff, 0xd3];
    let code = framed(&[PUSH_SI, CALL, CALL_BX, RESTORE]);
    let text = printed(&code, READS_ONE);
    assert!(text.contains("(si)"), "{text}");
    assert!(text.contains("= si;"), "{text}");
    // add sp,2 after f: the word is gone when g, which reads two, is called.
    let code = framed(&[PUSH_SI, CALL, REMOVE_1, CALL_SECOND, RESTORE]);
    let text = printed(&code, ONE_AND_TWO);
    assert!(text.contains("unknown arguments"), "{text}");
    assert!(text.contains("(si)"), "{text}");
    assert!(!text.contains("= si;"), "{text}");
    // The same with the removal put off: sp is above the word at g.
    let code = framed(&[PUSH_SI, CALL, &[0x90], REMOVE_1, CALL_SECOND, RESTORE]);
    let text = printed(&code, ONE_AND_TWO);
    assert!(text.contains("unknown arguments"), "{text}");
    assert!(!text.contains("= si;"), "{text}");
}

#[test]
fn a_store_in_the_block_before_is_shown_only_at_its_call() {
    // push 0x11; jmp to the call
    let code = framed(&[PUSH_11, &[0xeb, 0], CALL, REMOVE_1]);
    let text = printed(&code, READS_ONE);
    assert!(text.contains("(0x11)"), "{text}");
    assert_eq!(printed_stores(&text), 0, "{text}");
}

#[test]
fn a_callee_that_takes_registers_has_more_arguments() {
    // mov [0x60],ax; push bp; mov bp,sp; mov ax,[bp+4]; pop bp; ret
    let callee = [0xa3, 0x60, 0, 0x55, 0x8b, 0xec, 0x8b, 0x46, 4, 0x5d, 0xc3];
    let text = printed(&framed(&[PUSH_11, CALL, REMOVE_1]), &callee);
    assert!(
        text.contains("(0x11 /* , more arguments unknown */)"),
        "{text}"
    );
}

#[test]
fn a_word_read_before_a_nested_call_is_printed_as_read_then() {
    // g reads its word and writes [0x50]; f reads two words.
    let callee = [
        0x55, 0x8b, 0xec, 0xc7, 6, 0x50, 0, 5, 0, 0x8b, 0x46, 4, 0x5d, 0xc3, 0x55, 0x8b, 0xec,
        0x8b, 0x46, 6, 0x5d, 0xc3,
    ];
    // push word [0x50]; push 0x11; call g; add sp,2; push ax; call f;
    // add sp,4
    let code = framed(&[
        &[0xff, 0x36, 0x50, 0],
        PUSH_11,
        CALL,
        REMOVE_1,
        PUSH_AX,
        &[0xe8, 0x0e, 1],
        REMOVE_2,
    ]);
    let text = printed(&code, &callee);
    let lines: Vec<&str> = text.lines().collect();
    let inner = lines
        .iter()
        .position(|line| line.contains("sub_10000100(0x11)"))
        .unwrap_or_else(|| panic!("{text}"));
    let outer = lines
        .iter()
        .position(|line| line.contains("sub_1000010e("))
        .unwrap_or_else(|| panic!("{text}"));
    // The word is read into a variable above the first call.
    let read = lines
        .iter()
        .position(|line| line.contains("0x50") && line.contains(" = "))
        .unwrap_or_else(|| panic!("{text}"));
    assert!(read < inner && inner < outer, "{text}");
    assert!(!lines[outer].contains("0x50"), "{text}");
}

#[test]
fn a_bounded_effect_says_its_kind_and_what_it_reads() {
    // mov dx,0x3da; in al,dx; rep stosw; ret
    let ir = lifted(&[0xba, 0xda, 0x03, 0xec, 0xf3, 0xab, 0xc3], RET);
    let effects: Vec<_> = ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .flat_map(|instruction| &instruction.effects)
        .filter_map(|effect| match effect {
            Effect::BoundedOpaque { x86_16, .. } => x86_16.as_deref(),
            _ => None,
        })
        .collect();
    let reads = |effect: &X86_16Effect| {
        effect
            .reads
            .iter()
            .map(|slice| (slice.root.to_string(), slice.bits))
            .collect::<Vec<_>>()
    };
    let [port, stored] = effects.as_slice() else {
        panic!("{effects:?}");
    };
    assert_eq!(port.kind, X86_16EffectKind::Port);
    assert_eq!(reads(port), [("x86_16_dx".to_owned(), 16)]);
    assert!(!port.reads_direction_flag);
    assert_eq!(
        stored.kind,
        X86_16EffectKind::String {
            op: X86StringOp::Store,
            source: None,
            repeat: true,
        }
    );
    assert_eq!(
        reads(stored),
        ["ax", "di", "es", "cx"].map(|name| (format!("x86_16_{name}"), 16))
    );
    assert!(stored.reads_direction_flag);

    // Without one, as every other architecture has it, the field is not
    // written, and a stored effect without it reads back as having none.
    let other = Effect::BoundedOpaque {
        reason: "other".into(),
        registers: Vec::new(),
        segment_bases: Vec::new(),
        flags: false,
        direction_flag: false,
        memory: false,
        x86_16: None,
    };
    let json = serde_json::to_string(&other).unwrap();
    assert!(!json.contains("x86_16"), "{json}");
    assert_eq!(serde_json::from_str::<Effect>(&json).unwrap(), other);
}

#[test]
fn an_interrupt_given_a_stack_address_may_overwrite_the_return_address() {
    for code in [
        // push bp; mov bp,sp; lea dx,[bp+2]; mov ah,0x3f; int 0x21;
        // pop bp; ret
        &[
            0x55, 0x8b, 0xec, 0x8d, 0x56, 0x02, 0xb4, 0x3f, 0xcd, 0x21, 0x5d, 0xc3,
        ][..],
        // The same with an address that is not told apart.
        // lea dx,[bp+si+2]
        &[
            0x55, 0x8b, 0xec, 0x8d, 0x52, 0x02, 0xb4, 0x3f, 0xcd, 0x21, 0x5d, 0xc3,
        ],
        // Stored before: lea ax,[bp+si+2]; mov [0x50],ax; xor ax,ax;
        // int 0x21
        &[
            0x55, 0x8b, 0xec, 0x8d, 0x42, 0x02, 0xa3, 0x50, 0x00, 0x33, 0xc0, 0xcd, 0x21, 0x5d,
            0xc3,
        ],
    ] {
        let ir = lifted(code, RET);
        let ret = ir.blocks[0].instructions.last().unwrap().address;
        assert_eq!(walk(&ir).unproven, [ret], "{code:02x?}");
    }
}

#[test]
fn a_memory_operand_is_read_before_a_later_store() {
    // mul word [0x50]; mov word [0x50],0; mov [0x40],ax; ret
    let code = [
        0xf7, 0x26, 0x50, 0, 0xc7, 0x06, 0x50, 0, 0, 0, 0xa3, 0x40, 0, 0xc3,
    ];
    let text = printed(&code, RET);
    let read = text
        .find("*(uint16_t*)(0x50))")
        .unwrap_or_else(|| panic!("{text}"));
    let stored = text.find("= 0;").unwrap_or_else(|| panic!("{text}"));
    assert!(read < stored, "{text}");
}

#[test]
fn every_operand_of_a_multiply_divide_or_rotate_through_carry_is_printed() {
    for (code, operand) in [
        // mul word es:[bx+si+2]
        (
            &[0x26, 0xf7, 0x60, 0x02][..],
            "(uint16_t)(*(uint16_t*)((uint32_t)(es_base + (uint16_t)(bx + si + 2))))",
        ),
        // div word [bx]
        (&[0xf7, 0x37], "*(uint16_t*)(bx)"),
        // mul ah
        (&[0xf6, 0xe4], "src=(uint8_t)(ax >> 8)"),
        // imul bh
        (&[0xf6, 0xef], "src=(uint8_t)(bx >> 8)"),
        // rcl ax,1
        (&[0xd1, 0xd0], "flags=flags, count=1)"),
        // rcl ax,3
        (&[0xc1, 0xd0, 0x03], "flags=flags, count=3)"),
        // rcr ah,cl
        (&[0xd2, 0xdc], "count=(uint8_t)cx)"),
        // rcr word [0x50],2
        (
            &[0xc1, 0x1e, 0x50, 0x00, 0x02],
            "dst=*(uint16_t*)(0x50), count=2)",
        ),
    ] {
        // ...; mov [0x40],ax; ret
        let code = [code, &[0xa3, 0x40, 0x00, 0xc3]].concat();
        let text = printed(&code, RET);
        assert!(text.contains(operand), "{operand}\n{text}");
    }
}

#[test]
fn a_loop_that_counts_in_ecx_is_no_conditional_jump() {
    for opcode in [0xe1, 0xe0] {
        // loope/loopne with ecx, to itself; ret
        let ir = lifted(&[0x67, opcode, 0xfd, 0xc3], RET);
        let branch = &ir.blocks[0].instructions[0];
        assert_eq!(branch.status, crate::ir::LiftStatus::Opaque, "{branch:?}");
    }
}

#[test]
fn int_10h_may_change_bp() {
    // push bp; mov bp,sp; int 10h; mov sp,bp; pop bp; ret
    let code = [0x55, 0x8b, 0xec, 0xcd, 0x10, 0x8b, 0xe5, 0x5d, 0xc3];
    let ir = lifted(&code, RET);
    let ret = ir.blocks[0].instructions.last().expect("a return");
    assert_eq!(ret.status, crate::ir::LiftStatus::Opaque, "{ret:?}");
}

#[test]
fn the_header_of_a_caller_names_what_is_assumed_of_the_interrupts_of_its_callees() {
    // call 0x100; ret
    let code = [0xe8, 0xed, 0x00, 0xc3];
    for callee in [
        // int 21h; ret
        &[0xcd, 0x21, 0xc3][..],
        // call 0x104; ret; int 21h; ret
        &[0xe8, 0x01, 0x00, 0xc3, 0xcd, 0x21, 0xc3],
    ] {
        let text = printed(&code, callee);
        assert!(text.contains("software interrupts keep sp"), "{text}");
    }
    let text = printed(&code, RET);
    assert!(!text.contains("software interrupts"), "{text}");
}

#[test]
fn a_port_read_reads_dx() {
    // mov dx,0x3da; in al,dx; ret
    let evidence = walk(&lifted(&[0xba, 0xda, 0x03, 0xec, 0xc3], RET));
    assert_eq!(evidence.unread_dx, None, "{evidence:?}");
    // mov dx,1; int 21h; ret
    let evidence = walk(&lifted(&[0xba, 0x01, 0x00, 0xcd, 0x21, 0xc3], RET));
    assert_eq!(evidence.unread_dx, None, "{evidence:?}");
}

#[test]
fn lodsb_and_a_byte_port_read_keep_ah() {
    for code in [
        // mov ax,0x1234; lodsb; mov [0x40],ax; ret
        &[0xb8, 0x34, 0x12, 0xac, 0xa3, 0x40, 0x00, 0xc3][..],
        // mov ax,0x1234; in al,0x60; mov [0x40],ax; ret
        &[0xb8, 0x34, 0x12, 0xe4, 0x60, 0xa3, 0x40, 0x00, 0xc3],
    ] {
        let text = printed(code, RET);
        assert!(text.contains("__insert8_into16_at0(0x1234, "), "{text}");
    }
    // The word forms replace all of ax.
    for code in [
        &[0xb8, 0x34, 0x12, 0xad, 0xa3, 0x40, 0x00, 0xc3][..],
        &[0xb8, 0x34, 0x12, 0xe5, 0x60, 0xa3, 0x40, 0x00, 0xc3],
    ] {
        let text = printed(code, RET);
        assert!(!text.contains("0x1234, "), "{text}");
    }
}

#[test]
fn a_bounded_statement_shows_what_it_reads() {
    for (code, shown) in [
        // mov ah,0x3d; mov al,0; mov dx,0x40; int 21h; ret
        (
            &[0xb4, 0x3d, 0xb0, 0, 0xba, 0x40, 0, 0xcd, 0x21, 0xc3][..],
            "memory, ah=0x3d, al=0, ds=ds, dx=0x40)",
        ),
        // A service that is not known: what the function set.
        // mov ah,0x99; mov dx,0x40; int 21h; ret
        (
            &[0xb4, 0x99, 0xba, 0x40, 0, 0xcd, 0x21, 0xc3],
            "memory, ah=0x99, dx=0x40)",
        ),
        // Nothing left over from before an interrupt.
        // mov dx,1; int 2fh; mov ah,1; int 2fh; ret
        (
            &[0xba, 1, 0, 0xcd, 0x2f, 0xb4, 1, 0xcd, 0x2f, 0xc3],
            "memory, ah=1)",
        ),
        // Set on one path only. cmp bx,0; je +3; mov dx,1; int 2fh; ret
        (
            &[0x83, 0xfb, 0, 0x74, 3, 0xba, 1, 0, 0xcd, 0x2f, 0xc3],
            "int 2fh\", memory)",
        ),
        // mov dx,0x3c8; mov al,2; out dx,al; ret
        (
            &[0xba, 0xc8, 3, 0xb0, 2, 0xee, 0xc3],
            "memory, dx=0x3c8, al=2)",
        ),
        // std; mov cx,4; rep stosw; ret
        (
            &[0xfd, 0xb9, 4, 0, 0xf3, 0xab, 0xc3],
            "memory, ax=ax, di=di, es=es, cx=4, df=1)",
        ),
    ] {
        let text = printed(code, RET);
        let shown = shown.replace("int 2fh\", ", "not analysed\", ");
        assert!(text.contains(&shown), "{shown}\n{text}");
    }
}

#[test]
fn what_a_bounded_statement_reads_has_a_name() {
    for code in [
        // mov cx,4; lodsb; loop -3; ret: the load reads what it left the
        // time before.
        &[0xb9, 4, 0, 0xac, 0xe2, 0xfd, 0xc3][..],
        // mov ax,100; cwd; div word [0x40]; stosb; ret
        &[0xb8, 100, 0, 0x99, 0xf7, 0x36, 0x40, 0, 0xaa, 0xc3],
        // call 0x100; stosb; ret
        &[0xe8, 0xed, 0, 0xaa, 0xc3],
    ] {
        let text = printed(code, RET);
        assert!(!text.contains("__invalid"), "{text}");
    }
}

#[test]
fn the_inputs_of_an_interrupt_that_ends_its_path_are_shown() {
    // mov al,[bp+4]; mov ah,0x4c; int 21h
    let text = printed(
        &[0x55, 0x8b, 0xec, 0x8a, 0x46, 4, 0xb4, 0x4c, 0xcd, 0x21],
        RET,
    );
    assert!(text.contains("ah=0x4c, al="), "{text}");
}

#[test]
fn an_instruction_that_is_not_lifted_leaves_nothing_known() {
    // pushf; std; mov cx,1; rep movsb; popf; mov cx,1; rep movsb; ret
    let text = printed(
        &[
            0x9c, 0xfd, 0xb9, 1, 0, 0xf3, 0xa4, 0x9d, 0xb9, 1, 0, 0xf3, 0xa4, 0xc3,
        ],
        RET,
    );
    assert_eq!(text.matches("df=1").count(), 1, "{text}");
}

#[test]
fn what_an_unlifted_instruction_may_have_loaded_is_not_shown() {
    // mov dx,1; popa; int 2fh; ret
    let text = printed(&[0xba, 1, 0, 0x61, 0xcd, 0x2f, 0xc3], RET);
    assert!(!text.contains("dx="), "{text}");
}

/// The lines of `text` that have `what`.
fn lines_with(text: &str, what: &str) -> String {
    text.lines().filter(|line| line.contains(what)).collect()
}

#[test]
fn an_interrupt_10h_shows_bp_only_where_a_service_takes_it() {
    for (code, shown) in [
        // push bp; mov bp,sp; mov ah,0x0e; int 10h; pop bp; ret
        (
            &[0x55, 0x8b, 0xec, 0xb4, 0x0e, 0xcd, 0x10, 0x5d, 0xc3][..],
            false,
        ),
        // push bp; mov bp,sp; int 10h; pop bp; ret
        (&[0x55, 0x8b, 0xec, 0xcd, 0x10, 0x5d, 0xc3], false),
        // mov bp,0x100; mov ah,0x0e; int 10h; ret
        (&[0xbd, 0, 1, 0xb4, 0x0e, 0xcd, 0x10, 0xc3], false),
        // mov bp,0x100; mov ah,0x13; int 10h; ret
        (&[0xbd, 0, 1, 0xb4, 0x13, 0xcd, 0x10, 0xc3], true),
        // mov bp,0x100; int 10h; ret
        (&[0xbd, 0, 1, 0xcd, 0x10, 0xc3], true),
        // mov ax,sp; mov bp,ax; int 10h; ret
        (&[0x8b, 0xc4, 0x8b, 0xe8, 0xcd, 0x10, 0xc3], false),
        // mov si,sp; add si,2; mov bp,si; int 10h; ret
        (
            &[0x8b, 0xf4, 0x83, 0xc6, 2, 0x8b, 0xee, 0xcd, 0x10, 0xc3],
            false,
        ),
    ] {
        let text = printed(code, RET);
        let line = lines_with(&text, "interrupt 10h");
        assert!(!line.is_empty(), "{text}");
        assert_eq!(line.contains("bp="), shown, "{text}");
    }
}

#[test]
fn a_register_popped_back_is_not_set_for_an_interrupt() {
    // push dx; mov dx,0x3c8; mov al,1; out dx,al; pop dx; int 2fh; ret
    let text = printed(
        &[0x52, 0xba, 0xc8, 3, 0xb0, 1, 0xee, 0x5a, 0xcd, 0x2f, 0xc3],
        RET,
    );
    assert!(
        !lines_with(&text, "interrupt 2fh").contains("dx="),
        "{text}"
    );
    // mov dx,1; push dx; pop dx; int 2fh; ret
    let text = printed(&[0xba, 1, 0, 0x52, 0x5a, 0xcd, 0x2f, 0xc3], RET);
    assert!(lines_with(&text, "interrupt 2fh").contains("dx="), "{text}");
}

#[test]
fn any_register_popped_back_into_itself_is_a_save_under_the_arguments() {
    const CALL_BX: &[u8] = &[0xff, 0xd3];
    // push es or push cx; mov ax,0x11; push ax; call bx; add sp,2; pop
    for (push, pop, known) in [
        (0x06, 0x07, true),
        (0x51, 0x59, true),
        // What was in cx goes to dx.
        (0x51, 0x5a, false),
    ] {
        let code = framed(&[&[push], PUSH_11, CALL_BX, REMOVE_1, &[pop]]);
        assert_eq!(!last_call_is_unknown(&code, RET), known, "{push:x} {pop:x}");
    }
}

#[test]
fn different_unknown_registers_merged_into_one_stay_apart() {
    // call bx; mov cx,bx; jc +2; mov cx,ax; mov [si],cx; ret
    let text = printed(
        &[
            0xff, 0xd3, 0x89, 0xd9, 0x72, 2, 0x89, 0xc1, 0x89, 0x0c, 0xc3,
        ],
        RET,
    );
    assert!(!text.contains("unknown_cx"), "{text}");
}

/// The walk takes every 16-bit offset, also where an access or a push wraps.
#[test]
fn the_walk_takes_every_offset() {
    const AT: u16 = 0x1234;
    // push bp; mov bp,sp; mov ax,[bp+AT]; mov [bp+AT],ax; mov al,[bp+AT];
    // sub sp,AT; push ax; push dx; pop bx; pop ax; mov ax,[bp+AT]; ret
    let code = [
        0x55, 0x8b, 0xec, 0x8b, 0x86, 0x34, 0x12, 0x89, 0x86, 0x34, 0x12, 0x8a, 0x86, 0x34, 0x12,
        0x81, 0xec, 0x34, 0x12, 0x50, 0x52, 0x5b, 0x58, 0x8b, 0x86, 0x34, 0x12, 0xc3,
    ];
    let lifted = lifted(&code, RET);
    for offset in 0..=u16::MAX {
        let mut ir = lifted.clone();
        for effect in ir
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.instructions)
            .flat_map(|instruction| &mut instruction.effects)
        {
            let Effect::Write {
                destination, value, ..
            } = effect
            else {
                continue;
            };
            if let Location::Memory { address, .. } = destination
                && address.displacement == i64::from(AT)
            {
                address.displacement = i64::from(offset);
            }
            match value {
                Value::Read { location } => {
                    if let Location::Memory { address, .. } = location.as_mut()
                        && address.displacement == i64::from(AT)
                    {
                        address.displacement = i64::from(offset);
                    }
                }
                Value::Binary { right, .. } => {
                    if let Value::Constant { value, .. } = right.as_mut()
                        && *value == u64::from(AT)
                    {
                        *value = u64::from(offset);
                    }
                }
                _ => {}
            }
        }
        walk(&ir);
    }
}
