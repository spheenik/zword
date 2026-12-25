use super::*;
use crate::analysis::FunctionGraph;
use crate::analysis::{AnalysisProfile, Limits, analyze_function_with_profile};
use crate::ir::{FunctionIr, x86_16_stack_evidence};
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
    assert!(refused(&more).contains("not what its block pushed"));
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
    // call 0x100; ret, with no cleanup to say how many words it passes
    let result = decompiled(&[0xe8, 0xed, 0x00, 0xc3], RET);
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
