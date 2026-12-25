use super::*;
use crate::mz::tests::{open, program};

/// The address of offset 0 of a program's image.
const BASE: u64 = 0x1000_0000;

/// An image with each of `code` at its offset.
fn image(code: &[(u16, &[u8])]) -> Image {
    let mut bytes = vec![0; 0x200];
    for &(offset, part) in code {
        let at = usize::from(offset);
        bytes[at..at + part.len()].copy_from_slice(part);
    }
    open(&program(&bytes, &[], (0, 0))).unwrap()
}

/// The summary of the function at offset 0x10 of an image holding `code`
/// there and `ret 6` at 0x100.
fn summary(code: &[u8]) -> CalleeSummary {
    let image = image(&[(0x10, code), (0x100, &[0xc2, 6, 0])]);
    summarize(&image, BASE + 0x10, SUMMARY_DEPTH)
}

fn returns(return_bytes: u8, pops: u16, proven: bool) -> CalleeStack {
    CalleeStack::Returns {
        return_bytes,
        pops,
        proven,
    }
}

fn unknown(reason: &str) -> CalleeStack {
    CalleeStack::Unknown(reason.to_owned())
}

fn contradicts(how: &str) -> CalleeStack {
    CalleeStack::Contradicts(how.to_owned())
}

fn stack(code: &[u8]) -> CalleeStack {
    summary(code).stack
}

#[test]
fn plain_returns_that_agree() {
    assert_eq!(stack(&[0xc3]), returns(2, 0, true));
    assert_eq!(stack(&[0xcb]), returns(4, 0, true));
    assert_eq!(stack(&[0xc2, 4, 0]), returns(2, 4, true));
    assert_eq!(stack(&[0xca, 6, 0]), returns(4, 6, true));
    // push bp; mov bp,sp; mov sp,bp; pop bp; ret
    assert_eq!(
        stack(&[0x55, 0x8b, 0xec, 0x8b, 0xe5, 0x5d, 0xc3]),
        returns(2, 0, true)
    );
}

#[test]
fn returns_that_are_not_known() {
    // jz +1; ret; retf
    assert_eq!(stack(&[0x74, 1, 0xc3, 0xcb]), contradicts("mixed-returns"));
    // jz +1; ret; ret 2
    assert_eq!(
        stack(&[0x74, 1, 0xc3, 0xc2, 2, 0]),
        contradicts("pops-differ")
    );
    // iret
    assert_eq!(stack(&[0xcf]), contradicts("iret"));
    // hlt
    assert_eq!(stack(&[0xf4]), unknown("no-return"));
    // push ax; ret
    assert_eq!(stack(&[0x50, 0xc3]), contradicts("computed-return"));
}

#[test]
fn a_return_past_a_call_that_is_not_known_only_agrees() {
    // call near to the `ret 6` at 0x100, which leaves no balance; ret
    assert_eq!(stack(&[0xe8, 0xed, 0, 0xc3]), returns(2, 0, false));
    // push bp; mov bp,sp; call bx; mov sp,bp; pop bp; ret
    assert_eq!(
        stack(&[0x55, 0x8b, 0xec, 0xff, 0xd3, 0x8b, 0xe5, 0x5d, 0xc3]),
        returns(2, 0, false)
    );
    // push ax; push ax; push ax; call near to the `ret 6`; ret
    assert_eq!(
        stack(&[0x50, 0x50, 0x50, 0xe8, 0xea, 0, 0xc3]),
        returns(2, 0, true)
    );
}

/// Functions 0x10 apart from offset 0x10, each calling the next and the last
/// only returning.
fn chain(length: u16) -> Image {
    let mut bytes = vec![0; 0x200];
    for index in 0..length {
        let at = usize::from(0x10 * (index + 1));
        let code: &[u8] = if index + 1 < length {
            &[0xe8, 0x0d, 0, 0xc3]
        } else {
            &[0xc3]
        };
        bytes[at..at + code.len()].copy_from_slice(code);
    }
    open(&program(&bytes, &[], (0, 0))).unwrap()
}

#[test]
fn proof_reaches_a_bounded_depth() {
    let length = u16::from(SUMMARY_DEPTH) + 1;
    let within = summarize(&chain(length), BASE + 0x10, SUMMARY_DEPTH);
    assert_eq!(within.stack, returns(2, 0, true));
    let beyond = summarize(&chain(length + 1), BASE + 0x10, SUMMARY_DEPTH);
    assert_eq!(beyond.stack, returns(2, 0, false));
}

#[test]
fn a_recursion_is_never_proven_in_any_order() {
    // Two functions calling each other, and one calling the first.
    let code: [(u16, &[u8]); 3] = [
        (0x10, &[0xe8, 0x0d, 0, 0xc3]),
        (0x20, &[0xe8, 0xed, 0xff, 0xc3]),
        (0x30, &[0xe8, 0xdd, 0xff, 0xc3]),
    ];
    let summaries = |order: [u16; 3]| {
        let image = image(&code);
        let mut found: Vec<(u16, CalleeStack)> = order
            .map(|at| {
                let summary = summarize(&image, BASE + u64::from(at), SUMMARY_DEPTH);
                (at, summary.stack)
            })
            .into();
        found.sort_by_key(|&(at, _)| at);
        found
    };
    let expected = summaries([0x10, 0x20, 0x30]);
    assert!(
        expected
            .iter()
            .all(|(_, stack)| *stack == returns(2, 0, false))
    );
    let others = [[0x20, 0x10, 0x30], [0x30, 0x20, 0x10]];
    std::thread::scope(|scope| {
        for order in others {
            let expected = &expected;
            scope.spawn(move || assert_eq!(&summaries(order), expected));
        }
    });
    for order in others {
        assert_eq!(summaries(order), expected);
    }
}

/// `pop cx; pop dx; mov bx,sp; sub bx,ax; jc fail; cmp bx,[0x60];
/// jc fail; mov sp,bx; push dx; push cx; retf; fail: hlt`
const FAR_PROBE: [u8; 20] = [
    0x59, 0x5a, 0x8b, 0xdc, 0x2b, 0xd8, 0x72, 0x0b, 0x3b, 0x1e, 0x60, 0x00, 0x72, 0x05, 0x8b, 0xe3,
    0x52, 0x51, 0xcb, 0xf4,
];

/// `pop cx; mov bx,sp; sub bx,ax; jc fail; cmp bx,[0x60]; jc fail;
/// mov sp,bx; jmp cx; fail: hlt`
const NEAR_PROBE: [u8; 18] = [
    0x59, 0x8b, 0xdc, 0x2b, 0xd8, 0x72, 0x0a, 0x3b, 0x1e, 0x60, 0x00, 0x72, 0x04, 0x8b, 0xe3, 0xff,
    0xe1, 0xf4,
];

#[test]
fn stack_probes_by_their_instructions() {
    assert_eq!(
        stack(&FAR_PROBE),
        CalleeStack::StackProbe {
            far: true,
            proven: true
        }
    );
    assert_eq!(
        stack(&NEAR_PROBE),
        CalleeStack::StackProbe {
            far: false,
            proven: true
        }
    );
    // The other direction of `mov` and `sub`.
    let mut other = NEAR_PROBE;
    other[1..5].copy_from_slice(&[0x89, 0xe3, 0x29, 0xc3]);
    assert_eq!(
        stack(&other),
        CalleeStack::StackProbe {
            far: false,
            proven: true
        }
    );
}

#[test]
fn a_near_miss_is_no_probe() {
    // `add bx,ax` for `sub bx,ax`, in each form.
    let mut far = FAR_PROBE;
    far[4] = 0x03;
    assert!(!matches!(stack(&far), CalleeStack::StackProbe { .. }));
    let mut near = NEAR_PROBE;
    near[3] = 0x03;
    assert!(!matches!(stack(&near), CalleeStack::StackProbe { .. }));
    // The two failure jumps go to different places.
    let mut apart = NEAR_PROBE;
    apart[6] = 0x09;
    assert!(!matches!(stack(&apart), CalleeStack::StackProbe { .. }));
}

#[test]
fn a_jump_slot_answers_as_its_target() {
    // jmp near to the `ret 6` at 0x100
    let near = summary(&[0xe9, 0xed, 0]);
    assert_eq!(near.stack, returns(2, 6, true));
    assert_eq!(near.slot, Some(BASE + 0x100));
    // jmp far 0000:0100, relocated
    let mut bytes = vec![0; 0x200];
    bytes[0x10..0x15].copy_from_slice(&[0xea, 0, 1, 0, 0]);
    bytes[0x100] = 0xcb;
    let image = open(&program(&bytes, &[(0, 0x13)], (0, 0))).unwrap();
    let far = summarize(&image, BASE + 0x10, SUMMARY_DEPTH);
    assert_eq!(far.stack, returns(4, 0, true));
    assert_eq!(far.slot, Some(BASE + 0x100));
}

#[test]
fn long_and_circular_slot_chains_are_not_known() {
    // `jmp short +0` chains into the next jump.
    let chain = |jumps: usize| {
        let mut code = [0xeb, 0].repeat(jumps);
        code.push(0xc3);
        stack(&code)
    };
    assert_eq!(chain(MAX_SLOT_JUMPS), returns(2, 0, true));
    assert_eq!(chain(MAX_SLOT_JUMPS + 1), unknown("depth"));
    // jmp $
    assert_eq!(stack(&[0xeb, 0xfe]), unknown("recursive"));
    // Two jumps at each other, asked in both orders.
    for order in [[0, 2], [2, 0]] {
        let image = image(&[(0x10, &[0xeb, 0, 0xeb, 0xfc])]);
        for offset in order {
            let summary = summarize(&image, BASE + 0x10 + offset, SUMMARY_DEPTH);
            assert_eq!(summary.stack, unknown("recursive"));
        }
    }
}

#[test]
fn recursive_calls_do_not_depend_on_the_order_asked() {
    // At 0x10 a function that calls itself, at 0x20 and 0x30 two that call
    // each other.
    let code: [(u16, &[u8]); 3] = [
        (0x10, &[0xe8, 0xfd, 0xff, 0xc3]),
        (0x20, &[0xe8, 0x0d, 0x00, 0xc3]),
        (0x30, &[0xe8, 0xed, 0xff, 0xc3]),
    ];
    for order in [[0x10, 0x20, 0x30], [0x30, 0x20, 0x10]] {
        let image = image(&code);
        for offset in order {
            let summary = summarize(&image, BASE + offset, SUMMARY_DEPTH);
            assert_eq!(summary.stack, returns(2, 0, false), "{offset:x}");
        }
    }
}

#[test]
fn a_graph_records_its_direct_callees() {
    // call near 0x100; call far 0000:0010; call next; call bx; ret
    let mut bytes = vec![0; 0x200];
    bytes[..14].copy_from_slice(&[
        0xe8, 0xfd, 0x00, 0x9a, 0x10, 0x00, 0x00, 0x00, 0xe8, 0x00, 0x00, 0xff, 0xd3, 0xc3,
    ]);
    bytes[0x10] = 0xcb;
    bytes[0x100..0x103].copy_from_slice(&[0xc2, 6, 0]);
    let image = open(&program(&bytes, &[(0, 6)], (0, 0))).unwrap();
    let graph =
        analyze_function_with_profile(&image, BASE, SUMMARY_LIMITS, AnalysisProfile::Current, None)
            .unwrap();
    let summaries = callee_summaries(&graph);
    assert_eq!(summaries.len(), 2, "{:?}", graph.warnings);
    assert_eq!(summaries[&(BASE + 0x100)].stack, returns(2, 6, true));
    assert_eq!(summaries[&(BASE + 0x10)].stack, returns(4, 0, true));
}

#[test]
fn words_read_back() {
    for summary in [
        CalleeSummary {
            stack: returns(4, 6, true),
            slot: None,
            changes: 0,
            uses_frame: false,
            reach: 0,
            reach_writes: false,
            listed: false,
            register_arguments: Some(RegisterReads::default()),
            interrupts: false,
        },
        CalleeSummary {
            stack: returns(2, 0, false),
            slot: Some(BASE + 0x100),
            changes: 5,
            uses_frame: true,
            reach: 3,
            reach_writes: true,
            listed: false,
            register_arguments: Some(RegisterReads {
                read: 3,
                maybe: 1216,
            }),
            interrupts: true,
        },
        CalleeSummary {
            stack: CalleeStack::StackProbe {
                far: true,
                proven: false,
            },
            slot: Some(BASE),
            changes: 0,
            uses_frame: false,
            reach: 0,
            reach_writes: false,
            listed: false,
            register_arguments: Some(RegisterReads::default()),
            interrupts: false,
        },
        CalleeSummary {
            stack: unknown("recursive"),
            slot: None,
            changes: 0,
            uses_frame: false,
            reach: 2,
            reach_writes: false,
            listed: true,
            register_arguments: Some(RegisterReads::default()),
            interrupts: false,
        },
        CalleeSummary {
            stack: CalleeStack::Contradicts("iret".to_owned()),
            slot: None,
            changes: 0,
            uses_frame: false,
            reach: 0,
            reach_writes: false,
            listed: false,
            register_arguments: Some(RegisterReads::default()),
            interrupts: false,
        },
    ] {
        assert_eq!(CalleeSummary::parse(&summary.words()), Some(summary));
    }
}

#[test]
fn malformed_text_is_not_read() {
    for text in [
        "",
        "ret=2 pops=0",
        "ret=3 pops=0 proven",
        "ret=2 pops=x proven",
        "ret=2 pops=0 certain",
        "probe=middle",
        "unknown=",
        "proven",
        "slot=0x10",
        "unknown=limit slot=0xzz",
    ] {
        let words: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
        assert_eq!(CalleeSummary::parse(&words), None, "{text}");
    }
}

#[test]
fn a_jump_stored_in_data_is_a_slot() {
    let mut bytes = vec![0; 0x60];
    // mov di, 4; mov ss, di; call far 4:0000; call far 4:0008; ret
    bytes[..16].copy_from_slice(&[
        0xbf, 0x04, 0x00, 0x8e, 0xd7, 0x9a, 0x00, 0x00, 0x04, 0x00, 0x9a, 0x08, 0x00, 0x04, 0x00,
        0xc3,
    ]);
    // retf 6
    bytes[0x20..0x23].copy_from_slice(&[0xca, 6, 0]);
    // jmp far 2:0000, relocated; jmp far 0:0, to be filled in
    bytes[0x40..0x45].copy_from_slice(&[0xea, 0, 0, 2, 0]);
    bytes[0x48] = 0xea;
    let image = open(&program(&bytes, &[(0, 1), (0, 8), (0, 13), (4, 3)], (0, 0))).unwrap();
    assert!(!image.is_executable_address(BASE + 0x4_0000));

    let filled = summarize(&image, BASE + 0x4_0000, SUMMARY_DEPTH);
    // The program may rewrite the slot: never proven.
    assert_eq!(filled.stack, returns(4, 6, false));
    assert_eq!(filled.slot, Some(BASE + 0x2_0000));
    let empty = summarize(&image, BASE + 0x4_0008, SUMMARY_DEPTH);
    assert_eq!(empty.stack, unknown("runtime-slot"));
    assert_eq!(empty.slot, None);
}

#[test]
fn off_sixteen_bit_x86_the_profile_is_current() {
    let bytes = crate::sweep::pe32_fixture::Pe32::new().finish(false);
    let image = Image::open_snapshot_bytes(std::path::Path::new("pe32.exe"), bytes.into()).unwrap();
    let graph = |profile| {
        let graph = analyze_function_with_profile(&image, 0x40_1000, SUMMARY_LIMITS, profile, None)
            .unwrap();
        serde_json::to_value(graph).unwrap()
    };
    assert_eq!(
        graph(AnalysisProfile::X86_16Calls),
        graph(AnalysisProfile::Current)
    );
}

/// [`x86_16_own_stack`] and the lift reject the same returns.
#[test]
fn the_lift_rejects_the_returns_the_stack_walk_does() {
    // jz +2; push ax; ret; call near to the `ret 6` at 0x100; ret
    let image = image(&[
        (0x10, &[0x74, 2, 0x50, 0xc3, 0xe8, 0xe9, 0, 0xc3]),
        (0x100, &[0xc2, 6, 0]),
    ]);
    let graph = analyze_function_with_profile(
        &image,
        BASE + 0x10,
        SUMMARY_LIMITS,
        AnalysisProfile::Current,
        None,
    )
    .unwrap();
    let evidence = x86_16_own_stack(&graph, &HashMap::new()).evidence;
    assert_eq!(evidence.computed.len(), 1);
    let profile =
        crate::decompile::profile::for_graph(crate::decompile::profile::current(), &graph);
    let lifted = crate::ir::lift_function_for_profile(&graph, profile);
    let rejected: Vec<(u64, &str)> = lifted
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|instruction| match &instruction.effects[..] {
            [Effect::Opaque { reason }] => Some((instruction.address, reason.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(rejected, evidence.computed);
}

#[test]
fn a_probe_through_a_stored_jump_is_not_proven() {
    let mut bytes = vec![0; 0x60];
    // mov di, 4; mov ss, di; call far 4:0000; ret
    bytes[..11].copy_from_slice(&[
        0xbf, 0x04, 0x00, 0x8e, 0xd7, 0x9a, 0x00, 0x00, 0x04, 0x00, 0xc3,
    ]);
    // The far probe.
    bytes[0x20..0x20 + FAR_PROBE.len()].copy_from_slice(&FAR_PROBE);
    // jmp far 2:0000, relocated
    bytes[0x40..0x45].copy_from_slice(&[0xea, 0, 0, 2, 0]);
    let image = open(&program(&bytes, &[(0, 1), (0, 8), (4, 3)], (0, 0))).unwrap();
    assert!(!image.is_executable_address(BASE + 0x4_0000));
    assert_eq!(
        summarize(&image, BASE + 0x4_0000, SUMMARY_DEPTH).stack,
        CalleeStack::StackProbe {
            far: true,
            proven: false
        }
    );
}

#[test]
fn a_call_of_the_next_instruction_is_no_call_across_the_wrap() {
    // At offset 0xfffd: call 0x0000, which is the next instruction.
    let record = InstructionRecord {
        address: BASE + 0xfffd,
        size: 3,
        bytes: crate::analysis::RecordBytes::from_hex("e80000").unwrap(),
        text: String::new(),
        flow: Default::default(),
        successors: smallvec::SmallVec::new(),
        jump_table: None,
        go_call: None,
        thumb_it: None,
        pe_import: None,
        xbe_kernel_import: None,
    };
    assert_eq!(next_address(&record), BASE);
    assert_eq!(direct_callee(&record), None);
}

#[test]
fn changes_are_taken_from_the_returns_with_sp_back_at_entry() {
    let changes = |code: &[u8]| summary(code).effects().changes;
    let si = 2;
    // call bx; xor si,si; ret: past a call nothing says that this returns.
    assert_eq!(changes(&[0xff, 0xd3, 0x33, 0xf6, 0xc3]), 0);
    // push bp; mov bp,sp; call bx; mov sp,bp; pop bp; xor si,si; ret
    let framed = [
        0x55, 0x8b, 0xec, 0xff, 0xd3, 0x8b, 0xe5, 0x5d, 0x33, 0xf6, 0xc3,
    ];
    assert_eq!(changes(&framed), si);
    // jz +3; xor si,si; ret; mov sp,bp; ret: changed at one return, nothing
    // known at the other.
    let mixed = [0x74, 3, 0x33, 0xf6, 0xc3, 0x8b, 0xe5, 0xc3];
    assert_eq!(changes(&mixed), si);
}

#[test]
fn an_sp_merely_unknown_at_a_return_contradicts_nothing() {
    // mov sp,bp; ret
    assert_eq!(stack(&[0x8b, 0xe5, 0xc3]), unknown("unknown-sp"));
    // jz +2; push ax; ret; mov sp,bp; ret: the first return is one for sure.
    assert_eq!(
        stack(&[0x74, 2, 0x50, 0xc3, 0x8b, 0xe5, 0xc3]),
        contradicts("computed-return")
    );
}

#[test]
fn a_register_read_before_it_is_written_is_an_argument() {
    let takes = |code: &[u8]| summary(code).effects().register_arguments;
    // push bx; mov bx, 1; pop bx; ret: a save is no read.
    assert!(!takes(&[0x53, 0xbb, 1, 0, 0x5b, 0xc3]));
    // xor ax, ax; mov bx, ax; ret
    assert!(!takes(&[0x31, 0xc0, 0x8b, 0xd8, 0xc3]));
    // call 0x100; mov bx, ax; ret: what a call leaves is its result.
    assert!(!takes(&[0xe8, 0xed, 0, 0x8b, 0xd8, 0xc3]));
    // mov [0x60], ax; ret
    assert!(takes(&[0xa3, 0x60, 0, 0xc3]));
    // mov al, 1; mov [0x60], ax; ret: ah is the caller's.
    assert!(takes(&[0xb0, 1, 0xa3, 0x60, 0, 0xc3]));
    // jz +3; mov dx, 1; mov [0x60], dx; ret: not written on every path.
    assert!(takes(&[0x74, 3, 0xba, 1, 0, 0x89, 0x16, 0x60, 0, 0xc3]));
    // mov es:[0x60], cs; ret
    assert!(takes(&[0x26, 0x8c, 0x0e, 0x60, 0, 0xc3]));
}

#[test]
fn an_interrupt_may_read_the_registers_not_written() {
    let takes = |code: &[u8]| summary(code).effects().register_arguments;
    // mov ah, 9; int 0x21; ret: the service takes dx.
    assert!(takes(&[0xb4, 9, 0xcd, 0x21, 0xc3]));
}

#[test]
fn a_count_that_may_be_written_is_read() {
    let takes = |code: &[u8]| summary(code).effects().register_arguments;
    // xor bx, bx; mov es, bx; xor si, si; xor di, di; rep movsw; ret: cx.
    assert!(takes(&[
        0x31, 0xdb, 0x8e, 0xc3, 0x31, 0xf6, 0x31, 0xff, 0xf3, 0xa5, 0xc3
    ]));
}

#[test]
fn a_stored_summary_without_register_evidence_is_not_taken_to_take_none() {
    let words = ["ret=2", "pops=0", "proven"].map(str::to_owned);
    let summary = CalleeSummary::parse(&words).unwrap();
    assert!(summary.effects().register_arguments);
}

#[test]
fn a_pushed_register_passed_to_a_call_is_read() {
    let takes = |code: &[u8]| {
        // `ret 2` at 0x100.
        let image = image(&[(0x10, code), (0x100, &[0xc2, 2, 0])]);
        summarize(&image, BASE + 0x10, SUMMARY_DEPTH)
            .effects()
            .register_arguments
    };
    // push ax; call 0x100; ret
    assert!(takes(&[0x50, 0xe8, 0xec, 0, 0xc3]));
    // mov ax, 1; push ax; call 0x100; ret
    assert!(!takes(&[0xb8, 1, 0, 0x50, 0xe8, 0xe9, 0, 0xc3]));
    // push si; call 0x100; ret: si is kept by convention.
    assert!(!takes(&[0x56, 0xe8, 0xec, 0, 0xc3]));
    // push cx; push ax; call 0x100; pop cx; ret with ax written: the first
    // push passes nothing.
    assert!(!takes(&[0x51, 0xb8, 1, 0, 0x50, 0xe8, 0xe8, 0, 0x59, 0xc3]));
}

#[test]
fn a_pushed_register_loaded_back_is_read() {
    let takes = |code: &[u8]| summary(code).effects().register_arguments;
    // push bp; mov bp,sp; push ax; mov bx,[bp-2]; mov sp,bp; pop bp; ret
    assert!(takes(&[
        0x55, 0x8b, 0xec, 0x50, 0x8b, 0x5e, 0xfe, 0x8b, 0xe5, 0x5d, 0xc3
    ]));
    // The same, one byte of it.
    assert!(takes(&[
        0x55, 0x8b, 0xec, 0x50, 0x8a, 0x5e, 0xfe, 0x8b, 0xe5, 0x5d, 0xc3
    ]));
    // push dx; pop es; ret
    assert!(takes(&[0x52, 0x07, 0xc3]));
    // jc +3; push ax; jmp +1; push dx; pop es; ret: either may be loaded.
    assert!(takes(&[0x72, 3, 0x50, 0xeb, 1, 0x52, 0x07, 0xc3]));
    // jc +3; push ax; jmp +2; push 5; pop bx; ret
    assert!(takes(&[0x72, 3, 0x50, 0xeb, 2, 0x6a, 5, 0x5b, 0xc3]));
    // push ax; add sp,2; ret
    assert!(!takes(&[0x50, 0x83, 0xc4, 2, 0xc3]));
    // push ax; pop ax; ret
    assert!(!takes(&[0x50, 0x58, 0xc3]));
    // push bp; mov bp,sp; push ax; mov word [bp-2],1; mov bx,[bp-2];
    // mov sp,bp; pop bp; ret
    assert!(!takes(&[
        0x55, 0x8b, 0xec, 0x50, 0xc7, 0x46, 0xfe, 1, 0, 0x8b, 0x5e, 0xfe, 0x8b, 0xe5, 0x5d, 0xc3
    ]));
}

#[test]
fn a_stored_callee_without_register_evidence_is_not_taken_to_take_none() {
    let stored = r#"{"changes":0,"uses_frame":false,"reach":0,"reach_writes":false}"#;
    let callee: crate::ir::X86_16Callee = serde_json::from_str(stored).unwrap();
    assert!(callee.register_arguments);
}

#[test]
fn a_stored_summary_in_an_earlier_form_is_not_read() {
    for last in ["register-arguments", "no-register-arguments"] {
        let words = ["ret=0", "pops=0", "proven", last].map(str::to_owned);
        assert_eq!(CalleeSummary::parse(&words), None);
    }
}

#[test]
fn a_call_reads_what_its_callee_does_not_keep() {
    let takes = |code: &[u8], callee: &[u8]| {
        let image = image(&[(0x10, code), (0x100, callee)]);
        summarize(&image, BASE + 0x10, SUMMARY_DEPTH)
            .register_arguments
            .unwrap()
    };
    let reads = |read, maybe| RegisterReads { read, maybe };
    // mov [0x60],ax; ret and mov [0x60],si; ret
    let reads_ax: &[u8] = &[0xa3, 0x60, 0, 0xc3];
    let reads_si: &[u8] = &[0x89, 0x36, 0x60, 0, 0xc3];
    // call 0x100; ret
    assert_eq!(takes(&[0xe8, 0xed, 0, 0xc3], reads_ax), reads(3, 0));
    // mov ax, 1; call 0x100; ret
    assert_eq!(
        takes(&[0xb8, 1, 0, 0xe8, 0xea, 0, 0xc3], reads_ax),
        reads(0, 0)
    );
    // call 0x100; ret: si is kept by convention, so it is not passed up.
    assert_eq!(takes(&[0xe8, 0xed, 0, 0xc3], reads_si), reads(0, 0));
    // call 0x100; ret, of mov ah,9; int 0x21; ret: the service's documented
    // dx is read.
    assert_eq!(
        takes(&[0xe8, 0xed, 0, 0xc3], &[0xb4, 9, 0xcd, 0x21, 0xc3]),
        reads(192, 0)
    );
    // int 0x60; ret: what the handler reads is not known, and not passed up.
    assert_eq!(
        takes(&[0xe8, 0xed, 0, 0xc3], &[0xcd, 0x60, 0xc3]),
        reads(0, 0)
    );
}

#[test]
fn a_known_dos_service_narrows_what_an_interrupt_takes() {
    let takes = |code: &[u8]| {
        let image = image(&[(0x10, code)]);
        summarize(&image, BASE + 0x10, SUMMARY_DEPTH)
            .register_arguments
            .unwrap()
    };
    let reads = |read, maybe| RegisterReads { read, maybe };
    // int 21h; ret
    assert_eq!(takes(&[0xcd, 0x21, 0xc3]), reads(0, 0x7ff));
    // mov ah,9; int 21h; ret: dx, and ds, which passes no argument.
    assert_eq!(takes(&[0xb4, 9, 0xcd, 0x21, 0xc3]), reads(192, 0));
    // mov ax,0x2500; int 21h; ret: al is set, so dx alone is left.
    assert_eq!(takes(&[0xb8, 0, 0x25, 0xcd, 0x21, 0xc3]), reads(192, 0));
    // mov ah,0x3e; int 21h; ret
    assert_eq!(takes(&[0xb4, 0x3e, 0xcd, 0x21, 0xc3]), reads(12, 0));
    // mov ah,9; lahf; int 21h; ret: an instruction that is not modeled may
    // have written ah.
    assert_eq!(takes(&[0xb4, 9, 0x9f, 0xcd, 0x21, 0xc3]), reads(0, 0x7fd));
    // mov ah,0x99; int 21h; ret: an unlisted service.
    assert_eq!(takes(&[0xb4, 0x99, 0xcd, 0x21, 0xc3]), reads(0, 0x7fd));
}

#[test]
fn a_parameter_list_is_known_where_every_access_is() {
    let listed = |code: &[u8]| {
        let summary = summary(code);
        (summary.listed, summary.reach)
    };
    // push bp; mov bp, sp; mov ax, [bp+6]; pop bp; ret
    assert_eq!(
        listed(&[0x55, 0x8b, 0xec, 0x8b, 0x46, 6, 0x5d, 0xc3]),
        (true, 2)
    );
    assert_eq!(listed(&[0xc3]), (true, 0));
    // Also where the returns remove words.
    assert_eq!(listed(&[0xc2, 2, 0]), (true, 0));
    // push bp; mov bp, sp; add bp, ax; mov ax, [bp+4]; pop bp; ret
    assert!(!listed(&[0x55, 0x8b, 0xec, 0x03, 0xe8, 0x8b, 0x46, 4, 0x5d, 0xc3]).0);
}

#[test]
fn a_register_popped_back_holds_what_it_was_entered_with() {
    let read = |code: &[u8]| summary(code).register_arguments.unwrap().read;
    // push ax; mov ax,1; pop ax; mov bx,ax; ret
    assert_eq!(read(&[0x50, 0xb8, 1, 0, 0x58, 0x89, 0xc3, 0xc3]), 3);
    // push cx; mov cx,1; mov [0x60],cx; pop cx; ret
    assert_eq!(
        read(&[0x51, 0xb9, 1, 0, 0x89, 0x0e, 0x60, 0, 0x59, 0xc3]),
        0
    );
    // mov ax,1; push ax; pop ax; mov bx,ax; ret
    assert_eq!(read(&[0xb8, 1, 0, 0x50, 0x58, 0x89, 0xc3, 0xc3]), 0);
}

#[test]
fn a_pop_from_an_unknown_slot_may_give_a_register_back() {
    let reads = |code: &[u8]| summary(code).register_arguments.unwrap();
    // push ax; call [0x70]; pop ax; mov [0x60],ax; ret
    let popped = reads(&[0x50, 0xff, 0x16, 0x70, 0, 0x58, 0xa3, 0x60, 0, 0xc3]);
    assert_eq!((popped.read, popped.maybe), (0, 3));
    // push ax; call [0x70]; pop dx; mov [0x60],dx; ret: into another register.
    let moved = reads(&[0x50, 0xff, 0x16, 0x70, 0, 0x5a, 0x89, 0x16, 0x60, 0, 0xc3]);
    assert_eq!((moved.read, moved.maybe), (0, 192));
    // push ax; call [0x70]; pop word [0x60]; ret
    let stored = reads(&[0x50, 0xff, 0x16, 0x70, 0, 0x8f, 0x06, 0x60, 0, 0xc3]);
    assert_eq!((stored.read, stored.maybe), (0, 3));
    // mov ax,1; push ax; call [0x70]; pop ax; mov [0x60],ax; ret: nothing that
    // the function was entered with is pushed.
    let written = reads(&[
        0xb8, 1, 0, 0x50, 0xff, 0x16, 0x70, 0, 0x58, 0xa3, 0x60, 0, 0xc3,
    ]);
    assert_eq!(written, RegisterReads::default());
    // push ax; call [0x70]; pop ax; ret: not read.
    assert_eq!(
        reads(&[0x50, 0xff, 0x16, 0x70, 0, 0x58, 0xc3]),
        RegisterReads::default()
    );
}

#[test]
fn a_pop_of_a_word_pushed_past_a_call_is_known() {
    // call [0x70]; push di; pop word [0x60]; ret, after a push of si.
    let code = [0x56, 0xff, 0x16, 0x70, 0, 0x57, 0x8f, 0x06, 0x60, 0, 0xc3];
    assert_eq!(
        summary(&code).register_arguments,
        Some(RegisterReads::default())
    );
}

#[test]
fn a_pop_right_after_a_push_takes_that_word() {
    // push si; sub sp,dx; push ss; pop es; mov bx,es:[0x60]; ret
    let code = [
        0x56, 0x29, 0xd4, 0x16, 0x07, 0x26, 0x8b, 0x1e, 0x60, 0, 0xc3,
    ];
    assert_eq!(summary(&code).register_arguments.unwrap().maybe, 0);
}

#[test]
fn a_pushed_register_loaded_into_another_is_read() {
    // push si; pop bx; mov ax,[bx]; ret
    let moved = [0x56, 0x5b, 0x8b, 0x07, 0xc3];
    // push bp; mov bp,sp; push si; mov ax,[bp-2]; mov sp,bp; pop bp; ret
    let loaded = [
        0x55, 0x8b, 0xec, 0x56, 0x8b, 0x46, 0xfe, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    for code in [&moved[..], &loaded] {
        assert_eq!(summary(code).register_arguments.unwrap().read, 256);
    }
    // ... mov si,[bp-2] restores it.
    let restored = [
        0x55, 0x8b, 0xec, 0x56, 0x8b, 0x76, 0xfe, 0x8b, 0xe5, 0x5d, 0xc3,
    ];
    assert_eq!(summary(&restored).register_arguments.unwrap().read, 0);
}
