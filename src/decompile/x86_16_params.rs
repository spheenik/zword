//! Incoming stack parameters of 16-bit x86 (profile bit 89). The function's
//! own returns fix its convention (`CallConvention::X86_16`), which says
//! where the words above the return address start. The words its unsimplified
//! effects access, read or written, are its parameters, where those are all
//! it can access (`ir::x86_16_stack_evidence`). Otherwise the list is unknown.

use crate::ir::{CallConvention, FunctionIr, StackEvidence, x86_16_stack_evidence};

use super::calls::stack_argument_slot_bytes;
use super::confidence::Confidence;
use super::summary::{
    FunctionSummary, MAX_STACK_PARAMETERS, Param, ParamPlace, Returns, popped_slots,
};

/// What the header says of parameters found here.
pub(super) const ASSUMPTION: &str = "stack words above the return address are parameters";

/// What a function with a 16-bit software interrupt assumes.
pub(super) const INTERRUPT_ASSUMPTION: &str = "software interrupts keep sp, bp and ss";

/// Declare the stack parameters of a 16-bit x86 function, or say why they are
/// unknown. `graph_partial` says the recorded graph has gaps.
pub(super) fn infer(ir: &FunctionIr, graph_partial: bool, summary: &mut FunctionSummary) {
    let far = ir
        .x86_16_call
        .is_some_and(|call| call.return_address_bytes == 4);
    let evidence = x86_16_stack_evidence(&ir.blocks, ir.entry, &|_| far, &ir.x86_16_opaque_calls);
    summary.x86_16 = true;
    summary.unproven_return = evidence.unproven.first().copied();
    summary.unshown_dx = evidence.unread_dx;
    summary.loaded_segment_access = evidence.loaded_access;
    match words(&evidence, graph_partial, summary) {
        Ok((base, count)) => {
            summary.params = (0..count)
                .map(|index| {
                    let offset = (base + 2 * index) as u32;
                    Param {
                        place: ParamPlace::Stack { offset },
                        name: format!("stack_{offset:x}"),
                        confidence: Confidence::Low,
                    }
                })
                .collect();
        }
        Err(why) => summary.unknown_params = Some(why.to_owned()),
    }
}

/// The offset of the first parameter word from the entry `sp`, and how many
/// there are.
fn words(
    evidence: &StackEvidence,
    graph_partial: bool,
    summary: &FunctionSummary,
) -> Result<(usize, usize), &'static str> {
    let Some(convention @ CallConvention::X86_16(call)) = summary.convention else {
        return Err("the returns give no calling convention");
    };
    // What the returns pop beyond the return address: a far return also
    // pops CS.
    let removed = match summary.stack_pop_bytes {
        Some(popped) => Some(popped.saturating_sub(u16::from(call.return_address_bytes) - 2)),
        None if summary.returns == Returns::NoReturn => Some(0),
        None => None,
    };
    // Returns that are all proven and remove words say how many parameters
    // there are, whatever else is not known of the accesses.
    let counted = removed.is_some_and(|removed| removed > 0)
        && !evidence.open
        && evidence.unproven.is_empty();
    if let Some(why) = evidence.unknown.filter(|_| !counted) {
        return Err(why);
    }
    if graph_partial {
        return Err("the control flow graph has gaps");
    }
    if summary.tail_call_count != 0 {
        return Err("the function has tail calls");
    }
    let base = i32::from(call.return_address_bytes);
    let word = stack_argument_slot_bytes(convention) as u16;
    let mut read = 0;
    for &(start, bytes) in &evidence.accesses {
        let start = i32::from(start);
        let end = start + i32::from(bytes);
        if end > base {
            // The last slot the byte range reaches.
            read = read.max(((end - 1 - base) / i32::from(word)) as usize + 1);
        }
    }
    if read > MAX_STACK_PARAMETERS {
        return Err("a stack access lies beyond the supported parameter slots");
    }
    let removed = removed.ok_or("the returns remove different numbers of bytes")?;
    if removed == 0 {
        return Ok((base as usize, read));
    }
    let count = popped_slots(removed, word)
        .ok_or("the returns remove a number of bytes that is no supported word count")?;
    if read > count {
        return Err("an access reaches beyond the words the return removes");
    }
    Ok((base as usize, count))
}

#[cfg(test)]
mod tests {
    use crate::analysis::{
        AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord, Limits,
        RecordBytes,
    };
    use crate::decompile::DecompilationStatus;
    use crate::decompile::hir::IssueKind;
    use crate::decompile::{pipeline, profile};

    #[test]
    fn a_modelled_call_says_what_it_rests_on() {
        // push ax; call bx; pop cx; mov cx, 0; ret
        let text = text(&["50", "ffd3", "59", "b90000", "c3"], profile::current());
        assert!(
            text.contains("x86_16 1 (caller cleanup 1) at 1 call with inferred arguments"),
            "{text}"
        );
    }

    /// The text of the function whose one block has `code`, under `request`.
    fn text(code: &[&str], request: &'static profile::SemanticProfile) -> String {
        flow(&[(code, &[])], request)
    }

    /// The text of the function of `blocks`, laid out in order: each with its
    /// code and the indexes of its successors.
    fn flow(blocks: &[(&[&str], &[usize])], request: &'static profile::SemanticProfile) -> String {
        recorded(blocks, AnalysisStatus::Complete, request)
    }

    /// [`flow`] of a graph recorded with `status`.
    fn recorded(
        blocks: &[(&[&str], &[usize])],
        status: AnalysisStatus,
        request: &'static profile::SemanticProfile,
    ) -> String {
        decompiled(blocks, status, request)
            .lines
            .iter()
            .map(|line| format!("{}\n", line.text))
            .collect()
    }

    fn decompiled(
        blocks: &[(&[&str], &[usize])],
        status: AnalysisStatus,
        request: &'static profile::SemanticProfile,
    ) -> crate::decompile::Decompilation {
        let mut address = 0x1000_0000;
        let starts: Vec<u64> = blocks
            .iter()
            .scan(address, |next, (code, _)| {
                let start = *next;
                *next += code.iter().map(|hex| (hex.len() / 2) as u64).sum::<u64>();
                Some(start)
            })
            .collect();
        let count = blocks.iter().map(|(code, _)| code.len()).sum();
        let blocks: Vec<Block> = blocks
            .iter()
            .zip(&starts)
            .map(|(&(code, successors), &start)| Block {
                start,
                instructions: code
                    .iter()
                    .map(|hex| {
                        let record = InstructionRecord {
                            address,
                            size: (hex.len() / 2) as u32,
                            bytes: RecordBytes::from_hex(&(*hex).to_owned()).unwrap(),
                            text: String::new(),
                            flow: Default::default(),
                            successors: smallvec::SmallVec::new(),
                            jump_table: None,
                            go_call: None,
                            thumb_it: None,
                            pe_import: None,
                            xbe_kernel_import: None,
                        };
                        address += u64::from(record.size);
                        record
                    })
                    .collect(),
                successors: successors.iter().map(|&index| starts[index]).collect(),
            })
            .collect();
        let graph = FunctionGraph {
            schema_version: 1,
            stage: "test".to_owned(),
            format: crate::mz::FORMAT.to_owned(),
            architecture: crate::ne::ARCHITECTURE.to_owned(),
            arm_mode: None,
            entry: 0x1000_0000,
            limits: Limits {
                max_instructions: 100,
                max_blocks: 10,
            },
            status,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: count,
            blocks,
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let context = pipeline::Context::for_profile(request);
        pipeline::run(&graph, &context).decompilation
    }

    /// push bp; mov bp, sp; sub sp, 2; mov ax, [bp+first]; mov [bp-2], ax;
    /// add word [bp+first+2], 1; mov ax, [bp+first+2]; add ax, [bp-2];
    /// mov sp, bp; pop bp; then `ret`.
    fn body(first: u8, ret: &str) -> Vec<String> {
        let second = first + 2;
        [
            "55".to_owned(),
            "8bec".to_owned(),
            "83ec02".to_owned(),
            format!("8b46{first:02x}"),
            "8946fe".to_owned(),
            format!("8346{second:02x}01"),
            format!("8b46{second:02x}"),
            "0346fe".to_owned(),
            "8be5".to_owned(),
            "5d".to_owned(),
            ret.to_owned(),
        ]
        .into()
    }

    fn newer(code: &[String]) -> String {
        let code: Vec<&str> = code.iter().map(String::as_str).collect();
        text(&code, profile::current())
    }

    #[test]
    fn the_return_says_where_the_parameters_start() {
        // A slot the body writes is still a parameter.
        let far = newer(&body(6, "cb"));
        assert!(
            far.contains("(uint16_t stack_4, uint16_t stack_6)"),
            "{far}"
        );
        let near = newer(&body(4, "c3"));
        assert!(
            near.contains("(uint16_t stack_2, uint16_t stack_4)"),
            "{near}"
        );
        for output in [far, near] {
            assert!(output.contains("local_4"), "{output}");
            assert!(!output.contains("x86_16_"), "{output}");
            assert!(!output.contains("0xffff"), "{output}");
        }
    }

    #[test]
    fn a_multiply_and_a_divide_print_in_sixteen_bits() {
        // push bp; mov bp, sp; mov ax, [bp+4]; mov bx, [bp+6]; mul bx;
        // pop bp; ret
        let product = text(
            &["55", "8bec", "8b4604", "8b5e06", "f7e3", "5d", "c3"],
            profile::current(),
        );
        assert_params(&product, "uint16_t stack_2, uint16_t stack_4");
        assert!(
            product.contains("(uint32_t)(uint16_t)stack_2 * (uint16_t)"),
            "{product}"
        );
        // ...; mov ax, [bp+4]; xor dx, dx; mov bx, [bp+6]; div bx;
        // mov ax, dx; ...
        let remainder = text(
            &[
                "55", "8bec", "8b4604", "33d2", "8b5e06", "f7f3", "8bc2", "5d", "c3",
            ],
            profile::current(),
        );
        assert!(
            remainder.contains("(uint16_t)stack_2 % (uint16_t)"),
            "{remainder}"
        );
        // ...; mov ax, [bp+4]; cwd; mov bx, [bp+6]; idiv bx; ...
        let quotient = text(
            &["55", "8bec", "8b4604", "99", "8b5e06", "f7fb", "5d", "c3"],
            profile::current(),
        );
        assert!(
            quotient.contains("(int16_t)stack_2 / (int16_t)"),
            "{quotient}"
        );
        // A 16-bit address is not an operand the intrinsic prints; the
        // words read still count as parameters.
        // ...; mov ax, [bp+4]; mul word [bp+6]; pop bp; ret
        let memory = text(
            &["55", "8bec", "8b4604", "f76606", "5d", "c3"],
            profile::current(),
        );
        assert_params(&memory, "uint16_t stack_2, uint16_t stack_4");
        assert!(
            memory.contains("__x86_wide_multiply_bits16__ax(ax=stack_2)"),
            "{memory}"
        );
        // ...; mov ax, [bp+4]; cwd; idiv word [bp+6]; pop bp; ret
        let memory_divide = text(
            &["55", "8bec", "8b4604", "99", "f77e06", "5d", "c3"],
            profile::current(),
        );
        assert_params(&memory_divide, "uint16_t stack_2, uint16_t stack_4");
        for output in [product, remainder, quotient, memory, memory_divide] {
            assert!(!output.contains("rax"), "{output}");
            assert!(!output.contains("rdx"), "{output}");
        }
    }

    #[test]
    fn an_interrupt_shows_its_number_and_keeps_the_parameters() {
        // push bp; mov bp, sp; mov dx, [bp+4]; mov ah, 9; int 21h;
        // mov ax, [bp+6]; pop bp; ret
        let code: [&str; 8] = ["55", "8bec", "8b5604", "b409", "cd21", "8b4606", "5d", "c3"];
        let result = decompiled(
            &[(&code, &[])],
            AnalysisStatus::Complete,
            profile::current(),
        );
        assert_ne!(result.status, DecompilationStatus::Complete);
        let output = text(&code, profile::current());
        assert!(
            output.contains("software interrupt 21h runs code that is not analysed"),
            "{output}"
        );
        assert!(
            output.contains("software interrupts keep sp, bp and ss"),
            "{output}"
        );
        assert_params(&output, "uint16_t stack_2, uint16_t stack_4");
        // lea dx, [bp+4]; int 21h: the service may write the parameters.
        let output = newer(&[
            "55".into(),
            "8bec".into(),
            "8d5604".into(),
            "cd21".into(),
            "5d".into(),
            "c3".into(),
        ]);
        assert_unknown(&output, "a stack address escapes");
    }

    #[test]
    fn a_string_instruction_keeps_the_parameters_unless_it_reaches_the_stack() {
        // push bp; mov bp, sp; mov di, [bp+4]; mov cx, 8; rep stosb; pop bp; ret
        let output = text(
            &["55", "8bec", "8b7e04", "b90800", "f3aa", "5d", "c3"],
            profile::current(),
        );
        assert!(output.contains("rep stosb stores at es:di"), "{output}");
        assert_params(&output, "uint16_t stack_2");
        // ...; lea si, [bp+4]; movsw: it copies from the parameters.
        let output = text(
            &["55", "8bec", "8d7604", "a5", "5d", "c3"],
            profile::current(),
        );
        assert_unknown(&output, "a string instruction goes through a stack address");
    }

    #[test]
    fn a_table_lookup_prints_its_unsigned_index() {
        // mov bx, 0x100; mov al, 0x83; xlatb; ret
        let output = text(&["bb0001", "b083", "d7", "c3"], profile::current());
        assert!(output.contains("*(uint8_t*)0x183"), "{output}");
    }

    #[test]
    fn a_string_store_of_a_stack_address_counts_as_a_store_of_it() {
        // push bp; mov bp, sp; lea ax, [bp+4]; stosw; pop bp; ret
        let output = text(
            &["55", "8bec", "8d4604", "ab", "5d", "c3"],
            profile::current(),
        );
        assert!(output.contains("unknown arguments"), "{output}");
        // ...; lea ax, [bp-2]: a local is exposed, the parameters stay.
        let output = text(
            &["55", "8bec", "8d46fe", "ab", "5d", "c3"],
            profile::current(),
        );
        assert!(!output.contains("unknown arguments"), "{output}");
    }

    #[test]
    fn calls_and_unlifted_instructions_leave_parameters_unknown() {
        // call near; pushf; int 21h
        for (extra, why) in [
            ("e80000", "the function has calls"),
            ("9c", "an instruction is not lifted"),
            ("9c", "an instruction is not lifted"),
        ] {
            let mut code = body(4, "c3");
            code.insert(3, extra.to_owned());
            assert_unknown(&newer(&code), why);
        }
        // iret
        let output = newer(&body(4, "cf"));
        assert_unknown(&output, "the returns give no calling convention");
    }

    /// `output` says its parameter list is unknown, and why.
    fn assert_unknown(output: &str, why: &str) {
        let note = format!("// note: stack parameters are unknown: {why}\n");
        assert!(output.contains(&note), "{output}");
        assert!(
            output.contains("sub_10000000(/* unknown arguments */)"),
            "{output}"
        );
        assert!(!output.contains("stack_"), "{output}");
    }

    /// The parameter list `output` declares, under the line saying what that
    /// assumes.
    fn assert_params(output: &str, list: &str) {
        assert!(
            output.contains("stack words above the return address are parameters"),
            "{output}"
        );
        assert!(
            output.contains(&format!("sub_10000000({list})")),
            "{output}"
        );
        assert!(!output.contains("unknown arguments"), "{output}");
    }

    const ONE: &str = "uint16_t stack_4";
    const TWO: &str = "uint16_t stack_4, uint16_t stack_6";

    #[test]
    fn a_read_the_simplifier_drops_still_counts() {
        // push bp; mov bp, sp; cmp word [bp+6], 1; nop; nop; jmp L;
        // L: pop bp; retf
        let output = flow(
            &[
                (&["55", "8bec", "837e0601", "90", "90", "eb00"], &[1]),
                (&["5d", "cb"], &[]),
            ],
            profile::current(),
        );
        assert_params(&output, ONE);
    }

    #[test]
    fn a_far_pointer_and_a_pair_are_two_words() {
        // mov ax, [bp+6]; mov dx, [bp+8]
        let output = text(
            &["55", "8bec", "8b4606", "8b5608", "5d", "cb"],
            profile::current(),
        );
        assert_eq!(output, PAIR.trim_start());
        // mov bx, [bp+6]; mov es, [bp+8]; mov al, es:[bx]
        let output = text(
            &["55", "8bec", "8b5e06", "8e4608", "268a07", "5d", "cb"],
            profile::current(),
        );
        assert_params(&output, TWO);
    }

    const PAIR: &str = "
// assumes: saves of bp not shown; stack words above the return address are parameters
// note: the value left in dx at return is not shown
uint16_t sub_10000000(uint16_t stack_4, uint16_t stack_6) {
    return stack_4;
}
";

    #[test]
    fn sp_copied_to_a_register_reads_through_the_stack_segment_only() {
        // mov bx, sp; mov ax, ss:[bx+2]; ret
        let output = text(&["89e3", "368b4702", "c3"], profile::current());
        assert_params(&output, "uint16_t stack_2");
        // The same through ds, whose base may differ.
        let output = text(&["89e3", "8b4702", "c3"], profile::current());
        assert_unknown(&output, "a stack address is used with another segment");
    }

    #[test]
    fn every_slot_an_access_covers_is_a_parameter() {
        for (access, list) in [
            // mov al, [bp+7]
            ("8a4607", ONE),
            // mov ax, [bp+7]
            ("8b4607", TWO),
            // mov dword [bp+6], 0x12345678
            ("66c7460678563412", TWO),
            // mov word [bp+6], 1
            ("c746060100", ONE),
        ] {
            let output = text(&["55", "8bec", access, "5d", "cb"], profile::current());
            assert_params(&output, list);
        }
    }

    #[test]
    fn addresses_that_are_not_followed_leave_parameters_unknown() {
        for (code, why) in [
            // lea ax, [bp+6]; mov [0x100], ax
            (&["8d4606", "a30001"][..], "a stack address escapes"),
            // lea ax, [bp+6]
            (&["8d4606"], "a stack address escapes"),
            // mov ax, [bp+si+6]
            (&["8b4206"], "a stack access is indexed"),
            // lea ax, [bp+6]; add ax, si
            (
                &["8d4606", "01f0"],
                "a stack address is used in arithmetic that is not followed",
            ),
            // mov ax, [bp+0x40]
            (
                &["8b4640"],
                "a stack access lies beyond the supported parameter slots",
            ),
        ] {
            let code = [&["55", "8bec"][..], code, &["5d", "cb"]].concat();
            assert_unknown(&text(&code, profile::current()), why);
        }
    }

    #[test]
    fn the_address_of_a_local_may_leave_the_function() {
        // sub sp, 2; lea ax, [bp-2]; mov [0x100], ax; mov ax, [bp+6]
        let output = text(
            &[
                "55", "8bec", "83ec02", "8d46fe", "a30001", "8b4606", "89ec", "5d", "cb",
            ],
            profile::current(),
        );
        assert_params(&output, ONE);
    }

    #[test]
    fn a_return_above_pushed_words_is_a_computed_jump() {
        // push ax; push bx; retf
        let output = text(&["50", "53", "cb"], profile::current());
        assert_eq!(output, COMPUTED.trim_start());
        // Its far return says nothing where another returns near: after
        // cmp ax, 0; je: push ax; push bx; retf / ret
        let output = flow(
            &[
                (&["85c0", "7403"], &[1, 2]),
                (&["50", "53", "cb"], &[]),
                (&["c3"], &[]),
            ],
            profile::current(),
        );
        // The return address is the near one, or the note would name the
        // missing convention.
        assert_unknown(&output, "an instruction is not lifted");
        assert!(output.contains("__unknown_continuation"), "{output}");
    }

    const COMPUTED: &str = "
// note: stack parameters are unknown: the returns give no calling convention
void sub_10000000(/* unknown arguments */) {
    *(uint16_t*)((uint16_t)(sp - 2)) = ax;
    *(uint16_t*)((uint16_t)(sp - 4)) = bx;
    __unknown_continuation(); /* opaque memory: sp is not at its entry value at this return: a computed transfer */
}
";

    #[test]
    fn a_frame_pointer_saved_around_code_is_no_computed_jump() {
        // push bp; mov bp, sp; push bp; int 0x10; pop bp; mov sp, bp; pop bp
        let output = text(
            &["55", "8bec", "55", "cd10", "5d", "8be5", "5d", "cb"],
            profile::current(),
        );
        assert!(!output.contains("computed transfer"), "{output}");
        // push bp; mov bp, sp; push bp; mov bp, si; pop bp; mov ax, [bp+6]
        let output = text(
            &["55", "8bec", "55", "8bee", "5d", "8b4606", "5d", "cb"],
            profile::current(),
        );
        // The pop gives back exactly what was pushed: the frame's address.
        assert_params(&output, "uint16_t stack_4");
    }

    #[test]
    fn a_replaced_return_address_is_a_computed_jump() {
        let replaced = "the return address may be replaced before this return";
        // pop ax; push bx; ret
        let output = text(&["58", "53", "c3"], profile::current());
        assert!(output.contains(replaced), "{output}");
        // mov [bp+2], ax
        for ret in ["c3", "cb"] {
            let output = text(&["55", "8bec", "894602", "5d", ret], profile::current());
            assert!(output.contains(replaced), "{output}");
            assert_unknown(&output, "the returns give no calling convention");
        }
        // mov [bp+4], ax: the segment of a far return, a near one's
        // parameter
        let output = text(&["55", "8bec", "894604", "5d", "cb"], profile::current());
        assert!(output.contains(replaced), "{output}");
        let output = text(&["55", "8bec", "894604", "5d", "c3"], profile::current());
        assert_params(&output, "uint16_t stack_2");
        // Replaced on one path: cmp ax, 0; je: mov [bp+2], ax
        let output = flow(
            &[
                (&["55", "8bec", "85c0", "7403"], &[1, 2]),
                (&["894602"], &[2]),
                (&["5d", "c3"], &[]),
            ],
            profile::current(),
        );
        assert!(output.contains(replaced), "{output}");
        // pop ax; push ax; ret
        let output = text(&["58", "50", "c3"], profile::current());
        assert!(!output.contains("computed transfer"), "{output}");
        assert!(output.contains("sub_10000000() {"), "{output}");
    }

    #[test]
    fn words_pushed_after_a_join_with_a_call_still_show() {
        // test ax, ax; je: int 0x10 / push ax; push bx; retf
        let output = flow(
            &[
                (&["85c0", "7402"], &[1, 2]),
                (&["cd10"], &[2]),
                (&["50", "53", "cb"], &[]),
            ],
            profile::current(),
        );
        assert!(output.contains("a computed transfer"), "{output}");
        // A loop with a call: nop; L: call; jne L; push ax; push bx; retf
        let output = flow(
            &[
                (&["90"], &[1]),
                (&["e80000", "75fb"], &[1, 2]),
                (&["50", "53", "cb"], &[]),
            ],
            profile::current(),
        );
        assert!(output.contains("a computed transfer"), "{output}");
        // Nothing pushed after the join.
        let output = flow(
            &[
                (&["85c0", "7402"], &[1, 2]),
                (&["cd10"], &[2]),
                (&["cb"], &[]),
            ],
            profile::current(),
        );
        assert!(!output.contains("computed transfer"), "{output}");
    }

    #[test]
    fn a_stack_address_is_followed_through_an_index() {
        // mov si, sp; xor bx, bx; lea bx, [bx+si]; mov ax, ss:[bx+2]; ret
        let output = text(
            &["89e6", "31db", "8d18", "368b4702", "c3"],
            profile::current(),
        );
        assert_unknown(
            &output,
            "a stack address is used in arithmetic that is not followed",
        );
        // mov bx, [bp+4]; mov si, [bp+6]; mov al, [bx+si]
        let output = text(
            &["55", "8bec", "8b5e04", "8b7606", "8a00", "5d", "c3"],
            profile::current(),
        );
        assert_params(&output, "uint16_t stack_2, uint16_t stack_4");
    }

    #[test]
    fn a_frame_address_popped_from_the_stack_stays_one() {
        // push bp; pop bx; mov ax, [bx+4]
        let output = text(
            &["55", "8bec", "55", "5b", "8b4704", "5d", "c3"],
            profile::current(),
        );
        assert_unknown(&output, "a stack address is used with another segment");
        assert!(output.contains("= (uint16_t)&local_2;"), "{output}");
        // mov bx, [bp+4]; mov ax, [bx+4]
        let output = text(
            &["55", "8bec", "8b5e04", "8b4704", "5d", "c3"],
            profile::current(),
        );
        assert_params(&output, "uint16_t stack_2");
    }

    /// Whether the function of `code` has a return not proven to be one.
    fn unproven(code: &[&str]) -> bool {
        let output = decompiled(&[(code, &[])], AnalysisStatus::Complete, profile::current());
        let reason = crate::decompile::listing::issue_reason(IssueKind::UnprovenReturn);
        let found = output
            .unknowns
            .iter()
            .any(|unknown| unknown.reason == reason);
        assert!(
            !found || output.status == DecompilationStatus::Partial,
            "{output:?}"
        );
        found
    }

    #[test]
    fn a_return_is_proven_only_at_the_entry_sp_with_its_address_kept() {
        // ret
        assert!(!unproven(&["c3"]));
        // call near; ret: sp is past the call
        assert!(unproven(&["e80000", "c3"]));
        // The frame restores sp: push bp; mov bp, sp; call; mov sp, bp
        assert!(!unproven(&["55", "8bec", "e80000", "89ec", "5d", "c3"]));
        // int 0x25 is not lifted and may take bp with it; int 0x10 is
        // assumed to keep it
        assert!(unproven(&["55", "8bec", "cd25", "89ec", "5d", "c3"]));
        assert!(!unproven(&["55", "8bec", "cd10", "89ec", "5d", "c3"]));
        // mov byte [bp+si-8], 0: the index may reach the return address
        let code = ["55", "8bec", "83ec08", "c642f800", "89ec", "5d", "c3"];
        assert!(unproven(&code));
        let output = text(&code, profile::current());
        assert!(!output.contains("computed transfer"), "{output}");
        // mov byte [bp-8], 0
        assert!(!unproven(&[
            "55", "8bec", "83ec08", "c646f800", "89ec", "5d", "c3"
        ]));
    }

    #[test]
    fn sp_loaded_from_memory_is_not_known_to_be_back() {
        // mov sp, [0x100]; ret
        let output = text(&["8b260001", "c3"], profile::current());
        assert_unknown(&output, "the returns give no calling convention");
        assert!(
            output.contains("sp is not known to be at its entry value"),
            "{output}"
        );
        // mov bp, sp; mov bx, [bp+4]; mov sp, [bx+6]; retf: a longjmp
        let output = text(&["8bec", "8b5e04", "8b6706", "cb"], profile::current());
        assert!(
            output.contains("sp is not known to be at its entry value"),
            "{output}"
        );
    }

    #[test]
    fn a_return_that_removes_words_counts_them_whatever_is_accessed() {
        // mov ax, [bp+si+6]
        let indexed = ["55", "8bec", "8b4206", "5d", "ca0400"];
        assert_params(&text(&indexed, profile::current()), TWO);
        // A call, with the frame restoring sp
        let called = ["55", "8bec", "e80000", "89ec", "5d", "ca0400"];
        let output = text(&called, profile::current());
        assert!(output.contains(&format!("sub_10000000({TWO})")), "{output}");
        // The same returns removing nothing
        assert_unknown(
            &text(&["55", "8bec", "8b4206", "5d", "cb"], profile::current()),
            "a stack access is indexed",
        );
        // call; retf 4: sp is past the call, so the return proves nothing
        assert_unknown(
            &text(&["e80000", "ca0400"], profile::current()),
            "the function has calls",
        );
        // mov ax, [bp+0xa]; call; retf 2
        assert_unknown(
            &text(
                &["55", "8bec", "8b460a", "e80000", "89ec", "5d", "ca0200"],
                profile::current(),
            ),
            "an access reaches beyond the words the return removes",
        );
        // One path leaves by another way: je: jmp bx / retf 4
        let output = flow(
            &[
                (&["55", "8bec", "8b4206", "85c0", "7402"], &[1, 2]),
                (&["ffe3"], &[]),
                (&["5d", "ca0400"], &[]),
            ],
            profile::current(),
        );
        assert_unknown(&output, "a stack access is indexed");
    }

    #[test]
    fn a_stack_address_through_ds_is_no_stack_slot() {
        // push si; mov bx, sp; mov ax, [bx]; pop si; ret
        let code = ["56", "89e3", "8b07", "5e", "c3"];
        let output = text(&code, profile::current());
        assert!(output.contains("(sp - 2)) = si;"), "{output}");
        assert!(
            output.contains("return *(uint16_t*)((uint32_t)(ds_base + (uint16_t)(sp - 2)));"),
            "{output}"
        );
        // mov word [bx], 5 in its place: the save shows, and so does what
        // may overwrite it
        let code = ["56", "89e3", "c7070500", "5e", "c3"];
        let output = text(&code, profile::current());
        assert!(output.contains("(sp - 2)) = si;"), "{output}");
        assert!(output.contains("ds_base + (uint16_t)(sp - 2)"), "{output}");
        // mov word [bx], 5; pop ax: what is popped may not be si
        let output = text(&["56", "89e3", "c7070500", "58", "c3"], profile::current());
        assert!(output.contains("(sp - 2)) = si;"), "{output}");
        assert!(!output.contains("return si;"), "{output}");
        // mov bp, si; mov ax, [bp]: a plain word in bp reads through ss
        let output = text(
            &["55", "8bec", "89f5", "8b4600", "5d", "c3"],
            profile::current(),
        );
        assert!(output.contains("ss_base + si"), "{output}");
        // mov ax, [bp+6]: the caller's frame
        let output = text(&["8b4606", "c3"], profile::current());
        assert!(!output.contains("ss_base"), "{output}");
        // mov bx, [bp+4]; mov ax, [bx]; add ax, [0x100]: ordinary accesses
        // carry no base
        let output = text(
            &["55", "8bec", "8b5e04", "8b07", "03060001", "5d", "c3"],
            profile::current(),
        );
        assert!(!output.contains("_base"), "{output}");
    }

    #[test]
    fn the_bytes_a_return_removes_fix_the_count() {
        // mov ax, [bp+6]; retf 4
        let ret =
            |read: &str, ret: &str| text(&["55", "8bec", read, "5d", ret], profile::current());
        assert_params(&ret("8b4606", "ca0400"), TWO);
        // mov ax, [bp+8]; retf 2
        assert_unknown(
            &ret("8b4608", "ca0200"),
            "an access reaches beyond the words the return removes",
        );
        assert_unknown(
            &ret("8b4606", "ca0300"),
            "the returns remove a number of bytes that is no supported word count",
        );
    }

    #[test]
    fn a_near_return_removes_words_too() {
        // mov ax, [bp+4]; ret 4
        let output = text(
            &["55", "8bec", "8b4604", "5d", "c20400"],
            profile::current(),
        );
        assert_params(&output, "uint16_t stack_2, uint16_t stack_4");
    }

    #[test]
    fn a_graph_with_gaps_leaves_parameters_unknown() {
        let code = ["55", "8bec", "8b4606", "5d", "cb"];
        let output = recorded(&[(&code, &[])], AnalysisStatus::Partial, profile::current());
        assert_unknown(&output, "the control flow graph has gaps");
    }

    /// si is no save here, so the store that pushes it is printed.
    #[test]
    fn a_register_restored_on_one_path_is_no_save() {
        // push si; mov si, 1; je: pop si; pop bp; ret / mov sp, bp; pop bp
        let output = flow(
            &[
                (&["55", "8bec", "56", "be0100", "85c0", "7403"], &[1, 2]),
                (&["5e", "5d", "c3"], &[]),
                (&["89ec", "5d", "c3"], &[]),
            ],
            profile::current(),
        );
        assert!(output.contains("saves of bp not shown"), "{output}");
        assert!(output.contains("local_4 = si;"), "{output}");
    }

    #[test]
    fn a_jump_out_of_the_function_leaves_parameters_unknown() {
        // cmp ax, 0; je: mov ax, [bp+6]; pop bp; retf / jmp far out
        let output = flow(
            &[
                (&["55", "8bec", "85c0", "7405"], &[1, 2]),
                (&["8b4606", "5d", "cb"], &[]),
                (&["e90010"], &[]),
            ],
            profile::current(),
        );
        assert_unknown(&output, "control leaves the function");
    }

    #[test]
    fn a_stored_parameter_keeps_the_assumption() {
        // inc word [bp+4]; mov ax, [bp+4]
        let output = text(
            &["55", "8bec", "ff4604", "8b4604", "5d", "c3"],
            profile::current(),
        );
        assert_params(&output, "uint16_t stack_2");
    }

    #[test]
    fn a_function_without_parameters_says_so_by_listing_none() {
        let output = text(&["55", "8bec", "5d", "cb"], profile::current());
        assert!(output.contains("sub_10000000() {"), "{output}");
        assert!(!output.contains("note:"), "{output}");
    }

    #[test]
    fn a_value_left_in_dx_is_noted_unless_something_reads_it() {
        let note = "// note: the value left in dx at return is not shown";
        // mov dx, 1; ret
        let output = text(&["ba0100", "c3"], profile::current());
        assert!(output.contains(note), "{output}");
        // mov dx, 1; mov ax, dx; ret
        let output = text(&["ba0100", "89d0", "c3"], profile::current());
        assert!(!output.contains(note), "{output}");
        // push dx; mov dx, 1; pop dx; ret
        let output = text(&["52", "ba0100", "5a", "c3"], profile::current());
        assert!(!output.contains(note), "{output}");
    }

    #[test]
    fn a_result_without_a_convention_is_a_word() {
        // cmp ax, 0; je: mov ax, 1; retf / mov ax, 2; ret
        let output = flow(
            &[
                (&["85c0", "7404"], &[1, 2]),
                (&["b80100", "cb"], &[]),
                (&["b80200", "c3"], &[]),
            ],
            profile::current(),
        );
        assert!(output.contains("uint16_t sub_10000000("), "{output}");
        assert!(!output.contains("uint64_t"), "{output}");
    }

    #[test]
    fn a_lone_far_parameter_is_a_16_bit_word() {
        // push bp; mov bp, sp; mov ax, [bp+6]; pop bp; retf
        let output = text(&["55", "8bec", "8b4606", "5d", "cb"], profile::current());
        assert!(output.contains("(uint16_t stack_4)"), "{output}");
        assert!(output.contains("return stack_4;"), "{output}");
    }

    #[test]
    fn a_save_is_hidden_where_the_body_restores_the_register() {
        // push bp; mov bp, sp; push si; push di; push ds; mov si, [bp+4];
        // mov di, si; mov ds, di; mov ax, di; pop ds; pop di; pop si;
        // pop bp; ret
        let output = text(
            &[
                "55", "8bec", "56", "57", "1e", "8b7604", "89f7", "8edf", "89f8", "1f", "5f", "5e",
                "5d", "c3",
            ],
            profile::current(),
        );
        assert!(
            output.contains("saves of bp, si, di, ds not shown"),
            "{output}"
        );
        assert!(!output.contains("local_"), "{output}");
    }

    #[test]
    fn a_register_the_body_does_not_restore_keeps_its_save() {
        // push bp; mov bp, sp; push si; mov si, [bp+4]; mov ax, si;
        // mov sp, bp; pop bp; ret
        let output = text(
            &["55", "8bec", "56", "8b7604", "89f0", "89ec", "5d", "c3"],
            profile::current(),
        );
        assert!(output.contains("saves of bp not shown"), "{output}");
        assert!(output.contains("local_4 = si;"), "{output}");
    }

    #[test]
    fn near_and_far_returns_together_give_no_parameters_and_hide_no_save() {
        // push bp; mov bp, sp; push si; mov si, [bp+6]; mov ax, si;
        // pop si; pop bp; retf; ret
        let output = text(
            &["55", "8bec", "56", "8b7606", "89f0", "5e", "5d", "cb", "c3"],
            profile::current(),
        );
        assert!(!output.contains("stack_"), "{output}");
        assert!(!output.contains("not shown"), "{output}");
        assert!(output.contains("local_2 = bp;"), "{output}");
        assert!(output.contains("local_4 = si;"), "{output}");
    }

    #[test]
    fn the_older_profile_lifts_as_before() {
        let code = ["55", "8bec", "8b4606", "5d", "cb"];
        assert_eq!(
            text(&code, profile::before_x86_16_frames()),
            OLDER.trim_start()
        );
    }

    /// What the release without bit 89 printed for these bytes.
    const OLDER: &str = "
void sub_10000000() {
    *(uint16_t*)((uint16_t)(sp - 2)) = bp;
    __unknown_continuation(); /* opaque memory: return form is not modeled for 16-bit x86 */
}
";

    /// The status and text of the function of `blocks`.
    fn checked(blocks: &[(&[&str], &[usize])]) -> (DecompilationStatus, String) {
        let output = decompiled(blocks, AnalysisStatus::Complete, profile::current());
        let text = output
            .lines
            .iter()
            .map(|line| format!("{}\n", line.text))
            .collect();
        (output.status, text)
    }

    #[test]
    fn a_loaded_es_is_another_base() {
        // mov es, ax; mov cx, es:[0]; mov es, dx; mov bx, es:[0];
        // add cx, bx; mov ax, cx; ret
        let (status, output) = checked(&[(
            &[
                "8ec0",
                "268b0e0000",
                "8ec2",
                "268b1e0000",
                "01d9",
                "89c8",
                "c3",
            ],
            &[],
        )]);
        // The bases are not determined: the text reads unknown values.
        assert_eq!(status, DecompilationStatus::Partial);
        assert!(output.contains("unknown_es_base_10000000)"), "{output}");
        assert!(output.contains("unknown_es_base_10000007)"), "{output}");
        assert!(!output.contains("__opaque"), "{output}");
        // mov cx, es:[0]; mov es, dx; mov ax, cx; ret: nothing reads the
        // loaded base.
        let (status, output) = checked(&[(&["268b0e0000", "8ec2", "89c8", "c3"], &[])]);
        assert_eq!(status, DecompilationStatus::Complete);
        assert!(
            output.contains("return *(uint16_t*)((uint32_t)es_base);"),
            "{output}"
        );
    }

    #[test]
    fn a_store_through_a_reloaded_es_is_not_forwarded() {
        // mov es, ax; mov es:[0], si; mov es, dx; mov es:[0], di;
        // mov es, ax; mov bx, es:[0]; mov ax, bx; ret
        let (_, output) = checked(&[(
            &[
                "8ec0",
                "2689360000",
                "8ec2",
                "26893e0000",
                "8ec0",
                "268b1e0000",
                "89d8",
                "c3",
            ],
            &[],
        )]);
        for line in [
            "unknown_es_base_10000000) = si;",
            "unknown_es_base_10000007) = di;",
            "return *(uint16_t*)((uint32_t)unknown_es_base_1000000e);",
        ] {
            assert!(output.contains(line), "{output}");
        }
    }

    #[test]
    fn a_loaded_ds_cuts_the_default_accesses() {
        let loaded = "__opaque(\"ds is loaded: ds_base changes\", memory);";
        // mov ds, ax; mov cx, [0]; mov ds, dx; mov bx, [0]; sub cx, bx;
        // mov ax, cx; ret
        let (status, output) = checked(&[(
            &["8ed8", "8b0e0000", "8eda", "8b1e0000", "29d9", "89c8", "c3"],
            &[],
        )]);
        assert_eq!(status, DecompilationStatus::Partial);
        assert_eq!(output.matches(loaded).count(), 2, "{output}");
        assert!(
            output.contains("return (uint16_t)(v1 - *(uint16_t*)0);"),
            "{output}"
        );
        // mov [0], si; push ds; pop ds; mov ax, [0]; ret
        let (_, output) = checked(&[(&["89360000", "1e", "1f", "a10000", "c3"], &[])]);
        assert!(!output.contains(loaded), "{output}");
        // The selector copied: mov ax, ds; nop; inc bp; push bp;
        // mov bp, sp; push ds; mov ds, ax; mov cx, [0]; pop ds; pop bp;
        // dec bp; retf
        let (status, output) = checked(&[(
            &[
                "8cd8", "90", "45", "55", "8bec", "1e", "8ed8", "8b0e0000", "1f", "5d", "4d", "cb",
            ],
            &[],
        )]);
        assert_eq!(status, DecompilationStatus::Complete, "{output}");
        assert!(!output.contains(loaded), "{output}");
        // Loaded and nothing accessed through it: mov ds, ax; ret
        let (status, output) = checked(&[(&["8ed8", "c3"], &[])]);
        assert_eq!(status, DecompilationStatus::Complete, "{output}");
        // Restored before the access: push ds; mov ds, dx; pop ds;
        // mov ax, [0]; ret
        let (status, output) = checked(&[(&["1e", "8eda", "1f", "a10000", "c3"], &[])]);
        assert_eq!(status, DecompilationStatus::Complete, "{output}");
        assert_eq!(output.matches(loaded).count(), 2, "{output}");
        // Another word popped into ds: push dx; pop ds; mov ax, [0]; ret
        let (status, output) = checked(&[(&["52", "1f", "a10000", "c3"], &[])]);
        assert_eq!(status, DecompilationStatus::Partial, "{output}");
        assert!(output.contains(loaded), "{output}");
    }

    #[test]
    fn a_loaded_ss_forwards_nothing_and_proves_no_save() {
        // push bp; mov bp, sp; sub sp, 2; mov [bp-2], cx; mov ss, dx;
        // mov ax, [bp-2]; mov sp, bp; pop bp; retf
        let (_, output) = checked(&[(
            &[
                "55", "8bec", "83ec02", "894efe", "8ed2", "8b46fe", "8be5", "5d", "cb",
            ],
            &[],
        )]);
        assert!(output.contains("the stack segment is changed"), "{output}");
        assert!(
            output.contains("__opaque(\"ss is loaded: ss_base changes\", memory);"),
            "{output}"
        );
        assert!(!output.contains("saves of"), "{output}");
        assert!(output.contains("= bp;"), "{output}");
        assert!(!output.contains("return cx;"), "{output}");
    }

    #[test]
    fn a_load_of_a_segment_register_reads_through_the_old_base() {
        // mov es, es:[bx+2]; mov ax, es; ret
        let (status, output) = checked(&[(&["268e4702", "8cc0", "c3"], &[])]);
        assert_eq!(status, DecompilationStatus::Complete);
        assert!(output.contains("(es_base + "), "{output}");
        assert!(!output.contains("unknown_es_base"), "{output}");
        // mov ds, [bx]; mov ax, ds; ret
        let (_, output) = checked(&[(&["8e1f", "8cd8", "c3"], &[])]);
        let load = output.find("= *(uint16_t*)bx;").expect(&output);
        assert!(load < output.find("__opaque").expect(&output), "{output}");
    }

    #[test]
    fn a_changed_parameter_keeps_its_name() {
        // push bp; mov bp, sp; L: mov ax, [bp+4]; dec word [bp+4]; or ax, ax;
        // jne L; pop bp; ret
        let output = flow(
            &[
                (&["55", "8bec"], &[1]),
                (&["8b4604", "ff4e04", "0bc0", "75f6"], &[1, 2]),
                (&["5d", "c3"], &[]),
            ],
            profile::current(),
        );
        assert!(
            output.contains("stack_2 = (uint16_t)(stack_2 - 1);"),
            "{output}"
        );
        assert!(!output.contains("sp + "), "{output}");
        // mov byte [bp+4], 1; mov byte [bp+5], 1
        for (store, written) in [
            ("c6460401", "*(uint8_t*)&stack_2 = 1;"),
            ("c6460501", "*(uint8_t*)((uint8_t*)&stack_2 + 1) = 1;"),
        ] {
            let output = text(
                &["55", "8bec", store, "8b4604", "5d", "c3"],
                profile::current(),
            );
            assert!(output.contains(written), "{output}");
            assert!(!output.contains("sp + "), "{output}");
        }
        // lea bx, [bp+4]; mov ax, ss:[bx]; mov word ss:[bx], 1
        let output = text(
            &["55", "8bec", "8d5e04", "368b07", "36c7070100", "5d", "c3"],
            profile::current(),
        );
        assert!(output.contains("ss_base + (uint16_t)&stack_2;"), "{output}");
        assert!(!output.contains("sp + "), "{output}");
    }

    #[test]
    fn an_unknown_parameter_list_leaves_the_function_partial() {
        // pushf; ret
        let result = decompiled(
            &[(&["9c", "c3"], &[])],
            AnalysisStatus::Complete,
            profile::current(),
        );
        assert!(
            result
                .unknowns
                .iter()
                .any(|unknown| unknown.reason == "some arguments are not known"),
            "{:?}",
            result.unknowns
        );
    }
}
