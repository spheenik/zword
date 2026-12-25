use super::*;
use crate::mz::tests::{open, program};

/// The address of offset 0 of a program's code segment.
const BASE: u64 = 0x1000_0000;
/// Where the function asked about is.
const F: u16 = 0x40;

/// `mov ax, 1; ret`
const NEAR: &[u8] = &[0xb8, 1, 0, 0xc3];
/// `mov ax, 1; retf`
const FAR: &[u8] = &[0xb8, 1, 0, 0xcb];
/// `xor ax, ax; ret`: the end of a caller that reads nothing.
const DROP: &[u8] = &[0x33, 0xc0, 0xc3];
/// `mov bx, ax; ret`
const TAKE: &[u8] = &[0x89, 0xc3, 0xc3];

/// A program of one code segment with each of `code` at its offset, entered
/// at offset 0, and a data segment at image offset 0x200 with each of `data`.
/// `relocations` name words of the image by paragraph and offset; the last
/// one added names the data segment, so that it is one.
struct Program {
    image: Vec<u8>,
    relocations: Vec<(u16, u16)>,
}

impl Program {
    fn new(code: &[(u16, &[u8])]) -> Self {
        let mut image = vec![0xc3; 0x200];
        image.resize(0x300, 0);
        let mut made = Self {
            image,
            relocations: Vec::new(),
        };
        for &(offset, part) in code {
            made.put(usize::from(offset), part);
        }
        // mov ax, 0x20: the number of the data segment, where nothing runs.
        made.put(0x1f0, &[0xb8, 0x20, 0]);
        made.relocations.push((0, 0x1f1));
        made
    }

    fn put(&mut self, at: usize, part: &[u8]) {
        self.image[at..at + part.len()].copy_from_slice(part);
    }

    fn data(mut self, offset: u16, part: &[u8]) -> Self {
        self.put(0x200 + usize::from(offset), part);
        self
    }

    /// This program with `part` at image offset `at`.
    fn with(mut self, at: usize, part: &[u8]) -> Self {
        self.put(at, part);
        self
    }

    fn relocate(mut self, segment: u16, offset: u16) -> Self {
        self.relocations.push((segment, offset));
        self
    }

    fn open(&self) -> Image {
        open(&program(&self.image, &self.relocations, (0, 0))).unwrap()
    }

    fn ask(&self) -> ResultUse {
        let image = self.open();
        let index = Callers::build(&image).unwrap();
        index.result_use(&image, BASE + u64::from(F))
    }
}

/// `call` of the near function at `to` from `at`, then `then`.
fn call(at: u16, to: u16, then: &[u8]) -> Vec<u8> {
    let mut code = vec![0xe8];
    code.extend(to.wrapping_sub(at + 3).to_le_bytes());
    code.extend(then);
    code
}

/// `call far segment:offset`, then `then`. The segment word is at 3.
fn call_far(segment: u16, offset: u16, then: &[u8]) -> Vec<u8> {
    let mut code = vec![0x9a];
    code.extend(offset.to_le_bytes());
    code.extend(segment.to_le_bytes());
    code.extend(then);
    code
}

/// `F` returning near, called from the entry, which goes on with `then`.
fn called(then: &[u8]) -> Program {
    Program::new(&[(0, &call(0, F, then)), (F, NEAR)])
}

fn unread(calls: &[u16], handed_on: &[u16]) -> ResultUse {
    let at = |offsets: &[u16]| {
        offsets
            .iter()
            .map(|&offset| BASE + u64::from(offset))
            .collect()
    };
    ResultUse::Unread(UnreadResult {
        calls: at(calls),
        handed_on: at(handed_on),
        image_code_only: true,
        ..UnreadResult::default()
    })
}

fn read(site: u16, at: u16) -> ResultUse {
    ResultUse::Read {
        site: BASE + u64::from(site),
        at: BASE + u64::from(at),
    }
}

const TAKEN: ResultUse = ResultUse::Unknown(Reason::AddressTaken);

#[test]
fn a_result_every_near_caller_overwrites_is_unread() {
    assert_eq!(called(DROP).ask(), unread(&[0], &[]));
}

#[test]
fn a_result_a_caller_reads_is_read_at_that_instruction() {
    assert_eq!(called(TAKE).ask(), read(0, 3));
}

#[test]
fn far_calls_are_sites() {
    let far = |then| {
        Program::new(&[(0, &call_far(0, F, then)), (F, FAR)])
            .relocate(0, 3)
            .ask()
    };
    assert_eq!(far(DROP), unread(&[0], &[]));
    assert_eq!(far(TAKE), read(0, 5));
}

/// A program whose entry loads the data segment into DS, as a startup does,
/// and goes on with `code`, which calls the slot at the start of that segment:
/// `jmp far 0:to`. The relocations of `code` are relative to offset 5.
fn through_slot(code: &[u8], to: u8, relocations: &[u16]) -> Program {
    // mov ax, 0x20; mov ds, ax
    let mut entry = vec![0xb8, 0x20, 0, 0x8e, 0xd8];
    entry.extend(code);
    let mut program = Program::new(&[(0, &entry)])
        .data(0, &[0xea, to, 0, 0, 0])
        .relocate(0, 1)
        .relocate(0x20, 3);
    for &offset in relocations {
        program = program.relocate(0, 5 + offset);
    }
    program
}

#[test]
fn a_call_of_a_far_jump_slot_is_a_site_of_its_target() {
    let slot = |then| {
        through_slot(&call_far(0x20, 0, then), 0x40, &[3])
            .with(usize::from(F), FAR)
            .ask()
    };
    assert_eq!(slot(DROP), unread(&[5], &[]));
    assert_eq!(slot(TAKE), read(5, 10));
}

#[test]
fn a_call_of_a_slot_the_program_may_rewrite_after_a_site_is_not_followed() {
    // call F; call far the slot, which leads to 0x80
    let program = through_slot(&call(5, F, &call_far(0x20, 0, DROP)), 0x80, &[6])
        .with(usize::from(F), NEAR)
        .with(0x80, FAR);
    assert_eq!(program.ask(), ResultUse::Unknown(Reason::UnresolvedCall));
}

#[test]
fn a_callee_that_leaves_ax_hands_the_question_on() {
    let through = |callee: &[u8], then: &[u8]| {
        Program::new(&[
            (0, &call(0, F, &call(3, 0x80, then))),
            (F, NEAR),
            (0x80, callee),
        ])
        .ask()
    };
    // ret
    assert_eq!(through(&[0xc3], TAKE), read(0, 6));
    assert_eq!(through(&[0xc3], DROP), unread(&[0], &[]));
    assert_eq!(through(DROP, TAKE), unread(&[0], &[]));
    assert_eq!(through(TAKE, DROP), read(0, 0x80));
    // mov al, 0; ret: AH is left, which may not be the result
    assert_eq!(
        through(&[0xb0, 0, 0xc3], TAKE),
        ResultUse::Unknown(Reason::MayRead)
    );
}

#[test]
fn a_cycle_of_callees_is_judged_whole() {
    // 0x80: jcxz out; call 0x90; out: ret
    // 0x90: jcxz out; call 0x80; out: then `last`
    let cycle = |last: &[u8]| {
        let mut second = vec![0xe3, 3];
        second.extend(call(0x92, 0x80, last));
        Program::new(&[
            (0, &call(0, F, &call(3, 0x80, DROP))),
            (F, NEAR),
            (0x80, &[0xe3, 3, 0xe8, 0x0b, 0, 0xc3]),
            (0x90, &second),
        ])
        .ask()
    };
    assert_eq!(cycle(&[0xc3]), unread(&[0], &[]));
    assert_eq!(cycle(TAKE), read(0, 0x95));
}

/// A chain of `wrappers` functions, each only calling the one below it and
/// returning, above which the entry goes on with `then`. The lowest is `F`'s
/// caller.
fn wrapped(wrappers: u16, then: &[u8]) -> (Program, Vec<u16>) {
    let at = |index: u16| 0x80 + index * 8;
    let mut program = Program::new(&[(F, NEAR)]);
    let mut below = F;
    let mut holders = Vec::new();
    for index in 0..wrappers {
        program.put(usize::from(at(index)), &call(at(index), below, &[0xc3]));
        below = at(index);
        holders.push(below);
    }
    program.put(0, &call(0, below, then));
    (program, holders)
}

#[test]
fn a_returned_ax_is_asked_at_the_callers_of_the_caller() {
    let (program, holders) = wrapped(1, DROP);
    assert_eq!(program.ask(), unread(&[0x80], &holders));
    let (program, _) = wrapped(1, TAKE);
    assert_eq!(program.ask(), read(0x80, 3));
    let (program, holders) = wrapped(4, DROP);
    assert_eq!(program.ask(), unread(&[0x80], &holders[..1]));
    let (program, _) = wrapped(5, DROP);
    assert_eq!(program.ask(), ResultUse::Unknown(Reason::Depth));
}

#[test]
fn a_far_pointer_to_the_function_takes_its_address() {
    // In data.
    let in_data = called(DROP).data(0, &[0x40, 0, 0, 0]).relocate(0x20, 2);
    assert_eq!(in_data.ask(), TAKEN);
    // mov ax, 0; mov dx, F
    let in_code = called(DROP)
        .relocate(0, 0x101)
        .with(0x100, &[0xb8, 0, 0, 0xba, 0x40, 0]);
    assert_eq!(in_code.ask(), TAKEN);
}

#[test]
fn an_offset_loaded_in_the_segment_takes_the_address() {
    // mov ax, F; push F; mov [0x10], F; mov [bx+2], F; lea ax, [F]
    for load in [
        &[0xb8, 0x40, 0][..],
        &[0x68, 0x40, 0],
        &[0xc7, 0x06, 0x10, 0, 0x40, 0],
        &[0xc7, 0x47, 2, 0x40, 0],
        &[0x8d, 0x06, 0x40, 0],
    ] {
        assert_eq!(called(DROP).with(0x100, load).ask(), TAKEN, "{load:x?}");
    }
}

#[test]
fn a_data_word_takes_the_address_in_a_segment_with_an_indirect_branch() {
    let table = || called(DROP).data(0x10, &[0x40, 0]);
    assert_eq!(table().ask(), unread(&[0], &[]));
    // call bx; jmp bx
    for branch in [[0xff, 0xd3], [0xff, 0xe3]] {
        assert_eq!(table().with(0x100, &branch).ask(), TAKEN);
    }
}

#[test]
fn a_table_of_a_cs_dispatch_takes_the_addresses_in_it() {
    // call cs:[bx+0x110]; the table holds F and ends at a word past the code.
    let program = called(DROP)
        .with(0x100, &[0x2e, 0xff, 0x97, 0x10, 0x01])
        .with(0x110, &[0x40, 0, 0xff, 0xff]);
    assert_eq!(program.ask(), TAKEN);
}

#[test]
fn a_jump_to_the_entry_from_elsewhere_is_not_answered() {
    // jmp F
    let other = called(DROP).with(0x100, &[0xe9, 0x3d, 0xff]);
    assert_eq!(other.ask(), ResultUse::Unknown(Reason::JumpedInto));
    // F: jcxz F; ret
    let own = Program::new(&[(0, &call(0, F, DROP)), (F, &[0xe3, 0xfe, 0xc3])]);
    let ResultUse::Unread(answer) = own.ask() else {
        panic!("{:?}", own.ask());
    };
    assert_eq!(answer.jumps, [BASE + u64::from(F)]);
}

#[test]
fn an_interrupt_reads_what_its_service_takes() {
    let after = |then: &[u8]| called(then).ask();
    let unknown = ResultUse::Unknown(Reason::Interrupt);
    // mov ah, 0x19; int 0x21 (get the default drive takes nothing more); xor ax, ax
    assert_eq!(
        after(&[0xb4, 0x19, 0xcd, 0x21, 0x33, 0xc0, 0xc3]),
        unread(&[0], &[])
    );
    // mov ah, 2; int 0x21 takes DL only, but AL is then the service's to set
    assert_eq!(after(&[0xb4, 0x02, 0xcd, 0x21, 0x89, 0xc3, 0xc3]), unknown);
    // mov ah, 0x4c; int 0x21: the program ends with AL
    assert_eq!(after(&[0xb4, 0x4c, 0xcd, 0x21, 0xc3]), read(0, 5));
    // int 0x21 with the live AH as the service number
    assert_eq!(
        after(&[0xcd, 0x21, 0xc3]),
        ResultUse::Unknown(Reason::MayRead)
    );
    // mov ah, 0xf0; int 0x21
    assert_eq!(after(&[0xb4, 0xf0, 0xcd, 0x21, 0xc3]), unknown);
    // int 0x10
    assert_eq!(after(&[0xcd, 0x10, 0x33, 0xc0, 0xc3]), unknown);
}

#[test]
fn what_cannot_be_followed_is_not_answered() {
    // xor ah, ah leaves AL; call bx
    assert_eq!(
        called(&[0xff, 0xd3, 0xc3]).ask(),
        ResultUse::Unknown(Reason::IndirectCall)
    );
    // jmp bx
    assert_eq!(
        called(&[0xff, 0xe3]).ask(),
        ResultUse::Unknown(Reason::IndirectJump)
    );
}

#[test]
fn more_than_sixty_four_sites_are_not_answered() {
    let sites = |count: u16| {
        let mut program = Program::new(&[(F, NEAR)]);
        for index in 0..count {
            let at = 0x80 + index * 4;
            program.put(usize::from(at), &call(at, F, &[0x90]));
        }
        let end = 0x80 + count * 4;
        program.put(usize::from(end), DROP);
        program.ask()
    };
    assert_eq!(sites(65), ResultUse::Unknown(Reason::CallSites));
    assert!(matches!(sites(64), ResultUse::Unread(_)));
}

#[test]
fn an_answer_does_not_depend_on_what_was_asked_before() {
    let (program, holders) = wrapped(4, DROP);
    let image = program.open();
    let entries: Vec<u64> = holders
        .iter()
        .chain([&F])
        .map(|&offset| BASE + u64::from(offset))
        .collect();
    let alone = |entry| Callers::build(&image).unwrap().result_use(&image, entry);
    let shared = Callers::build(&image).unwrap();
    for &entry in &entries {
        assert_eq!(shared.result_use(&image, entry), alone(entry));
    }
}

#[test]
fn an_answer_replays_through_the_decomp_store() {
    use crate::decomp_store::{CalleeLog, Recording};
    use crate::decompile::callee_reads::StoredReads;
    use crate::decompile::calls::CalleeSource;
    use crate::decompile::return_uses::{
        Kept, kept_result_for, unread_result_for, visible_unread_result,
    };

    struct Stored(StoredReads);
    impl CalleeSource for Stored {
        fn unread_result(&self, entry: u64) -> Option<Arc<UnreadResult>> {
            self.0.unread_result(entry)
        }
    }
    struct Asked(Image, Callers);
    impl CalleeSource for Asked {
        fn unread_result(&self, entry: u64) -> Option<Arc<UnreadResult>> {
            let ResultUse::Unread(unread) = self.1.result_use(&self.0, entry) else {
                return None;
            };
            visible_unread_result(Some(Arc::new(unread)), Default::default())
        }
    }

    let now = crate::decompile::profile::current();
    let image = called(DROP).open();
    let index = Callers::build(&image).unwrap();
    let source = Asked(image, index);
    let entry = BASE + u64::from(F);
    let recording = Recording::for_profile(&source, now);
    let told = unread_result_for(&recording, entry, now.unread_view()).expect("unread");
    assert!(told.image_code_only);
    let format = 0x4030;
    let encoded = recording.into_log().encode(format).unwrap();
    let replay = CalleeLog::decode(&encoded, format).unwrap();
    assert_eq!(
        unread_result_for(&replay, entry, now.unread_view()),
        Some(told)
    );

    // So does the answer that a caller reads DX: mov bx, dx
    let then = [0x89, 0xd3, 0x33, 0xc0, 0x33, 0xd2, 0xc3];
    let taking = Program::new(&[(0, &call(0, F, &then)), (F, PAIR)]);
    let stored = Stored(StoredReads::of_image(taking.open()));
    let recording = Recording::for_profile(&stored, now);
    let told = kept_result_for(&recording, entry, now.unread_view());
    assert_eq!(told, Some(Kept::Upper));
    let encoded = recording.into_log().encode(format).unwrap();
    let replay = CalleeLog::decode(&encoded, format).unwrap();
    assert_eq!(kept_result_for(&replay, entry, now.unread_view()), told);
}

/// The consumer drops a handed-on result only when it can ask the same of
/// each function it was handed to.
#[test]
fn the_reads_of_an_image_answer_the_handed_on_question() {
    let (program, holders) = wrapped(2, DROP);
    let reads = crate::decompile::callee_reads::StoredReads::of_image(program.open());
    for entry in holders.iter().take(1).chain([&F]) {
        let entry = BASE + u64::from(*entry);
        assert!(reads.unread_result(entry).is_some());
        assert_eq!(
            reads.unread_result_handed_on(entry),
            reads.unread_result(entry)
        );
    }
}

/// An answer that keeps the result is no evidence of an unread one, and
/// replays as it was.
#[test]
fn a_kept_result_replays_through_the_decomp_store() {
    use crate::decomp_store::{CalleeLog, Recording};
    use crate::decompile::calls::CalleeSource;
    use crate::decompile::return_uses::{Kept, unread_result_for};

    let now = crate::decompile::profile::current();
    let reads = crate::decompile::callee_reads::StoredReads::of_image(called(TAKE).open());
    struct Asked(crate::decompile::callee_reads::StoredReads);
    impl CalleeSource for Asked {
        fn unread_result(&self, entry: u64) -> Option<Arc<UnreadResult>> {
            self.0.unread_result(entry)
        }
    }
    let source = Asked(reads);
    let entry = BASE + u64::from(F);
    let told = source.unread_result(entry).expect("an answer");
    assert_eq!(told.kept, Some(Kept::Read));
    let recording = Recording::for_profile(&source, now);
    assert_eq!(
        unread_result_for(&recording, entry, now.unread_view()),
        None
    );
    let format = 0x4030;
    let encoded = recording.into_log().encode(format).unwrap();
    let replay = CalleeLog::decode(&encoded, format).unwrap();
    assert_eq!(replay.unread_result(entry), Some(told));
}

#[test]
fn the_callers_in_an_ne_image_are_not_read() {
    use crate::decompile::return_uses::Kept;

    let image = crate::ne::tests::open(&crate::ne::tests::entry_module()).unwrap();
    let reads = crate::decompile::callee_reads::StoredReads::of_image(image);
    let told = reads.unread_result(BASE).expect("an answer");
    assert_eq!(
        told.kept,
        Some(Kept::Unknown(
            "the callers in this image are not read".to_owned()
        ))
    );
}

/// The later segment holds the word of an instruction that starts before its
/// base.
#[test]
fn a_far_call_across_the_base_of_the_next_segment_is_a_site() {
    // jmp 0x1fd, where the call's segment word is the data segment's first
    let program = Program::new(&[(0, &[0xe9, 0xfa, 0x01]), (F, FAR)])
        .with(0x1fd, &call_far(0, F, TAKE))
        .relocate(0, 0x200);
    assert_eq!(program.ask(), read(0x1fd, 0x202));
}

/// What is asked of the function at `entry` of a second code segment, far
/// called, whose far pointer `load` of the first one forms; the segment word
/// is `load`'s fifth byte.
fn loaded_pointer(entry: u8, load: &[u8]) -> ResultUse {
    let program = Program::new(&[(0, &call_far(0x10, entry.into(), DROP)), (0x80, load)])
        .with(0x100 + usize::from(entry), FAR)
        .relocate(0, 3)
        .relocate(0, 0x84);
    let image = program.open();
    let index = Callers::build(&image).unwrap();
    index.result_use(&image, BASE + 0x10_0000 + u64::from(entry))
}

#[test]
fn a_far_opcode_in_an_offset_does_not_hide_the_pointer() {
    for (entry, load) in [(0x9a, 0xb8), (0x9a, 0x68), (0xea, 0xb8), (0xea, 0x68)] {
        // mov ax, entry; mov dx, 0x10 (or push entry; push 0x10)
        let second = if load == 0xb8 { 0xba } else { 0x68 };
        let code = [load, entry, 0, second, 0x10, 0];
        assert_eq!(loaded_pointer(entry, &code), TAKEN, "{code:x?}");
    }
}

#[test]
fn a_taken_address_inside_a_function_is_not_passed_over() {
    // 0x80: mov ax, 1; jmp 0x90; 0x90: call F; ret
    let program = |taking: &[u8]| {
        let mut shared = vec![0xb8, 1, 0, 0xeb, 0x0b];
        shared.resize(0x10, 0x90);
        shared.extend(call(0x90, F, &[0xc3]));
        Program::new(&[(0, &call(0, 0x80, DROP)), (F, NEAR), (0x80, &shared)]).with(0x100, taking)
    };
    assert_eq!(program(&[]).ask(), unread(&[0x90], &[0x80]));
    // mov bx, 0x90; call bx
    assert_eq!(program(&[0xbb, 0x90, 0, 0xff, 0xd3]).ask(), TAKEN);
}

const MAY: ResultUse = ResultUse::Unknown(Reason::MayRead);

/// What is asked of `F`, called from the entry, which goes on with `then`,
/// where each of `others` is another function.
fn called_beside(then: &[u8], others: &[(u16, &[u8])]) -> ResultUse {
    let caller = call(0, F, then);
    let mut code: Vec<(u16, &[u8])> = vec![(0, &caller), (F, NEAR)];
    code.extend(others);
    Program::new(&code).ask()
}

#[test]
fn a_read_after_a_callee_that_may_write_is_not_certain() {
    // call 0x80; mov bx, ax; ret
    let then = call(3, 0x80, TAKE);
    // jz +3; mov ax, 1; ret
    let may: &[u8] = &[0x74, 3, 0xb8, 1, 0, 0xc3];
    assert_eq!(called_beside(&then, &[(0x80, may)]), MAY);
    assert_eq!(called_beside(&then, &[(0x80, &[0xc3])]), read(0, 6));
}

#[test]
fn a_read_after_a_cycle_that_may_write_is_not_certain() {
    // call 0x80; mov bx, ax; ret
    let then = call(3, 0x80, TAKE);
    // 0x80: jz +3; call 0x90; ret
    let mut first = vec![0x74, 3];
    first.extend(call(0x82, 0x90, &[0xc3]));
    // 0x90: jz +3; call 0x80; then what is given; ret
    let second = |last: &[u8]| {
        let mut code = vec![0x74, 3];
        code.extend(call(0x92, 0x80, last));
        code
    };
    // mov ax, 1; ret
    let writing = second(&[0xb8, 1, 0, 0xc3]);
    assert_eq!(
        called_beside(&then, &[(0x80, &first), (0x90, &writing)]),
        MAY
    );
    let keeping = second(&[0xc3]);
    assert_eq!(
        called_beside(&then, &[(0x80, &first), (0x90, &keeping)]),
        read(0, 6)
    );
}

#[test]
fn a_read_of_ah_or_of_a_saved_register_is_not_certain() {
    // mov bl, ah; xor ax, ax; ret
    assert_eq!(called(&[0x88, 0xe3, 0x33, 0xc0, 0xc3]).ask(), MAY);
    // push ax; mov ax, 1; pop ax; xor ax, ax; ret
    let saved = [0x50, 0xb8, 1, 0, 0x58, 0x33, 0xc0, 0xc3];
    assert_eq!(called(&saved).ask(), MAY);
    // push ax; pop ax; mov bx, ax; ret
    assert_eq!(called(&[0x50, 0x58, 0x89, 0xc3, 0xc3]).ask(), read(0, 5));
}

/// Saves of AX around work that is no read of it, without the `ret`: around
/// a call that is not followed, in a slot of the frame that `mov sp, bp`
/// drops, and by `pusha`.
const SAVES: [&[u8]; 3] = [
    // push ax; push dx; call [bx]; pop dx; pop ax
    &[0x50, 0x52, 0xff, 0x17, 0x5a, 0x58],
    // push bp; mov bp, sp; push ax; mov bx, 1; mov sp, bp; pop bp
    &[0x55, 0x8b, 0xec, 0x50, 0xbb, 1, 0, 0x8b, 0xe5, 0x5d],
    // pusha; mov bx, 1; popa
    &[0x60, 0xbb, 1, 0, 0x61],
];

#[test]
fn a_push_whose_word_nothing_reads_is_no_certain_read() {
    for save in SAVES {
        assert_eq!(called(&[save, DROP].concat()).ask(), MAY, "{save:02x?}");
        // The same in a callee.
        let callee = [save, &[0xc3]].concat();
        assert_eq!(
            called_beside(&call(3, 0x80, DROP), &[(0x80, &callee)]),
            MAY,
            "{save:02x?}"
        );
    }
    // push bp; mov bp, sp; push ax; mov word [bp-2], 5; mov bx, [bp-2];
    // mov sp, bp; pop bp: the word loaded is not the one pushed.
    let overwritten = [
        0x55, 0x8b, 0xec, 0x50, 0xc7, 0x46, 0xfe, 5, 0, 0x8b, 0x5e, 0xfe, 0x8b, 0xe5, 0x5d,
    ];
    assert_eq!(called(&[&overwritten[..], DROP].concat()).ask(), MAY);
}

#[test]
fn a_push_of_dx_whose_word_nothing_reads_is_no_certain_read() {
    for save in SAVES {
        // The same saves of DX, with AX written first.
        let save: Vec<u8> = save
            .iter()
            .map(|&byte| match byte {
                0x50 => 0x52,
                0x58 => 0x5a,
                byte => byte,
            })
            .collect();
        let dropped = [&[0x33, 0xc0][..], &save].concat();
        assert_eq!(pair_called(&dropped), unread(&[0], &[]), "{save:02x?}");
        // The same in a callee.
        let callee = [&dropped[..], &[0xc3]].concat();
        let then = call(3, 0x80, &[0x33, 0xc0, 0x33, 0xd2, 0xc3]);
        let program = Program::new(&[(0, &call(0, F, &then)), (F, PAIR), (0x80, &callee)]);
        assert_eq!(program.ask(), unread(&[0], &[]), "{save:02x?}");
    }
}

#[test]
fn a_push_whose_word_is_loaded_is_a_certain_read() {
    // push ax; pop bx
    assert_eq!(
        called(&[&[0x50, 0x5b][..], DROP].concat()).ask(),
        read(0, 3)
    );
    // push ax; call h; add sp, 2: h(f()), where h takes [bp+4]
    let taking = [0x55, 0x8b, 0xec, 0x8b, 0x46, 4, 0x5d, 0xc3];
    let mut then = vec![0x50];
    then.extend(call(4, 0x80, &[0x83, 0xc4, 2, 0x33, 0xc0, 0xc3]));
    assert_eq!(called_beside(&then, &[(0x80, &taking)]), read(0, 3));
    // The same, where h cleans up: ret 2
    let cleaning = [0x55, 0x8b, 0xec, 0x8b, 0x46, 4, 0x5d, 0xc2, 2, 0];
    let mut then = vec![0x50];
    then.extend(call(4, 0x80, DROP));
    assert_eq!(called_beside(&then, &[(0x80, &cleaning)]), read(0, 3));
    // And a far h, which takes [bp+6].
    let far = [0x55, 0x8b, 0xec, 0x8b, 0x46, 6, 0x5d, 0xcb];
    let mut then = vec![0x50];
    then.extend(call_far(0, 0x80, &[0x83, 0xc4, 2, 0x33, 0xc0, 0xc3]));
    let program = Program::new(&[(0, &call(0, F, &then)), (F, NEAR), (0x80, &far)]);
    assert_eq!(program.relocate(0, 7).ask(), read(0, 3));
}

/// `mov ax, 1; mov dx, 2; ret`
const PAIR: &[u8] = &[0xb8, 1, 0, 0xba, 2, 0, 0xc3];

/// `F` changing AX and DX, called from the entry, which goes on with `then`
/// and then writes both.
fn pair_called(then: &[u8]) -> ResultUse {
    let mut after = then.to_vec();
    // xor ax, ax; xor dx, dx; ret
    after.extend([0x33, 0xc0, 0x33, 0xd2, 0xc3]);
    Program::new(&[(0, &call(0, F, &after)), (F, PAIR)]).ask()
}

#[test]
fn a_result_a_caller_takes_from_dx_is_not_unread() {
    assert_eq!(pair_called(&[]), unread(&[0], &[]));
    // mov bx, dx
    assert_eq!(pair_called(&[0x89, 0xd3]), ResultUse::Upper);
    // mov bl, dh
    assert_eq!(pair_called(&[0x88, 0xf3]), ResultUse::Upper);
    // A function that does not change DX leaves nothing in it: mov bx, dx
    let kept = called(&[0x89, 0xd3, 0x33, 0xc0, 0xc3]);
    assert_eq!(kept.ask(), unread(&[0], &[]));
    // Where DX cannot be followed the answer stays: int 0x10
    assert_eq!(pair_called(&[0x33, 0xc0, 0xcd, 0x10]), unread(&[0], &[]));
}

#[test]
fn a_dos_service_takes_dx() {
    // mov ah, 2; int 0x21
    assert_eq!(pair_called(&[0xb4, 2, 0xcd, 0x21]), ResultUse::Upper);
}

/// `F` changing AX and DX, called from a function that goes on with `then`
/// and returns to the entry, which goes on with `outer`.
fn wrapped_pair(then: &[u8], outer: &[u8]) -> ResultUse {
    Program::new(&[
        (0, &call(0, 0x80, outer)),
        (F, PAIR),
        (0x80, &call(0x80, F, then)),
    ])
    .ask()
}

#[test]
fn dx_is_followed_to_the_callers_of_the_caller() {
    // xor ax, ax; ret
    let done = [0x33, 0xc0, 0xc3];
    // mov bx, dx; xor ax, ax; ret
    let taking = [0x89, 0xd3, 0x33, 0xc0, 0xc3];
    assert_eq!(wrapped_pair(&done, &taking), ResultUse::Upper);
    // push dx; mov dx, 1; pop dx; mov bx, cx; xor ax, ax; ret
    let saved = [0x52, 0xba, 1, 0, 0x5a, 0x33, 0xc0, 0xc3];
    assert!(matches!(wrapped_pair(&saved, &done), ResultUse::Unread(_)));
}

#[test]
fn a_call_inside_an_instruction_is_no_certain_site() {
    // 0x80: mov ax, the first two bytes of a call of F; its third byte and
    // what follows are the next instruction, add [bx+si], al; then
    // mov bx, ax; xor ax, ax; ret
    let mut code = vec![0xb8];
    code.extend(call(0x81, F, &[0x89, 0xc3, 0x33, 0xc0, 0xc3]));
    assert_eq!(code[3], 0xff);
    let program = Program::new(&[(0, &call(0, 0x80, DROP)), (F, NEAR), (0x80, &code)]);
    assert_eq!(program.ask(), MAY);
    // Nor where the call is code of its own at an address that may be taken:
    // mov bx, 0x81
    assert_eq!(program.with(0x100, &[0xbb, 0x81, 0]).ask(), MAY);
}

#[test]
fn a_target_past_its_segments_window_is_of_the_segment_that_holds_it() {
    // Code segment 0 ends where code segment 0x10 starts, at image 0x100.
    // `call far 0:0x140` calls the function at 0x10:0x40.
    let program = |then: &[u8]| {
        Program::new(&[(0, &call_far(0, 0x140, then))])
            .relocate(0, 3)
            // mov ax, 0x10
            .with(0x20, &[0xb8, 0x10, 0])
            .relocate(0, 0x21)
            .with(0x140, FAR)
            // A near caller in segment 0x10 that reads nothing.
            .with(0x180, &call(0x80, F, DROP))
    };
    let asked = |program: Program| {
        let image = program.open();
        let index = Callers::build(&image).unwrap();
        index.result_use(&image, BASE + 0x10_0000 + u64::from(F))
    };
    assert!(matches!(asked(program(TAKE)), ResultUse::Read { .. }));
    assert!(matches!(asked(program(DROP)), ResultUse::Unread(_)));
}

#[test]
fn a_callee_that_returns_past_its_caller_is_not_followed() {
    // 0x80: call F; call 0x90; xor ax, ax; ret
    let caller = call(0x80, F, &call(0x83, 0x90, &[0x33, 0xc0, 0xc3]));
    let program = |left: &[u8]| {
        Program::new(&[
            (0, &call(0, 0x80, TAKE)),
            (F, NEAR),
            (0x80, &caller),
            (0x90, left),
        ])
        .ask()
    };
    assert!(matches!(program(&[0xc3]), ResultUse::Unread(_)));
    // add sp, 2; ret
    assert_eq!(
        program(&[0x83, 0xc4, 2, 0xc3]),
        ResultUse::Unknown(Reason::Callee)
    );
    // pop bx; ret
    assert_eq!(program(&[0x5b, 0xc3]), ResultUse::Unknown(Reason::Callee));
    // mov ax, 1; pop bx; ret: what F left is gone
    assert!(matches!(
        program(&[0xb8, 1, 0, 0x5b, 0xc3]),
        ResultUse::Unread(_)
    ));
}

#[test]
fn a_holder_that_returns_past_its_caller_hands_nothing_on() {
    // 0x80: call F; add sp, 2; ret
    let program = Program::new(&[
        (0, &call(0, 0x80, DROP)),
        (F, NEAR),
        (0x80, &call(0x80, F, &[0x83, 0xc4, 2, 0xc3])),
    ]);
    assert_eq!(program.ask(), ResultUse::Unknown(Reason::Unbalanced));
}

#[test]
fn a_holder_that_is_not_followed_whole_is_not_trusted() {
    // 0x80: jz +4; call F; ret; jmp bx
    let mut code = vec![0x74, 4];
    code.extend(call(0x82, F, &[0xc3, 0xff, 0xe3]));
    let program = Program::new(&[(0, &call(0, 0x80, DROP)), (F, NEAR), (0x80, &code)]);
    assert_eq!(program.ask(), ResultUse::Unknown(Reason::Partial));
}

#[test]
fn a_site_held_by_too_many_functions_is_not_looked_at() {
    // 66 functions of one jump each to a tail that calls F, all called.
    let tail = 0x162u16;
    let mut image = Program::new(&[(F, NEAR), (tail, &call(tail, F, &[0xc3]))]);
    let mut calls = Vec::new();
    for number in 0..66u16 {
        let holder = match number {
            0..33 => 0x120 + 2 * number,
            _ => tail + 4 + 2 * (number - 33),
        };
        let jump = tail.wrapping_sub(holder + 2) as u8;
        image = image.with(usize::from(holder), &[0xeb, jump]);
        calls.extend(call(0x50 + 3 * number, holder, &[]));
    }
    calls.push(0xc3);
    let entry = call(0, 0x50, DROP);
    let image = image.with(0, &entry).with(0x50, &calls);
    assert_eq!(image.ask(), ResultUse::Unknown(Reason::Bound));
}

#[test]
fn a_push_one_of_its_holders_saves_is_no_certain_read() {
    // 0x80: push bp; mov bp,sp; push ax; xor ax,ax; lea sp,[bp-2]; pop ax;
    // pop bp; ret
    let saving = [
        0x55, 0x8b, 0xec, 0x50, 0x33, 0xc0, 0x8d, 0x66, 0xfe, 0x58, 0x5d, 0xc3,
    ];
    // What looks like a call of the middle of the prologue, from where BP
    // says nothing of the stack.
    let program = Program::new(&[
        (0, &call(0, F, &call(3, 0x80, DROP))),
        (F, NEAR),
        (0x80, &saving),
        (0xa0, &call(0xa0, 0x82, &[0xc3])),
    ]);
    assert_eq!(program.ask(), MAY);
}

#[test]
fn a_pushed_word_that_a_ret_goes_to_is_an_indirect_branch() {
    let table = || called(DROP).data(0x10, &[0x40, 0]);
    // push bx; ret, push word [0]; ret
    for branch in [&[0x53, 0xc3][..], &[0xff, 0x36, 0, 0, 0xc3]] {
        assert_eq!(table().with(0x100, branch).ask(), TAKEN, "{branch:x?}");
    }
    // push bx; nop; ret
    let saved = table().with(0x100, &[0x53, 0x90, 0xc3]);
    assert_eq!(saved.ask(), unread(&[0], &[]));
}

/// `call F`, with `dispatch` and `table` in the code segment.
fn dispatched(dispatch: &[u8], table_at: usize, table: &[u8]) -> ResultUse {
    called(DROP)
        .with(0x100, dispatch)
        .with(table_at, table)
        .ask()
}

/// `mov bx, cs:[bx+T]; call bx`
fn cs_load(table: u16) -> Vec<u8> {
    let mut code = vec![0x2e, 0x8b, 0x9f];
    code.extend(table.to_le_bytes());
    code.extend([0xff, 0xd3]);
    code
}

#[test]
fn a_table_a_cs_operand_names_takes_the_addresses_near_it() {
    let entry: &[u8] = &[0x40, 0];
    for (dispatch, table) in [
        (cs_load(0x110), entry),
        // push word cs:[bx+0x110]; ret
        (vec![0x2e, 0xff, 0xb7, 0x10, 0x01, 0xc3], entry),
        // a sentinel in its middle
        (cs_load(0x110), &[0x90, 0, 0xff, 0xff, 0x40, 0]),
        // entries of a byte and an offset
        (cs_load(0x110), &[1, 0x90, 0, 2, 0x40, 0]),
        // a displacement biased past the table's start
        (cs_load(0x114), entry),
        // cmp cs:[bx+0x110], ax, with the dispatch elsewhere: call bx
        (vec![0x2e, 0x39, 0x87, 0x10, 0x01, 0xff, 0xd3], entry),
    ] {
        assert_eq!(
            dispatched(&dispatch, 0x110, table),
            TAKEN,
            "{dispatch:x?} {table:x?}"
        );
    }
    // Without an indirect branch nothing goes through a table.
    let no_branch = [0x2e, 0x8b, 0x9f, 0x10, 0x01];
    assert_eq!(dispatched(&no_branch, 0x110, entry), unread(&[0], &[]));
    // Nor is DS known to be CS: mov bx, [bx+0x110]; call bx
    let other = [0x8b, 0x9f, 0x10, 0x01, 0xff, 0xd3];
    assert_eq!(dispatched(&other, 0x110, entry), unread(&[0], &[]));
}

#[test]
fn a_table_window_is_512_bytes_from_four_before_the_displacement() {
    // From a displacement of 0 the window wraps, and ends before 0x1fc.
    for (at, answer) in [(0x1fb, TAKEN), (0x1fc, unread(&[0], &[]))] {
        assert_eq!(dispatched(&cs_load(0), at, &[0x40, 0]), answer, "{at:#x}");
    }
    // The window of 0x120 starts at 0x11c.
    for (at, answer) in [(0x11c, TAKEN), (0x11a, unread(&[0], &[]))] {
        assert_eq!(
            dispatched(&cs_load(0x120), at, &[0x40, 0]),
            answer,
            "{at:#x}"
        );
    }
}

#[test]
fn a_summary_over_too_many_callees_is_unknown_in_any_order() {
    // call 0x80; mov bx, ax; ret, over a chain 0x80 -> 0x90 -> 0xa0
    let image = Program::new(&[
        (0, &call(0, F, &call(3, 0x80, TAKE))),
        (F, NEAR),
        (0x80, &call(0x80, 0x90, &[0xc3])),
        (0x90, &call(0x90, 0xa0, &[0xc3])),
        (0xa0, &[0xc3]),
    ])
    .open();
    let entry = BASE + u64::from(F);
    let mut index = Callers::build(&image).unwrap();
    index.summary_cap = 3;
    assert_eq!(index.result_use(&image, entry), read(0, 6));

    let mut index = Callers::build(&image).unwrap();
    index.summary_cap = 2;
    assert_eq!(index.result_use(&image, entry), MAY);
    // The same where the end of the chain was summarised before.
    let ax = register_bits(Register::AX);
    let [first, second] = [[0x80, 0x90], [0x90, 0x80]].map(|order| {
        let mut index = Callers::build(&image).unwrap();
        index.summary_cap = 2;
        let asked = order.map(|at| (at, index.summary(&image, (BASE + at, ax))));
        asked
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>()
    });
    assert_eq!(first, second);
    assert!(first[&0x80].unknown && !first[&0x90].unknown);
}

/// What is answered where the function at 0x38, which the entry calls after
/// `F` and writing AX, with `then` behind both calls, is `code` and falls into `F`.
fn fallen_into(code: &[u8], then: &[u8]) -> ResultUse {
    let mut before = code.to_vec();
    before.resize(usize::from(F - 0x38), 0x90);
    // xor ax, ax between the calls
    let entry = call(0, F, &[&[0x33, 0xc0][..], &call(5, 0x38, then)].concat());
    Program::new(&[(0, &entry), (0x38, &before), (F, NEAR)])
        // jmp bx
        .with(0xa0, &[0xff, 0xe3])
        .ask()
}

#[test]
fn a_function_that_falls_into_the_entry_is_trusted_as_one_handed_to() {
    assert!(matches!(fallen_into(&[], DROP), ResultUse::Unread(_)));
    // push bx: the return of F is not the holder's.
    assert_eq!(
        fallen_into(&[0x53], DROP),
        ResultUse::Unknown(Reason::Unbalanced)
    );
    // jz to the jmp bx: the holder is not followed whole.
    assert_eq!(
        fallen_into(&[0x74, 0x66], DROP),
        ResultUse::Unknown(Reason::Partial)
    );
    // mov bx, 0x3b behind the calls: what is at 0x3b may be called.
    let taking = [&[0xbb, 0x3b, 0][..], DROP].concat();
    assert_eq!(fallen_into(&[], &taking), TAKEN);
}

#[test]
fn a_far_jump_to_a_called_slot_is_a_jump_into_its_target() {
    let slot = through_slot(&call_far(0x20, 0, DROP), 0x40, &[3]).with(usize::from(F), FAR);
    // jmp far the slot, from what is no code of the function
    let jumping = slot.with(0x100, &[0xea, 0, 0, 0x20, 0]).relocate(0, 0x103);
    assert_eq!(jumping.ask(), ResultUse::Unknown(Reason::JumpedInto));
}

#[test]
fn a_far_jump_into_a_holder_is_not_passed_over() {
    // 0x80: mov ax, 1; nop; call F; ret, where 0x10:0x80 jumps to the nop
    let mut holder = vec![0xb8, 1, 0, 0x90];
    holder.extend(call(0x84, F, &[0xc3]));
    let program = Program::new(&[(0, &call(0, 0x80, DROP)), (F, NEAR), (0x80, &holder)])
        // mov ax, 0x10
        .with(0x20, &[0xb8, 0x10, 0])
        .relocate(0, 0x21);
    assert_eq!(program.ask(), unread(&[0x84], &[0x80]));
    let jumping = program
        .with(0x180, &[0xea, 0x83, 0, 0, 0])
        .relocate(0, 0x183);
    assert_eq!(jumping.ask(), ResultUse::Unknown(Reason::JumpedInto));
}

#[test]
fn a_taken_address_inside_an_instruction_of_a_holder_is_a_holder_itself() {
    // 0x80: mov ax, the first two bytes of a call of F; inc bx, of its third
    // byte and ret; ret. 0x81: call F; ret.
    let mut code = vec![0xb8];
    code.extend(call(0x81, F, &[0xc3, 0xc3]));
    assert_eq!(code[3], 0xff);
    let program = Program::new(&[(0, &call(0, 0x80, DROP)), (F, NEAR), (0x80, &code)])
        // mov bx, 0x81; call bx
        .with(0x100, &[0xbb, 0x81, 0, 0xff, 0xd3]);
    assert_eq!(program.ask(), TAKEN);
}

/// Code segment 0, which runs 15 bytes past the base of code segment 0x10,
/// with `F` at image offset 0x102 (0x10:2), which a caller in segment 0x10
/// drops the result of.
fn shared(entry: &[u8]) -> (Program, u64) {
    let program = Program::new(&[(0, entry)])
        // mov ax, 0x10
        .with(0x20, &[0xb8, 0x10, 0])
        .relocate(0, 0x21)
        .with(0x102, NEAR)
        .with(0x180, &call(0x80, 2, DROP))
        // call far 0x10:0x80
        .with(0x30, &call_far(0x10, 0x80, &[0xc3]))
        .relocate(0, 0x33);
    (program, BASE + 0x10_0000 + 2)
}

#[test]
fn a_call_into_the_shared_bytes_of_two_windows_is_of_both() {
    // call 0:0x102
    let (program, entry) = shared(&call(0, 0x102, TAKE));
    let image = program.open();
    let index = Callers::build(&image).unwrap();
    assert_eq!(index.result_use(&image, entry), read(0, 3));
}

#[test]
fn a_near_call_wraps_within_its_segment() {
    // At 0x10:0x80, `call 0xff40` goes to 0x10:0xff40, which the image does
    // not hold: not to the function 64 KiB below, at 0:0x40.
    let program = Program::new(&[(0, &call_far(0x10, 0x80, &[0xc3])), (F, NEAR)])
        .relocate(0, 3)
        .with(0x20, &[0xb8, 0x10, 0])
        .relocate(0, 0x21)
        .with(0x180, &call(0x80, 0xff40, TAKE));
    assert_eq!(program.ask(), ResultUse::Unknown(Reason::NoCallSite));
}

#[test]
fn a_register_exchange_is_no_certain_read() {
    // xchg ax, bx; xor ax, ax; ret
    assert_eq!(called(&[0x93, 0x33, 0xc0, 0xc3]).ask(), MAY);
}

#[test]
fn a_byte_cleared_or_filled_is_written_and_not_read() {
    // and al, 0 or or al, 0xff; mov ah, 0; ret
    for set in [[0x24, 0], [0x0c, 0xff]] {
        let then = [set[0], set[1], 0xb4, 0, 0xc3];
        assert_eq!(called(&then).ask(), unread(&[0], &[]), "{set:02x?}");
    }
}

#[test]
fn what_follows_a_call_that_does_not_return_is_no_evidence() {
    let never: [&[u8]; 3] = [
        // mov ax, 0x4c00; int 0x21; ret
        &[0xb8, 0, 0x4c, 0xcd, 0x21, 0xc3],
        // jmp self
        &[0xeb, 0xfe],
        // call 0x80, which exits; ret
        &[0xe8, 0x3d, 0, 0xc3],
    ];
    for callee in never {
        for then in [TAKE, DROP] {
            let program = Program::new(&[
                (0, &call(0, F, then)),
                (F, callee),
                (0x80, &[0xb8, 0, 0x4c, 0xcd, 0x21, 0xc3]),
            ]);
            assert_eq!(
                program.ask(),
                ResultUse::Unknown(Reason::NoReturn),
                "{callee:02x?} {then:02x?}"
            );
        }
    }
}

#[test]
fn a_function_that_restores_dx_has_not_written_it() {
    // call F; mov bx, dx; xor ax, ax; ret
    let ask = |callee: &[u8]| {
        Program::new(&[
            (0, &call(0, F, &[0x89, 0xd3, 0x33, 0xc0, 0xc3])),
            (F, callee),
        ])
        .ask()
    };
    // push dx; mov dx, 1; pop dx; ret
    assert_eq!(ask(&[0x52, 0xba, 1, 0, 0x5a, 0xc3]), unread(&[0], &[]));
    // push dx; mov dx, 1; jcxz out; pop dx; ret; out: add sp, 2; ret
    assert_eq!(
        ask(&[0x52, 0xba, 1, 0, 0xe3, 2, 0x5a, 0xc3, 0x83, 0xc4, 2, 0xc3]),
        ResultUse::Upper
    );
}

#[test]
fn a_walk_that_stops_at_a_read_does_not_show_that_dx_is_not_written() {
    // call F; mov bx, dx; xor ax, ax; ret. `push dx; mov bx, 1; pop dx; ret`
    // at 0x80, which F calls first, leaves what follows it uncertain.
    let caller = call(0, F, &[0x89, 0xd3, 0x33, 0xc0, 0xc3]);
    let save: &[u8] = &[0x52, 0xbb, 1, 0, 0x5a, 0xc3];
    // call 0x80; call 0x90; ret, over mov bx, dx; mov dx, 5; ret
    let image = Program::new(&[
        (0, &caller),
        (F, &call(F, 0x80, &call(F + 3, 0x90, &[0xc3]))),
        (0x80, save),
        (0x90, &[0x89, 0xd3, 0xba, 5, 0, 0xc3]),
    ])
    .open();
    let dx = register_bits(Register::DX);
    for first in [None, Some(0x90)] {
        let index = Callers::build(&image).unwrap();
        if let Some(callee) = first {
            index.summary(&image, (BASE + callee, dx));
        }
        let answer = index.result_use(&image, BASE + u64::from(F));
        assert_eq!(answer, ResultUse::Upper, "{first:x?}");
    }
    // call 0x80; mov ah, 9; int 0x21, which takes DX; mov dx, 1; ret
    let asked = Program::new(&[
        (0, &caller),
        (F, &call(F, 0x80, &[0xb4, 9, 0xcd, 0x21, 0xba, 1, 0, 0xc3])),
        (0x80, save),
    ]);
    assert_eq!(asked.ask(), ResultUse::Upper);
}

#[test]
fn what_a_callee_still_being_summarised_hides_is_not_taken_for_written() {
    // call F; mov bx, dx; xor ax, ax; ret. F: call H; mov bx, dx;
    // xor ax, ax; ret. H: jcxz out; call K; out: ret. K keeps dx.
    let image = Program::new(&[
        (0, &call(0, F, &[0x89, 0xd3, 0x33, 0xc0, 0xc3])),
        (F, &call(F, 0x80, &[0x89, 0xd3, 0x33, 0xc0, 0xc3])),
        (0x80, &[0xe3, 3, 0xe8, 0x0b, 0, 0xc3]),
        (0x90, &[0x52, 0xbb, 1, 0, 0x5a, 0xc3]),
    ])
    .open();
    let dx = register_bits(Register::DX);
    let keys = [u64::from(F), 0x80, 0x90].map(|at| (BASE + at, dx));
    let summaries = |order: [usize; 3]| {
        let index = Callers::build(&image).unwrap();
        for at in order {
            index.summary(&image, keys[at]);
        }
        keys.map(|key| index.summary(&image, key))
    };
    let cold = summaries([0, 1, 2]);
    for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        assert_eq!(summaries(order), cold, "{order:?}");
    }
    for first in [None, Some(keys[1])] {
        let index = Callers::build(&image).unwrap();
        if let Some(key) = first {
            index.summary(&image, key);
        }
        let answer = index.result_use(&image, BASE + u64::from(F));
        assert_eq!(answer, unread(&[0], &[]), "{first:x?}");
    }
}

#[test]
fn ax_of_a_function_that_cannot_change_it_is_not_its_result() {
    // mov ax, 0x4000; call F; mov [0x10], ax; ret. Neither constant here is
    // an offset in the code, so none takes an address.
    let ask = |callee: &[u8]| {
        Program::new(&[
            (0, &[0xb8, 0, 0x40]),
            (3, &call(3, F, &[0xa3, 0x10, 0, 0xc3])),
            (F, callee),
        ])
        .ask()
    };
    // ret, and push ax; mov ax, 1; pop ax; ret
    for keeps in [&[0xc3][..], &[0x50, 0xb8, 1, 0, 0x58, 0xc3]] {
        assert_eq!(ask(keeps), unread(&[3], &[]), "{keeps:02x?}");
    }
    // inc ax; ret
    assert_eq!(ask(&[0x40, 0xc3]), read(3, 6));
}
