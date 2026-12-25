# 16-bit NE modules

Zword opens 16-bit NE (New Executable) modules, the format of Windows 3.x
and OS/2 1.x programs and libraries, as an image. It follows their code
from the entry point, lifts it to IR and prints pseudocode through the same
pipeline as the other native formats. LE and LX stay unsupported.

## How NE code is addressed

NE is segmented: code lives in segments of up to 64 KiB, and the header's
entry point is a `CS:IP` pair whose high word is a segment number (from 1).
Zword gives each segment its own 64 KiB window:

> offset `o` in segment number `n` is the address `(n << 16) | o`

The image reports format `ne` and architecture `x86_16`. The entry is
`CS:IP` linearized the same way. A library without an initialization
routine (`CS:IP` 0), or a header that names a segment the table does not
have, has no entry.

A 16-bit near branch is relative to its segment, so the analysis, the IR
lift and the reference index wrap it back into the instruction's window. A
near branch with a 32-bit operand (`0x66`) that would leave the window has
no target, and a fall-through that leaves a window ends the block.

## What is read from the file

- The 64-byte header, the segment table (sector, length, flags, minimum
  allocation), the entry table, the module reference table and the imported
  names table. A segment's file offset is `sector << alignment_shift` (0
  means 9). A segment is never mapped smaller than the bytes the file stores
  for it. The image opens only when the segment table and every segment fit
  in the file; otherwise `inspect` reports it unsupported and `sweep`
  refuses it with the reason.
- The relocation records that follow each code segment. Only records that
  patch a 16:16 far pointer (source type 3) are named. Each resolves to an
  internal place (a fixed segment and offset, or a movable segment's entry
  through the entry table) or to an import (a module name and the function's
  name or ordinal). A non-additive record's chain of patched places is
  followed until `0xFFFF`, a link outside the segment, or a place patched
  already. Internal targets outside every declared segment are dropped.
  Selector, offset and low-byte records, operating-system fixups and 32-bit
  forms are not named yet.
- Bounds: the relocation pass reads at most 64 MiB of the file and refuses a
  module with more than 2^20 records or 2^22 patched places, and an entry
  table numbers at most 65,535 ordinals. A refused pass names no far calls;
  they stay unsupported in the IR.

Relocations and the entry table are observed metadata. Function starts come
from traversal only, so they and everything derived from them are inferred.

## Lifting

The 16-bit lift (`src/x86_16_ir.rs`) covers register and memory moves with
8-bit halves (`al`/`ah` are bits 0 and 8 of `ax`), arithmetic and logic with
flags, shifts, `imul` with two or three operands, `push`/`pop` against a
16-bit `sp`, `leave`, `setcc`, `cmovcc`, `cbw`/`cwd`, `movsx`/`movzx`, `lea`,
segment-register moves (`mov ds,ax`, `push es`), near calls, jumps,
conditional branches, `ret`/`ret N` and `retf`/`retf N`.

A segment override is kept on the memory operand (`es:[bx]`), and so is a
`ds:` override through `bp`, whose default segment is `ss`. Accesses with
their default segment are modelled in one 16-bit offset space; the segment
bases are unknown. Where that could confuse `ds` with `ss`, the address is
given its segment and prints under it (`ds_base + ...`, `ss_base + ...`): a
stack address used through `ds`, as in `mov bx, sp` followed by `[bx]`, and an
address through a `bp` holding neither a frame address nor the caller's `bp`.
Ordinary globals, pointers and frame accesses carry no base. Nothing states
that `ds` and `ss` differ.

A far call or far jump whose inline pointer a relocation record patches is
lifted with the record's target. An internal target is a direct transfer to
its linearized address. An import is a transfer through the patched far
pointer, the way a PE call goes through its IAT slot. The pseudocode names it
like a PE import (`KERNEL_ordinal_91`, or the function's name) with the
provenance comment `/* NE import "KERNEL.91" via relocated far pointer ... */`.

From semantic profile bit 89 the lift also covers, with the effects of x86-64
where they exist:

- `les` and `lds`: both words are read before either register is written.
- `mul`, `div`, `idiv` and the one-operand `imul`, on `ax` or `dx:ax`. A
  multiply or divide by a register prints as a C operator where C computes it
  exactly. The others name their operand, also where it is memory or `ah`,
  `bh`, `ch` or `dh`.
- `rol`, `ror`, `rcl`, `rcr`, with counts masked to 5 bits as from the 80186
  on; an 8086 does not mask. `rcl` and `rcr` show their count and a memory
  target. A shift or rotate of memory by `cl` stays unsupported.
- `clc`, `stc`, `cmc`, `cld`, `std`, `xchg` with memory and `xlatb`.
- `loop`, `loope`, `loopne` and `jcxz`, counting in `cx`. With the address-size
  prefix, `loope` and `loopne` count in `ecx` and stay unsupported.

Where paths join and each leaves a register unknown, the register is one unknown
after the join, named after it. Where one of the paths only copied an unknown
of another register into it, as `mov cx,bx` does, the values stay apart.

Some instructions are bounded instead: each shows as an opaque statement that
says which it is, and leaves the function partial.

- `int n`: `ax`, `bx`, `cx`, `dx`, `si`, `di`, `ds`, `es`, the flags and
  memory are unknown after it. `sp`, `bp` and `ss` are assumed to be kept,
  as DOS and BIOS services keep them, and the header says so, also for a
  function that only calls one with an interrupt. `int 10h` is the exception:
  it reads `bp` and may change it. A stack address in one of the registers
  escapes, and an interrupt given one, then or later, may have overwritten the
  return address, as a call may. `int 25h`, `26h` and `34h` to `3Fh` stay
  unsupported.
- `in`, `out`, `sti` and `cli`: memory is unknown, and after `in` so is `al`
  or `ax`. A port access by `dx` reads `dx`.
- `movs`, `stos`, `lods`, `scas` and `cmps`, also with `rep`, `repe` and
  `repne`: the index registers, `cx` under a repeat prefix, `al` or `ax` for
  `lods`, the flags for `scas` and `cmps` and memory for `movs` and `stos` are
  unknown. Where `si` or `di` holds a stack address, the parameter list is
  unknown. A source in `ss` stays unsupported.

The statement shows the registers the instruction reads by name, as in
`__opaque("port 0x40 is written", memory, al=0x36)`, and `df=1` where a string
instruction is known to go downwards. What an interrupt reads is not known. For
`int 21h` with a service number in `ah` that is constant at the site and one of
those in `DOS_SERVICES` (`src/x86_16_interrupts.rs`), the documented inputs of
that service are shown. For every other interrupt the statement shows those of
`ax`, `bx`, `cx`, `dx`, `si`, `di`, `ds` and `es` that the function has set
since its entry and since the last call or interrupt. A register it was entered
with, or that a `pop` gave back what a `push` of it saved, is not shown, though
the service may read it. `bp` is shown for `int 10h` only, where `ah` is 10h,
11h or 13h, or is not known and `bp` cannot hold an address in the function's
own frame. A copy of such an address is followed from register to register and
through a `pop` that gives a register back, not through memory.

Left unsupported, each as an explicit opaque effect: `iret`, far transfers
without a relocation record, indirect far transfers, `ins`/`outs`, `lock`
prefixes, `lahf`/`sahf`, `enter`, x87, and any instruction that uses a 32-bit
register or 32-bit addressing. Without bit 89, everything in the two lists
above is unsupported too.

## Stack frames and parameters

Semantic profile bit 89 gives the 16-bit registers their own width, so
addresses carry no 64-bit masks, follows `bp` and `sp` from the entry and
names the frame slots (`local_2` is two bytes below the entry `sp`). A
function's own returns fix its convention: the return address is two bytes
where all are `ret`, four where all are `retf`. A function with both, with an
`iret` or with no return has none. Under the convention the result is `ax`.
A 16-bit result is printed as `uint16_t`, with a convention or without one.

A push of `bp`, `si`, `di` or `ds` is not shown where the function restores the
register before every return. That these four are preserved is the custom of
Microsoft and Borland C, not something proven (see
[calls](#calls)). Where some return does not give the register back, the push
is shown as a store, also where another path restores it and no statement reads
the slot.

### Parameters

The evidence is what the lifted instructions do, before anything is simplified
away, so a parameter counts where nothing printed reads it. `sp` and the
registers holding a stack address are followed through the whole function in
16-bit arithmetic, and every access through the stack segment (through `bp` or
`sp` without an override, or with `ss:`) at or above the return address marks
each word it covers, whether it reads or writes.

Parameters start above the return address, two or four bytes above the entry
`sp`. The words from there up to the last one accessed are listed as `stack_2`,
`stack_4` and so on (hex offsets from the entry `sp`), under the line
`// assumes: stack words above the return address are parameters`. A trailing
parameter the function never accesses is not listed. A function that accesses
none declares `()`. At most 12 words are supported.

Every access to a listed word is written through its name, a plain assignable C
parameter: `stack_2 = ...` for the word, `*(uint8_t*)&stack_2` or
`*(uint8_t*)((uint8_t*)&stack_2 + 1)` for a byte of it, and `(uint16_t)&stack_2` for its
address. An access wider than a word starts at the first one, as in
`*(uint32_t*)&stack_2`.

A return that removes bytes (`ret N`, `retf N`, without the segment word) fixes
the count at N/2 words.

A function that prints `/* unknown arguments */`, in its own header or at a
call, is partial. Where the list cannot be known it is printed as
`(/* unknown arguments */)`, not shortened or left empty, under
`// note: stack parameters are unknown: ...` with one of these reasons:

- the function has no convention;
- it has a call that stays [opaque](#calls), a tail call, or an instruction
  that is not lifted (but see `ret N` below);
- control leaves the function, or the control flow graph has gaps;
- a stack access is indexed, such as `[bp+si+6]`, or goes through a stack
  address at an unknown offset or through a word read back from the stack;
- the address of a parameter or of the return address is stored, returned or
  used in arithmetic that is not followed. The address of a local, below the
  return address, may be: a pointer into a local does not lawfully reach a
  parameter;
- a stack address is used with another segment at or above the return address,
  as in `mov bx, sp` followed by `[bx+2]` through `ds`, whose base may differ
  from the stack's;
- the stack segment is changed;
- an access lies beyond the 12 words, or beyond what the return removes, or the
  return removes a number of bytes that is no supported word count;
- `sp` at a return is a word read back from the stack.

A return that removes N bytes also says what the list is when accesses are not
all known: where every return is proven to be one (below) and removes words,
calls, unlifted instructions, escapes and indexing no longer refuse the list.
It stays refused where control may leave the function another way, the control
flow graph has gaps, there is a tail call, or a known access reaches beyond the
words removed.

A frame address stored to the stack and read back is still one, as in
`push bp`, `pop bx`; a word that was never a frame address, such as a pointer
parameter, is not refused for being read back.

### Returns

`sp` must be back at its entry value at every return, and the return address
must be the one the function was entered with. A return reached with words
still pushed is a computed transfer. One reached with `sp` loaded from
elsewhere or moved by an unknown amount is one `sp` is not known to be back at.
One whose return address may have been replaced (`pop ax`, `push bx`, `ret`, or
a write to `[bp+2]`) is a computed transfer too; popping it and pushing the same
word back is not. Each is shown as an unknown continuation saying which, is not
counted among the returns that fix the convention, and leaves the function
partial.

After an opaque call, which may remove its own arguments, or an instruction
that is not lifted, `sp` is not known, and only words pushed since and not popped count. A
join with such a path counts from the join. A return reached that way without
`sp` restored from a frame, or after a write that may have reached the return
address, prints as a return but is not proven to be one: the function is
partial.

Only `ax` is shown as a result (whether there is one is in [Whether a function
returns a value](#whether-a-function-returns-a-value)). Where a value written to `dx` reaches a return
and nothing reads it, the function says
`// note: the value left in dx at return is not shown` and is partial: it may be
the high half of the result. A `dx` that holds its entry value again at the
return, as after `push dx` and `pop dx`, holds no result.

### Loaded segment registers

A write to `es`, `ds` or `ss` (`mov`, `pop`) gives that segment a base Zword
does not determine. No base is computed from the selector: two segment:offset
pairs may name one byte, and in a protected-mode NE module a selector is not a
segment number. Two bases may therefore name the same memory.

- After a write to `es`, `es:` accesses print under a new name
  (`unknown_es_base_<address>`, the address of the write). Text that reads it
  reads an unknown value, so the function is `partial`.
- `ds` and `ss` are also the segments of accesses whose address names none,
  which print as bare offsets. After a write to one of them, memory is unknown
  and the text says `__opaque("ds is loaded: ds_base changes", memory)` (or
  `ss`): nothing is carried from the accesses before it to those after. The
  same offset, and the same `g_` name, on both sides of that line is not the
  same place, so a function with such an access after the load is `partial`.
  Once `ds` holds its entry selector again, later accesses are not counted.
- A write of `ds` with the selector the function was entered with, while `ds`
  still holds it, changes no base and prints no such line: `mov ax, ds` and
  later `mov ds, ax`, or `push ds` and `pop ds`, as the prologue of an exported
  Windows function does. The selector is followed through registers and stack
  words as the return address is.
- After a write to `ss`, stack parameters are unknown and no saved register is
  hidden.

Other loaded selectors are not compared, also where the one loaded is the one
already there, as in `push ds`, `pop es`.
`fs`, `gs`, `les` and `lds` are not lifted.

The arguments and results of calls, the value of a segment base and
two-register results are not modelled.

### Calls

Where the stack effect of a call can be decided, the walk follows `sp`, `bp`
and the preserved registers across it. Which of the pushed words are its
arguments is decided separately (see [call arguments](#call-arguments)).

A call pushes 2 bytes (near) or 4 (far). Where the callee's returns take R
bytes of return address and N more, `sp` ends at its value before the call
instruction plus (R - pushed) + N. R - pushed is 0, or 2 for `push cs` then a
near call of a function that returns with `retf`; any other call is refused.
After the stack probe `sp` is also `ax` lower: at a known place where the block
sets `ax` to a constant, at an unknown one otherwise.

What decides a call, in this order:

1. `callee ret`: the callee is proven (below);
2. `callee ret, depth unproven`: the callee is not proven. The function says
   `16-bit x86 callee stack depth unproven at return` and is partial;
3. `caller cleanup`: the callee is unknown, imported or called through a
   pointer, and the caller removes right after the call (`add sp,N`, or `pop`s
   into `ax`, `bx`, `cx`, `dx` or `es`) exactly the words it pushed since the
   call before, the last other change of `sp` or the function's entry, on every
   path to it. It may remove fewer only where the words left are pushes of
   `bp`, `si`, `di` or `ds`, popped back or not (that is looked at only for the
   words counted below), or of another register where every way the word leaves
   the stack is a `pop` back into it, as `push es` before the arguments and
   `pop es` after their removal, and what each such `pop` wrote is read or the
   function is left with it (not where it is written first, or a call comes
   first). A `pop` counts only where
   its register is written before it is read, with no transfer between, and
   never for an imported callee, whether it is called directly or through a
   thunk (`jmp far IMPORT`). The callee is taken to return as it was called
   and to pop nothing;
4. otherwise the call is opaque, and its text says why.

A callee whose returns contradict each other or end otherwise (`pops-differ`,
`mixed-returns`, `iret`, `computed-return`) is opaque whatever the caller does.
`computed-return` is a return with `sp` known not to be at its entry value, or
with the return address replaced; a return with `sp` merely unknown leaves the
callee not known (`unknown-sp`), and the other evidence decides its call.

All but the first are assumptions. So is what a call preserves. `cs` and `sp`
are as above. A proven callee gives `bp`, `si`, `di`, `ds` and `ss` back; where
a callee's code changes one of them, its call does too, and where the code
does not tell, the register is taken as preserved by the custom of the
compilers and the callee is not proven. The code tells only at a return with
`sp` back at its entry value: past a call that does not come back, the walk
goes on into code that says nothing about the callee. `ax`, `bx`, `cx`, `dx`, `es` and the
flags are lost. The probe's code says it changes only `bx`, `cx`, in its far
form `dx`, and the flags; its call is still taken to change memory, and it is
proven only where no jump through data leads to it. The `// assumes:` line
counts the modelled calls of a function by basis.

A call that stays opaque is handed the same addresses as a modelled one, and
where its callee is a direct one with code to judge, what that code changes,
whether it uses the caller's frame and how far it reaches hold for it too.

The accesses of a function are unknown, and later returns unproven, where

- a callee uses `bp` before it sets it, itself or through a copy such as
  `push bp`, `pop bx`, and so may reach the caller's frame. `bp` moved by a
  constant and back, as in the `inc bp` ... `dec bp` of a Windows far
  prologue, is the caller's own again;
- a call is made with `sp` above its entry value, before it or after it;
- the address of a parameter, of the return address or of the saved `bp` is
  stored, pushed as an argument or in a register at a call. From the saved `bp`
  and above, the callee may also write: the words from that address up, and
  the whole frame where the address is below the return address, are no longer
  trusted;
- a stack address at an unknown place, as after a probe of unknown size, is
  handed on;
- a callee accesses further above its return address than the words the caller
  pushed below its own entry `sp`, and so reaches the caller's return address
  or parameters. Where it writes there, the words it covers are lost.

Words below the `sp` a call returns with are gone. The callee may change its
arguments: the words it pops, or those the caller removes afterwards, and where
neither is known, every word pushed in the block since the call before. The
address of a local that was stored, pushed or in a register at a call stays
handed on: at that call, at every later one and at every write through an
unknown pointer, the words from the lowest such address up to the saved `bp`
are no longer trusted. That a callee stays inside the object it was given is an
assumption, which the `// assumes:` line states.

Where the model does not fit a function (`sp` differs between paths that join,
or a return turns into a computed transfer that it is not with the calls left
opaque), all its calls are opaque. A return that is a computed transfer either
way leaves them modelled.

### Call arguments

A modelled call shows its stack arguments as `f(a, b)`, one 16-bit argument
per word, the word at the lowest address (the last one pushed) first. A far
pointer or a `long` is two arguments. The words start at `sp` of the call, two
bytes higher for `push cs` then a near call, whose `push cs` is part of the
call and not shown.

How many words a call passes is the first of:

1. the words the callee pops (`ret N`, `retf N`);
2. the words the caller removes right after the call. A `pop` that restores a
   register something reads is no argument removal;
3. without either, the words above its return address that the callee
   accesses, where every access of the callee is accounted for.

The first is what the callee's code says. The other two are inferences: a
caller may remove several calls' words at once, and a callee need not read
every argument.

Whatever gives the number, each of those words has to be one that a push put
there, on every path to the call. Words counted from the callee's accesses
also need every other word still pushed above them to be a saved register, one
that only ever leaves the stack back into the register it was read from, and
`sp` known at the call. A `pop` into `ax`, `bx`, `cx`, `dx` or `es` saves in
this way only where the function reads what it wrote: leaving the function is
no read here, and a call reads only its operands. A word below the frame that was stored
through a register other than `sp` and `bp`, as in `sub sp,2`, `mov bx,sp`,
`mov ss:[bx],ax`, counts as such a word: an argument may be built there. One
stored through `ds` is not seen. A callee that accesses none passes none
only where no other word is pushed for a call.

A call shows either all those words or none: where the store of one is not
found, or the callee accesses more words than the count, it prints
`/* unknown arguments */`. Where the callee accesses fewer words than the
caller removes and one of the others is missing, they may be an earlier call's
whose removal was left to this one, and nothing is shown either.

A callee that may read `ax`, `bx`, `cx`, `dx`, `si`, `di` or `es` before
writing it, or raises a software interrupt that may take one of them that is
not yet written, is taken to have arguments in registers. Its calls show the stack words followed by
`/* , more arguments unknown */`, and the function stays partial. A push of
`ax`, `bx`, `cx`, `dx` or `es` is counted as a read where the pushed word is an
argument of a call whose words are counted, or is loaded from its stack slot
other than by a `pop` into that register, as in `mov bx,[bp-2]` or `push dx`,
`pop es`, and a push of `si` or `di` where its word is proven loaded into
another register, as `push si`, `pop bx`. Any other push of a register is not
counted: it saves the register,
makes room, or its word is not seen to be read, which covers a word handed to a
call whose words are not counted and, past a call that is not modelled, a
`pop` into another register. A register popped back into itself holds what it
was entered with again where it did at the push, so a later read of it counts.
A `pop` of a word that cannot be placed, as past a call that is not modelled,
may give back any register pushed before it: where one of those was not written
yet, a read of what the `pop` wrote marks the callee as taking arguments in
registers, and is not passed up. A `pop` right after a push takes that word.
A read of `ax`, `bx`, `cx`, `dx` or `es` by a direct callee
of that callee counts too where the callee has not written the register before
the call, as far down as callees are looked at; `si` and `di`, which a callee
preserves by convention, are not passed up. `int 21h` with a constant service
number in `ah` that is listed in `DOS_SERVICES` (`src/x86_16_interrupts.rs`)
reads that service's documented inputs, and those are passed up like the reads
of an instruction. Any other interrupt may take every one of the registers;
that is not passed up, as what a handler reads is not known. A callee
that is called through a pointer or imported, or whose code is not looked at
(past the depth callees are judged to, say), is assumed to take its arguments
on the stack only. Where a call rests
on its caller's cleanup, the `// assumes:` line says so.

The words of a call may be pushed before an earlier one, as in `f(a, g(b))`.
The search goes on past `g` only where `g`'s own words are all known, `g` is
a direct callee whose accesses above the return address are all accounted
for, `g` does not use its caller's frame or
access beyond those words, and the function hands no frame address out; `a` is
then taken from above the words of `g`. It stops where paths that push
differently join.

A store is not printed where a call's argument list was read from it and every
call the word may reach from there shows it or has all of its own words found.
A word that its callee pops or its caller removes right after the call reaches
no further; one left on the stack may reach every later call, unless `sp` is
known to be above it there or something is stored over it.
A push no call shows stays a store, and so does one into a slot that the
function also uses as a local object whose address it hands out.

### What callees do to the stack

A function's graph records, as `x86-16 callee stack:` warnings, what each
direct callee (near, or far inside the image) does to the stack, judged from
the callee's own code, with the calls that code makes judged the same way to a
bounded depth.

- Its return-address bytes and the bytes `ret N` or `retf N` pops, where all
  its returns agree: `proven` where the stack walk finds `sp` at its entry
  value and the return address unwritten at each, there is no other way out
  and every call is decided by a proven callee, and `bp`, `si`, `di`, `ds` and
  `ss` are each known to be given back or changed, `returns-agree` otherwise. A
  recursive function, and one whose calls reach beyond the depth, is not
  proven.
- The registers among those five that the callee changes (`changes=`), read at
  its returns with `sp` back at its entry value, also where the callee's stack
  effect is not known, and whether it uses `bp` before it sets it
  (`uses-frame`).
- How many words above its return address it accesses (`reach=`), and whether
  it writes there (`writes`).
- A callee that is, or jumps to, a function of another module is `import`.
- Returns that disagree or end otherwise are `contradicts=` with the reason.
- The compiler runtime's stack probe, near or far, recognised by its
  instructions: `sp` ends `ax` lower. Its failure path is not looked at.
- A callee that starts with a direct jump, or is a relocated far jump stored
  in data, answers as the target, which is recorded (`slot=`). The jump is
  read from the image, so one a loader or overlay manager rewrites is not
  accounted for, and a callee read through a jump in data is never `proven`.
  A jump in data still to be filled in is
  `unknown=runtime-slot`.
- Anything else is `unknown=` with the reason.

## Whether a function returns a value

From semantic profile bit 89 the callers in a DOS program are asked what they
do with a function's result (`src/decompile/return_uses/x86_16.rs`). The text
then says one of three things:

- **No caller reads it.** The function is `void`. This holds only where no
  caller reads AX and none certainly reads DX, each only where the function
  may change it: what a caller reads of a register the function leaves is not
  its result.
- **A caller reads AX.** What AX holds at each return is the result, also
  where a call left it there (`return sub_x();`). A return that AX reaches
  only as the function was entered stays `return;`; where that is one of
  several values it may hold there, the value is shown.
- **Not known.** A value the function itself made for a return is shown as
  before, with a note that no caller is known to use it and it may be a
  leftover; the note does not make the function partial. Where AX holds only a call's result or a leftover, the function is
  declared `void /* return value unknown */`, a note gives the reason, and it
  is partial. So is one of which a caller certainly reads DX and none reads AX:
  DX is not shown. A function that leaves AX as entered at every exit is
  `void`.

An NE program's callers are not read (its exports and data relocations are
not), so every NE function is in the third case.

The image's bytes are all that is known, so the rules take more for a
possibility than is one:

- A call site is a near or a relocated far call anywhere in the image, also
  one that no traversal reaches, and a call of a far jump slot that leads to
  the function. More than 64 sites are not answered.
- The function's address is taken, and it is not answered, when a relocated
  segment word goes with its offset; when an instruction of its segment
  loads its offset as a constant or an address; when its offset is in a table
  of a `cs:` indirect call or jump; when, in a segment that can hold an
  indirect near call or jump, its offset is a word, at any byte, among the 512
  from four before the displacement of a `cs:` memory operand of that segment;
  or, where the segment's bytes can hold an
  indirect near call or jump (`push` with a `ret` right behind it is one),
  when a data segment has its offset as a word.
  The same holds, as far as the callers asked go, for an address inside a
  function whose code runs on to the call site or return in question.
- A jump to the function from outside it prevents an answer. So does a
  function holding a call site that is not followed whole or does not reach a
  return the walk found, and a return that the stack as analyzed may not take
  back behind the call.
- A function that cannot reach a return, as one that ends the program or
  loops, is not answered: what follows a call of it does not run after it.
- After each site the code is followed until AL and AH are both written,
  through the callees and, at a return, at the callers of the function that
  returns, at most four up. An indirect call or
  jump, a slot the program may rewrite, a software interrupt other than a
  listed DOS service and what follows one are not followed. A listed DOS
  service is followed: its documented inputs are reads.
- One question asks about at most 256 functions, looks at no call site that
  more than 64 functions hold, and answers nothing about a segment whose
  functions hold more than a megabyte between them. A callee that reaches
  more than 4096 pairs of callee and live register, its own among them, is
  unknown.
- A read says the function returns a value only if it is certain: an
  instruction reads AL, and no callee on the way may have written AX. A push
  is such a read only where each function that holds it is shown to load the
  pushed word; one that may only save the register or make room is not, nor
  are `pusha` and an exchange of two registers. `and al, 0` and `or al, 0ffh`
  write and do not read. After a read that is not certain, of AH alone or of
  what a callee may have replaced, whether there is a result is not known.
- A function that pushes AX or DX and pops it back on every path has not
  written it.

### Known limits

The rules may call a result unread, though it is read, where the reader is
reached only through:

- an address whose segment and offset are loaded more than 16 bytes apart;
- a table of offsets whose segment the code gives as a constant;
- a table in the code segment that no `cs:` operand names, also where DS is
  set from CS and the operand that reads it has no override, or where the
  table's address is only in a register or a variable;
- an entry more than 508 bytes past the displacement of a `cs:` operand that
  is no call or jump;
- a `call far [mem]` to an address nothing in the image spells out;
- code the program loads at run time from outside the image, as an overlay
  or a module (the text's note says so).

The text may show a value that is none:

- a value the function computed is shown where its callers are not known, as
  the `n + 1` that `n++` leaves in AX (a note says so);
- a register saved by other means than `push` and `pop`, stored and reloaded
  from its slot or moved to another register or to memory and back, counts as
  read;
- a `push` that only makes room, which the caller's cleanup removes, may
  count as an argument and so as a read.

A result is taken to be in AX or DX:AX. A caller that uses only the DX half
behind code that cannot be followed is not seen, and a result in DX:AX is
still printed as AX alone.

A table of offsets is not ended where a switch table of the function is, so
words behind one can leave a function unanswered.

## References

The quick reference index (`zword xrefs`) records near calls and jumps in
their windows and, for each internal far pointer a relocation record
patches, a `data_address` reference from the patched place to the target,
attributed to no function. 16-bit memory displacements and immediates are
segment offsets and are not matched to addresses. The persisted reference
index (`xref-build`) has no NE-specific rows.

## Usage

```bash
zword inspect APP.EXE                          # NE layout and segment table
zword decompile --entry APP.EXE                # the entry point
zword decompile LIB.DLL 0x20000 --assume-entry # segment 2, offset 0
zword xrefs APP.EXE 0x20000
cargo run --example decode_ne -- APP.EXE       # header dump and entry disassembly
cargo run --example ne_relocs -- APP.EXE       # resolved far-pointer relocations
```

## Known limitations

- No function names: the entry table's exported entry points and the
  resident and non-resident name tables are not used as function starts or
  names yet, so a library without an entry point needs `--assume-entry`.
- Function discovery does not follow far calls, so a function reached only
  by a relocated far call (as most Win16 code is) is not a sweep candidate;
  decompile it by address with `--assume-entry`.
- Data segments are mapped, but their relocation records are not read and
  they are not scanned for pointers.
- MCP `inspect_artifact` reports an NE module `partial`: inspection does not
  list its entry, import and resource tables.
