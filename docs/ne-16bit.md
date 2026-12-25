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

Left unsupported, each as an explicit opaque effect: `iret`, far transfers
without a relocation record, indirect far transfers, string instructions and
`rep`/`lock` prefixes, `int`, `in`/`out`, `jcxz`/`loop`, `les`/`lds`,
`mul`/`div`/`idiv`, rotates, `enter`, flag and interrupt-control instructions,
x87, and any instruction that uses a 32-bit register or 32-bit addressing.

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
Microsoft and Borland C, not something proven, and nothing is assumed about the
functions called. Where some return does not give the register back, the push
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
parameter the function never accesses is not listed. A parameter the body
writes is listed, and its accesses stay raw `sp` arithmetic. A function that
accesses none declares `()`. At most 12 words are supported.

A return that removes bytes (`ret N`, `retf N`, without the segment word) fixes
the count at N/2 words.

Where the list cannot be known it is printed as `(/* unknown arguments */)`,
not shortened or left empty, under
`// note: stack parameters are unknown: ...` with one of these reasons:

- the function has no convention;
- it has a call or a tail call, or an instruction that is not lifted (but see
  `ret N` below);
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

After a call, which may remove its own arguments, or an instruction that is not
lifted, `sp` is not known, and only words pushed since and not popped count. A
join with such a path counts from the join. A return reached that way without
`sp` restored from a frame, or after a write that may have reached the return
address, prints as a return but is not proven to be one: the function is
partial.

Only `ax` is shown as a result. Where a value written to `dx` reaches a return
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

Calls, their arguments and results, the value of a segment base and
two-register results are not modelled.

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
