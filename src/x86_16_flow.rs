//! The forward walk of the 16-bit x86 analyses of what the registers hold:
//! to a fixpoint over the blocks of a function, where a `pop` that gives a
//! register back what a push saved takes it from the state at that push.

use std::collections::{BTreeMap, HashMap};

pub(crate) trait Flow: Copy + PartialEq {
    /// What another state joins to unchanged: of a push not reached yet.
    const UNREACHED: Self;

    /// What holds where paths in `self` and `other` meet.
    fn join(self, other: Self) -> Self;

    /// A `pop` gave the register `root` back what a push saved in `saved`.
    fn restore(&mut self, root: &str, saved: Self);
}

pub(crate) struct Block<'a> {
    pub start: u64,
    pub successors: &'a [u64],
    /// Where its instructions are.
    pub addresses: Vec<u64>,
}

pub(crate) struct Fixpoint<'a, S> {
    /// By block, the state it is entered in, where it is reached.
    pub entered: Vec<Option<S>>,
    /// By the instruction that pops them, the registers given back, each
    /// with the push that saved it.
    restored: &'a BTreeMap<u64, Vec<(&'a str, u64)>>,
    /// The state at each of those pushes.
    saved: HashMap<u64, S>,
}

impl<S: Flow> Fixpoint<'_, S> {
    /// Give `state` back what the instruction at `address` pops back.
    pub(crate) fn restore(&self, state: &mut S, address: u64) {
        for &(root, push) in self.restored.get(&address).into_iter().flatten() {
            state.restore(root, self.saved[&push]);
        }
    }
}

/// Walk `blocks` from `entry`, entered in `initial`. `step` is what the
/// instruction of a block, both by number, does to the state, apart from
/// popping a register back.
pub(crate) fn fixpoint<'a, S: Flow>(
    blocks: &[Block],
    entry: u64,
    initial: S,
    restored: &'a BTreeMap<u64, Vec<(&'a str, u64)>>,
    mut step: impl FnMut(&mut S, usize, usize),
) -> Fixpoint<'a, S> {
    let index: HashMap<u64, usize> = blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let mut found = Fixpoint {
        entered: vec![None; blocks.len()],
        restored,
        saved: restored
            .values()
            .flatten()
            .map(|&(_, push)| (push, S::UNREACHED))
            .collect(),
    };
    let Some(&first) = index.get(&entry) else {
        return found;
    };
    found.entered[first] = Some(initial);
    let mut work = vec![first];
    while let Some(at) = work.pop() {
        let Some(mut state) = found.entered[at] else {
            continue;
        };
        for (instruction, &address) in blocks[at].addresses.iter().enumerate() {
            if let Some(saved) = found.saved.get_mut(&address) {
                let joined = saved.join(state);
                if joined != *saved {
                    *saved = joined;
                    // The instructions that pop it may have been seen.
                    work.extend((0..blocks.len()).filter(|&block| found.entered[block].is_some()));
                }
            }
            step(&mut state, at, instruction);
            found.restore(&mut state, address);
        }
        for successor in blocks[at].successors {
            let Some(&next) = index.get(successor) else {
                continue;
            };
            let joined = found.entered[next].map_or(state, |known| known.join(state));
            if found.entered[next] != Some(joined) {
                found.entered[next] = Some(joined);
                work.push(next);
            }
        }
    }
    found
}
