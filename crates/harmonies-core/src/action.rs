use crate::board::Color;
use crate::geometry::MAX_HEXES;

pub const NUM_ACTIONS: usize = 283;

pub const CHOOSE_SPIRIT_BASE: usize = 0;
pub const PICK_GROUP_BASE: usize = 2;
pub const DRAFT_RIVER_BASE: usize = 7;
pub const DRAFT_SANCTUARY_BASE: usize = 12;
pub const PLACE_TOKEN_BASE: usize = 15;
pub const SETTLE_CUBE_BASE: usize = PLACE_TOKEN_BASE + 6 * MAX_HEXES; // 171
pub const STORE_SANCTUARY_CUBE_BASE: usize = SETTLE_CUBE_BASE + 4 * MAX_HEXES; // 275
pub const END_TURN_ACTION: usize = STORE_SANCTUARY_CUBE_BASE + 4; // 279
pub const SOLO_DISCARD_RIVER_BASE: usize = END_TURN_ACTION + 1; // 280

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Action {
    /// Choose one of the two dealt Nature's Spirit cards (`0..=1`).
    ChooseSpirit(u8),
    /// Take all 3 tokens from central board space `0..=4` (`0..=2` in Solo).
    PickGroup(u8),
    /// Draft a face-up Animal/Pulse/Whisper card from river slot `0..=4` (`0..=2` in Solo).
    DraftRiver(u8),
    /// Draft a face-up Sanctuary card from sanctuary river slot `0..=2`.
    DraftSanctuary(u8),
    /// Place a token of `color` from hand onto `hex` (`0..=25`).
    PlaceToken { color: Color, hex: u8 },
    /// Place a cube from active card `slot` (`0..=3`) onto `hex` (`0..=25`).
    SettleCube { slot: u8, hex: u8 },
    /// Store the last remaining cube of an Animal/Pulse card in `slot` (`0..=3`) on a completed Sanctuary.
    StoreSanctuaryCube { slot: u8 },
    /// End the current turn once a group is picked and all hand tokens are placed.
    EndTurn,
    /// Solo only: discard river card `0..=2` at end of turn if no card was drafted.
    SoloDiscardRiver(u8),
}

impl Action {
    #[inline]
    pub const fn encode(self) -> u16 {
        match self {
            Action::ChooseSpirit(i) => (CHOOSE_SPIRIT_BASE + i as usize) as u16,
            Action::PickGroup(g) => (PICK_GROUP_BASE + g as usize) as u16,
            Action::DraftRiver(s) => (DRAFT_RIVER_BASE + s as usize) as u16,
            Action::DraftSanctuary(s) => (DRAFT_SANCTUARY_BASE + s as usize) as u16,
            Action::PlaceToken { color, hex } => {
                (PLACE_TOKEN_BASE + color as usize * MAX_HEXES + hex as usize) as u16
            }
            Action::SettleCube { slot, hex } => {
                (SETTLE_CUBE_BASE + slot as usize * MAX_HEXES + hex as usize) as u16
            }
            Action::StoreSanctuaryCube { slot } => {
                (STORE_SANCTUARY_CUBE_BASE + slot as usize) as u16
            }
            Action::EndTurn => END_TURN_ACTION as u16,
            Action::SoloDiscardRiver(s) => (SOLO_DISCARD_RIVER_BASE + s as usize) as u16,
        }
    }

    #[inline]
    pub const fn decode(action: u16) -> Option<Action> {
        let a = action as usize;
        if a < PICK_GROUP_BASE {
            Some(Action::ChooseSpirit((a - CHOOSE_SPIRIT_BASE) as u8))
        } else if a < DRAFT_RIVER_BASE {
            Some(Action::PickGroup((a - PICK_GROUP_BASE) as u8))
        } else if a < DRAFT_SANCTUARY_BASE {
            Some(Action::DraftRiver((a - DRAFT_RIVER_BASE) as u8))
        } else if a < PLACE_TOKEN_BASE {
            Some(Action::DraftSanctuary((a - DRAFT_SANCTUARY_BASE) as u8))
        } else if a < SETTLE_CUBE_BASE {
            let rel = a - PLACE_TOKEN_BASE;
            let color = match Color::from_index((rel / MAX_HEXES) as u8) {
                Some(c) => c,
                None => return None,
            };
            let hex = (rel % MAX_HEXES) as u8;
            Some(Action::PlaceToken { color, hex })
        } else if a < STORE_SANCTUARY_CUBE_BASE {
            let rel = a - SETTLE_CUBE_BASE;
            Some(Action::SettleCube {
                slot: (rel / MAX_HEXES) as u8,
                hex: (rel % MAX_HEXES) as u8,
            })
        } else if a < END_TURN_ACTION {
            Some(Action::StoreSanctuaryCube {
                slot: (a - STORE_SANCTUARY_CUBE_BASE) as u8,
            })
        } else if a == END_TURN_ACTION {
            Some(Action::EndTurn)
        } else if a < NUM_ACTIONS {
            Some(Action::SoloDiscardRiver((a - SOLO_DISCARD_RIVER_BASE) as u8))
        } else {
            None
        }
    }
}

/// Fixed-size stack bitset covering the 283-action flat space.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ActionMask {
    bits: [u64; 5],
}

impl ActionMask {
    #[inline]
    pub const fn empty() -> Self {
        Self { bits: [0u64; 5] }
    }

    #[inline]
    pub fn set(&mut self, action: u16) {
        let idx = action as usize;
        debug_assert!(idx < NUM_ACTIONS);
        self.bits[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear(&mut self, action: u16) {
        let idx = action as usize;
        debug_assert!(idx < NUM_ACTIONS);
        self.bits[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    pub const fn contains(&self, action: u16) -> bool {
        let idx = action as usize;
        if idx >= NUM_ACTIONS {
            return false;
        }
        (self.bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.bits[0] | self.bits[1] | self.bits[2] | self.bits[3] | self.bits[4]) == 0
    }

    #[inline]
    pub const fn count(&self) -> u32 {
        self.bits[0].count_ones()
            + self.bits[1].count_ones()
            + self.bits[2].count_ones()
            + self.bits[3].count_ones()
            + self.bits[4].count_ones()
    }

    #[inline]
    pub const fn raw_words(&self) -> &[u64; 5] {
        &self.bits
    }

    /// Returns the `n`-th set action id (0-indexed), if present.
    #[inline]
    pub fn nth_set(&self, mut n: u32) -> Option<u16> {
        let mut w = 0usize;
        while w < 5 {
            let word = self.bits[w];
            let c = word.count_ones();
            if n < c {
                let mut cur = word;
                while n > 0 {
                    cur &= cur - 1;
                    n -= 1;
                }
                return Some((w * 64 + cur.trailing_zeros() as usize) as u16);
            }
            n -= c;
            w += 1;
        }
        None
    }

    #[inline]
    pub fn iter(&self) -> ActionMaskIter {
        ActionMaskIter {
            bits: self.bits,
            word: 0,
        }
    }
}

pub struct ActionMaskIter {
    bits: [u64; 5],
    word: usize,
}

impl Iterator for ActionMaskIter {
    type Item = u16;

    #[inline]
    fn next(&mut self) -> Option<u16> {
        while self.word < 5 {
            let w = self.bits[self.word];
            if w != 0 {
                let bit = w.trailing_zeros() as usize;
                self.bits[self.word] = w & (w - 1);
                return Some((self.word * 64 + bit) as u16);
            }
            self.word += 1;
        }
        None
    }
}
