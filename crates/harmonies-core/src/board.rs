use crate::geometry::{BoardSide, MAX_HEXES};

pub const NUM_COLORS: usize = 6;
pub const NUM_STACK_STATES: usize = 15;
pub const ILLEGAL: u8 = 255;
pub const NO_COLOR: u8 = 255;

/// Initial token counts per color in the bag (sums to 120).
pub const INITIAL_BAG_COUNTS: [u8; NUM_COLORS] = [23, 23, 21, 19, 19, 15];
pub const TOTAL_TOKENS: u8 = 120;

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Color {
    Blue = 0,
    Grey = 1,
    Brown = 2,
    Green = 3,
    Yellow = 4,
    Red = 5,
}

pub const ALL_COLORS: [Color; NUM_COLORS] = [
    Color::Blue,
    Color::Grey,
    Color::Brown,
    Color::Green,
    Color::Yellow,
    Color::Red,
];

impl Color {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: u8) -> Option<Color> {
        match idx {
            0 => Some(Color::Blue),
            1 => Some(Color::Grey),
            2 => Some(Color::Brown),
            3 => Some(Color::Green),
            4 => Some(Color::Yellow),
            5 => Some(Color::Red),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_bga_type_arg(type_arg: u8) -> Option<Color> {
        match type_arg {
            1 => Some(Color::Blue),
            2 => Some(Color::Grey),
            3 => Some(Color::Brown),
            4 => Some(Color::Green),
            5 => Some(Color::Yellow),
            6 => Some(Color::Red),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_bga_type_arg(self) -> u8 {
        self as u8 + 1
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum StackState {
    Empty = 0,
    Water = 1,         // Bl
    Mountain1 = 2,     // Gr
    Mountain2 = 3,     // Gr+Gr
    Mountain3 = 4,     // Gr+Gr+Gr
    Trunk1 = 5,        // Br
    Trunk2 = 6,        // Br+Br
    Tree1 = 7,         // G
    Tree2 = 8,         // Br+G
    Tree3 = 9,         // Br+Br+G
    Field = 10,        // Y
    Red1 = 11,         // R
    BuildingGrey = 12, // Gr+R
    BuildingBrown = 13,// Br+R
    BuildingRed = 14,  // R+R
}

impl StackState {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<StackState> {
        match v {
            0 => Some(StackState::Empty),
            1 => Some(StackState::Water),
            2 => Some(StackState::Mountain1),
            3 => Some(StackState::Mountain2),
            4 => Some(StackState::Mountain3),
            5 => Some(StackState::Trunk1),
            6 => Some(StackState::Trunk2),
            7 => Some(StackState::Tree1),
            8 => Some(StackState::Tree2),
            9 => Some(StackState::Tree3),
            10 => Some(StackState::Field),
            11 => Some(StackState::Red1),
            12 => Some(StackState::BuildingGrey),
            13 => Some(StackState::BuildingBrown),
            14 => Some(StackState::BuildingRed),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_building(self) -> bool {
        matches!(
            self,
            StackState::BuildingGrey | StackState::BuildingBrown | StackState::BuildingRed
        )
    }

    #[inline]
    pub const fn top_color(self) -> Option<Color> {
        Color::from_index(TOP_COLOR[self as usize])
    }

    #[inline]
    pub const fn height(self) -> u8 {
        STACK_HEIGHT[self as usize]
    }
}

/// Bitmask of all 3 legal height-2 Building states (never includes bare Red1).
pub const BUILDING_STATE_MASK: u16 = (1u16 << StackState::BuildingGrey as u8)
    | (1u16 << StackState::BuildingBrown as u8)
    | (1u16 << StackState::BuildingRed as u8);

/// Top token color for each stack state (`NO_COLOR` for Empty).
pub const TOP_COLOR: [u8; NUM_STACK_STATES] = [
    NO_COLOR,              // Empty
    Color::Blue as u8,     // Water
    Color::Grey as u8,     // Mountain1
    Color::Grey as u8,     // Mountain2
    Color::Grey as u8,     // Mountain3
    Color::Brown as u8,    // Trunk1
    Color::Brown as u8,    // Trunk2
    Color::Green as u8,    // Tree1
    Color::Green as u8,    // Tree2
    Color::Green as u8,    // Tree3
    Color::Yellow as u8,   // Field
    Color::Red as u8,      // Red1
    Color::Red as u8,      // BuildingGrey
    Color::Red as u8,      // BuildingBrown
    Color::Red as u8,      // BuildingRed
];

pub const STACK_HEIGHT: [u8; NUM_STACK_STATES] = [
    0, // Empty
    1, // Water
    1, // Mountain1
    2, // Mountain2
    3, // Mountain3
    1, // Trunk1
    2, // Trunk2
    1, // Tree1
    2, // Tree2
    3, // Tree3
    1, // Field
    1, // Red1
    2, // BuildingGrey
    2, // BuildingBrown
    2, // BuildingRed
];

/// Exact O(1) stacking transition table `[current_state][placed_color] -> next_state | ILLEGAL`.
/// Buildings are strictly max height 2 (`Gr+R`, `Br+R`, `R+R`).
pub const PLACE_TRANSITION: [[u8; NUM_COLORS]; NUM_STACK_STATES] = {
    let x = ILLEGAL;
    [
        // [Blue, Grey, Brown, Green, Yellow, Red]
        [
            StackState::Water as u8,
            StackState::Mountain1 as u8,
            StackState::Trunk1 as u8,
            StackState::Tree1 as u8,
            StackState::Field as u8,
            StackState::Red1 as u8,
        ], // Empty
        [x, x, x, x, x, x],                                         // Water
        [x, StackState::Mountain2 as u8, x, x, x, StackState::BuildingGrey as u8], // Mountain1
        [x, StackState::Mountain3 as u8, x, x, x, x],               // Mountain2
        [x, x, x, x, x, x],                                         // Mountain3
        [x, x, StackState::Trunk2 as u8, StackState::Tree2 as u8, x, StackState::BuildingBrown as u8], // Trunk1
        [x, x, x, StackState::Tree3 as u8, x, x],                   // Trunk2
        [x, x, x, x, x, x],                                         // Tree1
        [x, x, x, x, x, x],                                         // Tree2
        [x, x, x, x, x, x],                                         // Tree3
        [x, x, x, x, x, x],                                         // Field
        [x, x, x, x, x, StackState::BuildingRed as u8],             // Red1
        [x, x, x, x, x, x],                                         // BuildingGrey
        [x, x, x, x, x, x],                                         // BuildingBrown
        [x, x, x, x, x, x],                                         // BuildingRed
    ]
};

const STATE_MASK_BITS: u8 = 0x0F;
const CUBE_BIT: u8 = 0x10;

/// Compact zero-allocation board representation.
/// Each cell packs `stack_state (bits 0..4) | (has_cube << 4)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Board {
    occupied_mask: u32,
    cube_mask: u32,
    cells: [u8; MAX_HEXES],
    empty_count: u8,
}

impl Board {
    #[inline]
    pub const fn new(side: BoardSide) -> Self {
        Self {
            occupied_mask: 0,
            cube_mask: 0,
            cells: [0u8; MAX_HEXES],
            empty_count: side.hex_count() as u8,
        }
    }

    #[inline]
    pub const fn state_raw(&self, hex: u8) -> u8 {
        self.cells[hex as usize] & STATE_MASK_BITS
    }

    #[inline]
    pub const fn state(&self, hex: u8) -> StackState {
        match StackState::from_u8(self.state_raw(hex)) {
            Some(s) => s,
            None => StackState::Empty,
        }
    }

    #[inline]
    pub const fn has_cube(&self, hex: u8) -> bool {
        (self.cells[hex as usize] & CUBE_BIT) != 0
    }

    #[inline]
    pub const fn occupied_mask(&self) -> u32 {
        self.occupied_mask
    }

    #[inline]
    pub const fn cube_mask(&self) -> u32 {
        self.cube_mask
    }

    #[inline]
    pub const fn empty_count(&self) -> u8 {
        self.empty_count
    }

    #[inline]
    pub const fn top_color(&self, hex: u8) -> Option<Color> {
        Color::from_index(TOP_COLOR[self.state_raw(hex) as usize])
    }

    #[inline]
    pub const fn can_place(&self, hex: u8, color: Color) -> bool {
        let cell = self.cells[hex as usize];
        if (cell & CUBE_BIT) != 0 {
            return false;
        }
        PLACE_TRANSITION[(cell & STATE_MASK_BITS) as usize][color as usize] != ILLEGAL
    }

    #[inline]
    pub fn place_token(&mut self, hex: u8, color: Color) -> bool {
        let idx = hex as usize;
        let cell = self.cells[idx];
        if (cell & CUBE_BIT) != 0 {
            return false;
        }
        let cur = cell & STATE_MASK_BITS;
        let next = PLACE_TRANSITION[cur as usize][color as usize];
        if next == ILLEGAL {
            return false;
        }
        self.cells[idx] = next;
        if cur == 0 {
            self.occupied_mask |= 1u32 << idx;
            self.empty_count -= 1;
        }
        true
    }

    #[inline]
    pub fn place_cube(&mut self, hex: u8) -> bool {
        let idx = hex as usize;
        let cell = self.cells[idx];
        if (cell & CUBE_BIT) != 0 || (cell & STATE_MASK_BITS) == 0 {
            return false;
        }
        self.cells[idx] = cell | CUBE_BIT;
        self.cube_mask |= 1u32 << idx;
        true
    }

    /// Sets a cell's stack state and cube flag directly (for fixtures/tests/replay loading).
    pub fn set_cell(&mut self, side: BoardSide, hex: u8, state: StackState, has_cube: bool) {
        debug_assert!((hex as usize) < side.hex_count());
        let idx = hex as usize;
        let bit = 1u32 << idx;
        let raw = state as u8;
        let was_occ = (self.occupied_mask & bit) != 0;
        let now_occ = raw != 0;

        self.cells[idx] = raw | if has_cube { CUBE_BIT } else { 0 };
        if now_occ {
            self.occupied_mask |= bit;
            if !was_occ {
                self.empty_count -= 1;
            }
        } else {
            self.occupied_mask &= !bit;
            if was_occ {
                self.empty_count += 1;
            }
        }
        if has_cube {
            self.cube_mask |= bit;
        } else {
            self.cube_mask &= !bit;
        }
    }

    /// Returns a bitmask of all active hexes where `color` can legally be placed right now.
    #[inline]
    pub fn legal_placement_mask(&self, side: BoardSide, color: Color) -> u32 {
        let active = side.active_mask();
        let empty = active & !self.occupied_mask;
        let mut mask = empty;
        let c = color as usize;
        let mut stackable = self.occupied_mask & !self.cube_mask;
        while stackable != 0 {
            let idx = stackable.trailing_zeros() as usize;
            stackable &= stackable - 1;
            let st = self.cells[idx] & STATE_MASK_BITS;
            if PLACE_TRANSITION[st as usize][c] != ILLEGAL {
                mask |= 1u32 << idx;
            }
        }
        mask
    }

    /// Total physical tokens on this board (used for conservation invariants).
    pub fn total_tokens(&self, side: BoardSide) -> u8 {
        let mut total = 0u8;
        let mut occ = self.occupied_mask & side.active_mask();
        while occ != 0 {
            let idx = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            total += STACK_HEIGHT[(self.cells[idx] & STATE_MASK_BITS) as usize];
        }
        total
    }
}
