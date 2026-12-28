use crate::geometry::{BoardSide, MAX_HEXES};

pub const NUM_COLORS: usize = 6;
pub const NUM_BASE_STACK_STATES: usize = 15;
pub const NUM_STACK_STATES: usize = 41;
pub const FIRST_SANCTUARY_DONE_STATE: u8 = 31;
pub const NUM_SANCTUARY_CARDS: usize = 10;
pub const FIRST_SANCTUARY_CARD_ID: u8 = 63;

pub const ILLEGAL: u8 = 255;
pub const NO_COLOR: u8 = 255;
pub const REACH_UNREACHABLE: u8 = 255;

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

/// Closed 41-state stack lattice covering all 15 base stacks (`0..=14`),
/// all 16 non-base unfinished Sanctuary prefixes (`15..=30`), and all 10
/// completed 4-high Sanctuary stacks (`31..=40`, matching card IDs `63..=72`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum StackState {
    Empty = 0,
    Water = 1,          // Bl
    Mountain1 = 2,      // Gr
    Mountain2 = 3,      // Gr+Gr
    Mountain3 = 4,      // Gr+Gr+Gr
    Trunk1 = 5,         // Br
    Trunk2 = 6,         // Br+Br
    Tree1 = 7,          // G
    Tree2 = 8,          // Br+G
    Tree3 = 9,          // Br+Br+G
    Field = 10,         // Y
    Red1 = 11,          // R
    BuildingGrey = 12,  // Gr+R
    BuildingBrown = 13, // Br+R
    BuildingRed = 14,   // R+R
    // Non-base unfinished Sanctuary prefixes (length 2, bottom -> top)
    Prefix11 = 15,      // Bl+Bl
    Prefix13 = 16,      // Bl+Br
    Prefix44 = 17,      // G+G
    Prefix51 = 18,      // Y+Bl
    Prefix53 = 19,      // Y+Br
    Prefix55 = 20,      // Y+Y
    // Non-base unfinished Sanctuary prefixes (length 3, bottom -> top)
    Prefix113 = 21,     // Bl+Bl+Br
    Prefix134 = 22,     // Bl+Br+G
    Prefix221 = 23,     // Gr+Gr+Bl
    Prefix223 = 24,     // Gr+Gr+Br
    Prefix336 = 25,     // Br+Br+R
    Prefix362 = 26,     // Br+R+Gr
    Prefix445 = 27,     // G+G+Y
    Prefix511 = 28,     // Y+Bl+Bl
    Prefix533 = 29,     // Y+Br+Br
    Prefix552 = 30,     // Y+Y+Gr
    // Completed 4-high Sanctuary stacks (`31 + (card_id - 63)`)
    Sanc63 = 31,        // Gr+Gr+Bl+Bl
    Sanc64 = 32,        // Y+Bl+Bl+Bl
    Sanc65 = 33,        // Gr+Gr+Br+G
    Sanc66 = 34,        // Br+Br+R+G
    Sanc67 = 35,        // Bl+Br+G+G
    Sanc68 = 36,        // Y+Br+Br+R
    Sanc69 = 37,        // Bl+Bl+Br+R
    Sanc70 = 38,        // Br+R+Gr+Gr
    Sanc71 = 39,        // Y+Y+Gr+Gr
    Sanc72 = 40,        // G+G+Y+Y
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
            15 => Some(StackState::Prefix11),
            16 => Some(StackState::Prefix13),
            17 => Some(StackState::Prefix44),
            18 => Some(StackState::Prefix51),
            19 => Some(StackState::Prefix53),
            20 => Some(StackState::Prefix55),
            21 => Some(StackState::Prefix113),
            22 => Some(StackState::Prefix134),
            23 => Some(StackState::Prefix221),
            24 => Some(StackState::Prefix223),
            25 => Some(StackState::Prefix336),
            26 => Some(StackState::Prefix362),
            27 => Some(StackState::Prefix445),
            28 => Some(StackState::Prefix511),
            29 => Some(StackState::Prefix533),
            30 => Some(StackState::Prefix552),
            31 => Some(StackState::Sanc63),
            32 => Some(StackState::Sanc64),
            33 => Some(StackState::Sanc65),
            34 => Some(StackState::Sanc66),
            35 => Some(StackState::Sanc67),
            36 => Some(StackState::Sanc68),
            37 => Some(StackState::Sanc69),
            38 => Some(StackState::Sanc70),
            39 => Some(StackState::Sanc71),
            40 => Some(StackState::Sanc72),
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
    pub const fn is_completed_sanctuary(self) -> bool {
        (self as u8) >= FIRST_SANCTUARY_DONE_STATE
    }

    #[inline]
    pub const fn completed_sanctuary_card_id(self) -> Option<u8> {
        let raw = self as u8;
        if raw >= FIRST_SANCTUARY_DONE_STATE {
            Some(FIRST_SANCTUARY_CARD_ID + (raw - FIRST_SANCTUARY_DONE_STATE))
        } else {
            None
        }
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
    NO_COLOR,            // 0 Empty
    Color::Blue as u8,   // 1 Water
    Color::Grey as u8,   // 2 Mountain1
    Color::Grey as u8,   // 3 Mountain2
    Color::Grey as u8,   // 4 Mountain3
    Color::Brown as u8,  // 5 Trunk1
    Color::Brown as u8,  // 6 Trunk2
    Color::Green as u8,  // 7 Tree1
    Color::Green as u8,  // 8 Tree2
    Color::Green as u8,  // 9 Tree3
    Color::Yellow as u8, // 10 Field
    Color::Red as u8,    // 11 Red1
    Color::Red as u8,    // 12 BuildingGrey
    Color::Red as u8,    // 13 BuildingBrown
    Color::Red as u8,    // 14 BuildingRed
    Color::Blue as u8,   // 15 Prefix11 (1,1)
    Color::Brown as u8,  // 16 Prefix13 (1,3)
    Color::Green as u8,  // 17 Prefix44 (4,4)
    Color::Blue as u8,   // 18 Prefix51 (5,1)
    Color::Brown as u8,  // 19 Prefix53 (5,3)
    Color::Yellow as u8, // 20 Prefix55 (5,5)
    Color::Brown as u8,  // 21 Prefix113 (1,1,3)
    Color::Green as u8,  // 22 Prefix134 (1,3,4)
    Color::Blue as u8,   // 23 Prefix221 (2,2,1)
    Color::Brown as u8,  // 24 Prefix223 (2,2,3)
    Color::Red as u8,    // 25 Prefix336 (3,3,6)
    Color::Grey as u8,   // 26 Prefix362 (3,6,2)
    Color::Yellow as u8, // 27 Prefix445 (4,4,5)
    Color::Blue as u8,   // 28 Prefix511 (5,1,1)
    Color::Brown as u8,  // 29 Prefix533 (5,3,3)
    Color::Grey as u8,   // 30 Prefix552 (5,5,2)
    Color::Blue as u8,   // 31 Sanc63 (2,2,1,1)
    Color::Blue as u8,   // 32 Sanc64 (5,1,1,1)
    Color::Green as u8,  // 33 Sanc65 (2,2,3,4)
    Color::Green as u8,  // 34 Sanc66 (3,3,6,4)
    Color::Green as u8,  // 35 Sanc67 (1,3,4,4)
    Color::Red as u8,    // 36 Sanc68 (5,3,3,6)
    Color::Red as u8,    // 37 Sanc69 (1,1,3,6)
    Color::Grey as u8,   // 38 Sanc70 (3,6,2,2)
    Color::Grey as u8,   // 39 Sanc71 (5,5,2,2)
    Color::Yellow as u8, // 40 Sanc72 (4,4,5,5)
];

pub const STACK_HEIGHT: [u8; NUM_STACK_STATES] = [
    0, // Empty
    1, 1, 2, 3, 1, 2, 1, 2, 3, 1, 1, 2, 2, 2, // base 1..=14
    2, 2, 2, 2, 2, 2, // len-2 prefixes 15..=20
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, // len-3 prefixes 21..=30
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, // completed sanctuaries 31..=40
];

/// Standard base stacking transition table `[current_state][placed_color] -> next_state | ILLEGAL`.
/// Non-base states (`15..=40`) return `ILLEGAL` here; active Sanctuary prefix extensions are
/// resolved via `SANCTUARY_STEPS`.
pub const PLACE_TRANSITION: [[u8; NUM_COLORS]; NUM_STACK_STATES] = {
    let x = ILLEGAL;
    let mut t = [[x; NUM_COLORS]; NUM_STACK_STATES];
    t[StackState::Empty as usize] = [
        StackState::Water as u8,
        StackState::Mountain1 as u8,
        StackState::Trunk1 as u8,
        StackState::Tree1 as u8,
        StackState::Field as u8,
        StackState::Red1 as u8,
    ];
    t[StackState::Mountain1 as usize][Color::Grey as usize] = StackState::Mountain2 as u8;
    t[StackState::Mountain1 as usize][Color::Red as usize] = StackState::BuildingGrey as u8;
    t[StackState::Mountain2 as usize][Color::Grey as usize] = StackState::Mountain3 as u8;
    t[StackState::Trunk1 as usize][Color::Brown as usize] = StackState::Trunk2 as u8;
    t[StackState::Trunk1 as usize][Color::Green as usize] = StackState::Tree2 as u8;
    t[StackState::Trunk1 as usize][Color::Red as usize] = StackState::BuildingBrown as u8;
    t[StackState::Trunk2 as usize][Color::Green as usize] = StackState::Tree3 as u8;
    t[StackState::Red1 as usize][Color::Red as usize] = StackState::BuildingRed as u8;
    t
};

/// Compile-time shortest-path token distance (`0..=3`, or `REACH_UNREACHABLE = 255`) between
/// base stack states `0..15`, derived directly from `PLACE_TRANSITION`.
pub const BASE_REACH_DIST: [[u8; NUM_BASE_STACK_STATES]; NUM_BASE_STACK_STATES] = {
    let mut dist = [[REACH_UNREACHABLE; NUM_BASE_STACK_STATES]; NUM_BASE_STACK_STATES];
    let mut from = 0usize;
    while from < NUM_BASE_STACK_STATES {
        dist[from][from] = 0;
        let mut iter = 0usize;
        while iter < 4 {
            let mut u = 0usize;
            while u < NUM_BASE_STACK_STATES {
                let du = dist[from][u];
                if du < REACH_UNREACHABLE {
                    let mut c = 0usize;
                    while c < NUM_COLORS {
                        let v = PLACE_TRANSITION[u][c];
                        if (v as usize) < NUM_BASE_STACK_STATES && du + 1 < dist[from][v as usize] {
                            dist[from][v as usize] = du + 1;
                        }
                        c += 1;
                    }
                }
                u += 1;
            }
            iter += 1;
        }
        from += 1;
    }
    dist
};

/// Compile-time 6-bit mask of legal next token color(s) strictly decreasing distance from `from`
/// to `to` in the base stack lattice `0..15`.
pub const BASE_NEXT_COLOR_MASK: [[u8; NUM_BASE_STACK_STATES]; NUM_BASE_STACK_STATES] = {
    let mut mask = [[0u8; NUM_BASE_STACK_STATES]; NUM_BASE_STACK_STATES];
    let mut from = 0usize;
    while from < NUM_BASE_STACK_STATES {
        let mut to = 0usize;
        while to < NUM_BASE_STACK_STATES {
            let d = BASE_REACH_DIST[from][to];
            if d > 0 && d < REACH_UNREACHABLE {
                let mut m = 0u8;
                let mut c = 0usize;
                while c < NUM_COLORS {
                    let nxt = PLACE_TRANSITION[from][c];
                    if (nxt as usize) < NUM_BASE_STACK_STATES
                        && BASE_REACH_DIST[nxt as usize][to] != REACH_UNREACHABLE
                        && BASE_REACH_DIST[nxt as usize][to] + 1 == d
                    {
                        m |= 1u8 << c;
                    }
                    c += 1;
                }
                mask[from][to] = m;
            }
            to += 1;
        }
        from += 1;
    }
    mask
};

/// Compile-time packed required color multiset (4 bits per color `c in 0..6`) along the unique
/// shortest path from `from` to `to` in the base stack tree `0..15` (`0` if `dist == 0` or unreachable).
pub const BASE_REQ_COLORS_PACKED: [[u32; NUM_BASE_STACK_STATES]; NUM_BASE_STACK_STATES] = {
    let mut req = [[0u32; NUM_BASE_STACK_STATES]; NUM_BASE_STACK_STATES];
    let mut from = 0usize;
    while from < NUM_BASE_STACK_STATES {
        let mut to = 0usize;
        while to < NUM_BASE_STACK_STATES {
            let d = BASE_REACH_DIST[from][to];
            if d > 0 && d < REACH_UNREACHABLE {
                let mut cur = from;
                let mut packed = 0u32;
                let mut rem = d;
                while rem > 0 {
                    let cmask = BASE_NEXT_COLOR_MASK[cur][to];
                    let c = cmask.trailing_zeros() as usize;
                    packed += 1u32 << (c * 4);
                    cur = PLACE_TRANSITION[cur][c] as usize;
                    rem -= 1;
                }
                req[from][to] = packed;
            }
            to += 1;
        }
        from += 1;
    }
    req
};

/// Computes `(min_dist, first_color_mask)` from `cur_state` to any target base stack state in
/// `target_mask`. Already-matched states return `(0, 0)` even if `has_any_cube` is true.
#[inline]
pub const fn step_reach(cur_state: u8, has_any_cube: bool, target_mask: u16) -> (u8, u8) {
    if (cur_state as usize) < NUM_BASE_STACK_STATES && (target_mask & (1u16 << cur_state)) != 0 {
        return (0, 0);
    }
    if has_any_cube || (cur_state as usize) >= NUM_BASE_STACK_STATES {
        return (REACH_UNREACHABLE, 0);
    }
    let cur = cur_state as usize;
    let mut min_dist = REACH_UNREACHABLE;
    let mut color_mask = 0u8;
    let mut m = target_mask;
    while m != 0 {
        let to = m.trailing_zeros() as usize;
        m &= m - 1;
        if to < NUM_BASE_STACK_STATES {
            let d = BASE_REACH_DIST[cur][to];
            if d < min_dist {
                min_dist = d;
                color_mask = BASE_NEXT_COLOR_MASK[cur][to];
            } else if d == min_dist && d < REACH_UNREACHABLE {
                color_mask |= BASE_NEXT_COLOR_MASK[cur][to];
            }
        }
    }
    (min_dist, color_mask)
}

/// Extended `step_reach` also returning `(packed_req_colors, is_empty_building_any)` for fast
/// hole-completability checks. When `is_empty_building_any` is true (`cur_state == Empty` and
/// `target_mask == BUILDING_STATE_MASK`), `packed_req_colors` is `0` and any of `{Gr+R, Br+R, R+R}`
/// satisfies this step.
#[inline]
pub const fn step_reach_with_req(
    cur_state: u8,
    has_any_cube: bool,
    target_mask: u16,
) -> (u8, u8, u32, bool) {
    if (cur_state as usize) < NUM_BASE_STACK_STATES && (target_mask & (1u16 << cur_state)) != 0 {
        return (0, 0, 0, false);
    }
    if has_any_cube || (cur_state as usize) >= NUM_BASE_STACK_STATES {
        return (REACH_UNREACHABLE, 0, 0, false);
    }
    if cur_state == 0 && target_mask == BUILDING_STATE_MASK {
        return (
            2,
            (1u8 << Color::Grey as u8) | (1u8 << Color::Brown as u8) | (1u8 << Color::Red as u8),
            0,
            true,
        );
    }
    let cur = cur_state as usize;
    let mut min_dist = REACH_UNREACHABLE;
    let mut color_mask = 0u8;
    let mut req_packed = 0u32;
    let mut m = target_mask;
    while m != 0 {
        let to = m.trailing_zeros() as usize;
        m &= m - 1;
        if to < NUM_BASE_STACK_STATES {
            let d = BASE_REACH_DIST[cur][to];
            if d < min_dist {
                min_dist = d;
                color_mask = BASE_NEXT_COLOR_MASK[cur][to];
                req_packed = BASE_REQ_COLORS_PACKED[cur][to];
            } else if d == min_dist && d < REACH_UNREACHABLE {
                color_mask |= BASE_NEXT_COLOR_MASK[cur][to];
            }
        }
    }
    (min_dist, color_mask, req_packed, false)
}

/// For each Sanctuary `s` (`0..10`, corresponding to card `63 + s`), its 3 stack-extension steps
/// `(from_state, color_idx, next_state)` advancing height 1->2, 2->3, and 3->4 (completed).
pub const SANCTUARY_STEPS: [[(u8, u8, u8); 3]; NUM_SANCTUARY_CARDS] = [
    // 63: [2, 2, 1, 1]
    [
        (StackState::Mountain1 as u8, Color::Grey as u8, StackState::Mountain2 as u8),
        (StackState::Mountain2 as u8, Color::Blue as u8, StackState::Prefix221 as u8),
        (StackState::Prefix221 as u8, Color::Blue as u8, StackState::Sanc63 as u8),
    ],
    // 64: [5, 1, 1, 1]
    [
        (StackState::Field as u8, Color::Blue as u8, StackState::Prefix51 as u8),
        (StackState::Prefix51 as u8, Color::Blue as u8, StackState::Prefix511 as u8),
        (StackState::Prefix511 as u8, Color::Blue as u8, StackState::Sanc64 as u8),
    ],
    // 65: [2, 2, 3, 4]
    [
        (StackState::Mountain1 as u8, Color::Grey as u8, StackState::Mountain2 as u8),
        (StackState::Mountain2 as u8, Color::Brown as u8, StackState::Prefix223 as u8),
        (StackState::Prefix223 as u8, Color::Green as u8, StackState::Sanc65 as u8),
    ],
    // 66: [3, 3, 6, 4]
    [
        (StackState::Trunk1 as u8, Color::Brown as u8, StackState::Trunk2 as u8),
        (StackState::Trunk2 as u8, Color::Red as u8, StackState::Prefix336 as u8),
        (StackState::Prefix336 as u8, Color::Green as u8, StackState::Sanc66 as u8),
    ],
    // 67: [1, 3, 4, 4]
    [
        (StackState::Water as u8, Color::Brown as u8, StackState::Prefix13 as u8),
        (StackState::Prefix13 as u8, Color::Green as u8, StackState::Prefix134 as u8),
        (StackState::Prefix134 as u8, Color::Green as u8, StackState::Sanc67 as u8),
    ],
    // 68: [5, 3, 3, 6]
    [
        (StackState::Field as u8, Color::Brown as u8, StackState::Prefix53 as u8),
        (StackState::Prefix53 as u8, Color::Brown as u8, StackState::Prefix533 as u8),
        (StackState::Prefix533 as u8, Color::Red as u8, StackState::Sanc68 as u8),
    ],
    // 69: [1, 1, 3, 6]
    [
        (StackState::Water as u8, Color::Blue as u8, StackState::Prefix11 as u8),
        (StackState::Prefix11 as u8, Color::Brown as u8, StackState::Prefix113 as u8),
        (StackState::Prefix113 as u8, Color::Red as u8, StackState::Sanc69 as u8),
    ],
    // 70: [3, 6, 2, 2]
    [
        (StackState::Trunk1 as u8, Color::Red as u8, StackState::BuildingBrown as u8),
        (StackState::BuildingBrown as u8, Color::Grey as u8, StackState::Prefix362 as u8),
        (StackState::Prefix362 as u8, Color::Grey as u8, StackState::Sanc70 as u8),
    ],
    // 71: [5, 5, 2, 2]
    [
        (StackState::Field as u8, Color::Yellow as u8, StackState::Prefix55 as u8),
        (StackState::Prefix55 as u8, Color::Grey as u8, StackState::Prefix552 as u8),
        (StackState::Prefix552 as u8, Color::Grey as u8, StackState::Sanc71 as u8),
    ],
    // 72: [4, 4, 5, 5]
    [
        (StackState::Tree1 as u8, Color::Green as u8, StackState::Prefix44 as u8),
        (StackState::Prefix44 as u8, Color::Yellow as u8, StackState::Prefix445 as u8),
        (StackState::Prefix445 as u8, Color::Yellow as u8, StackState::Sanc72 as u8),
    ],
];

/// For each non-base Sanctuary prefix state (`15..=30`), the 10-bit mask `1 << (card_id - 63)`
/// of the Sanctuary that owns it; `0` for base states (`0..=14`) and completed states (`31..=40`).
pub const PREFIX_OWNER_SANCTUARY_BIT: [u16; NUM_STACK_STATES] = {
    let mut table = [0u16; NUM_STACK_STATES];
    table[StackState::Prefix221 as usize] = 1u16 << 0; // S63
    table[StackState::Prefix51 as usize] = 1u16 << 1; // S64
    table[StackState::Prefix511 as usize] = 1u16 << 1;
    table[StackState::Prefix223 as usize] = 1u16 << 2; // S65
    table[StackState::Prefix336 as usize] = 1u16 << 3; // S66
    table[StackState::Prefix13 as usize] = 1u16 << 4; // S67
    table[StackState::Prefix134 as usize] = 1u16 << 4;
    table[StackState::Prefix53 as usize] = 1u16 << 5; // S68
    table[StackState::Prefix533 as usize] = 1u16 << 5;
    table[StackState::Prefix11 as usize] = 1u16 << 6; // S69
    table[StackState::Prefix113 as usize] = 1u16 << 6;
    table[StackState::Prefix362 as usize] = 1u16 << 7; // S70
    table[StackState::Prefix55 as usize] = 1u16 << 8; // S71
    table[StackState::Prefix552 as usize] = 1u16 << 8;
    table[StackState::Prefix44 as usize] = 1u16 << 9; // S72
    table[StackState::Prefix445 as usize] = 1u16 << 9;
    table
};

/// Resolves `(cur_state, color)` under standard stacking plus any held unbuilt Sanctuaries
/// (`held_sanctuary_mask` has bit `s` set when card `63 + s` is in hand).
#[inline]
pub const fn next_stack_state(cur_state: u8, color: Color, held_sanctuary_mask: u16) -> u8 {
    let base = PLACE_TRANSITION[cur_state as usize][color as usize];
    if base != ILLEGAL {
        return base;
    }
    let mut m = held_sanctuary_mask;
    let c = color as u8;
    while m != 0 {
        let s = m.trailing_zeros() as usize;
        m &= m - 1;
        let steps = SANCTUARY_STEPS[s];
        if steps[0].0 == cur_state && steps[0].1 == c {
            return steps[0].2;
        }
        if steps[1].0 == cur_state && steps[1].1 == c {
            return steps[1].2;
        }
        if steps[2].0 == cur_state && steps[2].1 == c {
            return steps[2].2;
        }
    }
    ILLEGAL
}

pub const STATE_MASK_BITS: u8 = 0x3F;
pub const ANIMAL_CUBE_BIT: u8 = 0x40;
pub const WHISPER_CUBE_BIT: u8 = 0x80;
pub const ANY_CUBE_BITS: u8 = ANIMAL_CUBE_BIT | WHISPER_CUBE_BIT;

/// Compact 44-byte zero-allocation board representation.
/// Each cell packs `stack_state (bits 0..6) | (animal_cube << 6) | (whisper_cube << 7)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Board {
    occupied_mask: u32,
    animal_cube_mask: u32,
    whisper_cube_mask: u32,
    sanctuary_done_mask: u32,
    cells: [u8; MAX_HEXES],
    empty_count: u8,
}

impl Board {
    #[inline]
    pub const fn new(side: BoardSide) -> Self {
        Self {
            occupied_mask: 0,
            animal_cube_mask: 0,
            whisper_cube_mask: 0,
            sanctuary_done_mask: 0,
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
    pub const fn has_animal_cube(&self, hex: u8) -> bool {
        (self.cells[hex as usize] & ANIMAL_CUBE_BIT) != 0
    }

    #[inline]
    pub const fn has_whisper_cube(&self, hex: u8) -> bool {
        (self.cells[hex as usize] & WHISPER_CUBE_BIT) != 0
    }

    #[inline]
    pub const fn has_any_cube(&self, hex: u8) -> bool {
        (self.cells[hex as usize] & ANY_CUBE_BITS) != 0
    }

    /// Backwards-compatible alias for `has_animal_cube`.
    #[inline]
    pub const fn has_cube(&self, hex: u8) -> bool {
        self.has_animal_cube(hex)
    }

    #[inline]
    pub const fn occupied_mask(&self) -> u32 {
        self.occupied_mask
    }

    #[inline]
    pub const fn animal_cube_mask(&self) -> u32 {
        self.animal_cube_mask
    }

    #[inline]
    pub const fn whisper_cube_mask(&self) -> u32 {
        self.whisper_cube_mask
    }

    #[inline]
    pub const fn any_cube_mask(&self) -> u32 {
        self.animal_cube_mask | self.whisper_cube_mask
    }

    /// Backwards-compatible alias for `animal_cube_mask`.
    #[inline]
    pub const fn cube_mask(&self) -> u32 {
        self.animal_cube_mask
    }

    #[inline]
    pub const fn sanctuary_done_mask(&self) -> u32 {
        self.sanctuary_done_mask
    }

    #[inline]
    pub const fn empty_count(&self) -> u8 {
        self.empty_count
    }

    #[inline]
    pub const fn top_color(&self, hex: u8) -> Option<Color> {
        Color::from_index(TOP_COLOR[self.state_raw(hex) as usize])
    }

    /// 10-bit mask of Sanctuaries that already have an in-progress non-base prefix stack on this board.
    /// Once started on a hex, a Sanctuary cannot be started a second time on another hex.
    #[inline]
    pub const fn started_sanctuary_mask(&self) -> u16 {
        let mut started = 0u16;
        let mut occ = self.occupied_mask & !self.sanctuary_done_mask;
        while occ != 0 {
            let idx = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            let st = (self.cells[idx] & STATE_MASK_BITS) as usize;
            started |= PREFIX_OWNER_SANCTUARY_BIT[st];
        }
        started
    }

    #[inline]
    pub const fn can_place_with_sanctuaries(
        &self,
        hex: u8,
        color: Color,
        held_sanctuary_mask: u16,
    ) -> bool {
        let cell = self.cells[hex as usize];
        if (cell & ANY_CUBE_BITS) != 0 {
            return false;
        }
        let cur = cell & STATE_MASK_BITS;
        if cur >= FIRST_SANCTUARY_DONE_STATE {
            return false;
        }
        let eff_held = if held_sanctuary_mask != 0 && (cur as usize) < NUM_BASE_STACK_STATES {
            held_sanctuary_mask & !self.started_sanctuary_mask()
        } else {
            held_sanctuary_mask
        };
        next_stack_state(cur, color, eff_held) != ILLEGAL
    }

    #[inline]
    pub const fn can_place(&self, hex: u8, color: Color) -> bool {
        self.can_place_with_sanctuaries(hex, color, 0)
    }

    /// Places `color` on `hex` allowing active Sanctuary prefix extensions.
    /// Returns `Some(completed_sanctuary_card_id)` if the placement succeeded (`None` inside
    /// `Some` when no Sanctuary completed, or `Some(63..=72)` when a Sanctuary completed);
    /// returns `None` if the placement is illegal.
    #[inline]
    pub fn place_token_with_sanctuaries(
        &mut self,
        hex: u8,
        color: Color,
        held_sanctuary_mask: u16,
    ) -> Option<Option<u8>> {
        let idx = hex as usize;
        let cell = self.cells[idx];
        if (cell & ANY_CUBE_BITS) != 0 {
            return None;
        }
        let cur = cell & STATE_MASK_BITS;
        if cur >= FIRST_SANCTUARY_DONE_STATE {
            return None;
        }
        let eff_held = if held_sanctuary_mask != 0 && (cur as usize) < NUM_BASE_STACK_STATES {
            held_sanctuary_mask & !self.started_sanctuary_mask()
        } else {
            held_sanctuary_mask
        };
        let next = next_stack_state(cur, color, eff_held);
        if next == ILLEGAL {
            return None;
        }
        self.cells[idx] = next;
        let bit = 1u32 << idx;
        if cur == 0 {
            self.occupied_mask |= bit;
            self.empty_count -= 1;
        }
        if next >= FIRST_SANCTUARY_DONE_STATE {
            self.sanctuary_done_mask |= bit;
            Some(Some(FIRST_SANCTUARY_CARD_ID + (next - FIRST_SANCTUARY_DONE_STATE)))
        } else {
            Some(None)
        }
    }

    #[inline]
    pub fn place_token(&mut self, hex: u8, color: Color) -> bool {
        self.place_token_with_sanctuaries(hex, color, 0).is_some()
    }

    #[inline]
    pub fn place_cube(&mut self, hex: u8) -> bool {
        let idx = hex as usize;
        let cell = self.cells[idx];
        let st = cell & STATE_MASK_BITS;
        if (cell & ANIMAL_CUBE_BIT) != 0 || st == 0 || st >= FIRST_SANCTUARY_DONE_STATE {
            return false;
        }
        self.cells[idx] = cell | ANIMAL_CUBE_BIT;
        self.animal_cube_mask |= 1u32 << idx;
        true
    }

    #[inline]
    pub fn place_whisper_cube(&mut self, hex: u8) -> bool {
        let idx = hex as usize;
        let cell = self.cells[idx];
        let st = cell & STATE_MASK_BITS;
        if (cell & WHISPER_CUBE_BIT) != 0 || st == 0 || st >= FIRST_SANCTUARY_DONE_STATE {
            return false;
        }
        self.cells[idx] = cell | WHISPER_CUBE_BIT;
        self.whisper_cube_mask |= 1u32 << idx;
        true
    }

    /// Sets a cell's stack state and cube flags directly (for fixtures/tests/replay loading).
    pub fn set_cell_full(
        &mut self,
        side: BoardSide,
        hex: u8,
        state: StackState,
        has_animal_cube: bool,
        has_whisper_cube: bool,
    ) {
        debug_assert!((hex as usize) < side.hex_count());
        let idx = hex as usize;
        let bit = 1u32 << idx;
        let raw = state as u8;
        let was_occ = (self.occupied_mask & bit) != 0;
        let now_occ = raw != 0;

        self.cells[idx] = raw
            | if has_animal_cube { ANIMAL_CUBE_BIT } else { 0 }
            | if has_whisper_cube { WHISPER_CUBE_BIT } else { 0 };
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
        if has_animal_cube {
            self.animal_cube_mask |= bit;
        } else {
            self.animal_cube_mask &= !bit;
        }
        if has_whisper_cube {
            self.whisper_cube_mask |= bit;
        } else {
            self.whisper_cube_mask &= !bit;
        }
        if raw >= FIRST_SANCTUARY_DONE_STATE {
            self.sanctuary_done_mask |= bit;
        } else {
            self.sanctuary_done_mask &= !bit;
        }
    }

    /// Sets a cell's stack state and Animal/Spirit cube flag (clears any Whisper cube).
    pub fn set_cell(&mut self, side: BoardSide, hex: u8, state: StackState, has_cube: bool) {
        self.set_cell_full(side, hex, state, has_cube, false);
    }

    /// Returns a bitmask of all active hexes where `color` can legally be placed right now,
    /// accounting for any held unbuilt Sanctuaries (`held_sanctuary_mask`).
    #[inline]
    pub fn legal_placement_mask_with_sanctuaries(
        &self,
        side: BoardSide,
        color: Color,
        held_sanctuary_mask: u16,
    ) -> u32 {
        let active = side.active_mask();
        let empty = active & !self.occupied_mask;
        let mut mask = empty;
        let started_sanc = if held_sanctuary_mask != 0 {
            self.started_sanctuary_mask()
        } else {
            0
        };
        let mut stackable = self.occupied_mask & !self.any_cube_mask() & !self.sanctuary_done_mask;
        while stackable != 0 {
            let idx = stackable.trailing_zeros() as usize;
            stackable &= stackable - 1;
            let st = self.cells[idx] & STATE_MASK_BITS;
            let eff_held = if (st as usize) < NUM_BASE_STACK_STATES {
                held_sanctuary_mask & !started_sanc
            } else {
                held_sanctuary_mask
            };
            if next_stack_state(st, color, eff_held) != ILLEGAL {
                mask |= 1u32 << idx;
            }
        }
        mask
    }

    /// Returns a bitmask of all active hexes where `color` can legally be placed under base rules.
    #[inline]
    pub fn legal_placement_mask(&self, side: BoardSide, color: Color) -> u32 {
        self.legal_placement_mask_with_sanctuaries(side, color, 0)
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
