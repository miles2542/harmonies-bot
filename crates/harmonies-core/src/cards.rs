use crate::board::{Board, StackState, BUILDING_STATE_MASK, NUM_BASE_STACK_STATES};
use crate::card_tables::{
    NUM_PATTERN_CARDS, PLACEMENTS_SIDE_A, PLACEMENTS_SIDE_B, PLACEMENTS_SIDE_C,
    PLACEMENTS_SIDE_D, PLACEMENT_OFFSETS_SIDE_A, PLACEMENT_OFFSETS_SIDE_B,
    PLACEMENT_OFFSETS_SIDE_C, PLACEMENT_OFFSETS_SIDE_D,
};
use crate::geometry::{BoardSide, MAX_HEXES, NO_HEX};

pub const NUM_CARDS: usize = 72;
pub const NUM_ANIMAL_CARDS: usize = 32;
pub const NUM_SPIRIT_CARDS: usize = 10;
pub const NUM_PULSE_CARDS: usize = 10;
pub const NUM_WHISPER_CARDS: usize = 10;
pub const NUM_SANCTUARY_CARDS: usize = 10;
pub const MAX_PATTERN_LEN: usize = 4;
pub const MAX_POINTS_LEN: usize = 5;

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CardKind {
    Animal = 0,
    Spirit = 1,
    Pulse = 2,
    Whisper = 3,
    Sanctuary = 4,
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct ActiveCard {
    pub card_id: u8,
    pub remaining_cubes: u8,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PatternStep {
    /// Raw color codes from cards_database.json (top-to-bottom, zero-padded).
    pub colors: [u8; 4],
    pub color_len: u8,
    pub position: u8,
    pub allow_cube: bool,
    pub state_mask: u16,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CardDef {
    pub type_arg: u8,
    pub card_type: u8,
    pub kind: CardKind,
    pub is_spirit: bool,
    pub is_whisper: bool,
    pub is_sanctuary: bool,
    pub spirit_is_group: bool,
    /// Bitmask of habitat/sanctuary colors (bit `bga_color - 1`).
    pub colors_mask: u8,
    /// Raw BGA color codes (`1..=6`, zero-padded).
    pub colors: [u8; 2],
    pub colors_len: u8,
    /// Point locations ascending, matching cards_database.json (`point_len = 0` for Sanctuaries).
    pub point_locations: [u8; MAX_POINTS_LEN],
    pub point_len: u8,
    pub pattern: [PatternStep; MAX_PATTERN_LEN],
    pub pattern_len: u8,
    pub cube_step_idx: u8,
    pub cube_state_mask: u16,
    pub other_state_masks: [u16; 3],
    pub other_len: u8,
    /// True if any pattern step matches a transient state that accepts further base stacking.
    pub has_transient_state: bool,
    /// 5-bit mask of transient stack states required by this card's pattern:
    /// bit 0 = Mountain1, bit 1 = Mountain2, bit 2 = Trunk1, bit 3 = Trunk2, bit 4 = Red1.
    pub transient_states_mask: u8,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PatternPlacement {
    pub cube_hex: u8,
    pub len: u8,
    pub reqs: [(u8, u16); MAX_PATTERN_LEN],
}

pub const EMPTY_STEP: PatternStep = PatternStep {
    colors: [0, 0, 0, 0],
    color_len: 0,
    position: 0,
    allow_cube: false,
    state_mask: 0,
};

const fn mask_for(colors: [u8; 4], len: u8) -> u16 {
    match (len, colors[0], colors[1], colors[2]) {
        (1, 1, _, _) => 1u16 << StackState::Water as u8,
        (1, 2, _, _) => 1u16 << StackState::Mountain1 as u8,
        (2, 2, 2, _) => 1u16 << StackState::Mountain2 as u8,
        (3, 2, 2, 2) => 1u16 << StackState::Mountain3 as u8,
        (1, 3, _, _) => 1u16 << StackState::Trunk1 as u8,
        (2, 3, 3, _) => 1u16 << StackState::Trunk2 as u8,
        (1, 4, _, _) => 1u16 << StackState::Tree1 as u8,
        (2, 4, 3, _) => 1u16 << StackState::Tree2 as u8,
        (3, 4, 3, 3) => 1u16 << StackState::Tree3 as u8,
        (1, 5, _, _) => 1u16 << StackState::Field as u8,
        (1, 6, _, _) => 1u16 << StackState::Red1 as u8,
        (2, 6, 7, _) => BUILDING_STATE_MASK,
        (4, _, _, _) => 0,
        _ => panic!("unsupported pattern colors"),
    }
}

const fn make_step(colors: [u8; 4], color_len: u8, position: u8, allow_cube: bool) -> PatternStep {
    PatternStep {
        colors,
        color_len,
        position,
        allow_cube,
        state_mask: mask_for(colors, color_len),
    }
}

#[allow(clippy::too_many_arguments)]
const fn make_card(
    type_arg: u8,
    card_type: u8,
    kind: CardKind,
    spirit_is_group: bool,
    colors: [u8; 2],
    colors_len: u8,
    point_locations: [u8; MAX_POINTS_LEN],
    point_len: u8,
    pattern: [PatternStep; MAX_PATTERN_LEN],
    pattern_len: u8,
) -> CardDef {
    let mut colors_mask = 0u8;
    let mut ci = 0usize;
    while ci < colors_len as usize {
        let c = colors[ci];
        if c >= 1 && c <= 6 {
            colors_mask |= 1u8 << (c - 1);
        }
        ci += 1;
    }
    let mut cube_step_idx = 0u8;
    let mut cube_state_mask = 0u16;
    let mut other_state_masks = [0u16; 3];
    let mut other_len = 0u8;
    let mut transient_states_mask = 0u8;
    let mut i = 0usize;
    while i < pattern_len as usize {
        let st = pattern[i];
        if (st.state_mask & (1u16 << StackState::Mountain1 as u8)) != 0 {
            transient_states_mask |= 1u8 << 0;
        }
        if (st.state_mask & (1u16 << StackState::Mountain2 as u8)) != 0 {
            transient_states_mask |= 1u8 << 1;
        }
        if (st.state_mask & (1u16 << StackState::Trunk1 as u8)) != 0 {
            transient_states_mask |= 1u8 << 2;
        }
        if (st.state_mask & (1u16 << StackState::Trunk2 as u8)) != 0 {
            transient_states_mask |= 1u8 << 3;
        }
        if (st.state_mask & (1u16 << StackState::Red1 as u8)) != 0 {
            transient_states_mask |= 1u8 << 4;
        }
        if st.allow_cube {
            cube_step_idx = i as u8;
            cube_state_mask = st.state_mask;
        } else {
            other_state_masks[other_len as usize] = st.state_mask;
            other_len += 1;
        }
        i += 1;
    }
    let has_transient_state = transient_states_mask != 0;
    CardDef {
        type_arg,
        card_type,
        kind,
        is_spirit: matches!(kind, CardKind::Spirit),
        is_whisper: matches!(kind, CardKind::Whisper),
        is_sanctuary: matches!(kind, CardKind::Sanctuary),
        spirit_is_group,
        colors_mask,
        colors,
        colors_len,
        point_locations,
        point_len,
        pattern,
        pattern_len,
        cube_step_idx,
        cube_state_mask,
        other_state_masks,
        other_len,
        has_transient_state,
        transient_states_mask,
    }
}

pub const CARDS: [CardDef; NUM_CARDS] = [
    make_card(1, 1, CardKind::Animal, false, [1, 0], 1, [4, 9, 15, 0, 0], 3, [
        make_step([4, 3, 3, 0], 3, 0, false),
        make_step([1, 0, 0, 0], 1, 3, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(2, 1, CardKind::Animal, false, [1, 0], 1, [4, 10, 16, 0, 0], 3, [
        make_step([2, 0, 0, 0], 1, 0, false),
        make_step([2, 0, 0, 0], 1, 4, false),
        make_step([1, 0, 0, 0], 1, 2, true),
        EMPTY_STEP,
    ], 3),
    make_card(3, 1, CardKind::Animal, false, [1, 0], 1, [3, 6, 10, 16, 0], 4, [
        make_step([2, 2, 2, 0], 3, 0, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(4, 1, CardKind::Animal, false, [1, 0], 1, [5, 10, 16, 0, 0], 3, [
        make_step([4, 0, 0, 0], 1, 0, false),
        make_step([4, 0, 0, 0], 1, 3, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(5, 1, CardKind::Animal, false, [1, 0], 1, [2, 4, 6, 10, 15], 5, [
        make_step([4, 0, 0, 0], 1, 0, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(6, 1, CardKind::Animal, false, [1, 0], 1, [2, 4, 8, 13, 0], 4, [
        make_step([6, 7, 0, 0], 2, 0, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(7, 1, CardKind::Animal, false, [1, 0], 1, [4, 10, 16, 0, 0], 3, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        make_step([5, 0, 0, 0], 1, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(8, 1, CardKind::Animal, false, [6, 0], 1, [5, 10, 16, 0, 0], 3, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([5, 0, 0, 0], 1, 3, false),
        make_step([6, 7, 0, 0], 2, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(9, 1, CardKind::Animal, false, [6, 0], 1, [5, 10, 17, 0, 0], 3, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([6, 7, 0, 0], 2, 2, true),
        make_step([5, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(10, 1, CardKind::Animal, false, [6, 0], 1, [5, 10, 17, 0, 0], 3, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([6, 7, 0, 0], 2, 2, true),
        make_step([1, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(11, 1, CardKind::Animal, false, [6, 0], 1, [4, 9, 15, 0, 0], 3, [
        make_step([4, 3, 3, 0], 3, 0, false),
        make_step([6, 7, 0, 0], 2, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(12, 1, CardKind::Animal, false, [6, 0], 1, [5, 12, 0, 0, 0], 2, [
        make_step([4, 3, 0, 0], 2, 0, false),
        make_step([6, 7, 0, 0], 2, 3, true),
        make_step([4, 3, 0, 0], 2, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(13, 1, CardKind::Animal, false, [4, 0], 1, [8, 18, 0, 0, 0], 2, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([4, 3, 0, 0], 2, 2, true),
        make_step([5, 0, 0, 0], 1, 4, false),
        make_step([5, 0, 0, 0], 1, 2, false),
    ], 4),
    make_card(14, 1, CardKind::Animal, false, [4, 0], 1, [5, 11, 0, 0, 0], 2, [
        make_step([2, 2, 0, 0], 2, 0, false),
        make_step([4, 0, 0, 0], 1, 3, true),
        make_step([2, 2, 0, 0], 2, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(15, 1, CardKind::Animal, false, [4, 0], 1, [5, 10, 17, 0, 0], 3, [
        make_step([6, 7, 0, 0], 2, 0, false),
        make_step([4, 0, 0, 0], 1, 3, false),
        make_step([4, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(16, 1, CardKind::Animal, false, [4, 0], 1, [4, 9, 14, 0, 0], 3, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([4, 3, 0, 0], 2, 3, true),
        make_step([1, 0, 0, 0], 1, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(17, 1, CardKind::Animal, false, [4, 0], 1, [4, 8, 13, 0, 0], 3, [
        make_step([6, 7, 0, 0], 2, 0, false),
        make_step([4, 3, 0, 0], 2, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(18, 1, CardKind::Animal, false, [4, 0], 1, [3, 6, 10, 15, 0], 4, [
        make_step([4, 0, 0, 0], 1, 0, false),
        make_step([4, 3, 0, 0], 2, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(19, 1, CardKind::Animal, false, [4, 0], 1, [4, 10, 16, 0, 0], 3, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([4, 3, 3, 0], 3, 3, true),
        make_step([5, 0, 0, 0], 1, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(20, 1, CardKind::Animal, false, [4, 0], 1, [5, 11, 18, 0, 0], 3, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([4, 3, 3, 0], 3, 2, true),
        make_step([1, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(21, 1, CardKind::Animal, false, [2, 0], 1, [4, 10, 16, 0, 0], 3, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([2, 0, 0, 0], 1, 2, true),
        make_step([1, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(22, 1, CardKind::Animal, false, [2, 0], 1, [3, 6, 10, 15, 0], 4, [
        make_step([4, 3, 3, 0], 3, 0, false),
        make_step([2, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(23, 1, CardKind::Animal, false, [2, 0], 1, [4, 9, 16, 0, 0], 3, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([2, 0, 0, 0], 1, 3, false),
        make_step([2, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(24, 1, CardKind::Animal, false, [2, 0], 1, [5, 11, 0, 0, 0], 2, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([2, 2, 0, 0], 2, 3, true),
        make_step([1, 0, 0, 0], 1, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(25, 1, CardKind::Animal, false, [2, 0], 1, [5, 11, 0, 0, 0], 2, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([2, 2, 2, 0], 3, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(26, 1, CardKind::Animal, false, [2, 0], 1, [2, 5, 9, 14, 0], 4, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([2, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(27, 1, CardKind::Animal, false, [5, 0], 1, [4, 9, 0, 0, 0], 2, [
        make_step([6, 7, 0, 0], 2, 0, false),
        make_step([5, 0, 0, 0], 1, 2, true),
        make_step([6, 7, 0, 0], 2, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(28, 1, CardKind::Animal, false, [5, 0], 1, [5, 12, 0, 0, 0], 2, [
        make_step([2, 2, 0, 0], 2, 0, false),
        make_step([5, 0, 0, 0], 1, 3, false),
        make_step([5, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(29, 1, CardKind::Animal, false, [5, 0], 1, [5, 10, 17, 0, 0], 3, [
        make_step([4, 3, 0, 0], 2, 0, false),
        make_step([5, 0, 0, 0], 1, 2, true),
        make_step([4, 3, 0, 0], 2, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(30, 1, CardKind::Animal, false, [5, 0], 1, [6, 12, 0, 0, 0], 2, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([5, 0, 0, 0], 1, 2, true),
        make_step([1, 0, 0, 0], 1, 4, false),
        make_step([1, 0, 0, 0], 1, 2, false),
    ], 4),
    make_card(31, 1, CardKind::Animal, false, [5, 0], 1, [2, 5, 8, 12, 17], 5, [
        make_step([4, 0, 0, 0], 1, 0, false),
        make_step([5, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(32, 1, CardKind::Animal, false, [5, 0], 1, [5, 11, 0, 0, 0], 2, [
        make_step([4, 3, 0, 0], 2, 0, false),
        make_step([4, 3, 0, 0], 2, 3, false),
        make_step([5, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(33, 1, CardKind::Spirit, true, [5, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([4, 3, 0, 0], 2, 0, false),
        make_step([5, 0, 0, 0], 1, 3, true),
        make_step([5, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(34, 1, CardKind::Spirit, true, [5, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([1, 0, 0, 0], 1, 2, false),
        make_step([1, 0, 0, 0], 1, 4, false),
        make_step([5, 0, 0, 0], 1, 2, true),
    ], 4),
    make_card(35, 1, CardKind::Spirit, false, [4, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([4, 3, 3, 0], 3, 0, false),
        make_step([4, 3, 0, 0], 2, 3, true),
        make_step([4, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(36, 1, CardKind::Spirit, false, [6, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([4, 0, 0, 0], 1, 0, false),
        make_step([4, 3, 3, 0], 3, 3, true),
        make_step([4, 0, 0, 0], 1, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(37, 1, CardKind::Spirit, true, [6, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([6, 7, 0, 0], 2, 0, false),
        make_step([4, 0, 0, 0], 1, 3, false),
        make_step([6, 7, 0, 0], 2, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(38, 1, CardKind::Spirit, true, [2, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([6, 7, 0, 0], 2, 3, false),
        make_step([6, 7, 0, 0], 2, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(39, 1, CardKind::Spirit, false, [2, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([2, 2, 0, 0], 2, 0, false),
        make_step([2, 2, 2, 0], 3, 3, true),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(40, 1, CardKind::Spirit, false, [1, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([2, 0, 0, 0], 1, 0, false),
        make_step([2, 2, 0, 0], 2, 2, true),
        make_step([2, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(41, 1, CardKind::Spirit, true, [1, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([4, 3, 0, 0], 2, 0, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        make_step([4, 3, 0, 0], 2, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(42, 1, CardKind::Spirit, false, [1, 0], 1, [0, 0, 0, 0, 0], 1, [
        make_step([2, 2, 0, 0], 2, 0, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        make_step([1, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(43, 2, CardKind::Pulse, false, [1, 0], 1, [6, 13, 0, 0, 0], 2, [
        make_step([5, 0, 0, 0], 1, 0, false),
        make_step([4, 3, 3, 0], 3, 2, false),
        make_step([1, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(44, 2, CardKind::Pulse, false, [1, 0], 1, [7, 16, 0, 0, 0], 2, [
        make_step([2, 2, 0, 0], 2, 0, false),
        make_step([4, 3, 0, 0], 2, 2, false),
        make_step([1, 0, 0, 0], 1, 4, true),
        EMPTY_STEP,
    ], 3),
    make_card(45, 2, CardKind::Pulse, false, [6, 0], 1, [4, 10, 17, 0, 0], 3, [
        make_step([4, 0, 0, 0], 1, 0, false),
        make_step([6, 7, 0, 0], 2, 3, true),
        make_step([2, 0, 0, 0], 1, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(46, 2, CardKind::Pulse, false, [6, 0], 1, [5, 11, 0, 0, 0], 2, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([5, 0, 0, 0], 1, 2, false),
        make_step([6, 7, 0, 0], 2, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(47, 2, CardKind::Pulse, false, [4, 0], 1, [3, 10, 16, 0, 0], 3, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([2, 0, 0, 0], 1, 2, false),
        make_step([4, 0, 0, 0], 1, 3, true),
        EMPTY_STEP,
    ], 3),
    make_card(48, 2, CardKind::Pulse, false, [4, 0], 1, [4, 8, 15, 0, 0], 3, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([4, 0, 0, 0], 1, 2, true),
        make_step([5, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(49, 2, CardKind::Pulse, false, [2, 0], 1, [4, 9, 16, 0, 0], 3, [
        make_step([6, 7, 0, 0], 2, 0, false),
        make_step([2, 0, 0, 0], 1, 2, true),
        make_step([5, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(50, 2, CardKind::Pulse, false, [2, 0], 1, [7, 16, 0, 0, 0], 2, [
        make_step([1, 0, 0, 0], 1, 0, false),
        make_step([2, 2, 0, 0], 2, 3, true),
        make_step([5, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(51, 2, CardKind::Pulse, false, [5, 0], 1, [5, 13, 0, 0, 0], 2, [
        make_step([4, 3, 3, 0], 3, 0, false),
        make_step([5, 0, 0, 0], 1, 3, true),
        make_step([2, 0, 0, 0], 1, 5, false),
        EMPTY_STEP,
    ], 3),
    make_card(52, 2, CardKind::Pulse, false, [5, 0], 1, [5, 12, 0, 0, 0], 2, [
        make_step([6, 7, 0, 0], 2, 0, false),
        make_step([5, 0, 0, 0], 1, 3, true),
        make_step([2, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
    ], 3),
    make_card(53, 3, CardKind::Whisper, false, [5, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([5, 0, 0, 0], 1, 0, true),
        make_step([6, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(54, 3, CardKind::Whisper, false, [6, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([6, 7, 0, 0], 2, 0, true),
        make_step([3, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(55, 3, CardKind::Whisper, false, [2, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([2, 0, 0, 0], 1, 0, true),
        make_step([1, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(56, 3, CardKind::Whisper, false, [4, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([4, 0, 0, 0], 1, 0, true),
        make_step([2, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(57, 3, CardKind::Whisper, false, [1, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([1, 0, 0, 0], 1, 0, true),
        make_step([5, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(58, 3, CardKind::Whisper, false, [5, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([5, 0, 0, 0], 1, 0, true),
        make_step([3, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(59, 3, CardKind::Whisper, false, [6, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([6, 7, 0, 0], 2, 0, true),
        make_step([4, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(60, 3, CardKind::Whisper, false, [2, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([2, 0, 0, 0], 1, 0, true),
        make_step([4, 3, 0, 0], 2, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(61, 3, CardKind::Whisper, false, [4, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([4, 3, 0, 0], 2, 0, true),
        make_step([1, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(62, 3, CardKind::Whisper, false, [1, 0], 1, [0, 0, 0, 0, 0], 2, [
        make_step([1, 0, 0, 0], 1, 0, true),
        make_step([3, 0, 0, 0], 1, 3, false),
        EMPTY_STEP,
        EMPTY_STEP,
    ], 2),
    make_card(63, 4, CardKind::Sanctuary, false, [2, 1], 2, [0, 0, 0, 0, 0], 0, [
        make_step([1, 1, 2, 2], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(64, 4, CardKind::Sanctuary, false, [1, 5], 2, [0, 0, 0, 0, 0], 0, [
        make_step([1, 1, 1, 5], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(65, 4, CardKind::Sanctuary, false, [2, 4], 2, [0, 0, 0, 0, 0], 0, [
        make_step([4, 3, 2, 2], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(66, 4, CardKind::Sanctuary, false, [6, 4], 2, [0, 0, 0, 0, 0], 0, [
        make_step([4, 6, 3, 3], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(67, 4, CardKind::Sanctuary, false, [1, 4], 2, [0, 0, 0, 0, 0], 0, [
        make_step([4, 4, 3, 1], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(68, 4, CardKind::Sanctuary, false, [6, 5], 2, [0, 0, 0, 0, 0], 0, [
        make_step([6, 3, 3, 5], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(69, 4, CardKind::Sanctuary, false, [6, 1], 2, [0, 0, 0, 0, 0], 0, [
        make_step([6, 3, 1, 1], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(70, 4, CardKind::Sanctuary, false, [2, 6], 2, [0, 0, 0, 0, 0], 0, [
        make_step([2, 2, 6, 3], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(71, 4, CardKind::Sanctuary, false, [2, 5], 2, [0, 0, 0, 0, 0], 0, [
        make_step([2, 2, 5, 5], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
    make_card(72, 4, CardKind::Sanctuary, false, [5, 4], 2, [0, 0, 0, 0, 0], 0, [
        make_step([5, 5, 4, 4], 4, 0, true),
        EMPTY_STEP,
        EMPTY_STEP,
        EMPTY_STEP,
    ], 1),
];

/// Bitmask indexed by `card_id - 1` (`0..62`) for pattern cards that require a transient
/// stack state (`Mountain1`, `Mountain2`, `Trunk1`, `Trunk2`, or `Red1`).
pub const TRANSIENT_STATE_CARDS_MASK: u64 = {
    let mut m = 0u64;
    let mut i = 0usize;
    while i < NUM_PATTERN_CARDS {
        if CARDS[i].has_transient_state {
            m |= 1u64 << i;
        }
        i += 1;
    }
    m
};

/// Backwards-compatible alias for `TRANSIENT_STATE_CARDS_MASK`.
pub const TRANSIENT_MOUNTAIN_CARDS_MASK: u64 = TRANSIENT_STATE_CARDS_MASK;

#[inline]
pub const fn get_card(card_id: u8) -> &'static CardDef {
    debug_assert!(card_id >= 1 && card_id as usize <= NUM_CARDS);
    &CARDS[(card_id - 1) as usize]
}

#[inline]
pub fn card_placements_for_hex(side: BoardSide, card_id: u8, cube_hex: u8) -> &'static [[u8; 3]] {
    if card_id == 0 || card_id as usize > NUM_PATTERN_CARDS {
        return &[];
    }
    let card_idx = (card_id - 1) as usize;
    let h = cube_hex as usize;
    match side {
        BoardSide::SideA => {
            let start = PLACEMENT_OFFSETS_SIDE_A[card_idx][h] as usize;
            let end = PLACEMENT_OFFSETS_SIDE_A[card_idx][h + 1] as usize;
            &PLACEMENTS_SIDE_A[start..end]
        }
        BoardSide::SideB => {
            let start = PLACEMENT_OFFSETS_SIDE_B[card_idx][h] as usize;
            let end = PLACEMENT_OFFSETS_SIDE_B[card_idx][h + 1] as usize;
            &PLACEMENTS_SIDE_B[start..end]
        }
        BoardSide::SideC => {
            let start = PLACEMENT_OFFSETS_SIDE_C[card_idx][h] as usize;
            let end = PLACEMENT_OFFSETS_SIDE_C[card_idx][h + 1] as usize;
            &PLACEMENTS_SIDE_C[start..end]
        }
        BoardSide::SideD => {
            let start = PLACEMENT_OFFSETS_SIDE_D[card_idx][h] as usize;
            let end = PLACEMENT_OFFSETS_SIDE_D[card_idx][h + 1] as usize;
            &PLACEMENTS_SIDE_D[start..end]
        }
    }
}

#[inline]
pub fn get_card_placement(
    side: BoardSide,
    card_id: u8,
    cube_hex: u8,
    idx: usize,
) -> PatternPlacement {
    let card = get_card(card_id);
    let others = card_placements_for_hex(side, card_id, cube_hex)[idx];
    let mut reqs = [(NO_HEX, 0u16); MAX_PATTERN_LEN];
    reqs[0] = (cube_hex, card.cube_state_mask);
    let mut i = 0usize;
    while i < card.other_len as usize {
        reqs[i + 1] = (others[i], card.other_state_masks[i]);
        i += 1;
    }
    PatternPlacement {
        cube_hex,
        len: card.other_len + 1,
        reqs,
    }
}

/// Returns a bitmask of all active hexes where a cube for `card_id` (`1..=62`) can legally be
/// placed right now. Supports 12-dihedral symmetry and Whisper / Animal co-occupancy.
#[inline]
pub fn legal_cube_hexes_mask(board: &Board, side: BoardSide, card_id: u8) -> u32 {
    if card_id == 0 || card_id as usize > NUM_PATTERN_CARDS {
        return 0;
    }
    let card = get_card(card_id);
    let cube_mask = card.cube_state_mask;
    let other_masks = card.other_state_masks;
    let other_len = card.other_len as usize;
    let card_idx = (card_id - 1) as usize;

    let (offsets, table): (&[u16; MAX_HEXES + 1], &[[u8; 3]]) = match side {
        BoardSide::SideA => (&PLACEMENT_OFFSETS_SIDE_A[card_idx], &PLACEMENTS_SIDE_A),
        BoardSide::SideB => (&PLACEMENT_OFFSETS_SIDE_B[card_idx], &PLACEMENTS_SIDE_B),
        BoardSide::SideC => (&PLACEMENT_OFFSETS_SIDE_C[card_idx], &PLACEMENTS_SIDE_C),
        BoardSide::SideD => (&PLACEMENT_OFFSETS_SIDE_D[card_idx], &PLACEMENTS_SIDE_D),
    };

    let blocking_cubes = if card.is_whisper {
        board.whisper_cube_mask()
    } else {
        board.animal_cube_mask()
    };

    let mut result = 0u32;
    let mut candidates =
        board.occupied_mask() & !blocking_cubes & !board.sanctuary_done_mask() & side.active_mask();
    while candidates != 0 {
        let h = candidates.trailing_zeros() as usize;
        candidates &= candidates - 1;
        let h_state = board.state_raw(h as u8);
        if h_state as usize >= NUM_BASE_STACK_STATES || (cube_mask & (1u16 << h_state)) == 0 {
            continue;
        }
        let start = offsets[h] as usize;
        let end = offsets[h + 1] as usize;
        for p in &table[start..end] {
            let mut ok = true;
            let mut k = 0usize;
            while k < other_len {
                let os = board.state_raw(p[k]);
                if os as usize >= NUM_BASE_STACK_STATES || (other_masks[k] & (1u16 << os)) == 0 {
                    ok = false;
                    break;
                }
                k += 1;
            }
            if ok {
                result |= 1u32 << h;
                break;
            }
        }
    }
    result
}
