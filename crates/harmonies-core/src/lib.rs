#![forbid(unused_must_use)]

pub mod action;
pub mod board;
pub mod cards;
pub mod geometry;
pub mod scoring;
pub mod state;

pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

pub use action::{
    Action, ActionMask, CHOOSE_SPIRIT_BASE, DRAFT_RIVER_BASE, END_TURN_ACTION, NUM_ACTIONS,
    PICK_GROUP_BASE, PLACE_TOKEN_BASE, SETTLE_CUBE_BASE, SOLO_DISCARD_RIVER_BASE,
};
pub use board::{
    Board, Color, StackState, ALL_COLORS, BUILDING_STATE_MASK, ILLEGAL, INITIAL_BAG_COUNTS,
    NO_COLOR, NUM_COLORS, NUM_STACK_STATES, PLACE_TRANSITION, STACK_HEIGHT, TOP_COLOR,
    TOTAL_TOKENS,
};
pub use cards::{
    card_placements_for_hex, get_card, get_card_placement, legal_cube_hexes_mask, ActiveCard,
    CardDef, PatternPlacement, PatternStep, CARDS, MAX_PATTERN_LEN, MAX_POINTS_LEN,
    NUM_ANIMAL_CARDS, NUM_CARDS, NUM_SPIRIT_CARDS, TRANSIENT_MOUNTAIN_CARDS_MASK,
};
pub use geometry::{
    coord_to_idx, BoardSide, ACTIVE_MASK, COORDS, HEX_COUNT, MAX_HEXES, NEIGHBORS, NEIGHBOR_MASK,
    NO_HEX, SIDE_A_ACTIVE_MASK, SIDE_A_HEX_COUNT, SIDE_B_ACTIVE_MASK, SIDE_B_HEX_COUNT,
};
pub use scoring::{score_animal_card, score_player, solo_suns, ScoreBreakdown};
pub use state::{
    GameConfig, GameState, Phase, PlayerState, Rng, MAX_HOLES, MAX_PLAYERS, MAX_RIVER, NO_HOLE,
    NO_PLACED_KEY, SOLO_HOLES, SOLO_RIVER,
};
