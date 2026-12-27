#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum BoardSide {
    SideA = 0,
    SideB = 1,
    SideC = 2,
    SideD = 3,
}

pub const NUM_SIDES: usize = 4;
pub const MAX_HEXES: usize = 26;
pub const NO_HEX: u8 = 255;

pub const SIDE_A_HEX_COUNT: usize = 23;
pub const SIDE_B_HEX_COUNT: usize = 25;
pub const SIDE_C_HEX_COUNT: usize = 26;
pub const SIDE_D_HEX_COUNT: usize = 25;

pub const SIDE_A_ACTIVE_MASK: u32 = (1u32 << SIDE_A_HEX_COUNT) - 1;
pub const SIDE_B_ACTIVE_MASK: u32 = (1u32 << SIDE_B_HEX_COUNT) - 1;
pub const SIDE_C_ACTIVE_MASK: u32 = (1u32 << SIDE_C_HEX_COUNT) - 1;
pub const SIDE_D_ACTIVE_MASK: u32 = (1u32 << SIDE_D_HEX_COUNT) - 1;

const EVEN_DIRS: [(i8, i8); 6] = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (0, 1)];
const ODD_DIRS: [(i8, i8); 6] = [(1, 1), (1, 0), (0, -1), (-1, 0), (-1, 1), (0, 1)];

const SIDE_C_COORDS: [(u8, u8); SIDE_C_HEX_COUNT] = [
    (0, 2), (0, 3), (0, 4),
    (1, 1), (1, 2), (1, 3), (1, 4),
    (2, 1), (2, 2), (2, 3), (2, 4),
    (3, 0), (3, 1), (3, 3), (3, 4), // center (3, 2) omitted
    (4, 1), (4, 2), (4, 3), (4, 4),
    (5, 1), (5, 2), (5, 3), (5, 4),
    (6, 2), (6, 3), (6, 4),
];

const SIDE_D_COORDS: [(u8, u8); SIDE_D_HEX_COUNT] = [
    (0, 1), (0, 2),
    (1, 0), (1, 1), (1, 2),
    (2, 1), (2, 2), (2, 3),
    (3, 0), (3, 1), (3, 2), (3, 3),
    (4, 1), (4, 2), (4, 3),
    (5, 0), (5, 1), (5, 2), (5, 3),
    (6, 0), (6, 1), (6, 2), (6, 3),
    (7, 0), (7, 1),
];

const fn build_coords(side: BoardSide) -> [(u8, u8); MAX_HEXES] {
    let mut coords = [(NO_HEX, NO_HEX); MAX_HEXES];
    match side {
        BoardSide::SideA => {
            let mut idx = 0usize;
            let mut col: u8 = 0;
            while col < 5 {
                let height: u8 = if col % 2 == 0 { 5 } else { 4 };
                let mut row: u8 = 0;
                while row < height {
                    coords[idx] = (col, row);
                    idx += 1;
                    row += 1;
                }
                col += 1;
            }
        }
        BoardSide::SideB => {
            let mut idx = 0usize;
            let mut col: u8 = 0;
            while col < 7 {
                let height: u8 = if col % 2 == 0 { 4 } else { 3 };
                let mut row: u8 = 0;
                while row < height {
                    coords[idx] = (col, row);
                    idx += 1;
                    row += 1;
                }
                col += 1;
            }
        }
        BoardSide::SideC => {
            let mut i = 0usize;
            while i < SIDE_C_HEX_COUNT {
                coords[i] = SIDE_C_COORDS[i];
                i += 1;
            }
        }
        BoardSide::SideD => {
            let mut i = 0usize;
            while i < SIDE_D_HEX_COUNT {
                coords[i] = SIDE_D_COORDS[i];
                i += 1;
            }
        }
    }
    coords
}

const fn const_coord_to_idx(side: BoardSide, col: i8, row: i8) -> u8 {
    if col < 0 || row < 0 {
        return NO_HEX;
    }
    let c = col as u8;
    let r = row as u8;
    match side {
        BoardSide::SideA => {
            if c >= 5 {
                return NO_HEX;
            }
            let h = if c % 2 == 0 { 5 } else { 4 };
            if r >= h {
                return NO_HEX;
            }
            let base = match c {
                0 => 0,
                1 => 5,
                2 => 9,
                3 => 14,
                _ => 18,
            };
            base + r
        }
        BoardSide::SideB => {
            if c >= 7 {
                return NO_HEX;
            }
            let h = if c % 2 == 0 { 4 } else { 3 };
            if r >= h {
                return NO_HEX;
            }
            let base = match c {
                0 => 0,
                1 => 4,
                2 => 7,
                3 => 11,
                4 => 14,
                5 => 18,
                _ => 21,
            };
            base + r
        }
        BoardSide::SideC => {
            let mut i = 0usize;
            while i < SIDE_C_HEX_COUNT {
                if SIDE_C_COORDS[i].0 == c && SIDE_C_COORDS[i].1 == r {
                    return i as u8;
                }
                i += 1;
            }
            NO_HEX
        }
        BoardSide::SideD => {
            let mut i = 0usize;
            while i < SIDE_D_HEX_COUNT {
                if SIDE_D_COORDS[i].0 == c && SIDE_D_COORDS[i].1 == r {
                    return i as u8;
                }
                i += 1;
            }
            NO_HEX
        }
    }
}

const fn build_neighbors(side: BoardSide) -> [[u8; 6]; MAX_HEXES] {
    let coords = build_coords(side);
    let count = match side {
        BoardSide::SideA => SIDE_A_HEX_COUNT,
        BoardSide::SideB => SIDE_B_HEX_COUNT,
        BoardSide::SideC => SIDE_C_HEX_COUNT,
        BoardSide::SideD => SIDE_D_HEX_COUNT,
    };
    let mut table = [[NO_HEX; 6]; MAX_HEXES];
    let mut i = 0usize;
    while i < count {
        let col = coords[i].0 as i8;
        let row = coords[i].1 as i8;
        let dirs = if col % 2 == 0 { &EVEN_DIRS } else { &ODD_DIRS };
        let mut d = 0usize;
        while d < 6 {
            table[i][d] = const_coord_to_idx(side, col + dirs[d].0, row + dirs[d].1);
            d += 1;
        }
        i += 1;
    }
    table
}

const fn build_neighbor_masks(side: BoardSide) -> [u32; MAX_HEXES] {
    let neighbors = build_neighbors(side);
    let mut masks = [0u32; MAX_HEXES];
    let mut i = 0usize;
    while i < MAX_HEXES {
        let mut m = 0u32;
        let mut d = 0usize;
        while d < 6 {
            let nb = neighbors[i][d];
            if nb != NO_HEX {
                m |= 1u32 << nb;
            }
            d += 1;
        }
        masks[i] = m;
        i += 1;
    }
    masks
}

/// Fixed 7-hex non-arid bitmask for Side D: {(0,1), (0,2), (1,0), (1,2), (6,0), (7,0), (7,1)}.
pub const SIDE_D_NON_ARID_MASK: u32 = {
    let non_arid: [(i8, i8); 7] = [
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 2),
        (6, 0),
        (7, 0),
        (7, 1),
    ];
    let mut mask = 0u32;
    let mut i = 0usize;
    while i < non_arid.len() {
        let idx = const_coord_to_idx(BoardSide::SideD, non_arid[i].0, non_arid[i].1);
        mask |= 1u32 << idx;
        i += 1;
    }
    mask
};

pub const HEX_COUNT: [usize; NUM_SIDES] = [
    SIDE_A_HEX_COUNT,
    SIDE_B_HEX_COUNT,
    SIDE_C_HEX_COUNT,
    SIDE_D_HEX_COUNT,
];

pub const ACTIVE_MASK: [u32; NUM_SIDES] = [
    SIDE_A_ACTIVE_MASK,
    SIDE_B_ACTIVE_MASK,
    SIDE_C_ACTIVE_MASK,
    SIDE_D_ACTIVE_MASK,
];

pub const COORDS: [[(u8, u8); MAX_HEXES]; NUM_SIDES] = [
    build_coords(BoardSide::SideA),
    build_coords(BoardSide::SideB),
    build_coords(BoardSide::SideC),
    build_coords(BoardSide::SideD),
];

pub const NEIGHBORS: [[[u8; 6]; MAX_HEXES]; NUM_SIDES] = [
    build_neighbors(BoardSide::SideA),
    build_neighbors(BoardSide::SideB),
    build_neighbors(BoardSide::SideC),
    build_neighbors(BoardSide::SideD),
];

pub const NEIGHBOR_MASK: [[u32; MAX_HEXES]; NUM_SIDES] = [
    build_neighbor_masks(BoardSide::SideA),
    build_neighbor_masks(BoardSide::SideB),
    build_neighbor_masks(BoardSide::SideC),
    build_neighbor_masks(BoardSide::SideD),
];

impl BoardSide {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn hex_count(self) -> usize {
        HEX_COUNT[self as usize]
    }

    #[inline]
    pub const fn active_mask(self) -> u32 {
        ACTIVE_MASK[self as usize]
    }

    #[inline]
    pub const fn coords(self) -> &'static [(u8, u8); MAX_HEXES] {
        &COORDS[self as usize]
    }

    #[inline]
    pub const fn neighbors(self) -> &'static [[u8; 6]; MAX_HEXES] {
        &NEIGHBORS[self as usize]
    }

    #[inline]
    pub const fn neighbor_mask(self, hex: u8) -> u32 {
        NEIGHBOR_MASK[self as usize][hex as usize]
    }
}

#[inline]
pub const fn coord_to_idx(side: BoardSide, col: u8, row: u8) -> Option<u8> {
    let idx = const_coord_to_idx(side, col as i8, row as i8);
    if idx == NO_HEX {
        None
    } else {
        Some(idx)
    }
}
