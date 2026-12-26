#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum BoardSide {
    SideA = 0,
    SideB = 1,
}

pub const MAX_HEXES: usize = 25;
pub const NO_HEX: u8 = 255;
pub const SIDE_A_HEX_COUNT: usize = 23;
pub const SIDE_B_HEX_COUNT: usize = 25;

pub const SIDE_A_ACTIVE_MASK: u32 = (1u32 << SIDE_A_HEX_COUNT) - 1;
pub const SIDE_B_ACTIVE_MASK: u32 = (1u32 << SIDE_B_HEX_COUNT) - 1;

const EVEN_DIRS: [(i8, i8); 6] = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (0, 1)];
const ODD_DIRS: [(i8, i8); 6] = [(1, 1), (1, 0), (0, -1), (-1, 0), (-1, 1), (0, 1)];

const fn build_coords(side: BoardSide) -> [(u8, u8); MAX_HEXES] {
    let mut coords = [(NO_HEX, NO_HEX); MAX_HEXES];
    let mut idx = 0usize;
    let num_cols: u8 = match side {
        BoardSide::SideA => 5,
        BoardSide::SideB => 7,
    };
    let mut col: u8 = 0;
    while col < num_cols {
        let height: u8 = match side {
            BoardSide::SideA => {
                if col % 2 == 0 {
                    5
                } else {
                    4
                }
            }
            BoardSide::SideB => {
                if col % 2 == 0 {
                    4
                } else {
                    3
                }
            }
        };
        let mut row: u8 = 0;
        while row < height {
            coords[idx] = (col, row);
            idx += 1;
            row += 1;
        }
        col += 1;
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
            // Columns 0..5 have heights 5, 4, 5, 4, 5 -> offsets 0, 5, 9, 14, 18.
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
            // Columns 0..7 have heights 4, 3, 4, 3, 4, 3, 4 -> offsets 0, 4, 7, 11, 14, 18, 21.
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
    }
}

const fn build_neighbors(side: BoardSide) -> [[u8; 6]; MAX_HEXES] {
    let coords = build_coords(side);
    let count = match side {
        BoardSide::SideA => SIDE_A_HEX_COUNT,
        BoardSide::SideB => SIDE_B_HEX_COUNT,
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

pub const HEX_COUNT: [usize; 2] = [SIDE_A_HEX_COUNT, SIDE_B_HEX_COUNT];
pub const ACTIVE_MASK: [u32; 2] = [SIDE_A_ACTIVE_MASK, SIDE_B_ACTIVE_MASK];

pub const COORDS: [[(u8, u8); MAX_HEXES]; 2] = [
    build_coords(BoardSide::SideA),
    build_coords(BoardSide::SideB),
];

pub const NEIGHBORS: [[[u8; 6]; MAX_HEXES]; 2] = [
    build_neighbors(BoardSide::SideA),
    build_neighbors(BoardSide::SideB),
];

pub const NEIGHBOR_MASK: [[u32; MAX_HEXES]; 2] = [
    build_neighbor_masks(BoardSide::SideA),
    build_neighbor_masks(BoardSide::SideB),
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
