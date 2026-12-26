# Harmonies Game Rules Reference

Grounded in `docs/LIBELLUD_HARMONIES_RULES_EN-1 (downloaded from BGA).pdf` and `docs/cards_database.json` (card art cross-checked against `docs/animalCards.webp`).

## Components

| Component | Count | Details |
| --- | --- | --- |
| Landscape tokens | 120 | `23` Blue, `23` Grey, `21` Brown, `19` Green, `19` Yellow, `15` Red |
| Animal cards | 32 | `type_arg` `1..=32` |
| Nature's Spirit cards | 10 | `type_arg` `33..=42` |
| Animal cubes | 66 | Shared reserve |
| Nature's Spirit cubes | 4 | 1 per player when playing with Nature's Spirit |
| Central board | 1 | 2–4 Player side (`5` spaces) / Solo side (`3` spaces) |
| Personal boards | 4 | Double-sided: Side A / Side B |

## Board Layouts (odd-q flat-top hexes)

- **Side A (The River):** `23` hexes — 5 columns of heights `5-4-5-4-5` (`col 0: r 0..=4`, `col 1: r 0..=3`, `col 2: r 0..=4`, `col 3: r 0..=3`, `col 4: r 0..=4`).
- **Side B (The Islands):** `25` hexes — 7 columns of heights `4-3-4-3-4-3-4` (exact BGA `gamedatas.hexes` row offsets pending live verification).
- **Odd-q neighbor offsets `(dc, dr)`:**
  - Even `col`: `(+1, 0)`, `(+1, -1)`, `(0, -1)`, `(-1, -1)`, `(-1, 0)`, `(0, +1)`
  - Odd `col`: `(+1, +1)`, `(+1, 0)`, `(0, -1)`, `(-1, 0)`, `(-1, +1)`, `(0, +1)`

> Note: The temporary fixtures under `fixtures/score_parity/` store 25 rectangular `(col 0..=4, row 0..=4)` cells from legacy DOM parsing where `(1, 4)` and `(3, 4)` are always empty. Side A itself is strictly 23 hexes.

## Token Color Codes

In `docs/cards_database.json`, `colors` arrays are listed **top-to-bottom** (e.g. `[4, 3, 3]` is a height-3 Tree: Green on Brown on Brown):

- `1`: Blue (`Bl`) — Water
- `2`: Grey (`Gr`) — Mountain
- `3`: Brown (`Br`) — Trunk / Wood
- `4`: Green (`G`) — Leaf / Foliage
- `5`: Yellow (`Y`) — Field / Wheat
- `6`: Red (`R`) — Building / Brick
- `7`: Virtual Building base marker paired with `6` as `[6, 7]` to match any legal Building (`Gr+R`, `Br+R`, or `R+R`)

## Stacking Rules & All 15 Legal Physical Stack States

- A token may always be placed on an empty hex.
- A token can never be placed underneath an existing token or onto a hex occupied by a cube.
- **Buildings are strictly max height 2** (`Gr+R`, `Br+R`, `R+R`). Height-3 Buildings do not exist.
- **Monotonic stacking order:** `Blue < Grey < Brown < Green < Yellow < Red`. Every legal multi-token stack is non-decreasing from bottom to top; `Blue` and `Yellow` never stack with any token.

Listed bottom → top:

| Height | Count | Legal Stacks |
| --- | --- | --- |
| 0 | 1 | `Empty` |
| 1 | 6 | `Bl` (Water), `Gr` (Mountain h1), `Br` (Trunk base h1), `G` (Tree h1), `Y` (Field), `R` (Building base h1) |
| 2 | 6 | `Gr+Gr` (Mountain h2), `Br+Br` (Trunk base h2), `Br+G` (Tree h2), `Gr+R` (Building), `Br+R` (Building), `R+R` (Building) |
| 3 | 2 | `Gr+Gr+Gr` (Mountain h3), `Br+Br+G` (Tree h3) |

Total: `1 + 6 + 6 + 2 = 15` legal physical stack states.

## Setup & Turn Structure

- **2–4 Players setup:** Central board on 2–4 side (`5` spaces, each filled with `3` random tokens from the Pouch). Place `5` Animal cards faceup; remaining cards form the draw pile.
- **Optional Nature's Spirit variant:** Deal `2` Spirit cards facedown to each player. On Turn 1, inspect both, keep `1` faceup above your Personal board with `1` Spirit cube on it, and return the other to the box. An uncompleted Spirit card counts against the 4-card hand limit.
- **Turn actions** (perform in any order; optional actions may interleave between individual token placements):
  - **Mandatory (once per turn):** Take all `3` tokens from one Central board space and place all `3` legally on your Personal board.
  - **Optional (at most once per turn):** Take `1` faceup Animal card (max `4` active uncompleted cards above your Personal board, including an uncompleted Nature's Spirit card). Fill all empty point spaces on the card with cubes from the reserve.
  - **Optional (unlimited):** Place `1` Animal or Nature's Spirit cube onto a matching Habitat on your Personal board:
    - Pattern may be in any rotation (chirality/mirror rule pending BGA verification).
    - Tree and Mountain heights must match the pattern exactly; Buildings match any bottom token (`Gr+R`, `Br+R`, `R+R`).
    - Target hex must not already contain a cube.
    - One token may be shared across multiple Habitats.
    - Remove the bottom-most cube from the card; once the last cube is placed, the card is completed and no longer counts against the 4-card limit.
    - Cube placement is permanent even if later stacking breaks the Habitat.
- **End of turn:** Refill the emptied Central board space with `3` tokens from the Pouch. Refill the faceup Animal card row back to `5` cards if needed.

## End of Game & Tiebreaker

The game ends when either trigger occurs at the end of a turn:

1. The Pouch is empty when attempting to refill the Central board.
2. Any player has `2` or fewer unoccupied hexes on their Personal board.

Complete the current round so all players take an equal number of turns. Highest total score wins.

- **Tiebreaker:** Most Animal cubes placed on the Personal board (Spirit cube treatment pending BGA verification). If still tied, players share the victory.

## Scoring

### Landscape Categories

| Category | Score Rule |
| --- | --- |
| **Trees** (`G`, `Br+G`, `Br+Br+G`) | h1 = `1`, h2 = `3`, h3 = `7` pts per Tree. Unfinished `Br` / `Br+Br` bases score `0`. |
| **Mountains** (`Gr`, `Gr+Gr`, `Gr+Gr+Gr`) | h1 = `1`, h2 = `3`, h3 = `7` pts per Mountain **only if adjacent to ≥ 1 other Mountain**; isolated Mountains score `0`. |
| **Fields** (`Y`) | `5` pts per contiguous group of `≥ 2` Yellow tokens; isolated single Yellow scores `0`. |
| **Buildings** (`Gr+R`, `Br+R`, `R+R`) | `5` pts per Building if surrounded by `≥ 3` **distinct top-token colors** (among all 6 colors, including Red) on adjacent hexes; otherwise `0`. Single `R` base scores `0`. |
| **Water — Side A (River)** | Shortest path (endpoints included) from one end of a river to the other. Score only your single best river: length `0–1` = `0`, `2` = `2`, `3` = `5`, `4` = `8`, `5` = `11`, `6` = `15`, and `+4` per token beyond `6` (`15 + 4 × (L - 6)`). |
| **Water — Side B (Islands)** | `5` pts per contiguous region of non-Blue hexes separated by Blue tokens (always at least `1` island). |

### Cards

- **Animal cards:** For each card (completed or not), score the value on the **topmost space without an Animal cube**. All cubes still on the card = `0` pts.
- **Nature's Spirit cards:** Worth `0` if its cube remains on the card. Once placed, score its end-of-game bonus in addition to normal Landscape points.

## Nature's Spirit Cards (`33..=42`)

Pattern chains are relative odd-q step sequences from `docs/cards_database.json` (`pos 0` = start hex; subsequent `position` values step from the previous hex in direction `0..=5`; `*` marks `allowCube: true`). Stacks shown bottom → top; `Bldg` = any legal height-2 Building (`[6, 7]`).

| ID | Scoring Type (Solo Sun) | Pattern Chain | End-of-Game Scoring Rule |
| --- | --- | --- | --- |
| `33` | Group (`+1`) | `Br+G` (0) → `Y`* (3) → `Y` (3) | `10` pts per group of `3+` field tokens; `2` pts per group of `1–2` |
| `34` | Group (`+1`) | `Y` (0) → `Bl` (2) → `Bl` (4) → `Y`* (2) | `5` pts per group of `1+` field tokens |
| `35` | Individual (`+0`) | `Br+Br+G` (0) → `Br+G`* (3) → `G` (3) | `4` pts per tree of height `2` or `3` |
| `36` | Individual (`+0`) | `G` (0) → `Br+Br+G`* (3) → `G` (5) | `3` pts per tree of height `1` or `2`; `1` pt per tree of height `3` |
| `37` | Group (`+1`) | `Bldg` (0) → `G` (3) → `Bldg`* (3) | `4` pts per group of `1+` buildings |
| `38` | Group (`+1`) | `Y` (0) → `Bldg` (3) → `Bldg`* (3) | `6` pts per group of `2+` buildings |
| `39` | Individual (`+0`) | `Gr+Gr` (0) → `Gr+Gr+Gr`* (3) | `4` pts per mountain of height `2` or `3` (isolated included) |
| `40` | Individual (`+0`) | `Gr` (0) → `Gr+Gr`* (2) → `Gr` (3) | `3` pts per mountain of height `1` or `2`; `1` pt per mountain of height `3` |
| `41` | Group (`+1`) | `Br+G` (0) → `Bl`* (3) → `Br+G` (3) | `7` pts per group of `2+` water tokens |
| `42` | Individual (`+0`) | `Gr+Gr` (0) → `Bl`* (3) → `Bl` (3) | `2` pts per water token |

## Solo Mode

- Use the Central board Solo side (`3` spaces, `9` tokens drawn at setup) and `3` faceup Animal cards.
- End of turn: discard the remaining `6` tokens to the box (do not return them to the Pouch) and refill all `3` spaces with `3` tokens each. If you did not take an Animal card this turn, you may discard `1` faceup card and replace it from the draw pile.
- All other rules are unchanged.

**Solo Sun thresholds:**

- **Score:** `40` → 1, `70` → 2, `90` → 3, `110` → 4, `130` → 5, `140` → 6, `150` → 7, `160` → 8 Suns.
- **Board side:** Side A → `+1` Sun; Side B → `+0` Suns.
- **Nature's Spirit:** None → `+2` Suns; Group-scoring card → `+1` Sun; Individual-landscape card → `+0` Suns.

## BGA Parity Items Pending Live Verification

1. Cyclic River diameter / shortest-path endpoint rules on Side A (loops, branches, degree-2 cycles).
2. Side B `gamedatas.hexes` coordinate indexing and row offsets.
3. Turn 35 vs Turn 36 bag depletion / final-round boundary when the Pouch empties.
4. Solo Turn 13 handling (`120` tokens = `13` full draws of `9` with `3` leftover).
5. `66`-cube reserve limit enforcement (drafting when reserve cannot fill all card spaces).
6. Animal deck exhaustion and refill behavior when the draw pile empties.
7. Market refill timing (intra-turn vs end-of-turn for cards and Central board spaces).
8. Nature's Spirit cube inclusion in the Animal-cube tiebreaker.
9. Spirit `#37`, `#38`, and `#40` edge cases (single `R` bases vs height-2 Buildings for `#37`/`#38`; isolated mountains for `#40`; adjacency rules).
10. Solo Spirit Sun icon classification (`+1` group vs `+0` individual) on BGA for all 10 Spirit cards.
11. Spirit Turn 1 selection privacy (opponent choice visibility in `gamedatas`/DOM).
12. Habitat pattern chirality (whether mirrored orientations are accepted alongside rotations).
13. `type_arg = 7` semantics and `colors` ordering in live BGA payloads vs `docs/cards_database.json`.
14. `gamestate.name` transitions and mid-turn undo boundaries.
15. Red height-2 enforcement on BGA (confirming height-3 Buildings are always rejected).
