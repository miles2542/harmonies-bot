# Harmonies Game Rules Reference

Grounded in `docs/LIBELLUD_HARMONIES_RULES_EN-1 (downloaded from BGA).pdf`, official Pulse and expansion rules, and `docs/cards_database.json` (card art cross-checked against `docs/animalCards.webp` and verified against live BGA payloads).

## Components

| Component | Count | Details |
| --- | --- | --- |
| Landscape tokens | 120 | `23` Blue, `23` Grey, `21` Brown, `19` Green, `19` Yellow, `15` Red |
| Base Animal cards | 32 | `type = 1`, `type_arg = 1..=32` |
| Nature's Spirit cards | 10 | `type = 1`, `type_arg = 33..=42`, `isSpirit = true` |
| Pulse Animal cards | 10 | `type = 2`, `type_arg = 43..=52` (shuffled into Animal deck) |
| Whisper cards | 10 | `type = 3`, `type_arg = 53..=62`, `isWhisper = true` (shuffled into Animal deck) |
| Sanctuary cards | 10 | `type = 4`, `type_arg = 63..=72`, `isSanctuary = true` (separate 3-card river) |
| Animal cubes | 66 | Shared reserve |
| Nature's Spirit cubes | 4 | 1 per player when playing with Nature's Spirit |
| Whisper cubes | 20 | 2 per Whisper card |
| Central board | 1 | 2–4 Player side (`5` spaces) / Solo side (`3` spaces) |
| Personal boards | 4 | Side A (River), Side B (Islands), Side C (Crater), Side D (Arid / Oasis) |

## Board Layouts (odd-q flat-top hexes)

All four board sides use odd-q flat-top coordinates `(col, row)` and fit within `MAX_HEXES = 26`:

- **Side A (The River):** `23` hexes — 5 columns of heights `5-4-5-4-5` (`(0, 0..=4), (1, 0..=3), (2, 0..=4), (3, 0..=3), (4, 0..=4)`).
- **Side B (The Islands):** `25` hexes — 7 columns of heights `4-3-4-3-4-3-4` (`(0, 0..=3), (1, 0..=2), (2, 0..=3), (3, 0..=2), (4, 0..=3), (5, 0..=2), (6, 0..=3)`).
- **Side C (Crater):** `26` hexes — 7 columns `3-4-4-4-4-4-3` with center hex `(3, 2)` omitted (`(0, 2..=4), (1, 1..=4), (2, 1..=4), (3, 0..=1), (3, 3..=4), (4, 1..=4), (5, 1..=4), (6, 2..=4)`).
- **Side D (Arid / Oasis):** `25` hexes — 8 columns `2-3-3-4-3-4-4-2` (`(0, 1..=2), (1, 0..=2), (2, 1..=3), (3, 0..=3), (4, 1..=3), (5, 0..=3), (6, 0..=3), (7, 0..=1)`).
  - **7 fixed non-arid edge hexes:** `(0, 1), (0, 2), (1, 0), (1, 2), (6, 0), (7, 0), (7, 1)`.
  - **18 arid interior hexes:** all remaining hexes on Side D. BGA `gamedatas.hexes` carries only `{"col", "row"}` with no `arid` flag; the 7-hex non-arid mask is fixed by board geometry.
- **Odd-q neighbor offsets `(dc, dr)`:**
  - Even `col`: `(+1, 0)`, `(+1, -1)`, `(0, -1)`, `(-1, -1)`, `(-1, 0)`, `(0, +1)`
  - Odd `col`: `(+1, +1)`, `(+1, 0)`, `(0, -1)`, `(-1, 0)`, `(-1, +1)`, `(0, +1)`

> Note: The temporary fixtures under `fixtures/score_parity/` store 25 rectangular `(col 0..=4, row 0..=4)` cells from legacy DOM parsing where `(1, 4)` and `(3, 4)` are always empty. Side A itself is strictly 23 hexes.

## Token Color Codes

In `docs/cards_database.json`, `pattern[].colors` arrays are listed **top-to-bottom** (e.g. `[4, 3, 3]` is a height-3 Tree: Green on Brown on Brown), while `pointLocations` are stored **ascending** (note: live BGA payloads send `pointLocations` descending):

- `1`: Blue (`Bl`) — Water
- `2`: Grey (`Gr`) — Mountain
- `3`: Brown (`Br`) — Trunk / Wood
- `4`: Green (`G`) — Leaf / Foliage
- `5`: Yellow (`Y`) — Field / Wheat
- `6`: Red (`R`) — Building / Brick
- `7`: Virtual Building base marker paired with `6` as `[6, 7]` to match any legal Building (`Gr+R`, `Br+R`, or `R+R`)

## Stacking Rules & Closed 41-State Stack Lattice

- A token may always be placed on an empty hex.
- A token can never be placed underneath an existing token or onto a hex occupied by **any** cube (Animal, Spirit, or Whisper) or a completed Sanctuary.
- **Buildings are strictly max height 2** (`Gr+R`, `Br+R`, `R+R`). Height-3 Buildings do not exist.
- **Monotonic base stacking order:** `Blue < Grey < Brown < Green < Yellow < Red`. Without a held Sanctuary, every legal multi-token stack is non-decreasing from bottom to top; `Blue` and `Yellow` never stack with any token.

### 15 Base Physical Stack States (bottom → top)

| Height | Count | Legal Base Stacks |
| --- | --- | --- |
| 0 | 1 | `Empty` |
| 1 | 6 | `Bl` (Water), `Gr` (Mountain h1), `Br` (Trunk base h1), `G` (Tree h1), `Y` (Field), `R` (Building base h1) |
| 2 | 6 | `Gr+Gr` (Mountain h2), `Br+Br` (Trunk base h2), `Br+G` (Tree h2), `Gr+R` (Building), `Br+R` (Building), `R+R` (Building) |
| 3 | 2 | `Gr+Gr+Gr` (Mountain h3), `Br+Br+G` (Tree h3) |

### Sanctuary 4-High Prefix Stacking (26 Additional States)

When playing with Sanctuaries (`63..=72`), each Sanctuary defines a fixed 4-token build stack (`reversed(pattern[0].colors)` bottom → top):

- A non-standard token placement onto an occupied, unlocked hex is legal **if and only if** `current_stack + token` is a strict prefix of an unbuilt Sanctuary currently in the player's hand.
- Players may build a Sanctuary on top of pre-existing base tokens that match its bottom prefix, and may hold multiple unbuilt Sanctuaries simultaneously (each enabling its own prefixes).
- Taking all prefixes of length `1..=4` across all 10 Sanctuaries yields a closed set of **41 stack states** (`0..=14` base, `15..=30` non-base length 2–3 prefixes, `31..=40` completed 4-high Sanctuaries `#63..=#72`).
- Completing the 4th token immediately completes the Sanctuary card (freeing the hand slot), locks that hex against all further tokens and cubes, and unlocks its two `colors` for last-cube storage.

## Setup & Turn Structure

- **2–4 Players setup:** Central board on 2–4 side (`5` spaces, each filled with `3` random tokens from the Pouch). Place `5` cards faceup in the Animal river (shuffled from Base `1..=32`, plus Pulse `43..=52` and/or Whispers `53..=62` if enabled). If Sanctuaries are enabled, deal `3` Sanctuary cards (`63..=72`) to a separate Sanctuary river.
- **Optional Nature's Spirit variant:** Deal `2` Spirit cards facedown to each player. On Turn 1, inspect both, keep `1` faceup above your Personal board with `1` Spirit cube on it, and return the other to the box. An uncompleted Spirit card counts against the 4-card hand limit.
- **Turn actions** (perform in any order; optional actions may interleave between individual token placements):
  - **Mandatory (once per turn):** Take all `3` tokens from one Central board space and place all `3` legally on your Personal board.
  - **Optional (at most once per turn):** Take `1` faceup card from the Animal river (max `4` active uncompleted cards above your Personal board, including Spirit, Whisper, and unbuilt Sanctuary cards). Fill all empty point spaces on the card with cubes from the reserve.
  - **Optional (at most once per turn, independent of Animal river draft, if Sanctuaries enabled):** Take `1` faceup Sanctuary card from the Sanctuary river (also subject to the 4-card active hand limit).
  - **Optional (unlimited):** Place `1` Animal, Pulse, Nature's Spirit, or Whisper cube onto a matching Habitat on your Personal board:
    - **Dihedral-12 symmetry:** Patterns may be rotated (6 orientations) **or mirrored and rotated** (12 orientations total). All Base, Spirit, and Whisper patterns are achiral, while several Pulse cards (`43..=52`) are chiral and accept mirror orientations.
    - Tree and Mountain heights must match the pattern exactly; `[6, 7]` matches any height-2 Building (`Gr+R`, `Br+R`, `R+R`); `[6]` (Whisper `#53`) matches bare `Red1` (`R`); `[3]` (Whispers `#54`, `#58`, `#62`) matches bare `Trunk1` (`Br`).
    - **Cube occupancy & co-occupancy:** At most `1` Animal/Pulse/Spirit cube per hex, and at most `1` Whisper cube per hex. A Whisper cube **may co-occupy** a hex with an Animal/Pulse/Spirit cube (in either placement order), but two Whisper cubes cannot share a hex. Any cube blocks further token stacking on that hex. Completed Sanctuary hexes cannot receive cubes.
    - One token may be shared across multiple Habitats.
    - Remove the bottom-most cube from the card; once the last cube is placed, the card is completed and no longer counts against the 4-card limit.
    - Cube placement is permanent even if later stacking breaks the Habitat.
  - **Optional (unlimited, if Sanctuaries enabled):** Store the **last remaining cube** (`remaining_cubes == 1`) of a Base or Pulse Animal card (`type ∈ {1, 2}`, not Spirit or Whisper) onto a completed Sanctuary whose two `colors` include the Animal card's habitat color (`colors[0]`). Multiple cubes may be stored on the same Sanctuary. This completes the Animal card and awards its full `pointLocations` value, without placing a cube on the board.
- **End of turn:** Refill the emptied Central board space with `3` tokens from the Pouch, refill the Animal river back to `5` cards, and refill the Sanctuary river back to `3` cards if needed. All refills occur strictly at turn end.

## End of Game & Tiebreaker

The game ends when either trigger occurs at the end of a turn:

1. The Pouch is empty when attempting to refill the Central board.
2. Any player has `2` or fewer unoccupied hexes on their Personal board.

Complete the current round so all players take an equal number of turns (e.g., in a 4-player game where the Pouch empties on seat 3's turn 35 refill, seat 4 still takes turn 36). Highest total score wins.

- **Tiebreaker (`score_aux`):** Most cubes placed **on board hexes** (Animal + Pulse + Spirit + Whisper cubes). Cubes stored in Sanctuaries are **excluded** from `score_aux`. If still tied, players share the victory.

## Scoring

### Landscape Categories

Completed 4-high Sanctuary hexes are **excluded** from all base Landscape and Spirit scoring, though their top token color still counts as an adjacent color for Buildings and Sanctuaries. Unfinished Sanctuary stacks (height 2–3 non-standard prefixes remaining at game end) are evaluated in base Landscape scoring only when their `(top_color, height)` is valid for that landscape (for example, `[G, G]` scores as a height-2 Tree, whereas `[Y, Y]` or `[Bl, Bl]` do not score as height-1 Fields or Water).

| Category | Score Rule |
| --- | --- |
| **Trees** (`G` on top, height `1..=3`) | Side A/B/C: h1 = `1`, h2 = `3`, h3 = `7` pts per Tree. **Side D:** non-arid or Water-irrigated Trees score h1 = `2`, h2 = `4`, h3 = `9`; arid Trees score `0`. Unfinished `Br` / `Br+Br` bases score `0`. |
| **Mountains** (`Gr` on top, height `1..=3`) | h1 = `1`, h2 = `3`, h3 = `7` pts per Mountain **only if adjacent to ≥ 1 other Mountain**; isolated Mountains score `0`. |
| **Fields** (`Y` on top) | Side A/B/C: `5` pts per contiguous group of `≥ 2` Yellow tokens. **Side D:** `6` pts per contiguous group of `≥ 2` Yellow tokens if **at least one (`≥ 1`)** hex in the group is non-arid or Water-irrigated; all-arid groups score `0`. |
| **Buildings** (`R` on top, height `≥ 2`) | Side A/B/D: `5` pts per Building if surrounded by `≥ 3` **distinct top-token colors** (among all 6 colors, including Red and completed Sanctuaries) on adjacent hexes. **Side C:** `8` pts if surrounded by `≥ 4` distinct adjacent top-token colors; `0` otherwise. Single `R` base scores `0`. |
| **Water — Side A / C / D (River)** | All-pairs shortest-path diameter (endpoints included) across connected Blue components. Score only your single best river: length `0–1` = `0`, `2` = `2`, `3` = `5`, `4` = `8`, `5` = `11`, `6` = `15`, and `+4` per token beyond `6` (`15 + 4 × (L - 6)`). |
| **Water — Side B (Islands)** | `5` pts per contiguous region of non-Blue hexes separated by Blue tokens (always at least `1` island). |
| **Side D Irrigation** | The 7 fixed non-arid edge hexes plus every hex orthogonally adjacent to a Water token are irrigated for Side D Trees and Fields. |

### Cards & Expansion Categories

- **Animal & Pulse cards (`1..=32`, `43..=52`):** For each card (completed or not), score the value on the **topmost space without an Animal cube**. All cubes still on the card = `0` pts.
- **Nature's Spirit cards (`33..=42`):** Worth `0` if its cube remains on the card. Once placed, score its end-of-game bonus in addition to normal Landscape points.
- **Whisper cards (`53..=62`):** Each Whisper cube placed on the board scores **`2` pts** if alone on its hex, or **`5` pts** if co-located with an Animal, Pulse, or Spirit cube.
- **Sanctuary cards (`63..=72`):** Each completed Sanctuary hex scores **`3` pts** per adjacent occupied hex whose top token color matches either of the Sanctuary's two `colors`.

## Nature's Spirit Cards (`33..=42`)

Pattern chains are relative odd-q step sequences from `docs/cards_database.json` (`pos 0` = start hex; subsequent `position` values step from the previous hex in direction `0..=5`; `*` marks `allowCube: true`). Stacks shown bottom → top; `Bldg` = any legal height-2 Building (`[6, 7]`).

| ID | Scoring Type (Solo Sun) | Pattern Chain | End-of-Game Scoring Rule |
| --- | --- | --- | --- |
| `33` | Group (`+1`) | `Br+G` (0) → `Y`* (3) → `Y` (3) | `10` pts per group of `3+` field tokens; `2` pts per group of `1–2` |
| `34` | Group (`+1`) | `Y` (0) → `Bl` (2) → `Bl` (4) → `Y`* (2) | `5` pts per group of `1+` field tokens |
| `35` | Individual (`+0`) | `Br+Br+G` (0) → `Br+G`* (3) → `G` (3) | `4` pts per tree of height `2` or `3` |
| `36` | Individual (`+0`) | `G` (0) → `Br+Br+G`* (3) → `G` (5) | `3` pts per tree of height `1` or `2`; `1` pt per tree of height `3` |
| `37` | Group (`+1`) | `Bldg` (0) → `G` (3) → `Bldg`* (3) | `4` pts per group of `1+` buildings (height-2 only) |
| `38` | Group (`+1`) | `Y` (0) → `Bldg` (3) → `Bldg`* (3) | `6` pts per group of `2+` buildings (height-2 only) |
| `39` | Individual (`+0`) | `Gr+Gr` (0) → `Gr+Gr+Gr`* (3) | `4` pts per mountain of height `2` or `3` (isolated included) |
| `40` | Individual (`+0`) | `Gr` (0) → `Gr+Gr`* (2) → `Gr` (3) | `3` pts per mountain of height `1` or `2`; `1` pt per mountain of height `3` (isolated included) |
| `41` | Group (`+1`) | `Br+G` (0) → `Bl`* (3) → `Br+G` (3) | `7` pts per group of `2+` water tokens |
| `42` | Individual (`+0`) | `Gr+Gr` (0) → `Bl`* (3) → `Bl` (3) | `2` pts per water token |

## Solo Mode

- Use the Central board Solo side (`3` spaces, `9` tokens drawn at setup) and `3` faceup Animal cards.
- End of turn: discard the remaining `6` tokens to the box (do not return them to the Pouch) and refill all `3` spaces with `3` tokens each. If you did not take an Animal card this turn, you may discard `1` faceup card and replace it from the draw pile.
- All other rules are unchanged.

**Solo Sun thresholds:**

- **Score:** `40` → 1, `70` → 2, `90` → 3, `110` → 4, `130` → 5, `140` → 6, `150` → 7, `160` → 8 Suns.
- **Board side:** Side A → `+1` Sun; Side B / C / D → `+0` Suns.
- **Nature's Spirit:** None → `+2` Suns; Group-scoring card → `+1` Sun; Individual-landscape card → `+0` Suns.

## BGA Parity Status

### Verified Against Live BGA Replays

- **Board geometry:** Side A (`23`), Side B (`25`), Side C (`26`, crater `(3, 2)`), Side D (`25`, 7 fixed non-arid hexes).
- **72-card catalog:** All Base (`1..=32`), Spirit (`33..=42`), Pulse (`43..=52`), Whisper (`53..=62`), and Sanctuary (`63..=72`) cards verified; `[6, 7]` = any height-2 Building; BGA `pointLocations` is descending vs ascending in `docs/cards_database.json`.
- **Dihedral-12 chirality:** Uniform 12-orientation symmetry (6 rotations + 6 mirror-rotations) matches all pattern cards including chiral Pulse cards.
- **Stacking & Sanctuaries:** Red max height 2 (non-Sanctuary); Sanctuary 4-high prefix-only stacking (including onto pre-existing base tokens and dual-held Sanctuaries); completed Sanctuary lock & exclusion from base/Spirit scoring; unfinished Sanctuary `(top_color, height)` base scoring; `3` pts/adj matching color; last-cube storage for color-matching Animal/Pulse cards.
- **Whispers:** Shuffled into Animal deck, counts toward 4-card hand limit, bidirectional co-occupancy with Animal/Spirit cubes, blocks further token stacking, scores `2` alone / `5` co-located.
- **Scoring & Tiebreaker:** Cyclic/branched River BFS-diameter, Side B Islands, Side C Buildings (`≥ 4` colors = `8` pts), Side D Trees (`2/4/9` non-arid/irrigated) & Fields (`6` pts for `≥ 1` non-arid/irrigated hex), all 10 Spirits (`#37/#38` height-2 Buildings only; `#39/#40` include isolated Mountains), `score_aux` = board-placed Animal + Pulse + Spirit + Whisper cubes (Sanctuary-stored cubes excluded).
- **Turn flow & refills:** Bag depletion completes the current round; Central board and river refills occur strictly at turn end; archive `undoRestoreDISAB` logs already prune undone moves; Spirit Turn 1 selection deals `2 × playerCount` cards at setup.

### Remaining Unobserved Edge Cases

1. Solo mode Turn 13 handling (`120` tokens = `13` full draws of `9` with `3` leftover) and Solo Spirit Sun icon classification on BGA.
2. `66`-cube shared reserve exhaustion (drafting when reserve cannot fill all card spaces).
3. Animal draw pile exhaustion and refill behavior when empty.
4. Adjacent completed Sanctuaries scoring each other's top token color.
