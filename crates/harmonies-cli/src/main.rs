mod replay_parity;

use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use harmonies_core::{
    coord_to_idx, encode_obs_v1_into, ActiveCard, Board, BoardSide, GameConfig, GameState,
    HarmoniesNet, Hrm1Config, NnOutput, ObsV1, Phase, Rng, StackState, CARDS, NUM_CARDS,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct CatalogPatternStep {
    colors: Vec<u8>,
    position: u8,
    #[serde(rename = "allowCube")]
    allow_cube: bool,
}

#[derive(Deserialize)]
struct CatalogCard {
    #[serde(rename = "type")]
    card_type: u8,
    type_arg: u8,
    #[serde(default)]
    colors: Vec<u8>,
    #[serde(rename = "pointLocations")]
    point_locations: Vec<u8>,
    pattern: Vec<CatalogPatternStep>,
    #[serde(rename = "isSpirit")]
    is_spirit: bool,
    #[serde(rename = "isWhisper", default)]
    is_whisper: bool,
    #[serde(rename = "isSanctuary", default)]
    is_sanctuary: bool,
}

#[derive(Deserialize)]
struct Manifest {
    cases: Vec<ManifestCase>,
}

#[derive(Deserialize)]
struct ManifestCase {
    name: String,
    snapshot: String,
    expected: BTreeMap<String, u16>,
}

#[derive(Deserialize)]
struct FixtureSnapshot {
    #[serde(rename = "boardSide")]
    board_side: String,
    players: Vec<FixturePlayer>,
}

#[derive(Deserialize)]
struct FixturePlayer {
    #[serde(rename = "playerId")]
    player_id: String,
    cells: Vec<FixtureCell>,
    #[serde(rename = "activeCards")]
    active_cards: Vec<FixtureCard>,
    #[serde(rename = "completedCards")]
    completed_cards: Vec<FixtureCard>,
}

#[derive(Deserialize)]
struct FixtureCell {
    coord: FixtureCoord,
    stack: FixtureStack,
    #[serde(rename = "lockedByCube")]
    locked_by_cube: bool,
}

#[derive(Deserialize)]
struct FixtureCoord {
    col: u8,
    row: u8,
}

#[derive(Deserialize)]
struct FixtureStack {
    tokens: Vec<String>,
}

#[derive(Deserialize)]
struct FixtureCard {
    #[serde(rename = "typeArg")]
    type_arg: u8,
    #[serde(rename = "remainingCubes")]
    remaining_cubes: u8,
    #[serde(rename = "isSpirit")]
    is_spirit: bool,
}

fn parse_stack(tokens: &[String]) -> Result<StackState, String> {
    let refs: Vec<&str> = tokens.iter().map(|s| s.as_str()).collect();
    match refs.as_slice() {
        [] => Ok(StackState::Empty),
        ["water"] => Ok(StackState::Water),
        ["mountain"] => Ok(StackState::Mountain1),
        ["mountain", "mountain"] => Ok(StackState::Mountain2),
        ["mountain", "mountain", "mountain"] => Ok(StackState::Mountain3),
        ["trunk"] => Ok(StackState::Trunk1),
        ["trunk", "trunk"] => Ok(StackState::Trunk2),
        ["foliage"] => Ok(StackState::Tree1),
        ["trunk", "foliage"] => Ok(StackState::Tree2),
        ["trunk", "trunk", "foliage"] => Ok(StackState::Tree3),
        ["field"] => Ok(StackState::Field),
        ["building"] => Ok(StackState::Red1),
        ["mountain", "building"] => Ok(StackState::BuildingGrey),
        ["trunk", "building"] => Ok(StackState::BuildingBrown),
        ["building", "building"] => Ok(StackState::BuildingRed),
        _ => Err(format!("unrecognized token stack: {tokens:?}")),
    }
}

fn verify_catalog() -> Result<(), String> {
    let raw = fs::read_to_string("docs/cards_database.json")
        .map_err(|e| format!("failed to read docs/cards_database.json: {e}"))?;
    let map: BTreeMap<String, CatalogCard> =
        serde_json::from_str(&raw).map_err(|e| format!("invalid cards_database.json: {e}"))?;
    if map.len() != NUM_CARDS {
        return Err(format!(
            "expected {NUM_CARDS} cards in catalog JSON, got {}",
            map.len()
        ));
    }
    for i in 1..=NUM_CARDS as u8 {
        let jc = map
            .get(&i.to_string())
            .ok_or_else(|| format!("missing card {i} in JSON"))?;
        let rc = &CARDS[(i - 1) as usize];
        if jc.type_arg != rc.type_arg {
            return Err(format!("card {i}: type_arg mismatch"));
        }
        if jc.card_type != rc.card_type {
            return Err(format!("card {i}: type mismatch"));
        }
        if jc.is_spirit != rc.is_spirit {
            return Err(format!("card {i}: isSpirit mismatch"));
        }
        if jc.is_whisper != rc.is_whisper {
            return Err(format!("card {i}: isWhisper mismatch"));
        }
        if jc.is_sanctuary != rc.is_sanctuary {
            return Err(format!("card {i}: isSanctuary mismatch"));
        }
        let mut expected_colors_mask = 0u8;
        for &c_arg in &jc.colors {
            if let Some(col) = harmonies_core::Color::from_bga_type_arg(c_arg) {
                expected_colors_mask |= 1u8 << (col as u8);
            }
        }
        if expected_colors_mask != rc.colors_mask {
            return Err(format!(
                "card {i}: colors_mask mismatch json={expected_colors_mask:#x} core={:#x}",
                rc.colors_mask
            ));
        }
        let rpts: Vec<u8> = rc.point_locations[..rc.point_len as usize].to_vec();
        if jc.is_sanctuary {
            if !rpts.is_empty() {
                return Err(format!("card {i}: expected empty core pointLocations for Sanctuary"));
            }
        } else if jc.point_locations != rpts {
            return Err(format!(
                "card {i}: pointLocations mismatch json={:?} core={rpts:?}",
                jc.point_locations
            ));
        }
        if jc.pattern.len() != rc.pattern_len as usize {
            return Err(format!("card {i}: pattern length mismatch"));
        }
        for (si, js) in jc.pattern.iter().enumerate() {
            let rs = rc.pattern[si];
            let rcols: Vec<u8> = rs.colors[..rs.color_len as usize].to_vec();
            if js.colors != rcols || js.position != rs.position || js.allow_cube != rs.allow_cube {
                return Err(format!(
                    "card {i} step {si}: mismatch json=({:?},{},{}) core=({rcols:?},{},{})",
                    js.colors, js.position, js.allow_cube, rs.position, rs.allow_cube
                ));
            }
        }
    }
    println!("verify-catalog: OK (all {NUM_CARDS} cards match docs/cards_database.json)");
    Ok(())
}

fn score_parity() -> Result<(), String> {
    let dir = Path::new("fixtures/score_parity");
    let manifest_raw = fs::read_to_string(dir.join("manifest.json"))
        .map_err(|e| format!("failed to read manifest.json: {e}"))?;
    let manifest: Manifest =
        serde_json::from_str(&manifest_raw).map_err(|e| format!("invalid manifest.json: {e}"))?;

    let mut total_checks = 0usize;
    let mut failures = 0usize;

    for case in &manifest.cases {
        let snap_raw = fs::read_to_string(dir.join(&case.snapshot))
            .map_err(|e| format!("failed to read {}: {e}", case.snapshot))?;
        let snap: FixtureSnapshot = serde_json::from_str(&snap_raw)
            .map_err(|e| format!("invalid {}: {e}", case.snapshot))?;
        let side = match snap.board_side.as_str() {
            "sideA" => BoardSide::SideA,
            "sideB" => BoardSide::SideB,
            other => return Err(format!("unknown boardSide {other}")),
        };

        for player in &snap.players {
            let expected = *case
                .expected
                .get(&player.player_id)
                .ok_or_else(|| format!("missing expected score for {}", player.player_id))?;

            let mut board = Board::new(side);
            for cell in &player.cells {
                // Skip legacy dummy cells outside Side A geometry ((1,4), (3,4)).
                let Some(hex) = coord_to_idx(side, cell.coord.col, cell.coord.row) else {
                    if !cell.stack.tokens.is_empty() {
                        return Err(format!(
                            "{} {}: non-empty token stack at out-of-board ({},{})",
                            case.name, player.player_id, cell.coord.col, cell.coord.row
                        ));
                    }
                    continue;
                };
                let st = parse_stack(&cell.stack.tokens)?;
                board.set_cell(side, hex, st, cell.locked_by_cube);
            }

            let mut active = [ActiveCard::default(); 4];
            let mut active_idx = 0usize;
            let mut completed_pts = 0u16;
            let mut spirit_card = 0u8;
            let mut spirit_settled = false;

            for c in &player.active_cards {
                if c.is_spirit {
                    spirit_card = c.type_arg;
                    spirit_settled = c.remaining_cubes == 0;
                } else {
                    active[active_idx] = ActiveCard {
                        card_id: c.type_arg,
                        remaining_cubes: c.remaining_cubes,
                    };
                    active_idx += 1;
                }
            }
            for c in &player.completed_cards {
                if c.is_spirit {
                    spirit_card = c.type_arg;
                    spirit_settled = true;
                } else {
                    let def = harmonies_core::get_card(c.type_arg);
                    completed_pts += def.point_locations[(def.point_len - 1) as usize] as u16;
                }
            }

            let got = harmonies_core::score_player(
                &board,
                side,
                &active,
                completed_pts,
                spirit_card,
                spirit_settled,
            );
            total_checks += 1;
            if got.total == expected {
                println!(
                    "  OK   {} {}: {} (T={} M={} F={} B={} W={} A={} S={} cubes={})",
                    case.name,
                    player.player_id,
                    got.total,
                    got.trees,
                    got.mountains,
                    got.fields,
                    got.buildings,
                    got.water,
                    got.animals,
                    got.spirit,
                    got.cubes_placed
                );
            } else {
                failures += 1;
                println!(
                    "  FAIL {} {}: got {} expected {} (T={} M={} F={} B={} W={} A={} S={})",
                    case.name,
                    player.player_id,
                    got.total,
                    expected,
                    got.trees,
                    got.mountains,
                    got.fields,
                    got.buildings,
                    got.water,
                    got.animals,
                    got.spirit
                );
            }
        }
    }

    if failures > 0 {
        return Err(format!("score-parity failed: {failures}/{total_checks} mismatches"));
    }
    println!("score-parity: OK ({total_checks}/{total_checks} exact matches)");
    Ok(())
}

fn bench() {
    println!(
        "sizes: Board={}B, PlayerState={}B, GameState={}B",
        std::mem::size_of::<Board>(),
        std::mem::size_of::<harmonies_core::PlayerState>(),
        std::mem::size_of::<GameState>()
    );
    // 1. Score throughput on realistic mid/endgame board.
    let side = BoardSide::SideA;
    let mut b = Board::new(side);
    let states = [
        StackState::Water,
        StackState::Water,
        StackState::Mountain3,
        StackState::Mountain2,
        StackState::Tree3,
        StackState::Tree2,
        StackState::Tree1,
        StackState::Field,
        StackState::Field,
        StackState::BuildingGrey,
        StackState::BuildingBrown,
        StackState::BuildingRed,
        StackState::Water,
        StackState::Water,
        StackState::Water,
        StackState::Field,
        StackState::Field,
        StackState::Mountain3,
        StackState::Tree2,
        StackState::Trunk1,
    ];
    for (i, &st) in states.iter().enumerate() {
        b.set_cell(side, i as u8, st, i % 3 == 0);
    }
    let active = [
        ActiveCard { card_id: 29, remaining_cubes: 2 },
        ActiveCard { card_id: 28, remaining_cubes: 1 },
        ActiveCard::default(),
        ActiveCard::default(),
    ];
    let score_iters = 500_000u64;
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..score_iters {
        sink = sink.wrapping_add(
            harmonies_core::score_player(&b, side, &active, 25, 33, true).total as u64,
        );
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(sink);
    println!(
        "score_player: {:.2}M scores/sec ({:.3}s for {})",
        score_iters as f64 / dt / 1e6,
        dt,
        score_iters
    );

    // 2. Full random playouts across base, Arena, and Crescendo configs.
    let configs = [
        ("2P Side A Spirit", GameConfig::new(2, BoardSide::SideA, true), 4_000u64),
        ("2P Side B Spirit", GameConfig::new(2, BoardSide::SideB, true), 4_000u64),
        ("4P Side A", GameConfig::new(4, BoardSide::SideA, false), 4_000u64),
        ("1P Solo", GameConfig::new(1, BoardSide::SideA, false), 6_000u64),
        ("2P Side C Cresc", GameConfig::crescendo(2, BoardSide::SideC, true), 4_000u64),
        ("2P Side D Cresc", GameConfig::crescendo(2, BoardSide::SideD, true), 4_000u64),
        ("4P Side C Cresc", GameConfig::crescendo(4, BoardSide::SideC, true), 2_000u64),
    ];

    for (label, cfg, games) in configs {
        let mut rng = Rng::new(0xBEEF_1234_5678_9ABC);
        let mut steps = 0u64;
        let mut total_score = 0u64;
        let t = Instant::now();
        for _ in 0..games {
            let mut st = GameState::new_game(cfg, &mut rng);
            while st.phase != Phase::GameOver {
                if st.phase == Phase::AwaitingRefill {
                    st.apply_refill(&mut rng);
                    continue;
                }
                let mask = st.legal_actions();
                let cnt = mask.count();
                let pick = rng.gen_range(cnt as usize) as u32;
                let a = mask.nth_set(pick).unwrap();
                st.apply_action(a);
                steps += 1;
            }
            total_score += st.score_player(0).total as u64;
        }
        let elapsed = t.elapsed().as_secs_f64();
        black_box(total_score);
        println!(
            "{label:18}: {:>8.0} games/sec | {:>6.2}M micro-steps/sec ({} games, {} steps in {:.3}s)",
            games as f64 / elapsed,
            steps as f64 / elapsed / 1e6,
            games,
            steps,
            elapsed
        );
    }
}

fn bench_nn() {
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    let mut states = Vec::with_capacity(64);
    let cfgs = [
        GameConfig::new(2, BoardSide::SideA, true),
        GameConfig::with_expansions(2, BoardSide::SideB, true, true, false, false),
        GameConfig::crescendo(2, BoardSide::SideC, true),
        GameConfig::crescendo(4, BoardSide::SideD, true),
    ];
    for &cfg in &cfgs {
        for _ in 0..16 {
            let mut st = GameState::new_game(cfg, &mut rng);
            for _ in 0..35 {
                if st.phase == Phase::GameOver {
                    break;
                }
                if st.phase == Phase::AwaitingRefill {
                    st.apply_refill(&mut rng);
                    continue;
                }
                let m = st.canonical_actions();
                let pick = rng.gen_range(m.count() as usize) as u32;
                st.apply_action(m.nth_set(pick).unwrap());
            }
            if st.phase != Phase::GameOver {
                states.push(st);
            }
        }
    }

    // 1. ObsV1 encode benchmark
    let mut obs_buf = ObsV1::zeroed();
    let enc_iters = 20_000usize;
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for i in 0..enc_iters {
        let st = &states[i % states.len()];
        encode_obs_v1_into(st, true, st.phase == Phase::AwaitingRefill, &mut obs_buf);
        sink += obs_buf.global_feats[47];
    }
    let dt_enc = t0.elapsed().as_secs_f64();
    black_box(sink);
    println!(
        "ObsV1 encode    : {:>8.2} us/state ({:>9.0} states/sec, {} iters in {:.3}s)",
        dt_enc * 1e6 / enc_iters as f64,
        enc_iters as f64 / dt_enc,
        enc_iters,
        dt_enc
    );

    // Pre-encode 16 observations for NN eval benchmarks
    let mut obs_batch = Vec::with_capacity(16);
    for st in states.iter().take(16) {
        let mut o = ObsV1::zeroed();
        encode_obs_v1_into(st, true, st.phase == Phase::AwaitingRefill, &mut o);
        obs_batch.push(o);
    }

    let presets = [
        ("base", Hrm1Config::base(), 500usize),
        ("medium", Hrm1Config::medium(), 250usize),
        ("large", Hrm1Config::large(), 100usize),
    ];
    for (name, cfg, iters) in presets {
        let params = cfg.expected_param_count().unwrap();
        let net = HarmoniesNet::init_random(cfg, 0xCAFE_BABE);
        let mut scratch = net.make_scratch();
        let mut out = NnOutput::zeroed();

        // Warmup
        net.forward_into(&obs_batch[0], true, &mut scratch, &mut out);

        // Single-eval
        let t1 = Instant::now();
        let mut acc = 0.0f32;
        for i in 0..iters {
            net.forward_into(&obs_batch[i % obs_batch.len()], true, &mut scratch, &mut out);
            acc += out.v_dec_win[0] + out.policy_logits[0];
        }
        let dt_single = t1.elapsed().as_secs_f64();
        black_box(acc);

        // Batch-16 sequential eval
        let batch_rounds = (iters / 16).max(4);
        let t2 = Instant::now();
        let mut acc2 = 0.0f32;
        for _ in 0..batch_rounds {
            for o in &obs_batch {
                net.forward_into(o, true, &mut scratch, &mut out);
                acc2 += out.v_dec_win[0];
            }
        }
        let dt_batch = t2.elapsed().as_secs_f64();
        black_box(acc2);
        let batch_evals = batch_rounds * obs_batch.len();

        println!(
            "HRM1 {:6} ({:>4.2}M, {:>4.2}MB f16) | single: {:>7.1} us/eval ({:>6.0}/s) | batch-16: {:>7.1} us/eval ({:>6.0}/s)",
            name,
            params as f64 / 1e6,
            (64 + params * 2) as f64 / (1024.0 * 1024.0),
            dt_single * 1e6 / iters as f64,
            iters as f64 / dt_single,
            dt_batch * 1e6 / batch_evals as f64,
            batch_evals as f64 / dt_batch
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let res = match args.get(1).map(|s| s.as_str()) {
        Some("verify-catalog") => verify_catalog(),
        Some("score-parity") => score_parity(),
        Some("replay-parity") => match args.get(2) {
            Some(p) => replay_parity::run_replay_parity(p),
            None => Err("usage: harmonies-cli replay-parity <file-or-dir>".to_string()),
        },
        Some("bench") => {
            bench();
            Ok(())
        }
        Some("bench-nn") => {
            bench_nn();
            Ok(())
        }
        None => {
            println!("harmonies-cli {}", harmonies_core::CRATE_VERSION);
            println!(
                "subcommands: verify-catalog | score-parity | replay-parity <path> | bench | bench-nn"
            );
            Ok(())
        }
        Some(other) => Err(format!(
            "unknown subcommand '{other}' (expected verify-catalog | score-parity | replay-parity | bench | bench-nn)"
        )),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
