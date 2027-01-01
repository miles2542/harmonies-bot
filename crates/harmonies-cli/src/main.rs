mod human_eval;
mod human_match;
mod replay_parity;

use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use harmonies_core::{
    coord_to_idx, encode_obs_into, encode_obs_v1_into, run_crn_arena, ActiveCard, ArenaConfig,
    Board, BoardSide,
    Bot, GameConfig, GameState, GreedyTurnBot, HarmoniesNet, Hrm1Config, MacroSearchBot,
    MacroSearchConfig, NnOutput, NnPolicyBot, ObsV1, Phase, RandomBot, Rng, SearchBot,
    SearchConfig, SearchSession, StackState, CARDS, NUM_CARDS,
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

    // 1. ObsV1 & ObsV2 encode benchmarks
    let mut obs_buf = ObsV1::zeroed();
    let enc_iters = 20_000usize;
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for i in 0..enc_iters {
        let st = &states[i % states.len()];
        encode_obs_v1_into(st, true, st.phase == Phase::AwaitingRefill, &mut obs_buf);
        sink += obs_buf.global_feats[47];
    }
    let dt_enc_v1 = t0.elapsed().as_secs_f64();
    black_box(sink);
    println!(
        "ObsV1 encode    : {:>8.2} us/state ({:>9.0} states/sec, {} iters in {:.3}s)",
        dt_enc_v1 * 1e6 / enc_iters as f64,
        enc_iters as f64 / dt_enc_v1,
        enc_iters,
        dt_enc_v1
    );

    let t0_v2 = Instant::now();
    let mut sink_v2 = 0.0f32;
    for i in 0..enc_iters {
        let st = &states[i % states.len()];
        encode_obs_into(st, true, st.phase == Phase::AwaitingRefill, &mut obs_buf);
        sink_v2 += obs_buf.global_feats[47] + obs_buf.hero_hex[0][40];
    }
    let dt_enc_v2 = t0_v2.elapsed().as_secs_f64();
    black_box(sink_v2);
    println!(
        "ObsV2 encode    : {:>8.2} us/state ({:>9.0} states/sec, {} iters in {:.3}s)",
        dt_enc_v2 * 1e6 / enc_iters as f64,
        enc_iters as f64 / dt_enc_v2,
        enc_iters,
        dt_enc_v2
    );

    // Pre-encode 16 ObsV2 observations for HRM1 v2 NN eval benchmarks
    let mut obs_batch = Vec::with_capacity(16);
    for st in states.iter().take(16) {
        let mut o = ObsV1::zeroed();
        encode_obs_into(st, true, st.phase == Phase::AwaitingRefill, &mut o);
        obs_batch.push(o);
    }

    let presets = [
        ("base", Hrm1Config::base(), 500usize),
        ("medium", Hrm1Config::medium(), 250usize),
        ("large", Hrm1Config::large(), 100usize),
        ("xlarge", Hrm1Config::xlarge(), 50usize),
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

fn parse_config_preset(name: &str) -> Result<GameConfig, String> {
    match name {
        "2p-arena" => Ok(GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false)),
        "2p-base-a" => Ok(GameConfig::with_expansions(2, BoardSide::SideA, false, false, false, false)),
        "2p-spirit-a" => Ok(GameConfig::with_expansions(2, BoardSide::SideA, true, false, false, false)),
        "2p-crescendo-c" => Ok(GameConfig::with_expansions(2, BoardSide::SideC, false, true, true, true)),
        "2p-crescendo-d" => Ok(GameConfig::with_expansions(2, BoardSide::SideD, false, true, true, true)),
        "3p-crescendo" => Ok(GameConfig::with_expansions(3, BoardSide::SideC, false, true, true, true)),
        "4p-crescendo" => Ok(GameConfig::with_expansions(4, BoardSide::SideC, false, true, true, true)),
        "4p-base-a" => Ok(GameConfig::with_expansions(4, BoardSide::SideA, false, false, false, false)),
        "1p-solo" => Ok(GameConfig::with_expansions(1, BoardSide::SideA, false, false, false, false)),
        other => Err(format!(
            "unknown config preset '{other}' (expected 2p-arena | 2p-base-a | 2p-spirit-a | 2p-crescendo-c | 2p-crescendo-d | 3p-crescendo | 4p-crescendo | 4p-base-a | 1p-solo)"
        )),
    }
}

fn load_model_spec(spec: &str) -> Result<HarmoniesNet, String> {
    match spec {
        "random-base" => Ok(HarmoniesNet::init_random(Hrm1Config::base(), 0xCAFE_BABE)),
        "random-medium" => Ok(HarmoniesNet::init_random(Hrm1Config::medium(), 0xCAFE_BABE)),
        "random-large" => Ok(HarmoniesNet::init_random(Hrm1Config::large(), 0xCAFE_BABE)),
        "random-xlarge" => Ok(HarmoniesNet::init_random(Hrm1Config::xlarge(), 0xCAFE_BABE)),
        path => {
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read weights file '{path}': {e}"))?;
            HarmoniesNet::from_hrm1_bytes(&bytes)
                .map_err(|e| format!("failed to load HRM1 weights '{path}': {e:?}"))
        }
    }
}

pub(crate) enum ParsedBotSpec {
    Random,
    Greedy,
    Nn(HarmoniesNet),
    Search(HarmoniesNet, SearchConfig),
    Macro(HarmoniesNet, MacroSearchConfig),
}

pub(crate) fn parse_bot_spec(spec: &str) -> Result<ParsedBotSpec, String> {
    if spec == "random" {
        return Ok(ParsedBotSpec::Random);
    }
    if spec == "greedy" {
        return Ok(ParsedBotSpec::Greedy);
    }
    if let Some(rest) = spec.strip_prefix("nn:") {
        let mut use_int8 = false;
        let mut path_parts: Vec<&str> = Vec::new();
        for part in rest.split(':') {
            if let Some(v) = part.strip_prefix("int8=") {
                use_int8 = match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(format!("invalid int8='{v}' in '{spec}'")),
                };
            } else {
                path_parts.push(part);
            }
        }
        let model_path = path_parts.join(":");
        return Ok(ParsedBotSpec::Nn(load_model_spec(&model_path)?.with_int8(use_int8)));
    }
    if let Some(rest) = spec.strip_prefix("search:") {
        let mut cfg = SearchConfig::default();
        let mut use_int8 = false;
        let mut path_parts: Vec<&str> = Vec::new();
        for part in rest.split(':') {
            if let Some(v) = part.strip_prefix("sims=") {
                cfg.sims = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid sims='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("worlds=") {
                cfg.num_worlds = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid worlds='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("c_puct=") {
                cfg.c_puct = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid c_puct='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("reuse=") {
                cfg.reuse_subtree = match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(format!("invalid reuse='{v}' in '{spec}'")),
                };
            } else if let Some(v) = part.strip_prefix("min_new_sims=") {
                cfg.min_new_sims = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid min_new_sims='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("int8=") {
                use_int8 = match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(format!("invalid int8='{v}' in '{spec}'")),
                };
            } else {
                path_parts.push(part);
            }
        }
        let model_path = path_parts.join(":");
        return Ok(ParsedBotSpec::Search(
            load_model_spec(&model_path)?.with_int8(use_int8),
            cfg,
        ));
    }
    if let Some(rest) = spec.strip_prefix("macro:") {
        let mut cfg = MacroSearchConfig::reanalyze_std();
        let mut use_int8 = false;
        let mut path_parts: Vec<&str> = Vec::new();
        for part in rest.split(':') {
            if let Some(v) = part.strip_prefix("preset=") {
                cfg = match v {
                    "reanalyze_fast" => MacroSearchConfig::reanalyze_fast(),
                    "reanalyze_std" => MacroSearchConfig::reanalyze_std(),
                    "live_2s" | "live_fast_2s" => MacroSearchConfig::live_fast_2s(),
                    "live_5s" | "live_fast_5s" => MacroSearchConfig::live_fast_5s(),
                    "live_15s" | "live_deep_15s" => MacroSearchConfig::live_deep_15s(),
                    "live_45s" | "live_deep_45s" => MacroSearchConfig::live_deep_45s(),
                    "strong_1050" => MacroSearchConfig::strong_1050(),
                    "strong_2s" => MacroSearchConfig::strong_2s(),
                    "strong_deep" => MacroSearchConfig::strong_deep(),
                    _ => return Err(format!("invalid preset='{v}' in '{spec}'")),
                };
            } else if let Some(v) = part.strip_prefix("evals=") {
                let evals = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid evals='{v}' in '{spec}'"))?;
                cfg.eval_budget = evals;
                cfg.max_sims = evals.saturating_mul(2);
            } else if let Some(v) = part.strip_prefix("w_root=") {
                cfg.w_root = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid w_root='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("k_root=") {
                cfg.k_root = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid k_root='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("w_d1=") {
                cfg.w_int_d1 = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid w_d1='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("k_d1=") {
                cfg.k_int_d1 = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid k_d1='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("w_deep=") {
                cfg.w_int_deep = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid w_deep='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("k_deep=") {
                cfg.k_int_deep = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid k_deep='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("tau=") {
                cfg.tau_macro = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid tau='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("r_max=") {
                cfg.max_refill_children = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid r_max='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("strat=") {
                cfg.stratify_holes_ply1 = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid strat='{v}' in '{spec}'"))?;
            } else if let Some(v) = part.strip_prefix("int8=") {
                use_int8 = match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(format!("invalid int8='{v}' in '{spec}'")),
                };
            } else {
                path_parts.push(part);
            }
        }
        let model_path = path_parts.join(":");
        return Ok(ParsedBotSpec::Macro(
            load_model_spec(&model_path)?.with_int8(use_int8),
            cfg,
        ));
    }
    Err(format!(
        "unknown bot spec '{spec}' (expected random | greedy | nn:<path> | search:<path>[:sims=64] | macro:<path>[:evals=350])"
    ))
}

pub(crate) struct OwnedBot<'a> {
    inner: Box<dyn Bot + 'a>,
}

impl<'a> Bot for OwnedBot<'a> {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16 {
        self.inner.select_action(state, rng)
    }
}

pub(crate) fn instantiate_bot<'a>(spec: &'a ParsedBotSpec) -> OwnedBot<'a> {
    match spec {
        ParsedBotSpec::Random => OwnedBot {
            inner: Box::new(RandomBot),
        },
        ParsedBotSpec::Greedy => OwnedBot {
            inner: Box::new(GreedyTurnBot),
        },
        ParsedBotSpec::Nn(net) => OwnedBot {
            inner: Box::new(NnPolicyBot::new(net, 0.0)),
        },
        ParsedBotSpec::Search(net, cfg) => OwnedBot {
            inner: Box::new(SearchBot::new(net, *cfg)),
        },
        ParsedBotSpec::Macro(net, cfg) => OwnedBot {
            inner: Box::new(MacroSearchBot::new(net, *cfg)),
        },
    }
}

fn run_arena_cmd(args: &[String]) -> Result<(), String> {
    let mut hero_s: Option<String> = None;
    let mut opp_s: Option<String> = None;
    let mut cfg_s = "2p-arena".to_string();
    let mut num_seeds = 20u32;
    let mut base_seed = 42u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--hero" => {
                i += 1;
                hero_s = args.get(i).cloned();
            }
            "--opp" => {
                i += 1;
                opp_s = args.get(i).cloned();
            }
            "--config" => {
                i += 1;
                cfg_s = args
                    .get(i)
                    .cloned()
                    .ok_or_else(|| "missing value for --config".to_string())?;
            }
            "--seeds" => {
                i += 1;
                num_seeds = args
                    .get(i)
                    .ok_or_else(|| "missing value for --seeds".to_string())?
                    .parse::<u32>()
                    .map_err(|_| "invalid --seeds value".to_string())?;
            }
            "--seed" => {
                i += 1;
                base_seed = args
                    .get(i)
                    .ok_or_else(|| "missing value for --seed".to_string())?
                    .parse::<u64>()
                    .map_err(|_| "invalid --seed value".to_string())?;
            }
            other => return Err(format!("unknown flag '{other}' for arena")),
        }
        i += 1;
    }

    let hero_str = hero_s.ok_or_else(|| {
        "usage: harmonies-cli arena --hero <spec> --opp <spec> [--config <preset>] [--seeds <N>] [--seed <S>]".to_string()
    })?;
    let opp_str = opp_s.ok_or_else(|| {
        "usage: harmonies-cli arena --hero <spec> --opp <spec> [--config <preset>] [--seeds <N>] [--seed <S>]".to_string()
    })?;

    let game_config = parse_config_preset(&cfg_s)?;
    let hero_parsed = parse_bot_spec(&hero_str)?;
    let opp_parsed = parse_bot_spec(&opp_str)?;
    let mut hero_bot = instantiate_bot(&hero_parsed);
    let mut opp_bot = instantiate_bot(&opp_parsed);

    let t0 = Instant::now();
    let res = run_crn_arena(
        ArenaConfig {
            game_config,
            num_seeds,
            base_seed,
        },
        &mut hero_bot,
        &mut opp_bot,
    );
    let dt = t0.elapsed().as_secs_f64();

    println!(
        "arena ({cfg_s}, {} games across {num_seeds} CRN seeds, {:.2}s):",
        res.games_played, dt
    );
    println!("  hero={hero_str} vs opp={opp_str}");
    println!(
        "  WinRate : {:.2}% ({:.1}/{}) | Elo {:+.1} (95% CI [{:+.1}, {:+.1}])",
        res.hero_win_rate * 100.0,
        res.hero_wins,
        res.games_played,
        res.elo_delta,
        res.elo_ci95_low,
        res.elo_ci95_high
    );
    println!(
        "  Scores  : hero={:.2} | opp={:.2} | margin={:+.2} | mean_turns={:.1}",
        res.hero_mean_score, res.opp_mean_score, res.mean_score_margin, res.mean_turns
    );
    Ok(())
}

fn run_search_bench_cmd(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: harmonies-cli search-bench <path.hrm1 | random-base> [--sims 64] [--worlds 1] [--positions 16]"
                .to_string(),
        );
    }
    let model_spec = &args[0];
    let mut sims = 64u32;
    let mut worlds = 1u32;
    let mut positions = 16usize;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--sims" => {
                i += 1;
                sims = args
                    .get(i)
                    .ok_or_else(|| "missing value for --sims".to_string())?
                    .parse::<u32>()
                    .map_err(|_| "invalid --sims".to_string())?;
            }
            "--worlds" => {
                i += 1;
                worlds = args
                    .get(i)
                    .ok_or_else(|| "missing value for --worlds".to_string())?
                    .parse::<u32>()
                    .map_err(|_| "invalid --worlds".to_string())?;
            }
            "--positions" => {
                i += 1;
                positions = args
                    .get(i)
                    .ok_or_else(|| "missing value for --positions".to_string())?
                    .parse::<usize>()
                    .map_err(|_| "invalid --positions".to_string())?;
            }
            other => return Err(format!("unknown flag '{other}' for search-bench")),
        }
        i += 1;
    }

    let net = load_model_spec(model_spec)?;
    let configs = [
        GameConfig::with_expansions(2, BoardSide::SideA, true, false, false, false),
        GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false),
        GameConfig::with_expansions(2, BoardSide::SideC, false, true, true, true),
        GameConfig::with_expansions(3, BoardSide::SideD, false, true, true, true),
    ];

    let mut rng = Rng::new(0x5EA1_C801);
    let mut states = Vec::with_capacity(positions);
    let mut greedy = GreedyTurnBot;
    for idx in 0..positions {
        let cfg = configs[idx % configs.len()];
        let mut st = GameState::new_game(cfg, &mut rng);
        let target_steps = 12 + (idx % 24);
        for _ in 0..target_steps {
            if st.phase == Phase::GameOver {
                break;
            }
            if st.phase == Phase::AwaitingRefill {
                st.apply_refill(&mut rng);
                continue;
            }
            let act = greedy.select_action(&st, &mut rng);
            st.apply_action(act);
        }
        while st.phase == Phase::AwaitingRefill {
            st.apply_refill(&mut rng);
        }
        if st.phase != Phase::GameOver {
            states.push(st);
        }
    }

    let scfg = SearchConfig {
        sims,
        num_worlds: worlds,
        ..SearchConfig::default()
    };

    let t0 = Instant::now();
    let mut total_sims = 0u64;
    let mut total_evals = 0u64;
    let mut sink = 0u64;
    for (idx, st) in states.iter().enumerate() {
        let mut sess = SearchSession::new(*st, &net, scfg, 1000 + idx as u64);
        let adv = sess.finish(&net);
        total_sims += adv.sims_done as u64;
        total_evals += adv.nn_evals as u64;
        sink = sink.wrapping_add(adv.best_action as u64);
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(sink);

    let n = states.len().max(1) as f64;
    println!(
        "search-bench (model={model_spec}, positions={}, sims={sims}, worlds={worlds}):",
        states.len()
    );
    println!(
        "  ms/move={:.2} | sims/sec={:.0} | nn_evals/move={:.1} | total_time={:.3}s",
        dt * 1000.0 / n,
        total_sims as f64 / dt.max(1e-9),
        total_evals as f64 / n,
        dt
    );
    Ok(())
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
        Some("arena") => run_arena_cmd(&args[2..]),
        Some("search-bench") => run_search_bench_cmd(&args[2..]),
        Some("human-eval") => human_eval::run_human_eval(&args[2..]),
        Some("human-match") => human_match::run_human_match(&args[2..]),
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
                "subcommands: verify-catalog | score-parity | replay-parity <path> | arena | search-bench | human-eval | human-match | bench | bench-nn"
            );
            Ok(())
        }
        Some(other) => Err(format!(
            "unknown subcommand '{other}' (expected verify-catalog | score-parity | replay-parity | arena | search-bench | human-eval | human-match | bench | bench-nn)"
        )),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
