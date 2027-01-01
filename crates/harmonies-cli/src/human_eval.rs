use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use harmonies_core::{
    encode_obs_into_version, HarmoniesNet, Hrm1Config, NnOutput, ObsV1, DRAFT_RIVER_BASE,
    DRAFT_SANCTUARY_BASE, END_TURN_ACTION, NUM_ACTIONS, PICK_GROUP_BASE, PLACE_TOKEN_BASE,
    SCORE_PMF_BINS, SCORE_PMF_MIN, SCORE_PMF_STEP, SETTLE_CUBE_BASE, STORE_SANCTUARY_CUBE_BASE,
};
use serde_json::Value;

use crate::replay_parity::{collect_replay_files, parse_and_step_replay};

const FAMILY_NAMES: [&str; 8] = [
    "ChooseSpirit",
    "PickGroup",
    "DraftRiver",
    "DraftSanctuary",
    "PlaceToken",
    "SettleCube",
    "StoreSanctuaryCube",
    "EndTurn",
];

#[inline]
fn action_family_idx(a: u16) -> usize {
    let idx = a as usize;
    if idx < PICK_GROUP_BASE {
        0
    } else if idx < DRAFT_RIVER_BASE {
        1
    } else if idx < DRAFT_SANCTUARY_BASE {
        2
    } else if idx < PLACE_TOKEN_BASE {
        3
    } else if idx < SETTLE_CUBE_BASE {
        4
    } else if idx < STORE_SANCTUARY_CUBE_BASE {
        5
    } else if idx < END_TURN_ACTION {
        6
    } else {
        7
    }
}

#[derive(Default)]
struct FamilyStats {
    count: usize,
    top1: usize,
    top3: usize,
    nll_sum: f64,
}

#[derive(Default)]
struct ValueStats {
    count: usize,
    brier_sum: f64,
    logloss_sum: f64,
    pmf_mae_sum: f64,
    pmf_count: usize,
}

fn load_net(spec: &str) -> Result<HarmoniesNet, String> {
    match spec {
        "random-base" => Ok(HarmoniesNet::init_random(Hrm1Config::base(), 0x1234_5678)),
        "random-medium" => Ok(HarmoniesNet::init_random(Hrm1Config::medium(), 0x1234_5678)),
        "random-large" => Ok(HarmoniesNet::init_random(Hrm1Config::large(), 0x1234_5678)),
        "random-xlarge" => Ok(HarmoniesNet::init_random(Hrm1Config::xlarge(), 0x1234_5678)),
        path => {
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read weights file '{path}': {e}"))?;
            HarmoniesNet::from_hrm1_bytes(&bytes)
                .map_err(|e| format!("failed to load HRM1 weights '{path}': {e:?}"))
        }
    }
}

fn load_split_filter(manifest_path: &str, split_name: &str) -> Result<HashSet<String>, String> {
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("failed to read manifest '{manifest_path}': {e}"))?;
    let v: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in '{manifest_path}': {e}"))?;
    let arr = v
        .get("splits")
        .and_then(|s| s.get(split_name))
        .or_else(|| v.get(split_name))
        .and_then(|a| a.as_array())
        .ok_or_else(|| format!("split '{split_name}' not found in '{manifest_path}'"))?;
    let mut set = HashSet::new();
    for item in arr {
        if let Some(s) = item.as_str() {
            set.insert(s.to_string());
        } else if let Some(n) = item.as_u64() {
            set.insert(n.to_string());
        } else if let Some(obj) = item.as_object() {
            if let Some(tid) = obj.get("tableId") {
                if let Some(s) = tid.as_str() {
                    set.insert(s.to_string());
                } else if let Some(n) = tid.as_u64() {
                    set.insert(n.to_string());
                }
            }
        }
    }
    Ok(set)
}

fn eval_value_and_pmf(
    stats: &mut ValueStats,
    np: usize,
    ap: usize,
    win_logits: &[f32; 4],
    pmf_logits: &[[f32; SCORE_PMF_BINS]; 4],
    final_win_targets: &[f32; 4],
    final_scores: &[f32; 4],
) {
    if np >= 2 {
        let mut max_l = f32::NEG_INFINITY;
        for r in 0..np {
            if win_logits[r] > max_l {
                max_l = win_logits[r];
            }
        }
        let mut sum_e = 0.0f64;
        let mut probs = [0.0f64; 4];
        for r in 0..np {
            let e = ((win_logits[r] - max_l) as f64).exp();
            probs[r] = e;
            sum_e += e;
        }
        for r in 0..np {
            probs[r] /= sum_e.max(1e-12);
        }
        let mut brier = 0.0f64;
        let mut ll = 0.0f64;
        for r in 0..np {
            let abs_seat = (ap + r) % np;
            let y = final_win_targets[abs_seat] as f64;
            let p = probs[r].clamp(1e-7, 1.0 - 1e-7);
            let diff = p - y;
            brier += diff * diff;
            ll -= y * p.ln();
        }
        stats.brier_sum += brier / (np as f64);
        stats.logloss_sum += ll;
        stats.count += 1;
    }

    for r in 0..np {
        let abs_seat = (ap + r) % np;
        let logits = &pmf_logits[r];
        let mut max_l = f32::NEG_INFINITY;
        for &l in logits {
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_e = 0.0f64;
        let mut exp_score = 0.0f64;
        for b in 0..SCORE_PMF_BINS {
            let e = ((logits[b] - max_l) as f64).exp();
            sum_e += e;
            exp_score += e * ((SCORE_PMF_MIN + SCORE_PMF_STEP * b as f32) as f64);
        }
        exp_score /= sum_e.max(1e-12);
        stats.pmf_mae_sum += (exp_score - final_scores[abs_seat] as f64).abs();
        stats.pmf_count += 1;
    }
}

pub fn run_human_eval(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: harmonies-cli human-eval <replays_dir> <path.hrm1 | random-base> [--manifest <splits.json>] [--split heldout_test]"
                .to_string(),
        );
    }
    let target = &args[0];
    let model_spec = &args[1];
    let mut manifest_path: Option<String> = None;
    let mut split_name: Option<String> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                manifest_path = args.get(i).cloned();
            }
            "--split" => {
                i += 1;
                split_name = args.get(i).cloned();
            }
            other => return Err(format!("unknown flag '{other}' for human-eval")),
        }
        i += 1;
    }

    let filter: Option<HashSet<String>> = match (manifest_path.as_deref(), split_name.as_deref()) {
        (Some(m), Some(s)) => Some(load_split_filter(m, s)?),
        (Some(_), None) => {
            return Err("--manifest requires --split <name>".to_string());
        }
        (None, Some(_)) => {
            return Err("--split requires --manifest <splits.json>".to_string());
        }
        (None, None) => None,
    };

    let all_files = collect_replay_files(target)?;
    let files: Vec<PathBuf> = if let Some(ref allowed) = filter {
        all_files
            .into_iter()
            .filter(|p| {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                allowed.contains(stem)
                    || allowed.iter().any(|tid| stem.contains(tid.as_str()))
            })
            .collect()
    } else {
        all_files
    };

    if files.is_empty() {
        return Err("no replay files matched filter".to_string());
    }

    let net = load_net(model_spec)?;
    let mut scratch = net.make_scratch();
    let mut obs = ObsV1::zeroed();
    let mut out = NnOutput::zeroed();

    let mut total_decisions = 0usize;
    let mut total_top1 = 0usize;
    let mut total_top3 = 0usize;
    let mut total_nll = 0.0f64;
    let mut total_unmapped = 0usize;
    let mut total_illegal = 0usize;
    let mut unmapped_samples: Vec<String> = Vec::new();
    let mut fam_stats: [FamilyStats; 8] = Default::default();
    let mut v_dec_stats = ValueStats::default();
    let mut v_after_stats = ValueStats::default();
    let mut replays_evaluated = 0usize;

    for f in &files {
        let trace = parse_and_step_replay(f, None, true)?;
        if let Some(ref allowed) = filter {
            if !allowed.contains(&trace.table_id) {
                continue;
            }
        }
        replays_evaluated += 1;
        total_unmapped += trace.unmapped_actions;
        total_illegal += trace.illegal_actions;
        for s in trace.unmapped_samples {
            if unmapped_samples.len() < 16 {
                unmapped_samples.push(s);
            }
        }

        let obs_ver = net.obs_version();
        for dec in &trace.decisions {
            // Human players do not follow canonical token placement ordering; use full legal mask.
            encode_obs_into_version(&dec.state, false, false, obs_ver, &mut obs);
            net.forward_into(&obs, false, &mut scratch, &mut out);

            let act = dec.action as usize;
            let mut max_l = f32::NEG_INFINITY;
            for a in 0..NUM_ACTIONS {
                if obs.action_mask[a] != 0 && out.policy_logits[a] > max_l {
                    max_l = out.policy_logits[a];
                }
            }
            let mut sum_e = 0.0f64;
            for a in 0..NUM_ACTIONS {
                if obs.action_mask[a] != 0 {
                    sum_e += ((out.policy_logits[a] - max_l) as f64).exp();
                }
            }
            let target_l = out.policy_logits[act];
            let nll = -(((target_l - max_l) as f64) - sum_e.max(1e-12).ln());

            let mut better = 0usize;
            for a in 0..NUM_ACTIONS {
                if a != act && obs.action_mask[a] != 0 && out.policy_logits[a] > target_l {
                    better += 1;
                }
            }
            let is_top1 = better == 0;
            let is_top3 = better < 3;

            total_decisions += 1;
            if is_top1 {
                total_top1 += 1;
            }
            if is_top3 {
                total_top3 += 1;
            }
            total_nll += nll;

            let fidx = action_family_idx(dec.action);
            fam_stats[fidx].count += 1;
            if is_top1 {
                fam_stats[fidx].top1 += 1;
            }
            if is_top3 {
                fam_stats[fidx].top3 += 1;
            }
            fam_stats[fidx].nll_sum += nll;

            eval_value_and_pmf(
                &mut v_dec_stats,
                trace.num_players,
                dec.state.active_player as usize,
                &out.v_dec_win,
                &out.pmf_dec,
                &trace.final_win_targets,
                &trace.final_scores,
            );
        }

        for aft in &trace.afterstates {
            encode_obs_into_version(&aft.state, false, true, obs_ver, &mut obs);
            net.forward_into(&obs, true, &mut scratch, &mut out);
            eval_value_and_pmf(
                &mut v_after_stats,
                trace.num_players,
                aft.state.active_player as usize,
                &out.v_after_win,
                &out.pmf_after,
                &trace.final_win_targets,
                &trace.final_scores,
            );
        }
    }

    let denom = total_decisions.max(1) as f64;
    println!(
        "human-eval ({replays_evaluated} replays, model={model_spec}, decisions={total_decisions}, skipped/unmapped={}):",
        total_unmapped + total_illegal
    );
    println!(
        "  Overall Policy : Top-1={:.2}% | Top-3={:.2}% | Mean NLL={:.4}",
        100.0 * total_top1 as f64 / denom,
        100.0 * total_top3 as f64 / denom,
        total_nll / denom
    );
    println!("  Per-Family Policy:");
    for (idx, name) in FAMILY_NAMES.iter().enumerate() {
        let fs = &fam_stats[idx];
        if fs.count > 0 {
            let d = fs.count as f64;
            println!(
                "    {:18} : n={:>5} | Top-1={:>6.2}% | Top-3={:>6.2}% | NLL={:.4}",
                name,
                fs.count,
                100.0 * fs.top1 as f64 / d,
                100.0 * fs.top3 as f64 / d,
                fs.nll_sum / d
            );
        }
    }
    if v_dec_stats.count > 0 {
        let d = v_dec_stats.count as f64;
        let pd = v_dec_stats.pmf_count.max(1) as f64;
        println!(
            "  V_dec Value    : Brier={:.4} | LogLoss={:.4} | Score-PMF MAE={:.2} pts (n={})",
            v_dec_stats.brier_sum / d,
            v_dec_stats.logloss_sum / d,
            v_dec_stats.pmf_mae_sum / pd,
            v_dec_stats.count
        );
    }
    if v_after_stats.count > 0 {
        let d = v_after_stats.count as f64;
        let pd = v_after_stats.pmf_count.max(1) as f64;
        println!(
            "  V_after Value  : Brier={:.4} | LogLoss={:.4} | Score-PMF MAE={:.2} pts (n={})",
            v_after_stats.brier_sum / d,
            v_after_stats.logloss_sum / d,
            v_after_stats.pmf_mae_sum / pd,
            v_after_stats.count
        );
    }

    if total_unmapped + total_illegal > 0 {
        for s in &unmapped_samples {
            eprintln!("  UNMAPPED/ILLEGAL: {s}");
        }
    }

    Ok(())
}
