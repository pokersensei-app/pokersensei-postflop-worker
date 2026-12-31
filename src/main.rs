use postflop_solver::{
    card_from_str, card_to_string, flop_from_str, solve, Action, ActionTree, BetSizeOptions,
    CardConfig, PostFlopGame, TreeConfig, NOT_DEALT,
};
use serde::{Deserialize, Serialize};
use std::io::{self, Read};
use std::time::Instant;

#[derive(Deserialize)]
struct SolveRequest {
    oop_range: String,
    ip_range: String,
    board: Vec<String>,
    hero_cards: [String; 2],
    hero_is_ip: bool,
    pot: i32,
    effective_stack: i32,
    #[serde(default)]
    facing_bet: i32,
    #[serde(default = "default_iters")]
    max_iterations: u32,
    #[serde(default = "default_target")]
    target_exploitability: f32,
    #[serde(default)]
    return_all_hands: bool,
    #[serde(default)]
    high_precision: bool,
}

fn default_iters() -> u32 {
    45
}

fn default_target() -> f32 {
    1.2
}

#[derive(Serialize, Clone)]
struct ActionOut {
    action_type: String,
    amount: i32,
    frequency: f32,
    ev: f32,
}

#[derive(Serialize)]
struct RangeActionSummary {
    action_type: String,
    amount: i32,
    frequency: f32,
}

#[derive(Serialize)]
struct HandComboSolution {
    cards: [String; 2],
    actions: Vec<ActionOut>,
}

#[derive(Serialize)]
struct SolveResponse {
    engine: String,
    exploitability_pct: f32,
    actions: Vec<ActionOut>,
    range_summary: Vec<RangeActionSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    all_hands: Option<Vec<HandComboSolution>>,
}

fn map_action(act: Action) -> (String, i32) {
    match act {
        Action::Fold => ("FOLD".to_string(), 0),
        Action::Check => ("CHECK".to_string(), 0),
        Action::Call => ("CALL".to_string(), 0),
        Action::Bet(amt) => ("BET".to_string(), amt),
        Action::Raise(amt) => ("RAISE".to_string(), amt),
        Action::AllIn(amt) => ("ALL_IN".to_string(), amt),
        _ => ("CHECK".to_string(), 0),
    }
}

fn main() {
    let mut input = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut input) {
        eprintln!("Failed to read stdin: {}", e);
        std::process::exit(1);
    }

    let req: SolveRequest = match serde_json::from_str(&input) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Invalid JSON request: {}", e);
            std::process::exit(1);
        }
    };

    if req.board.len() < 3 {
        eprintln!("Board must have at least 3 cards");
        std::process::exit(1);
    }

    let flop_str = format!("{}{}{}", req.board[0], req.board[1], req.board[2]);
    let flop = flop_from_str(&flop_str).expect("invalid flop string");
    let turn = if req.board.len() >= 4 {
        card_from_str(&req.board[3]).expect("invalid turn card")
    } else {
        NOT_DEALT
    };
    let river = if req.board.len() >= 5 {
        card_from_str(&req.board[4]).expect("invalid river card")
    } else {
        NOT_DEALT
    };

    let oop_range = req.oop_range.parse().expect("invalid OOP range");
    let ip_range = req.ip_range.parse().expect("invalid IP range");

    let card_config = CardConfig {
        range: [oop_range, ip_range],
        flop,
        turn,
        river,
    };

    // Street-aware tree sizing:
    // - On FLOP (board.len() == 3): keep future Turn/River abstraction to 1 size (75%) so the full tree
    //   solves in ~1.5-3s on 16 cores instead of exploding 4x-8x in size.
    // - On TURN / RIVER (board.len() >= 4): tree is 50x-2000x smaller, so expose full 33%/66%/125% overbet
    //   sizing on the active street with sub-second solve times!
    let is_flop_solve = req.board.len() == 3;
    let is_turn_solve = req.board.len() == 4;
    let need_oop_xr = req.hero_is_ip && req.facing_bet > 0;
    let (oop_flop_sizes, ip_flop_sizes, turn_sizes, river_sizes) = if req.high_precision {
        (
            BetSizeOptions::try_from(("", "50%")).expect("invalid oop flop sizes"),
            BetSizeOptions::try_from(("33%, 75%", "")).expect("invalid ip flop sizes"),
            BetSizeOptions::try_from(("50%, 100%", "")).expect("invalid turn sizes"),
            BetSizeOptions::try_from(("75%, 125%", "")).expect("invalid river sizes"),
        )
    } else if !is_flop_solve {
        // Turn or River live solve: fast enough for full 33% / 66% / 125% polarized overbet tree
        let raise_opt = if need_oop_xr { "50%" } else { "" };
        (
            BetSizeOptions::try_from(("", "")).expect("invalid oop flop sizes"),
            BetSizeOptions::try_from(("33%, 75%", "")).expect("invalid ip flop sizes"),
            BetSizeOptions::try_from((if is_turn_solve { "33%, 66%, 125%" } else { "75%" }, raise_opt))
                .expect("invalid turn sizes"),
            BetSizeOptions::try_from((if is_turn_solve { "75%" } else { "33%, 66%, 125%" }, raise_opt))
                .expect("invalid river sizes"),
        )
    } else if need_oop_xr {
        (
            BetSizeOptions::try_from(("", "50%")).expect("invalid oop flop sizes"),
            BetSizeOptions::try_from(("33%, 75%", "50%")).expect("invalid ip flop sizes"),
            BetSizeOptions::try_from(("75%", "50%")).expect("invalid turn sizes"),
            BetSizeOptions::try_from(("75%", "50%")).expect("invalid river sizes"),
        )
    } else {
        (
            BetSizeOptions::try_from(("", "")).expect("invalid oop flop sizes"),
            BetSizeOptions::try_from(("33%, 75%", "")).expect("invalid ip flop sizes"),
            BetSizeOptions::try_from(("75%", "")).expect("invalid turn sizes"),
            BetSizeOptions::try_from(("75%", "")).expect("invalid river sizes"),
        )
    };

    let tree_config = TreeConfig {
        initial_state: if req.board.len() == 3 {
            postflop_solver::BoardState::Flop
        } else if req.board.len() == 4 {
            postflop_solver::BoardState::Turn
        } else {
            postflop_solver::BoardState::River
        },
        starting_pot: req.pot.max(10),
        effective_stack: req.effective_stack.max(10),
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: [oop_flop_sizes, ip_flop_sizes],
        turn_bet_sizes: [turn_sizes.clone(), turn_sizes],
        river_bet_sizes: [river_sizes.clone(), river_sizes],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 0.5,
        force_allin_threshold: 0.3,
        merging_threshold: 0.25,
    };

    let t0 = Instant::now();
    let action_tree = ActionTree::new(tree_config).expect("failed to build action tree");
    let mut game = PostFlopGame::with_config(card_config, action_tree).expect("failed to build game");
    let (mem_uncomp, mem_comp) = game.memory_usage();
    eprintln!(
        "[rust-solver] tree built in {}ms, mem_compressed={}MB (raw={}MB)",
        t0.elapsed().as_millis(),
        mem_comp / (1024 * 1024),
        mem_uncomp / (1024 * 1024)
    );
    game.allocate_memory(true);

    let target_ev = (req.pot as f32) * (req.target_exploitability / 100.0);
    let exploitability = solve(&mut game, req.max_iterations, target_ev, false);
    eprintln!("[rust-solver] solve finished in {}ms", t0.elapsed().as_millis());
    let exploitability_pct = (exploitability / (req.pot.max(1) as f32)) * 100.0;

    // Advance tree to Hero's exact decision node
    let player_idx = if req.hero_is_ip { 1 } else { 0 };
    if req.hero_is_ip {
        let root_actions = game.available_actions();
        if let Some(check_idx) = root_actions.iter().position(|a| matches!(a, Action::Check)) {
            game.play(check_idx);
            // If IP Hero is facing an OOP Check-Raise (facing_bet > 0), advance: IP Bet -> OOP Raise
            if req.facing_bet > 0 {
                let ip_actions = game.available_actions();
                if let Some(bet_idx) = ip_actions
                    .iter()
                    .position(|a| matches!(a, Action::Bet(_)))
                {
                    game.play(bet_idx);
                    let oop_resp = game.available_actions();
                    let mut best_raise_idx: Option<usize> = None;
                    let mut best_diff = i32::MAX;
                    for (idx, act) in oop_resp.iter().enumerate() {
                        if let Action::Raise(amt) | Action::AllIn(amt) = *act {
                            let diff = (amt - req.facing_bet).abs();
                            if diff < best_diff {
                                best_diff = diff;
                                best_raise_idx = Some(idx);
                            }
                        }
                    }
                    if let Some(r_idx) = best_raise_idx {
                        game.play(r_idx);
                    } else {
                        eprintln!("No OOP raise node available for IP facing_bet={}", req.facing_bet);
                        std::process::exit(2);
                    }
                } else {
                    eprintln!("No IP bet node available to reach check-raise state");
                    std::process::exit(2);
                }
            }
        }
    } else if req.facing_bet > 0 {
        let root_actions = game.available_actions();
        if let Some(check_idx) = root_actions.iter().position(|a| matches!(a, Action::Check)) {
            game.play(check_idx);
            let ip_actions = game.available_actions();
            let mut best_bet_idx: Option<usize> = None;
            let mut best_diff = i32::MAX;
            for (idx, act) in ip_actions.iter().enumerate() {
                if let Action::Bet(amt) | Action::AllIn(amt) = *act {
                    let diff = (amt - req.facing_bet).abs();
                    if diff < best_diff {
                        best_diff = diff;
                        best_bet_idx = Some(idx);
                    }
                }
            }
            if let Some(b_idx) = best_bet_idx {
                game.play(b_idx);
            }
        }
    }

    // Cache normalized weights AFTER game.play() and BEFORE immutable borrow
    game.cache_normalized_weights();

    let c1 = card_from_str(&req.hero_cards[0]).expect("invalid hero card 1");
    let c2 = card_from_str(&req.hero_cards[1]).expect("invalid hero card 2");
    let target_pair = if c1 < c2 { (c1, c2) } else { (c2, c1) };

    let hands = game.private_cards(player_idx);
    let weights = game.normalized_weights(player_idx);
    let available = game.available_actions();
    let strategy = game.strategy();
    let evs_detail = game.expected_values_detail(player_idx);
    let num_hands = hands.len();
    let has_per_action_ev = evs_detail.len() == available.len() * num_hands;

    let hand_idx = hands
        .iter()
        .position(|&(a, b)| {
            let p = if a < b { (a, b) } else { (b, a) };
            p == target_pair
        })
        .unwrap_or(0);

    let mut actions_out = Vec::new();
    let mut range_summary = Vec::new();
    let total_weight: f32 = weights.iter().copied().sum::<f32>().max(1e-6);

    for (a_idx, &act) in available.iter().enumerate() {
        let (action_type, amount) = map_action(act);
        let freq = strategy.get(a_idx * num_hands + hand_idx).copied().unwrap_or(0.0);
        let ev = if has_per_action_ev {
            evs_detail.get(a_idx * num_hands + hand_idx).copied().unwrap_or(0.0)
        } else {
            evs_detail.get(hand_idx).copied().unwrap_or(0.0)
        };
        actions_out.push(ActionOut {
            action_type: action_type.clone(),
            amount,
            frequency: (freq * 100.0).round() / 100.0,
            ev: (ev * 100.0).round() / 100.0,
        });

        let mut weighted_freq = 0.0f32;
        for h in 0..num_hands {
            let w = weights.get(h).copied().unwrap_or(0.0);
            let f = strategy.get(a_idx * num_hands + h).copied().unwrap_or(0.0);
            weighted_freq += w * f;
        }
        range_summary.push(RangeActionSummary {
            action_type,
            amount,
            frequency: ((weighted_freq / total_weight) * 100.0).round() / 100.0,
        });
    }

    let all_hands = if req.return_all_hands {
        let mut list = Vec::with_capacity(num_hands);
        for h in 0..num_hands {
            let w = weights.get(h).copied().unwrap_or(0.0);
            if w <= 0.0001 {
                continue;
            }
            let (ca, cb) = hands[h];
            let s1 = card_to_string(ca).unwrap_or_else(|_| "As".to_string());
            let s2 = card_to_string(cb).unwrap_or_else(|_| "Kd".to_string());
            let mut h_acts = Vec::with_capacity(available.len());
            for (a_idx, &act) in available.iter().enumerate() {
                let (action_type, amount) = map_action(act);
                let freq = strategy.get(a_idx * num_hands + h).copied().unwrap_or(0.0);
                let ev = if has_per_action_ev {
                    evs_detail.get(a_idx * num_hands + h).copied().unwrap_or(0.0)
                } else {
                    evs_detail.get(h).copied().unwrap_or(0.0)
                };
                h_acts.push(ActionOut {
                    action_type,
                    amount,
                    frequency: (freq * 100.0).round() / 100.0,
                    ev: (ev * 100.0).round() / 100.0,
                });
            }
            list.push(HandComboSolution {
                cards: [s1, s2],
                actions: h_acts,
            });
        }
        Some(list)
    } else {
        None
    };

    let resp = SolveResponse {
        engine: "Rust postflop-solver (Exact DCFR)".to_string(),
        exploitability_pct: (exploitability_pct * 100.0).round() / 100.0,
        actions: actions_out,
        range_summary,
        all_hands,
    };

    println!("{}", serde_json::to_string(&resp).unwrap());
}
