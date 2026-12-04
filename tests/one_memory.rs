use llm_one_memory::{
    Config, DAY, DreamDecision, MemoryKind, MemoryPolicy, MemoryStore, ObserveOutcome, OneMemory,
    Perspective, QuantVec, YEAR, fmt_local, retrievability_finite,
};
use std::time::Instant;

fn synth_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut v = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f64;
    for _ in 0..dim {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let f = ((x as f64) / (u64::MAX as f64)) * 2.0 - 1.0;
        norm_sq += f * f;
        v.push(f as f32);
    }
    let inv = (1.0 / norm_sq.sqrt()) as f32;
    for e in &mut v {
        *e *= inv;
    }
    v
}

#[test]
fn conscious_and_invariant_memories_naturally_decay_and_can_evict() {
    let cfg = Config {
        capacity: 4,
        implicit_cap: 2,
        forget_below_r: 1e-4,
        explicit_decay_evict_r: 0.05,
        ..Config::default()
    };
    cfg.validate().unwrap();
    let mut eng = OneMemory::new(cfg).unwrap();
    let t0 = 1_700_000_000.0;
    let v1 = vec![1.0, 0.0, 0.0, 0.0];
    let v2 = vec![0.0, 1.0, 0.0, 0.0];

    let ObserveOutcome::Encoded { id: inv_id, .. } =
        eng.remember_explicit("safety", "Never drop production tables", MemoryKind::Invariant, 1.0, &[], &v1, t0)
    else {
        panic!("expected encoded");
    };
    let ObserveOutcome::Encoded { id: exp_id, .. } =
        eng.remember_explicit("work", "Quarterly OKR draft", MemoryKind::Semantic, 1.0, &[], &v2, t0)
    else {
        panic!("expected encoded");
    };

    // After 1 year of disuse: Invariant (90d half-life) still strongly retrievable, Semantic (14d) nearly gone.
    let r_inv_1y = eng.retrievability(eng.get(inv_id).unwrap(), t0 + YEAR);
    let r_exp_1y = eng.retrievability(eng.get(exp_id).unwrap(), t0 + YEAR);
    assert!(r_inv_1y > 0.05 && r_inv_1y < 0.10, "r_inv_1y={r_inv_1y}");
    assert!(r_exp_1y < 1e-4, "r_exp_1y={r_exp_1y}");

    // Natural decay pruning removes the long-forgotten Semantic explicit trace, keeps Invariant at 1 year.
    let pruned_1y = eng.prune_decayed(t0 + YEAR);
    assert!(pruned_1y.contains(&exp_id));
    assert!(eng.get(inv_id).is_some());

    // After 5 years of TOTAL disuse (20+ half-lives), even the Invariant naturally fades below 1e-4!
    let r_inv_5y = eng.retrievability(eng.get(inv_id).unwrap(), t0 + 5.0 * YEAR);
    assert!(r_inv_5y < 1e-4, "even invariant decays finitely: {r_inv_5y}");
    let pruned_5y = eng.prune_decayed(t0 + 5.0 * YEAR);
    assert!(pruned_5y.contains(&inv_id));
    assert!(eng.is_empty());

    // Capacity pressure also evicts decayed explicit/invariant memories!
    let ObserveOutcome::Encoded { id: old_inv, .. } =
        eng.remember_explicit("safety", "Old rule", MemoryKind::Invariant, 1.0, &[], &v1, t0)
    else {
        panic!();
    };
    let later = t0 + 2.0 * YEAR; // R(old_inv) < 0.05 (explicit_decay_evict_r)
    for i in 0..5 {
        let v = synth_vec(100 + i, 4);
        eng.remember_explicit("work", &format!("Fresh explicit #{i}"), MemoryKind::Semantic, 1.0, &[], &v, later + i as f64);
    }
    assert!(eng.len() <= 4);
    assert!(eng.get(old_inv).is_none(), "decayed invariant must be evictable under capacity pressure");
}

#[test]
fn anti_autophagy_presets_policy_json_and_schedule_consolidation() {
    // 1. Presets
    let mut factual = OneMemory::new(Config::factual()).unwrap();
    let v = vec![1.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        factual.observe("daily", "仮説: テスト", Perspective::Thought, &[], &v, 100.0),
        ObserveOutcome::FilteredOut
    ));
    assert!(matches!(
        factual.observe("daily", "疲れたけど安心した", Perspective::Affect, &[], &v, 100.0),
        ObserveOutcome::FilteredOut
    ));

    // 2. JSON config roundtrip & validation
    let parsed = Config::from_json(r#"{"capacity": 2048, "forget_below_r": 0.0005}"#).unwrap();
    assert_eq!(parsed.capacity, 2048);
    assert_eq!(parsed.implicit_cap, 1024);
    let rt = Config::from_json(&parsed.to_json().unwrap()).unwrap();
    assert_eq!(rt.capacity, 2048);
    assert!(Config::from_json(r#"{"conflict_damp": 0.9}"#).is_err());

    // 3. Anti-autophagy: Thought cannot supersede Explicit/Invariant & stability capped at 7d
    let mut c = OneMemory::new(Config::default()).unwrap();
    let v_fact = vec![1.0, 0.0, 0.0, 0.0];
    let v_th = vec![0.90, 0.435, 0.0, 0.0];
    let ObserveOutcome::Encoded { .. } =
        c.remember_explicit("coding", "Auth uses Ed25519", MemoryKind::Invariant, 1.0, &["Auth".into()], &v_fact, 1000.0)
    else {
        panic!();
    };
    let ObserveOutcome::Encoded { id: th_id, superseded, .. } =
        c.observe("coding", "仮説: Auth は HS256 に移行かも", Perspective::Thought, &["Auth".into()], &v_th, 2000.0)
    else {
        panic!();
    };
    assert_eq!(superseded, None);
    for step in 1..=20 {
        let now = 2000.0 + step as f64 * DAY;
        let _ = c.recall("coding", "Auth", &v_th, now, false);
        c.cite(&[th_id]);
    }
    let th = c.get(th_id).unwrap();
    assert_eq!(th.kind, MemoryKind::Episodic);
    assert!(th.stability <= 7.0 * DAY + 1e-6);

    // 4. Custom policy + Phase 2 dense schedule fragment consolidation + exact undo
    struct SchedulePolicy;
    impl MemoryPolicy for SchedulePolicy {
        fn salience(&self, _: &str, _: Perspective, _: &[String]) -> f64 { 0.9 }
        fn is_update(&self, text: &str) -> bool { text.contains("やっぱ") }
    }
    let mut eng = OneMemory::with_policy(Config::factual(), Box::new(SchedulePolicy)).unwrap();
    let v_a = vec![0.85, 0.527, 0.0, 0.0];
    let v_b = vec![0.85, 0.0, 0.527, 0.0];
    let v_c = vec![0.85, 0.0, 0.0, 0.527];
    let ObserveOutcome::Encoded { id: id1, .. } = eng.observe("cal", "京都旅行は来週土曜", Perspective::User, &[], &v_a, 1000.0) else { panic!() };
    let ObserveOutcome::Encoded { .. } = eng.observe("cal", "京都旅行のホテルは四条", Perspective::User, &[], &v_b, 2000.0) else { panic!() };
    let ObserveOutcome::Encoded { .. } = eng.observe("cal", "京都旅行は9時新幹線集合", Perspective::User, &[], &v_c, 3000.0) else { panic!() };
    let gist_v = vec![0.95, 0.18, 0.18, 0.18];
    let reps = eng.dream(|cluster| {
        assert_eq!(cluster.len(), 3);
        Some(vec![("京都旅行まとめ: 来週土曜9時新幹線集合・ホテル四条".into(), gist_v.clone())])
    }, 4, 4000.0);
    assert_eq!(reps.len(), 1);
    assert_eq!(eng.len(), 1);
    eng.undo_all(&reps);
    assert_eq!(eng.len(), 3);

    // Custom update cue supersedes id1
    let v_upd = vec![0.75, 0.50, 0.433, 0.0];
    let ObserveOutcome::Encoded { superseded, .. } = eng.observe("cal", "京都旅行はやっぱ日曜集合", Perspective::User, &[], &v_upd, 5000.0) else { panic!() };
    assert_eq!(superseded, Some(id1));
}

#[test]
fn o1_cold_open_and_wal_crash_recovery_at_10k_768d() {
    let dir = std::env::temp_dir().join(format!("lom_o1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("memory.lom");

    let n = 10_000usize;
    let dim = 768usize;
    let t0 = 1_700_000_000.0;
    let cfg = Config {
        capacity: 20_000,
        implicit_cap: 10_000,
        wal_compact_threshold: 256,
        ..Config::default()
    };

    // Build 10k x 768d engine and write sectioned LOM1 snapshot
    let mut mem = OneMemory::new(cfg.clone()).unwrap();
    mem.set_defaults("Asia/Tokyo;+09:00", "gemma2-q4");
    for i in 0..n {
        let v = synth_vec(i as u64 + 1, dim);
        let ns = if i % 3 == 0 { "coding" } else if i % 3 == 1 { "research" } else { "daily" };
        let txt = format!("Trace #{i}: project_alpha_{i} architecture note and decision record");
        mem.remember_explicit(ns, &txt, MemoryKind::Semantic, 1.0, &[], &v, t0 + i as f64);
    }
    let target_v = synth_vec(7777, dim);
    mem.remember_explicit("coding", "Critical Ed25519 token verification fix for project_alpha_7777", MemoryKind::Invariant, 1.0, &["Ed25519".into()], &target_v, t0 + 20_000.0);

    {
        let mut store = MemoryStore::open(&path, cfg.clone()).unwrap();
        store.write_snapshot_from_engine(&mem).unwrap();
    }

    let disk_bytes = std::fs::metadata(&path).unwrap().len();
    assert!(disk_bytes < 16 * 1024 * 1024, "compact disk footprint expected, got {disk_bytes}");

    // 1. Measure O(1) Cold Open + O(1) Stats!
    let t_open = Instant::now();
    let mut store = MemoryStore::open(&path, cfg.clone()).unwrap();
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let t_stats = Instant::now();
    let st = store.stats("").unwrap();
    let stats_ms = t_stats.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(st.records, n + 1);
    eprintln!("[LLM One Memory 10k x 768d] cold_open={open_ms:.3}ms, o1_stats={stats_ms:.3}ms, disk={:.2}MB", disk_bytes as f64 / 1_048_576.0);
    // Strict O(1) open bound (typically 0.05–0.8 ms)
    assert!(open_ms < 25.0, "O(1) cold open too slow: {open_ms:.3}ms");

    // 2. Lazy Recall (Cauchy-Schwarz skips Cold Tails; Cold Arena read only for winners)
    let t_first_recall = Instant::now();
    let r1 = store.peek("coding", "Ed25519 token verification project_alpha_7777", &target_v, t0 + 21_000.0, false).unwrap();
    let first_recall_ms = t_first_recall.elapsed().as_secs_f64() * 1000.0;
    assert!(!r1.items.is_empty());
    assert!(r1.items[0].text.contains("Ed25519"), "got: {:?}", r1.items[0].text);

    let t_warm_recall = Instant::now();
    let r2 = store.peek("coding", "Ed25519 token verification project_alpha_7777", &target_v, t0 + 21_000.0, false).unwrap();
    let warm_recall_ms = t_warm_recall.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(r1.items[0].id, r2.items[0].id);

    // 3. O(1) WAL incremental write + crash tail resilience
    let wal_v = synth_vec(999_999, dim);
    let t_write = Instant::now();
    let ObserveOutcome::Encoded { id: wal_id, .. } =
        store.remember_explicit("daily", "Tomorrow lunch with Kenji at Ginza 12:30", MemoryKind::Episodic, 1.0, &["Kenji".into()], &wal_v, t0 + 22_000.0).unwrap()
    else {
        panic!();
    };
    let write_ms = t_write.elapsed().as_secs_f64() * 1000.0;
    eprintln!("[LLM One Memory 10k x 768d] first_recall={first_recall_ms:.3}ms, warm_recall={warm_recall_ms:.3}ms, wal_write={write_ms:.3}ms");
    drop(store);

    // Simulate abrupt power loss: append 7 garbage truncated bytes to WAL!
    let wal_path = dir.join("memory.lom.wal");
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().append(true).open(&wal_path).unwrap();
        f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33]).unwrap();
    }
    let mut reopened = MemoryStore::open(&path, cfg).unwrap();
    assert!(reopened.get(wal_id).unwrap().is_some(), "valid WAL entry must survive truncated crash tail");
    let hit = reopened.peek("daily", "Kenji Ginza lunch", &wal_v, t0 + 22_500.0, false).unwrap();
    assert!(hit.items.iter().any(|x| x.id == wal_id));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn time_format_and_dream_decision_parser_edge_cases() {
    assert_eq!(fmt_local(0, "UTC"), "1970-01-01 00:00 +00:00");
    assert_eq!(fmt_local(0, "Asia/Tokyo;+09:00"), "1970-01-01 09:00 +09:00");
    assert_eq!(fmt_local(-62_167_219_200, "UTC"), "0000-01-01 00:00 +00:00");
    let d1 = DreamDecision::parse("Sure! ```json\n{\"action\":\"keep\"}\n```").unwrap();
    assert!(d1.is_keep());
    let d2 = DreamDecision::parse("Here:\n{\"action\":\"replace\",\"ids\":[\"1\",\"2\"],\"memories\":[\"Merged fact\"]}").unwrap();
    assert_eq!(d2.memories, vec!["Merged fact"]);
    assert_eq!(d2.absorbed_ids, vec!["1", "2"]);

    // Quantization accuracy check
    let a = synth_vec(42, 768);
    let b = synth_vec(43, 768);
    let exact: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
    let q = QuantVec::from_f32(&a).dot(&QuantVec::from_f32(&b));
    assert!((exact - q).abs() < 0.01);
    assert!((retrievability_finite(DAY, 100, 50.0) - 1.0).abs() < 1e-12); // clock reversal safe
}
