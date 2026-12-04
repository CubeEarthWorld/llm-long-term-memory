use llm_one_memory::{
    Config, DAY, DreamDecision, FlatCsrIndex, MemoryKind, MemoryPolicy, MemoryStore,
    ObserveOutcome, Perspective, QuantVec, YEAR, clean_text, fmt_local, normalize_entities,
    parse_utc_offset_secs, quant::find_min, retrievability_finite, tokenize_hashes,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_store_path(tag: &str) -> (PathBuf, PathBuf) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("lom_t_{}_{}_{}", tag, std::process::id(), seq));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("memory.lom");
    (dir, path)
}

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
    let (dir, path) = temp_store_path("decay");
    let cfg = Config {
        capacity: 4,
        implicit_cap: 2,
        forget_below_r: 1e-4,
        explicit_decay_evict_r: 0.05,
        ..Config::default()
    };
    cfg.validate().unwrap();
    let mut store = MemoryStore::open(&path, cfg).unwrap();
    let t0 = 1_700_000_000.0;
    let v1 = vec![1.0, 0.0, 0.0, 0.0];
    let v2 = vec![0.0, 1.0, 0.0, 0.0];

    let ObserveOutcome::Encoded { id: inv_id, .. } =
        store.remember_explicit("Never drop production tables", MemoryKind::Invariant, 1.0, &[], &v1, t0).unwrap()
    else {
        panic!("expected encoded");
    };
    let ObserveOutcome::Encoded { id: exp_id, .. } =
        store.remember_explicit("Quarterly OKR draft", MemoryKind::Semantic, 1.0, &[], &v2, t0).unwrap()
    else {
        panic!("expected encoded");
    };

    // After 1 year of disuse: Invariant (90d half-life) still strongly retrievable, Semantic (14d) nearly gone.
    let inv_t = store.get(inv_id).unwrap().unwrap();
    let exp_t = store.get(exp_id).unwrap().unwrap();
    let r_inv_1y = store.retrievability(&inv_t, t0 + YEAR);
    let r_exp_1y = store.retrievability(&exp_t, t0 + YEAR);
    assert!(r_inv_1y > 0.05 && r_inv_1y < 0.10, "r_inv_1y={r_inv_1y}");
    assert!(r_exp_1y < 1e-4, "r_exp_1y={r_exp_1y}");

    // Natural decay pruning during compact() removes the long-forgotten Semantic trace, keeps Invariant at 1 year.
    let pruned_1y = store.compact(t0 + YEAR).unwrap();
    assert!(pruned_1y.contains(&exp_id));
    assert!(store.get(inv_id).unwrap().is_some());

    // After 5 years of TOTAL disuse (20+ half-lives), even the Invariant naturally fades below 1e-4!
    let inv_t5 = store.get(inv_id).unwrap().unwrap();
    let r_inv_5y = store.retrievability(&inv_t5, t0 + 5.0 * YEAR);
    assert!(r_inv_5y < 1e-4, "even invariant decays finitely: {r_inv_5y}");
    let pruned_5y = store.compact(t0 + 5.0 * YEAR).unwrap();
    assert!(pruned_5y.contains(&inv_id));
    assert_eq!(store.stats("").unwrap().records, 0);

    // Capacity pressure also evicts decayed explicit/invariant memories!
    let ObserveOutcome::Encoded { id: old_inv, .. } =
        store.remember_explicit("Old rule", MemoryKind::Invariant, 1.0, &[], &v1, t0).unwrap()
    else {
        panic!();
    };
    let later = t0 + 2.0 * YEAR;
    for i in 0..5 {
        let v = synth_vec(100 + i, 4);
        store.remember_explicit(&format!("Fresh explicit #{i}"), MemoryKind::Semantic, 1.0, &[], &v, later + i as f64).unwrap();
    }
    store.compact(later + 10.0).unwrap();
    assert!(store.stats("").unwrap().records <= 4);
    assert!(store.get(old_inv).unwrap().is_none(), "decayed invariant must be evictable under capacity pressure");
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn anti_autophagy_presets_policy_json_and_schedule_consolidation() {
    let (dir1, path1) = temp_store_path("factual");
    let mut factual = MemoryStore::open(&path1, Config::factual()).unwrap();
    let v = vec![1.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        factual.observe("仮説: テスト", Perspective::Thought, &[], &v, 100.0).unwrap(),
        ObserveOutcome::FilteredOut
    ));
    assert!(matches!(
        factual.observe("疲れたけど安心した", Perspective::Affect, &[], &v, 100.0).unwrap(),
        ObserveOutcome::FilteredOut
    ));
    drop(factual);
    let _ = std::fs::remove_dir_all(&dir1);

    // JSON config roundtrip & validation
    let parsed = Config::from_json(r#"{"capacity": 2048, "forget_below_r": 0.0005}"#).unwrap();
    assert_eq!(parsed.capacity, 2048);
    assert_eq!(parsed.implicit_cap, 1024);
    let rt = Config::from_json(&parsed.to_json().unwrap()).unwrap();
    assert_eq!(rt.capacity, 2048);
    assert!(Config::from_json(r#"{"conflict_damp": 0.9}"#).is_err());

    // Anti-autophagy: Thought cannot supersede Explicit/Invariant & stability capped at 7d
    let (dir2, path2) = temp_store_path("anti");
    let mut c = MemoryStore::open(&path2, Config::default()).unwrap();
    let v_fact = vec![1.0, 0.0, 0.0, 0.0];
    let v_th = vec![0.90, 0.435, 0.0, 0.0];
    let ObserveOutcome::Encoded { .. } =
        c.remember_explicit("Auth uses Ed25519", MemoryKind::Invariant, 1.0, &["Auth".into()], &v_fact, 1000.0).unwrap()
    else {
        panic!();
    };
    let ObserveOutcome::Encoded { id: th_id, superseded, .. } =
        c.observe("仮説: Auth は HS256 に移行かも", Perspective::Thought, &["Auth".into()], &v_th, 2000.0).unwrap()
    else {
        panic!();
    };
    assert_eq!(superseded, None);
    for step in 1..=20 {
        let now = 2000.0 + step as f64 * DAY;
        let _ = c.recall("Auth", &v_th, now, false).unwrap();
        c.cite(&[th_id]).unwrap();
    }
    let th = c.get(th_id).unwrap().unwrap();
    assert_eq!(th.kind, MemoryKind::Episodic);
    assert!(th.stability <= 7.0 * DAY + 1e-6);
    drop(c);
    let _ = std::fs::remove_dir_all(&dir2);

    // Custom policy + Phase 2 dense schedule fragment consolidation + exact undo
    struct SchedulePolicy;
    impl MemoryPolicy for SchedulePolicy {
        fn salience(&self, _: &str, _: Perspective, _: &[String]) -> f64 { 0.9 }
        fn is_update(&self, text: &str) -> bool { text.contains("やっぱ") }
    }
    let (dir3, path3) = temp_store_path("dream");
    let mut store = MemoryStore::open_with_policy(&path3, Config::factual(), Box::new(SchedulePolicy)).unwrap();
    let v_a = vec![0.85, 0.527, 0.0, 0.0];
    let v_b = vec![0.85, 0.0, 0.527, 0.0];
    let v_c = vec![0.85, 0.0, 0.0, 0.527];
    let ObserveOutcome::Encoded { id: id1, .. } = store.observe("京都旅行は来週土曜", Perspective::User, &[], &v_a, 1000.0).unwrap() else { panic!() };
    let ObserveOutcome::Encoded { .. } = store.observe("京都旅行のホテルは四条", Perspective::User, &[], &v_b, 2000.0).unwrap() else { panic!() };
    let ObserveOutcome::Encoded { .. } = store.observe("京都旅行は9時新幹線集合", Perspective::User, &[], &v_c, 3000.0).unwrap() else { panic!() };
    let gist_v = vec![0.95, 0.18, 0.18, 0.18];
    let reps = store.dream(|cluster| {
        assert_eq!(cluster.len(), 3);
        Some(vec![("京都旅行まとめ: 来週土曜9時新幹線集合・ホテル四条".into(), gist_v.clone())])
    }, 4, 4000.0).unwrap();
    assert_eq!(reps.len(), 1);
    assert_eq!(store.stats("").unwrap().records, 1);
    store.undo_all(&reps).unwrap();
    assert_eq!(store.stats("").unwrap().records, 3);

    // Custom update cue supersedes id1
    let v_upd = vec![0.75, 0.50, 0.433, 0.0];
    let ObserveOutcome::Encoded { superseded, .. } = store.observe("京都旅行はやっぱ日曜集合", Perspective::User, &[], &v_upd, 5000.0).unwrap() else { panic!() };
    assert_eq!(superseded, Some(id1));
    drop(store);
    let _ = std::fs::remove_dir_all(&dir3);
}

#[test]
fn o1_cold_open_and_wal_crash_recovery_at_10k_768d() {
    let (dir, path) = temp_store_path("o1_10k");
    let n = 10_000usize;
    let dim = 768usize;
    let t0 = 1_700_000_000.0;
    let cfg = Config {
        capacity: 20_000,
        implicit_cap: 10_000,
        wal_compact_threshold: 25_000,
        ..Config::default()
    };

    {
        let mut store = MemoryStore::open(&path, cfg.clone()).unwrap();
        store.set_defaults("Asia/Tokyo;+09:00", "embeddinggemma-2");
        for i in 0..n {
            let v = synth_vec(i as u64 + 1, dim);
            let txt = format!("Trace #{i}: project_alpha_{i} architecture note and decision record");
            store.remember_explicit(&txt, MemoryKind::Semantic, 1.0, &[], &v, t0 + i as f64).unwrap();
        }
        let target_v = synth_vec(7777, dim);
        store.remember_explicit("Critical Ed25519 token verification fix for project_alpha_7777", MemoryKind::Invariant, 1.0, &["Ed25519".into()], &target_v, t0 + 20_000.0).unwrap();
        store.compact(t0 + 20_500.0).unwrap();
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
    assert_eq!(store.dim(), dim);
    eprintln!("[LLM One Memory 10k x 768d] cold_open={open_ms:.3}ms, o1_stats={stats_ms:.3}ms, disk={:.2}MB", disk_bytes as f64 / 1_048_576.0);
    assert!(open_ms < 25.0, "O(1) cold open too slow: {open_ms:.3}ms");

    // 2. Lazy Recall (Cauchy-Schwarz skips Cold Tails; Cold Arena read only for winners)
    let target_v = synth_vec(7777, dim);
    let t_first_recall = Instant::now();
    let r1 = store.peek("Ed25519 token verification project_alpha_7777", &target_v, t0 + 21_000.0, false).unwrap();
    let first_recall_ms = t_first_recall.elapsed().as_secs_f64() * 1000.0;
    assert!(!r1.items.is_empty());
    assert!(r1.items[0].text.contains("Ed25519"), "got: {:?}", r1.items[0].text);

    let t_warm_recall = Instant::now();
    let r2 = store.peek("Ed25519 token verification project_alpha_7777", &target_v, t0 + 21_000.0, false).unwrap();
    let warm_recall_ms = t_warm_recall.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(r1.items[0].id, r2.items[0].id);

    // 3. O(1) WAL incremental write + crash tail resilience
    let wal_v = synth_vec(999_999, dim);
    let t_write = Instant::now();
    let ObserveOutcome::Encoded { id: wal_id, .. } =
        store.remember_explicit("Tomorrow lunch with Kenji at Ginza 12:30", MemoryKind::Episodic, 1.0, &["Kenji".into()], &wal_v, t0 + 22_000.0).unwrap()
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
    let hit = reopened.peek("Kenji Ginza lunch", &wal_v, t0 + 22_500.0, false).unwrap();
    assert!(hit.items.iter().any(|x| x.id == wal_id));
    drop(reopened);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn arbitrary_dimensions_and_matryoshka_prefix_recall() {
    let t0 = 1_700_000_000.0;
    // Test across small, non-multiple-of-32, medium, and large embedding dimensions
    for &dim in &[4usize, 64, 100, 128, 384, 768, 1536, 3072] {
        let (dir, path) = temp_store_path(&format!("dim_{dim}"));
        let mut store = MemoryStore::open(&path, Config::default()).unwrap();
        for i in 0..12 {
            let v = synth_vec(1000 + i, dim);
            store.remember_explicit(&format!("item #{i} dim={dim}"), MemoryKind::Semantic, 1.0, &[], &v, t0 + i as f64).unwrap();
        }
        store.compact(t0 + 100.0).unwrap();
        assert_eq!(store.dim(), dim);

        let qv = synth_vec(1005, dim);
        let res = store.peek("item #5", &qv, t0 + 120.0, false).unwrap();
        assert!(res.items.first().is_some_and(|it| it.text.contains("item #5")), "failed same-dim recall for dim={dim}");

        // Matryoshka cross-dimension prefix query (e.g. 256d query against 768d/1536d/3072d store)
        if dim >= 768 {
            let matryoshka_q: Vec<f32> = qv[..256].to_vec();
            let mres = store.peek("item #5", &matryoshka_q, t0 + 130.0, false).unwrap();
            assert!(mres.items.first().is_some_and(|it| it.text.contains("item #5")), "failed Matryoshka 256d->{dim}d recall");
        }
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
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

    let a = synth_vec(42, 768);
    let b = synth_vec(43, 768);
    let exact: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
    let q = QuantVec::from_f32(&a).dot(&QuantVec::from_f32(&b));
    assert!((exact - q).abs() < 0.01);
    assert!((retrievability_finite(DAY, 100, 50.0) - 1.0).abs() < 1e-12);
}

#[test]
fn language_agnostic_tokenization_and_observation() {
    let mut toks = Vec::new();
    tokenize_hashes("the and for", &mut toks);
    assert!(!toks.is_empty(), "English function words must not be dropped");
    tokenize_hashes("これはてすとです", &mut toks);
    assert_eq!(toks.len(), 7, "pure hiragana must emit all overlapping bigrams");

    assert!(normalize_entities(&[]).is_empty());
    assert_eq!(normalize_entities(&[" Auth ".into(), "auth".into()]), vec!["Auth"]);

    let (dir, path) = temp_store_path("lang");
    let mut store = MemoryStore::open(&path, Config::default()).unwrap();
    for (i, txt) in ["ok", "こんにちは", "안녕하세요", "مرحبا"].iter().enumerate() {
        let v = synth_vec(500 + i as u64, 16);
        let out = store.observe(txt, Perspective::User, &[], &v, 1000.0 + i as f64).unwrap();
        assert!(matches!(out, ObserveOutcome::Encoded { .. }), "failed for {txt}");
    }
    assert_eq!(store.stats("").unwrap().records, 4);
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wal_epoch_ignores_stale_wal_after_compaction_crash() {
    let (dir, path) = temp_store_path("wal_epoch");
    let wal_path = dir.join("memory.lom.wal");
    let v1 = synth_vec(1, 32);
    let v2 = synth_vec(2, 32);
    let v3 = synth_vec(3, 32);

    let mut store = MemoryStore::open(&path, Config::default()).unwrap();
    let id1 = match store.remember_explicit("Epoch zero fact", MemoryKind::Invariant, 1.0, &[], &v1, 100.0).unwrap() {
        ObserveOutcome::Encoded { id, .. } => id,
        other => panic!("unexpected: {other:?}"),
    };
    assert_eq!(id1, 1);

    // Simulate a crash right between snapshot rename and WAL removal:
    // save the epoch-0 WAL bytes before compact(), then restore them after compact().
    let stale_wal = std::fs::read(&wal_path).unwrap();
    assert_eq!(&stale_wal[..4], b"LMW2");
    store.compact(110.0).unwrap();
    assert!(!wal_path.exists());
    // Also remove id1 in epoch 1, compact again, and restore the stale epoch-0 WAL that had id1.
    store.forget(id1).unwrap();
    store.compact(120.0).unwrap();
    drop(store);

    std::fs::write(&wal_path, &stale_wal).unwrap();
    let mut reopened = MemoryStore::open(&path, Config::default()).unwrap();
    assert_eq!(reopened.stats("").unwrap().records, 0, "stale epoch-0 WAL must be ignored");

    // New writes must overwrite the stale WAL with the current epoch and replay cleanly.
    reopened.remember_explicit("Epoch two fact", MemoryKind::Semantic, 1.0, &[], &v2, 200.0).unwrap();
    reopened.remember_explicit("Epoch two second", MemoryKind::Semantic, 1.0, &[], &v3, 201.0).unwrap();
    drop(reopened);

    let mut reopened2 = MemoryStore::open(&path, Config::default()).unwrap();
    assert_eq!(reopened2.stats("").unwrap().records, 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quant_and_find_min_edge_cases() {
    assert_eq!(find_min(&[]), (0, 0.0));
    assert_eq!(find_min(&[(10, 0.5), (20, -0.2), (30, 0.1)]), (1, -0.2));

    let q_bad = QuantVec::from_f32(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0]);
    assert_eq!(q_bad.data, vec![0, 0, 0, 0]);
    assert_eq!(q_bad.dot(&q_bad), 0.0);
    assert_eq!(QuantVec { scale: 1.0, data: vec![] }.dot(&q_bad), 0.0);
}

#[test]
fn config_validation_and_json_roundtrip_edge_cases() {
    let cfg = Config::companion();
    let json = cfg.to_json().unwrap();
    let round = Config::from_json(&json).unwrap();
    assert_eq!(round.enabled_perspectives, cfg.enabled_perspectives);
    assert_eq!(round.capacity, cfg.capacity);

    assert!(Config::from_json("not json").is_err());
    assert!(Config::from_json("[]").is_err());
    assert!(Config::from_json("{\"capacity\": 1}").is_err());
    assert!(Config::from_json("{\"capacity\": 10, \"implicit_cap\": 10}").is_err());
    assert!(Config::from_json("{\"w_dense\": 0.9, \"w_lexical\": 0.9, \"w_graph\": 0.0}").is_err());
    assert!(Config::from_json("{\"conflict_damp\": 0.6}").is_err());
    assert!(Config::from_json("{\"enabled_perspectives\": [true, false]}").is_err());

    let bad = Config { min_score: f64::NAN, ..Config::default() };
    assert!(bad.validate().is_err());
}

#[test]
fn flat_csr_rejects_corrupt_and_overflow_headers() {
    let csr = FlatCsrIndex::build([("hello world", &["Rust".to_owned()][..])]);
    let mut bytes = Vec::new();
    csr.write_to(&mut bytes).unwrap();
    assert!(FlatCsrIndex::read_from(&mut bytes.as_slice()).is_ok());

    // Truncated header
    assert!(FlatCsrIndex::read_from(&mut &bytes[..10]).is_err());

    // Excessive doc_count exceeding safety bounds
    let mut bad_count = bytes.clone();
    bad_count[0..4].copy_from_slice(&20_000_000u32.to_le_bytes());
    assert!(FlatCsrIndex::read_from(&mut bad_count.as_slice()).is_err());
}

#[test]
fn clean_text_and_time_offset_edge_cases() {
    assert_eq!(clean_text("  hello   \n\t world  ", 100), "hello world");
    assert_eq!(clean_text("あいうえお", 3), "あいう");
    assert_eq!(clean_text("   ", 10), "");

    assert_eq!(parse_utc_offset_secs("UTC"), 0);
    assert_eq!(parse_utc_offset_secs("Asia/Tokyo;+09:00"), 9 * 3600);
    assert_eq!(parse_utc_offset_secs("-0530"), -(5 * 3600 + 30 * 60));
    assert_eq!(parse_utc_offset_secs("+25:00"), 0);
    assert_eq!(parse_utc_offset_secs("invalid"), 0);
    assert!(fmt_local(-62_200_000_000, "UTC").starts_with('-'));
}
