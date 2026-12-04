//! Off-Topic Intrusion & Multi-Memory Recall Benchmark (ENGRAM v2.3)
//!
//! Models the exact real-world failure mode where a user has a skewed hobby/work memory bank
//! (e.g. 120 electronics/soldering/ESP32 memories) and makes unrelated casual small talk
//! ("今日はいい天気だね、ラーメン食べたいな", "眠いからコーヒー飲もう", etc.).
//!
//! Tests 3 realistic embedding anisotropy regimes (low=0.25, medium=0.45, high=0.60 like EmbeddingGemma):
//! - Suite A: Unrelated small talk & off-topic queries -> measures Off-Topic Intrusion Rate (OIR)
//! - Suite B: Multi-memory on-topic queries -> measures Recall@5, Multi-Hit Rate, and Precision
//! - Suite C: Single-fact & rare-identifier queries -> ensures sharp precision without junk padding

use engram::{Config, Engram, MemoryKind, Perspective, DAY};

const DIM: usize = 128;

/// Deterministic realistic embedding simulator with configurable anisotropy cone (`cone_weight`),
/// orthogonal topic basis vectors, and deterministic per-text random residual noise.
struct RealisticEmbedder {
    cone_weight: f32,
}

impl RealisticEmbedder {
    fn new(cone_weight: f32) -> Self {
        Self { cone_weight }
    }

    fn hash_f32(seed: u64) -> f32 {
        let mut x = seed ^ 0x9e3779b97f4a7c15;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        // Map to [-1, 1]
        ((x as f64 / u64::MAX as f64) * 2.0 - 1.0) as f32
    }

    /// Embeds `text` belonging to `topic_id` (0..24) with realistic anisotropy:
    /// - Shared anisotropy cone axis (dims 0..16): creates realistic baseline cosine `~cone_weight^2`
    /// - Topic subspace (4 dedicated dims per topic): strong positive correlation within same topic
    /// - Per-text fine noise across all 128 dims: creates realistic Gaussian spread `sigma ~ 0.03-0.05`
    fn embed(&self, text: &str, topic_id: usize, subtopic_id: usize, noise_scale: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; DIM];
        // 1. Global anisotropy cone (every sentence in natural language shares this cone)
        let cone_per_dim = self.cone_weight / 4.0;
        for x in v.iter_mut().take(16) {
            *x += cone_per_dim;
        }
        // 2. Topic cluster subspace (dims 16..112, 4 dims per topic)
        let base = 16 + (topic_id % 24) * 4;
        v[base] += 0.65;
        v[base + 1] += 0.55;
        v[base + 2] += 0.35 * ((subtopic_id % 3) as f32 * 0.3 + 0.5);
        v[base + 3] += 0.25;
        // 3. Deterministic per-text semantic/lexical variation (Gaussian-like sum of 3 hashes)
        let mut h = 0xcbf29ce484222325u64;
        for b in text.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        for (d, x) in v.iter_mut().enumerate() {
            let n = (Self::hash_f32(h.wrapping_add(d as u64 * 3))
                + Self::hash_f32(h.wrapping_add(d as u64 * 3 + 1))
                + Self::hash_f32(h.wrapping_add(d as u64 * 3 + 2)))
                / 3.0;
            *x += n * noise_scale;
        }
        // L2 normalize
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut v {
            *x /= norm;
        }
        v
    }
}

struct BenchMetrics {
    intrusion_rate: f64,
    mean_intrusions: f64,
    multi_recall: f64,
    multi_hit_rate: f64,
    multi_precision: f64,
    rare_id_hit: bool,
}

fn run_regime(cone_weight: f32, label: &str) -> BenchMetrics {
    let emb = RealisticEmbedder::new(cone_weight);
    let mut eng = Engram::new(Config::default()).unwrap();
    let t0 = 1_700_000_000.0;

    // Populate 120 electronics/hardware memories (topics 0..5) with realistic Japanese/English phrasing
    let electronics_templates = [
        (0, "ESP32-S3の電源回路には3.3V低ドロップアウトレギュレータを使っている"),
        (0, "ESP32のディープスリープ時の消費電流を20uA以下に抑える設計にしている"),
        (0, "ESP32のGPIO0はブートモード選択に使うためプルアップ抵抗を入れている"),
        (0, "ESP32のWi-Fi送信時は瞬間電流が大きいので470uFの電解コンデンサを配置している"),
        (1, "鉛フリーはんだ付けのコテ先温度は普段350度に設定している"),
        (1, "SMD部品のリフローには低温はんだペーストとホットプレートを使っている"),
        (1, "フラックス洗浄にはIPAを使って基板のベタつきを落としている"),
        (1, "細いピッチのQFN実装ではソルダーウィックでブリッジを除去している"),
        (2, "KiCadで2層基板を設計するときはGNDベタを裏面全面に敷いている"),
        (2, "JLCPCBへの基板発注時はガーバーデータとドリルファイルをZIPにまとめている"),
        (2, "KiCadの電源配線幅は1Aあたり0.5mm以上を確保するルールにしている"),
        (2, "基板のシルク印刷は部品実装後に読める位置へずらして配置している"),
        (3, "オシロスコープの帯域は100MHzの4チャンネル機をデスクに置いている"),
        (3, "I2Cバスの波形確認にはロジックアナライザとプルアップ4.7kオームを使っている"),
        (3, "UARTデバッグでは115200bpsでシリアルログを常時出力している"),
        (3, "MOSFETのゲート駆動にはリンギング防止の100オーム抵抗を直列に入れている"),
        (4, "STM32F407のDMA転送でADCサンプリングを高速化している"),
        (4, "エラーコードERR_I2C_NACK_0x48は温湿度センサの配線断線が原因だった"),
        (4, "リチウムイオン電池の充電回路にはTP4056モジュールと保護ICを組み合わせている"),
        (4, "ブレッドボード試作ではジャンパ線の接触不良に気をつけている"),
    ];

    for rep in 0..6 {
        for (idx, &(topic, text)) in electronics_templates.iter().enumerate() {
            let full = if rep == 0 {
                text.to_owned()
            } else {
                format!("{text}（実験メモ#{rep}-{idx}）")
            };
            let v = emb.embed(&full, topic, idx, 0.22);
            eng.remember_explicit("electronics", &full, MemoryKind::Semantic, 1.0, &[], &v, t0 + (rep * 20 + idx) as f64 * 3600.0);
        }
    }

    // Add 10 daily preference memories (topic 6)
    let daily_facts = [
        "普段は浅煎りのエチオピア産ハンドドリップコーヒーを朝に飲んでいる",
        "コーヒーはブラック派で砂糖やミルクは入れない",
        "デスクワーク中の飲み物はコーヒーかほうじ茶が多い",
        "週末は近所の公園を30分ほどジョギングしている",
        "アレルギーはなく辛い料理も好き",
    ];
    for (i, fact) in daily_facts.iter().enumerate() {
        let v = emb.embed(fact, 6, i, 0.20);
        eng.remember_explicit("daily", fact, MemoryKind::Semantic, 1.0, &[], &v, t0 + 10.0 * DAY + i as f64 * 3600.0);
    }

    let now = t0 + 15.0 * DAY;

    // -----------------------------------------------------------------------
    // Suite A: 30 completely unrelated small-talk & off-topic queries (topics 10..23)
    // Intentionally contain common Japanese particles/verbs ("している", "使っている", "好き", "今日")!
    // -----------------------------------------------------------------------
    let unrelated_queries: &[(usize, &str)] = &[
        (10, "今日はいい天気だね、お昼にラーメンでも食べようかな"),
        (10, "最近すごく眠いんだけど午後も頑張っている"),
        (11, "こんにちは！今日は元気にしてる？"),
        (11, "雨降ってきたから傘を持って出かけないと"),
        (12, "昨日見た映画がすごく面白かったんだよね"),
        (12, "今度の連休に温泉旅行へ行きたいと思っている"),
        (13, "猫が窓際で昼寝していてかわいい"),
        (13, "パスタを茹でる時の塩加減って難しいよね"),
        (14, "確定申告の医療費控除の書き方を教えて"),
        (14, "中世ヨーロッパのゴシック建築の特徴を知りたい"),
        (15, "ギターのFコードがうまく押さえられない"),
        (15, "新幹線の自由席と指定席の料金差ってどれくらい？"),
        (16, "今年のプロ野球の順位予想どう思う？"),
        (16, "サッカーのオフサイドルールを簡単に説明して"),
        (17, "洗濯物を部屋干しする時に臭わないコツはある？"),
        (17, "観葉植物のモンステラに水をあげる頻度を教えて"),
        (18, "東京駅から羽田空港まで一番早い行き方は？"),
        (18, "英語の現在完了形と過去形の使い分けがわからない"),
        (19, "おすすめのミステリー小説を3冊教えてほしい"),
        (19, "カレーに隠し味でチョコレートを入れるとおいしいらしい"),
        (20, "Hey, how is your day going today?"),
        (20, "I feel like eating sushi for dinner tonight"),
        (21, "What is the capital city of Iceland?"),
        (21, "Can you tell me a short joke about penguins?"),
        (22, "ピアノの発表会に向けて毎日少しずつ練習している"),
        (22, "夏休みの自由研究で星空観察をする予定なんだ"),
        (23, "スーパーでキャベツが安かったから回鍋肉を作るよ"),
        (23, "肩こりがひどいので簡単なストレッチを知りたい"),
        (10, "今夜は月がきれいだね"),
        (11, "ありがとう、助かったよ！"),
    ];

    let mut intruded_queries = 0usize;
    let mut total_intrusions = 0usize;
    for &(topic, q) in unrelated_queries {
        let qv = emb.embed(q, topic, 0, 0.24);
        let res = eng.peek("", q, &qv, now, false);
        if !res.items.is_empty() {
            intruded_queries += 1;
            total_intrusions += res.items.len();
        }
    }
    let intrusion_rate = intruded_queries as f64 / unrelated_queries.len() as f64;
    let mean_intrusions = total_intrusions as f64 / unrelated_queries.len() as f64;

    // -----------------------------------------------------------------------
    // Suite B: Multi-memory on-topic queries (should recall MULTIPLE relevant memories, not just 1!)
    // -----------------------------------------------------------------------
    let on_topic_queries: &[(usize, &str, &str)] = &[
        (0, "ESP32の電源回路や消費電流の設計ってどうしてたっけ？", "ESP32"),
        (1, "はんだ付けの温度設定やフラックス洗浄のやり方を教えて", "はんだ"),
        (2, "KiCadの基板設計やJLCPCB発注のルールどうなってた？", "基板"),
        (3, "オシロスコープやI2Cのデバッグ環境どうしてたっけ", "オシロ"),
        (6, "普段飲んでいるコーヒーの好みを教えて", "コーヒー"),
    ];

    let mut sum_recall = 0.0;
    let mut multi_hits = 0usize;
    let mut sum_precision = 0.0;
    for &(topic, q, expected_kw) in on_topic_queries {
        let qv = emb.embed(q, topic, 0, 0.16);
        let res = eng.peek("", q, &qv, now, false);
        let relevant_returned = res.items.iter().filter(|it| {
            // Relevant if from the target topic's namespace/content
            it.text.contains(expected_kw)
                || (topic == 1 && (it.text.contains("フラックス") || it.text.contains("SMD") || it.text.contains("QFN")))
                || (topic == 2 && (it.text.contains("KiCad") || it.text.contains("JLCPCB")))
                || (topic == 3 && (it.text.contains("I2C") || it.text.contains("UART") || it.text.contains("MOSFET")))
                || (topic == 6 && it.namespace == "daily")
        }).count();
        if relevant_returned >= 2 {
            multi_hits += 1;
        }
        sum_recall += (relevant_returned as f64 / 3.0).min(1.0);
        if !res.items.is_empty() {
            sum_precision += relevant_returned as f64 / res.items.len() as f64;
        }
    }
    let n_on = on_topic_queries.len() as f64;

    // -----------------------------------------------------------------------
    // Suite C: Rare identifier lookup (even with weak dense vector, exact error code must hit!)
    // -----------------------------------------------------------------------
    let rare_q = "ERR_I2C_NACK_0x48 の原因なんだった？";
    let rare_v = emb.embed(rare_q, 18, 0, 0.25); // deliberately off-topic dense vector!
    let rare_res = eng.peek("", rare_q, &rare_v, now, false);
    let rare_id_hit = rare_res.items.iter().any(|it| it.text.contains("ERR_I2C_NACK_0x48"));

    // Also verify perspective check (unused warning guard)
    let _ = Perspective::User;

    println!(
        "[{label} (cone={cone_weight:.2})] OIR={:.1}% ({intruded_queries}/{}) | mean_intrusions={mean_intrusions:.2} | multi_recall={:.1}% | multi_hit(>1)={:.1}% | precision={:.1}% | rare_id={rare_id_hit}",
        intrusion_rate * 100.0,
        unrelated_queries.len(),
        (sum_recall / n_on) * 100.0,
        (multi_hits as f64 / n_on) * 100.0,
        (sum_precision / n_on) * 100.0,
    );

    BenchMetrics {
        intrusion_rate,
        mean_intrusions,
        multi_recall: sum_recall / n_on,
        multi_hit_rate: multi_hits as f64 / n_on,
        multi_precision: sum_precision / n_on,
        rare_id_hit,
    }
}

#[test]
fn off_topic_intrusion_and_multi_memory_benchmark() {
    let low = run_regime(0.45, "low-anisotropy");
    let med = run_regime(0.68, "med-anisotropy");
    let high = run_regime(0.80, "high-anisotropy/Gemma");

    for (name, m) in [("low", low), ("med", med), ("high", high)] {
        assert!(
            m.intrusion_rate <= 0.05,
            "{name}: off-topic intrusion rate too high: {:.1}% (mean={:.2})",
            m.intrusion_rate * 100.0,
            m.mean_intrusions
        );
        assert!(
            m.multi_recall >= 0.90,
            "{name}: multi-memory on-topic recall too low: {:.1}%",
            m.multi_recall * 100.0
        );
        assert!(
            m.multi_hit_rate >= 0.80,
            "{name}: expected multiple memories recalled per query, got {:.1}%",
            m.multi_hit_rate * 100.0
        );
        assert!(
            m.multi_precision >= 0.90,
            "{name}: on-topic precision too low: {:.1}%",
            m.multi_precision * 100.0
        );
        assert!(m.rare_id_hit, "{name}: rare error code lookup missed");
    }

    // Verify persistent EngramStore (ENG3 snapshot + FlatCsrIndex) matches in-memory 0% OIR & multi-hit recall
    #[cfg(feature = "store")]
    {
        let dir = std::env::temp_dir().join(format!("engram_intrusion_store_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mem.eng");
        let emb = RealisticEmbedder::new(0.80);
        let t0 = 1_700_000_000.0;
        {
            let mut st = engram::EngramStore::open(&path, Config::default()).unwrap();
            let facts = [
                (0, "ESP32-S3の電源回路には3.3V低ドロップアウトレギュレータを使っている"),
                (0, "ESP32のディープスリープ時の消費電流を20uA以下に抑える設計にしている"),
                (0, "ESP32のWi-Fi送信時は瞬間電流が大きいので470uFの電解コンデンサを配置している"),
                (1, "鉛フリーはんだ付けのコテ先温度は普段350度に設定している"),
                (2, "KiCadで2層基板を設計するときはGNDベタを裏面全面に敷いている"),
            ];
            for rep in 0..8 {
                for (i, &(topic, txt)) in facts.iter().enumerate() {
                    let full = if rep == 0 { txt.to_owned() } else { format!("{txt} #{rep}-{i}") };
                    let v = emb.embed(&full, topic, i, 0.22);
                    st.remember_explicit("electronics", &full, MemoryKind::Semantic, 1.0, &[], &v, t0 + (rep * 10 + i) as f64 * 60.0).unwrap();
                }
            }
            st.compact(t0 + DAY).unwrap();
        }
        // Cold-open from disk and test off-topic small talk vs multi-memory on-topic recall
        let mut st = engram::EngramStore::open(&path, Config::default()).unwrap();
        let now = t0 + 2.0 * DAY;
        for (topic, q) in [
            (10, "今日はいい天気だね、お昼にラーメンでも食べようかな"),
            (12, "サッカーのオフサイドルールを簡単に説明して"),
            (14, "確定申告の医療費控除の書き方を教えて"),
        ] {
            let qv = emb.embed(q, topic, 0, 0.24);
            let res = st.peek("", q, &qv, now, false).unwrap();
            assert!(res.items.is_empty(), "EngramStore intruded on '{q}': {:?}", res.items);
        }
        let on_q = "ESP32の電源回路や消費電流の設計ってどうしてたっけ？";
        let on_v = emb.embed(on_q, 0, 0, 0.16);
        let on_res = st.peek("", on_q, &on_v, now, false).unwrap();
        assert!(on_res.items.len() >= 2, "EngramStore should recall multiple ESP32 memories, got {}", on_res.items.len());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
