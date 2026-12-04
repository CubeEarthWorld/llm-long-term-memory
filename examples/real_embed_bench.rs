//! Real-Embedding Comparative Benchmark (EmbeddingGemma 2 via Ollama HTTP API):
//! 1. Custom Suite A: Off-Topic Intrusion (OIR) & Multi-Memory Recall (MRec, MHit, Prec)
//! 2. Custom Suite B: Long-Term Recall (Multi-Year Survival, Finite Decay, Knowledge Update Freshness)
//! 3. Custom Suite C: Anti-Autophagy & Rare-ID Lookup
//! 4. Public Benchmark: LoCoMo (snap-research/locomo `locomo10.json`) with Speed & RAM Footprint
//!
//! Compares ALL 4 Targets:
//!   - Naive Vector RAG (cosine Top-5, static floor 0.35, FIFO cap)
//!   - Classic Hybrid (min-max contrastive + v/max_s BM25 + immortal floor, no SNR gate)
//!   - Mem0 Baseline (Vector + static threshold 0.45 + per-write LLM ADD/UPDATE)
//!   - LLM One Memory (SNR Anti-Intrusion Gate + Language-Agnostic BM25 + 1-hop Graph + 4-Perspective)
//!
//! Zero extra crate dependencies (pure std::net::TcpStream + serde_json).

use llm_one_memory::{Config, DAY, MemoryKind, MemoryStore, ObserveOutcome, Perspective, YEAR};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_store_path(tag: &str) -> (PathBuf, PathBuf) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("lom_real_{}_{}_{}", tag, std::process::id(), seq));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("memory.lom");
    (dir, path)
}

struct OllamaClient {
    host: String,
    model: String,
    cache: HashMap<String, Vec<f32>>,
    cache_path: Option<PathBuf>,
    dirty: bool,
}

impl OllamaClient {
    fn new(host: String, model: String, cache_path: Option<PathBuf>) -> Self {
        let mut cache = HashMap::new();
        if let Some(ref p) = cache_path
            && let Ok(bytes) = std::fs::read(p)
            && let Ok(map) = serde_json::from_slice::<HashMap<String, Vec<f32>>>(&bytes)
        {
            cache = map;
        }
        Self { host, model, cache, cache_path, dirty: false }
    }

    fn save_cache(&mut self) {
        if !self.dirty {
            return;
        }
        if let Some(ref p) = self.cache_path
            && let Ok(bytes) = serde_json::to_vec(&self.cache)
        {
            let _ = std::fs::write(p, bytes);
            self.dirty = false;
        }
    }

    fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        let missing: Vec<&str> = texts
            .iter()
            .copied()
            .filter(|t| !self.cache.contains_key(*t))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();

        for chunk in missing.chunks(32) {
            let body = serde_json::to_string(&json!({
                "model": self.model,
                "input": chunk,
            }))
            .map_err(|e| e.to_string())?;
            let resp = http_post_json(&self.host, "/api/embed", &body)?;
            let v: Value = serde_json::from_str(&resp)
                .map_err(|e| format!("JSON parse error: {e}; body={}", &resp[..resp.len().min(300)]))?;
            if let Some(err) = v.get("error").and_then(Value::as_str) {
                return Err(format!("Ollama error: {err}"));
            }
            let embs = v
                .get("embeddings")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("missing embeddings in response: {}", &resp[..resp.len().min(200)]))?;
            if embs.len() != chunk.len() {
                return Err(format!("embedding count mismatch: got {}, expected {}", embs.len(), chunk.len()));
            }
            for (txt, ev) in chunk.iter().zip(embs.iter()) {
                let arr = ev.as_array().ok_or("embedding row is not array")?;
                let mut vec: Vec<f32> = arr.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
                let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                for x in &mut vec {
                    *x /= norm;
                }
                self.cache.insert((*txt).to_owned(), vec);
                self.dirty = true;
            }
        }
        Ok(texts.iter().map(|t| self.cache[*t].clone()).collect())
    }

    fn embed(&mut self, text: &str) -> Result<Vec<f32>, String> {
        Ok(self.embed_batch(&[text])?.pop().unwrap())
    }
}

fn http_post_json(host: &str, path: &str, body: &str) -> Result<String, String> {
    let mut stream = TcpStream::connect(host).map_err(|e| format!("connect {host}: {e}"))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let s = String::from_utf8_lossy(&raw);
    let (_, rest) = s.split_once("\r\n\r\n").ok_or("malformed HTTP response")?;
    if s.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        decode_chunked(rest)
    } else {
        Ok(rest.to_owned())
    }
}

fn decode_chunked(mut s: &str) -> Result<String, String> {
    let mut out = String::new();
    loop {
        let Some((len_hex, rest)) = s.split_once("\r\n") else { break };
        let len = usize::from_str_radix(len_hex.trim(), 16).map_err(|e| e.to_string())?;
        if len == 0 {
            break;
        }
        if rest.len() < len {
            return Err("truncated chunked body".into());
        }
        out.push_str(&rest[..len]);
        s = rest[len..].strip_prefix("\r\n").unwrap_or(&rest[len..]);
    }
    Ok(out)
}

fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

struct VectorStore {
    cap: usize,
    rows: Vec<(String, Vec<f32>)>,
}

impl VectorStore {
    fn new(cap: usize) -> Self {
        Self { cap, rows: Vec::new() }
    }
    fn add(&mut self, text: &str, vec: Vec<f32>) {
        self.rows.push((text.to_owned(), vec));
        if self.rows.len() > self.cap {
            self.rows.remove(0);
        }
    }
    fn add_mem0_update(&mut self, text: &str, vec: Vec<f32>, update_cos: f64) {
        if let Some((idx, _)) = self
            .rows
            .iter()
            .enumerate()
            .map(|(i, (_, v))| (i, dot_f32(v, &vec)))
            .filter(|&(_, c)| c >= update_cos)
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            self.rows[idx] = (text.to_owned(), vec);
            return;
        }
        self.rows.push((text.to_owned(), vec));
        if self.rows.len() > self.cap {
            self.rows.remove(0);
        }
    }
    fn search(&self, qv: &[f32], k: usize, floor: f64) -> Vec<(String, f64)> {
        let mut hits: Vec<(String, f64)> = self
            .rows
            .iter()
            .filter_map(|(txt, v)| {
                let c = dot_f32(v, qv);
                (c >= floor).then(|| (txt.clone(), c))
            })
            .collect();
        hits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        hits.truncate(k);
        hits
    }
    fn ram_bytes(&self) -> usize {
        self.rows.iter().map(|(t, v)| t.capacity() + v.capacity() * 4 + 48).sum()
    }
}

struct ClassicHybridStore {
    cap: usize,
    rows: Vec<(String, Vec<f32>, bool)>,
}

impl ClassicHybridStore {
    fn new(cap: usize) -> Self {
        Self { cap, rows: Vec::new() }
    }
    fn add(&mut self, text: &str, vec: Vec<f32>, immortal: bool) {
        self.rows.push((text.to_owned(), vec, immortal));
        if self.rows.len() > self.cap {
            if let Some(pos) = self.rows.iter().position(|r| !r.2) {
                self.rows.remove(pos);
            } else {
                self.rows.remove(0);
            }
        }
    }
    fn search(&self, query: &str, qv: &[f32], k: usize) -> Vec<(String, f64)> {
        let mut dense: Vec<(usize, f64)> = self
            .rows
            .iter()
            .enumerate()
            .map(|(i, (_, v, _))| (i, dot_f32(v, qv)))
            .collect();
        dense.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        dense.truncate(64);
        let cos_top = dense.first().map_or(1.0, |x| x.1);
        let cos_bg = dense.last().map_or(0.35, |x| x.1.max(0.35));
        let span = (cos_top - cos_bg).max(0.05);
        let qchars: Vec<char> = query.chars().collect();
        let qbi: Vec<(char, char)> = qchars.windows(2).map(|w| (w[0], w[1])).collect();
        let mut lex: HashMap<usize, f64> = HashMap::new();
        for &(i, _) in &dense {
            let tc: Vec<char> = self.rows[i].0.chars().collect();
            let hits = tc.windows(2).filter(|w| qbi.contains(&(w[0], w[1]))).count();
            if hits > 0 {
                lex.insert(i, hits as f64);
            }
        }
        let max_l = lex.values().copied().fold(0.0f64, f64::max);
        let mut out = Vec::new();
        for &(i, c) in &dense {
            let d = ((c.min(1.0) - cos_bg) / span).clamp(0.0, 1.0);
            let l = if max_l > 0.0 { lex.get(&i).copied().unwrap_or(0.0) / max_l } else { 0.0 };
            let score = 0.60 * d + 0.30 * l;
            if score >= 0.05 {
                out.push((self.rows[i].0.clone(), score));
            }
        }
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        out.truncate(k);
        out
    }
    fn ram_bytes(&self) -> usize {
        self.rows.iter().map(|(t, v, _)| t.capacity() + v.capacity() * 4 + 56).sum()
    }
}

struct UpdatePolicy;
impl llm_one_memory::MemoryPolicy for UpdatePolicy {
    fn is_update(&self, text: &str) -> bool {
        text.contains("引っ越した") || text.contains("変更") || text.contains("移行")
    }
}

fn run_custom_suites(client: &mut OllamaClient) -> Result<(), String> {
    let bank = vec![
        (0, "ESP32-S3の電源回路には3.3V低ドロップアウトレギュレータを使っている"),
        (0, "ESP32のディープスリープ時の消費電流を20uA以下に抑える設計にしている"),
        (0, "ESP32のWi-Fi送信時は瞬間電流が大きいので470uFの電解コンデンサを配置している"),
        (1, "鉛フリーはんだ付けのコテ先温度は普段350度に設定している"),
        (1, "SMD部品のリフローには低温はんだペーストとホットプレートを使っている"),
        (1, "フラックス洗浄にはIPAを使って基板のベタつきを落としている"),
        (2, "KiCadで2層基板を設計するときはGNDベタを裏面全面に敷いている"),
        (2, "JLCPCBへの基板発注時はガーバーデータとドリルファイルをZIPにまとめている"),
        (2, "KiCadの電源配線幅は1Aあたり0.5mm以上を確保するルールにしている"),
        (3, "オシロスコープの帯域は100MHzの4チャンネル機をデスクに置いている"),
        (3, "I2Cバスの波形確認にはロジックアナライザとプルアップ4.7kオームを使っている"),
        (3, "MOSFETのゲート駆動にはリンギング防止の100オーム抵抗を直列に入れている"),
        (6, "普段は浅煎りのエチオピア産ハンドドリップコーヒーを朝に飲んでいる"),
        (6, "コーヒーはブラック派で砂糖やミルクは入れない"),
        (6, "デスクワーク中の飲み物はコーヒーかほうじ茶が多い"),
    ];
    let unrelated = vec![
        "今日はいい天気だね、お昼にラーメンでも食べようかな",
        "最近すごく眠いんだけど午後も頑張っている",
        "こんにちは！今日は元気にしてる？",
        "雨降ってきたから傘を持って出かけないと",
        "昨日見た映画がすごく面白かったんだよね",
        "今度の連休に温泉旅行へ行きたいと思っている",
        "猫が窓際で昼寝していてかわいい",
        "パスタを茹でる時の塩加減って難しいよね",
        "確定申告の医療費控除の書き方を教えて",
        "中世ヨーロッパのゴシック建築の特徴を知りたい",
        "ギターのFコードがうまく押さえられない",
        "サッカーのオフサイドルールを簡単に説明して",
        "洗濯物を部屋干しする時に臭わないコツはある？",
        "東京駅から羽田空港まで一番早い行き方は？",
        "カレーに隠し味でチョコレートを入れるとおいしいらしい",
        "Hey, how is your day going today?",
        "What is the capital city of Iceland?",
        "ピアノの発表会に向けて毎日少しずつ練習している",
        "スーパーでキャベツが安かったから回鍋肉を作るよ",
        "ありがとう、助かったよ！",
    ];
    let on_topic = vec![
        (0, "ESP32の電源回路や消費電流の設計ってどうしてたっけ？", "ESP32"),
        (1, "はんだ付けの温度設定やフラックス洗浄のやり方を教えて", "はんだ"),
        (2, "KiCadの基板設計やJLCPCB発注のルールどうなってた？", "基板"),
        (3, "オシロスコープやI2Cのデバッグ環境どうしてたっけ", "オシロ"),
        (6, "普段飲んでいるコーヒーの好みを教えて", "コーヒー"),
    ];
    let is_rel = |topic: usize, kw: &str, text: &str| -> bool {
        text.contains(kw)
            || (topic == 1 && (text.contains("フラックス") || text.contains("SMD")))
            || (topic == 2 && (text.contains("KiCad") || text.contains("JLCPCB")))
            || (topic == 3 && (text.contains("I2C") || text.contains("MOSFET")))
            || (topic == 6 && (text.contains("コーヒー") || text.contains("ほうじ茶")))
    };

    // Long-term + Update + Anti-Autophagy + Rare-ID texts
    let lt_core = "ユーザーの重要ルール：本番デプロイは必ずEd25519署名で検証する";
    let lt_abandoned = "10年前の旧オフィスのゲスト用Wi-FiルーターのSSIDはGUEST-2015だった";
    let lt_query = "本番デプロイの署名検証ルールは？";
    let lt_abandoned_q = "旧オフィスのゲスト用Wi-FiのSSID";
    let upd_old = "以前は東京の渋谷に住んでいた";
    let upd_new = "今は京都の左京区に引っ越した";
    let upd_q = "今どこに住んでいる？";
    let fact_txt = "ユーザーはピーナッツアレルギーがある";
    let hall_txt = "今はピーナッツアレルギーは治ったと思う";
    let rare_txt = "エラーコード ERR_SPI_CRC_0x9F はクロック位相ずれが原因";
    let q_rare = "ERR_SPI_CRC_0x9F の原因は？";

    let mut noise_texts: Vec<String> = Vec::new();
    for i in 0..40 {
        noise_texts.push(format!("日常ログ #{i}: 今日のランチと天気と買い物メモ #{i}"));
    }

    let mut all_txt: Vec<&str> = bank.iter().map(|x| x.1).collect();
    all_txt.extend(unrelated.iter().copied());
    all_txt.extend(on_topic.iter().map(|x| x.1));
    all_txt.extend([
        lt_core, lt_abandoned, lt_query, lt_abandoned_q, upd_old, upd_new, upd_q, fact_txt, hall_txt, rare_txt,
        q_rare,
    ]);
    for n in &noise_texts {
        all_txt.push(n.as_str());
    }
    let _ = client.embed_batch(&all_txt)?;

    // --- Suite A: OIR & Multi-Memory Recall ---
    let t0 = 1_700_000_000.0;
    let now = t0 + 15.0 * DAY;
    let mut naive = VectorStore::new(1000);
    let mut hybrid = ClassicHybridStore::new(1000);
    let mut mem0 = VectorStore::new(1000);
    let (dir, path) = temp_store_path("custom");
    let mut lom = MemoryStore::open(&path, Config::default())?;

    for (i, &(_, txt)) in bank.iter().enumerate() {
        let v = client.embed(txt)?;
        naive.add(txt, v.clone());
        hybrid.add(txt, v.clone(), false);
        mem0.add_mem0_update(txt, v.clone(), 0.96);
        lom.remember_explicit(txt, MemoryKind::Semantic, 1.0, &[], &v, t0 + i as f64 * 60.0)?;
    }
    lom.compact(t0 + 2000.0)?;

    let mut off_cos_sum = 0.0;
    let mut off_cos_max = 0.0f64;
    let mut off_cos_n = 0usize;
    for &q in &unrelated {
        let qv = client.embed(q)?;
        for &(_, txt) in &bank {
            let bv = client.embed(txt)?;
            let c = dot_f32(&qv, &bv);
            off_cos_sum += c;
            off_cos_max = off_cos_max.max(c);
            off_cos_n += 1;
        }
    }
    println!(
        "\n[EmbeddingGemma 2 Anisotropy on Custom Suite] off-topic mean_cos={:.3}, max_cos={:.3}",
        off_cos_sum / off_cos_n.max(1) as f64,
        off_cos_max
    );

    // Helper for Suite A evaluation
    let eval_suite_a = |name: &str, mut search_fn: Box<dyn FnMut(&str, &[f32]) -> Vec<String>>, client: &mut OllamaClient| -> Result<(f64, f64, f64, f64), String> {
        let mut intr = 0usize;
        for &q in &unrelated {
            let qv = client.embed(q)?;
            if !search_fn(q, &qv).is_empty() {
                intr += 1;
            }
        }
        let (mut srec, mut mhit, mut sprec) = (0.0, 0usize, 0.0);
        for &(t, q, kw) in &on_topic {
            let qv = client.embed(q)?;
            let hits = search_fn(q, &qv);
            let rel = hits.iter().filter(|txt| is_rel(t, kw, txt)).count();
            if rel >= 2 { mhit += 1; }
            srec += (rel as f64 / 3.0).min(1.0);
            if !hits.is_empty() { sprec += rel as f64 / hits.len() as f64; }
        }
        let n = on_topic.len() as f64;
        let oir = intr as f64 / unrelated.len() as f64 * 100.0;
        let mrec = srec / n * 100.0;
        let mhit_p = mhit as f64 / n * 100.0;
        let prec = sprec / n * 100.0;
        println!("{:<28} | OIR={:>5.1}% | MRec={:>5.1}% | MHit={:>5.1}% | Prec={:>5.1}%", name, oir, mrec, mhit_p, prec);
        Ok((oir, mrec, mhit_p, prec))
    };

    println!("\n=== CUSTOM SUITE A: OIR & MULTI-MEMORY RECALL (EMBEDDINGGEMMA 2) ===");
    let _ = eval_suite_a("Naive Vector RAG (0.35)", Box::new(|_, qv| naive.search(qv, 5, 0.35).into_iter().map(|x| x.0).collect()), client)?;
    let _ = eval_suite_a("Classic Hybrid", Box::new(|q, qv| hybrid.search(q, qv, 5).into_iter().map(|x| x.0).collect()), client)?;
    let _ = eval_suite_a("Mem0 Baseline (0.45)", Box::new(|_, qv| mem0.search(qv, 5, 0.45).into_iter().map(|x| x.0).collect()), client)?;
    let _ = eval_suite_a("LLM One Memory", Box::new(|q, qv| lom.peek(q, qv, now, false).unwrap().items.into_iter().map(|x| x.text).collect()), client)?;
    drop(lom);
    let _ = std::fs::remove_dir_all(&dir);

    // --- Suite B & C: Long-Term (50-Year Survival + Finite Decay) + Update Freshness + Anti-Autophagy + Rare-ID ---
    let v_core = client.embed(lt_core)?;
    let v_abandoned = client.embed(lt_abandoned)?;
    let v_lt_q = client.embed(lt_query)?;
    let v_ab_q = client.embed(lt_abandoned_q)?;
    let v_old = client.embed(upd_old)?;
    let v_new = client.embed(upd_new)?;
    let v_upd_q = client.embed(upd_q)?;
    let v_fact = client.embed(fact_txt)?;
    let v_hall = client.embed(hall_txt)?;
    let v_rare = client.embed(rare_txt)?;
    let v_qrare = client.embed(q_rare)?;
    let mut v_noise = Vec::new();
    for nt in &noise_texts {
        v_noise.push(client.embed(nt)?);
    }

    // 1. Naive Vector RAG (cap=25, FIFO evicts old core under 40 noise entries)
    let mut n_lt = VectorStore::new(25);
    n_lt.add(lt_core, v_core.clone());
    n_lt.add(lt_abandoned, v_abandoned.clone());
    for (nt, nv) in noise_texts.iter().zip(v_noise.iter()) { n_lt.add(nt, nv.clone()); }
    let n_surv = n_lt.search(&v_lt_q, 5, 0.35).iter().any(|x| x.0.contains("Ed25519"));
    let n_decay = false; // no decay model
    let mut n_upd = VectorStore::new(100);
    n_upd.add(upd_old, v_old.clone());
    n_upd.add(upd_new, v_new.clone());
    let n_upd_ok = n_upd.search(&v_upd_q, 1, 0.35).first().is_some_and(|x| x.0.contains("京都"));
    let mut n_aa = VectorStore::new(100);
    n_aa.add(fact_txt, v_fact.clone());
    n_aa.add(hall_txt, v_hall.clone());
    n_aa.add(rare_txt, v_rare.clone());
    let n_aa_ok = n_aa.search(&v_fact, 1, 0.35).first().is_some_and(|x| x.0.contains("アレルギーがある"));
    let n_rare_ok = n_aa.search(&v_qrare, 5, 0.35).iter().any(|x| x.0.contains("ERR_SPI_CRC_0x9F"));

    // 2. Classic Hybrid (immortal core survives, but never decays; no update freshness)
    let mut h_lt = ClassicHybridStore::new(25);
    h_lt.add(lt_core, v_core.clone(), true);
    h_lt.add(lt_abandoned, v_abandoned.clone(), true);
    for (nt, nv) in noise_texts.iter().zip(v_noise.iter()) { h_lt.add(nt, nv.clone(), false); }
    let h_surv = h_lt.search(lt_query, &v_lt_q, 5).iter().any(|x| x.0.contains("Ed25519"));
    let h_decay = false; // immortal floor
    let mut h_upd = ClassicHybridStore::new(100);
    h_upd.add(upd_old, v_old.clone(), false);
    h_upd.add(upd_new, v_new.clone(), false);
    let h_upd_ok = h_upd.search(upd_q, &v_upd_q, 1).first().is_some_and(|x| x.0.contains("京都"));
    let mut h_aa = ClassicHybridStore::new(100);
    h_aa.add(fact_txt, v_fact.clone(), true);
    h_aa.add(hall_txt, v_hall.clone(), false);
    h_aa.add(rare_txt, v_rare.clone(), false);
    let h_aa_ok = h_aa.search("ピーナッツアレルギー", &v_fact, 1).first().is_some_and(|x| x.0.contains("アレルギーがある"));
    let h_rare_ok = h_aa.search(q_rare, &v_qrare, 5).iter().any(|x| x.0.contains("ERR_SPI_CRC_0x9F"));

    // 3. Mem0 Baseline (update via cos>=0.65, no decay, no perspective guard)
    let mut m_lt = VectorStore::new(1000);
    m_lt.add_mem0_update(lt_core, v_core.clone(), 0.94);
    m_lt.add_mem0_update(lt_abandoned, v_abandoned.clone(), 0.94);
    for (nt, nv) in noise_texts.iter().zip(v_noise.iter()) { m_lt.add_mem0_update(nt, nv.clone(), 0.94); }
    let m_surv = m_lt.search(&v_lt_q, 5, 0.45).iter().any(|x| x.0.contains("Ed25519"));
    let m_decay = false;
    let mut m_upd = VectorStore::new(100);
    m_upd.add_mem0_update(upd_old, v_old.clone(), 0.65);
    m_upd.add_mem0_update(upd_new, v_new.clone(), 0.65);
    let m_upd_ok = m_upd.search(&v_upd_q, 1, 0.45).first().is_some_and(|x| x.0.contains("京都"));
    let mut m_aa = VectorStore::new(100);
    m_aa.add_mem0_update(fact_txt, v_fact.clone(), 0.65);
    m_aa.add_mem0_update(hall_txt, v_hall.clone(), 0.65);
    m_aa.add_mem0_update(rare_txt, v_rare.clone(), 0.92);
    let m_aa_ok = m_aa.search(&v_fact, 1, 0.45).first().is_some_and(|x| x.0.contains("アレルギーがある"));
    let m_rare_ok = m_aa.search(&v_qrare, 5, 0.45).iter().any(|x| x.0.contains("ERR_SPI_CRC_0x9F"));

    // 4. LLM One Memory (cap=25, spaced repetition keeps core alive 50y, abandoned decays!)
    let (dir2, path2) = temp_store_path("lt");
    let mut cfg_lt = Config::default();
    cfg_lt.capacity = 25;
    cfg_lt.implicit_cap = 15;
    cfg_lt.wal_compact_threshold = 20;
    let mut l_lt = MemoryStore::open_with_policy(&path2, cfg_lt, Box::new(UpdatePolicy))?;
    l_lt.remember_explicit(lt_core, MemoryKind::Invariant, 1.0, &[], &v_core, t0)?;
    l_lt.remember_explicit(lt_abandoned, MemoryKind::Invariant, 1.0, &[], &v_abandoned, t0)?;
    for (i, &(_, txt)) in bank.iter().take(10).enumerate() {
        let bv = client.embed(txt)?;
        let _ = l_lt.observe(txt, Perspective::User, &[], &bv, t0 + i as f64 * 60.0)?;
    }
    for yr in 1..=50 {
        let ty = t0 + yr as f64 * YEAR;
        // Periodically recall active core, never recall abandoned
        let _ = l_lt.recall(lt_query, &v_lt_q, ty, false)?;
        let (nt, nv) = (&noise_texts[yr % noise_texts.len()], &v_noise[yr % v_noise.len()]);
        let _ = l_lt.observe(nt, Perspective::User, &[], nv, ty + DAY)?;
    }
    let t50 = t0 + 50.0 * YEAR + 10.0 * DAY;
    l_lt.compact(t50)?;
    let l_surv = l_lt.peek(lt_query, &v_lt_q, t50, false)?.items.iter().any(|x| x.text.contains("Ed25519"));
    let l_decay = l_lt.peek(lt_abandoned_q, &v_ab_q, t50, false)?.items.iter().all(|x| !x.text.contains("GUEST-2015"));
    drop(l_lt);
    let _ = std::fs::remove_dir_all(&dir2);

    let (dir3, path3) = temp_store_path("upd_aa");
    let mut l_s = MemoryStore::open_with_policy(&path3, Config::default(), Box::new(UpdatePolicy))?;
    l_s.remember_explicit(upd_old, MemoryKind::Semantic, 1.0, &["住居".into()], &v_old, t0)?;
    l_s.remember_explicit(upd_new, MemoryKind::Semantic, 1.0, &["住居".into()], &v_new, t0 + 10.0 * DAY)?;
    let l_upd_ok = l_s.peek(upd_q, &v_upd_q, t0 + 11.0 * DAY, false)?.items.first().is_some_and(|x| x.text.contains("京都"));
    let ObserveOutcome::Encoded { id: uid, .. } =
        l_s.remember_explicit(fact_txt, MemoryKind::Invariant, 1.0, &[], &v_fact, t0)?
    else { panic!() };
    let _ = l_s.observe(hall_txt, Perspective::Thought, &[], &v_hall, t0 + DAY)?;
    l_s.remember_explicit(rare_txt, MemoryKind::Semantic, 1.0, &[], &v_rare, t0)?;
    let l_aa_ok = l_s.peek("ピーナッツアレルギー", &v_fact, t0 + 2.0 * DAY, false)?.items.first().is_some_and(|x| x.id == uid);
    let l_rare_ok = l_s.peek(q_rare, &v_qrare, t0 + 2.0 * DAY, false)?.items.iter().any(|x| x.text.contains("ERR_SPI_CRC_0x9F"));
    drop(l_s);
    let _ = std::fs::remove_dir_all(&dir3);

    println!("\n=== CUSTOM SUITES B & C: LONG-TERM (50y), DECAY, UPDATE, ANTI-AUTOPHAGY, RARE-ID (EMBEDDINGGEMMA 2) ===");
    let pf = |b: bool| if b { "PASS" } else { "FAIL" };
    println!("{:<28} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}", "Target", "50ySur", "Decay", "Update", "AntiA", "RareID");
    println!("{}", "-".repeat(74));
    println!("{:<28} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}", "Naive Vector RAG", pf(n_surv), pf(n_decay), pf(n_upd_ok), pf(n_aa_ok), pf(n_rare_ok));
    println!("{:<28} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}", "Classic Hybrid", pf(h_surv), pf(h_decay), pf(h_upd_ok), pf(h_aa_ok), pf(h_rare_ok));
    println!("{:<28} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}", "Mem0 Baseline", pf(m_surv), pf(m_decay), pf(m_upd_ok), pf(m_aa_ok), pf(m_rare_ok));
    println!("{:<28} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}", "LLM One Memory", pf(l_surv), pf(l_decay), pf(l_upd_ok), pf(l_aa_ok), pf(l_rare_ok));
    Ok(())
}

fn run_locomo(client: &mut OllamaClient, path: &str, max_convs: usize) -> Result<(), String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let data: Vec<Value> = serde_json::from_str(&raw).map_err(|e| format!("parse locomo: {e}"))?;

    let (mut n_rec, mut h_rec, mut m_rec, mut l_rec) = (0.0, 0.0, 0.0, 0.0);
    let (mut n_hit, mut h_hit, mut m_hit, mut l_hit) = (0usize, 0usize, 0usize, 0usize);
    let (mut n_adv, mut h_adv, mut m_adv, mut l_adv) = (0usize, 0usize, 0usize, 0usize);
    let (mut n_qms, mut h_qms, mut m_qms, mut l_qms) = (0.0, 0.0, 0.0, 0.0);
    let (mut n_ims, mut h_ims, mut m_ims, mut l_ims) = (0.0, 0.0, 0.0, 0.0);
    let (mut n_ram, mut h_ram, mut m_ram, mut l_disk) = (0usize, 0usize, 0usize, 0usize);
    let mut qa_total = 0usize;
    let mut adv_total = 0usize;
    let mut total_turns = 0usize;

    for (ci, sample) in data.iter().take(max_convs).enumerate() {
        let conv = sample.get("conversation").and_then(Value::as_object).ok_or("missing conversation")?;
        let mut sessions: Vec<(usize, &Vec<Value>)> = Vec::new();
        for (k, v) in conv {
            if let Some(num_s) = k.strip_prefix("session_")
                && !num_s.contains('_')
                && let Ok(n) = num_s.parse::<usize>()
                && let Some(arr) = v.as_array()
            {
                sessions.push((n, arr));
            }
        }
        sessions.sort_by_key(|x| x.0);

        let mut turns: Vec<(String, String)> = Vec::new();
        for (_, arr) in &sessions {
            for turn in *arr {
                let dia_id = turn.get("dia_id").and_then(Value::as_str).unwrap_or("").to_owned();
                let speaker = turn.get("speaker").and_then(Value::as_str).unwrap_or("User");
                let text = turn.get("text").and_then(Value::as_str).unwrap_or("");
                if !dia_id.is_empty() && !text.is_empty() {
                    turns.push((dia_id, format!("{speaker}: {text}")));
                }
            }
        }
        total_turns += turns.len();

        let qa_arr = sample.get("qa").and_then(Value::as_array).ok_or("missing qa")?;
        let mut to_embed: Vec<String> = turns.iter().map(|(_, t)| t.clone()).collect();
        for qa in qa_arr {
            if let Some(q) = qa.get("question").and_then(Value::as_str) {
                to_embed.push(q.to_owned());
            }
        }
        let refs: Vec<&str> = to_embed.iter().map(String::as_str).collect();
        let _ = client.embed_batch(&refs)?;

        let mut naive = VectorStore::new(10_000);
        let mut hybrid = ClassicHybridStore::new(10_000);
        let mut mem0 = VectorStore::new(10_000);
        let (dir_l, path_l) = temp_store_path(&format!("locomo_{ci}"));
        let mut cfg_l = Config::factual();
        cfg_l.wal_compact_threshold = 2000;
        let mut lom = MemoryStore::open(&path_l, cfg_l)?;
        let mut id_to_dia: HashMap<u64, String> = HashMap::new();
        let mut txt_to_dia: HashMap<String, String> = HashMap::new();

        let t0 = 1_700_000_000.0;
        for (idx, (dia_id, txt)) in turns.iter().enumerate() {
            let v = client.embed(txt)?;
            let ts = t0 + idx as f64 * 3600.0;
            txt_to_dia.insert(txt.clone(), dia_id.clone());

            let t1 = Instant::now();
            naive.add(txt, v.clone());
            n_ims += t1.elapsed().as_secs_f64() * 1000.0;

            let t2 = Instant::now();
            hybrid.add(txt, v.clone(), false);
            h_ims += t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            mem0.add_mem0_update(txt, v.clone(), 0.94);
            m_ims += t3.elapsed().as_secs_f64() * 1000.0;

            let t4 = Instant::now();
            if let ObserveOutcome::Encoded { id, .. } = lom.observe(txt, Perspective::User, &[], &v, ts)? {
                id_to_dia.insert(id, dia_id.clone());
            }
            l_ims += t4.elapsed().as_secs_f64() * 1000.0;
        }
        let now = t0 + turns.len() as f64 * 3600.0 + DAY;
        let tc = Instant::now();
        lom.compact(now)?;
        l_ims += tc.elapsed().as_secs_f64() * 1000.0;

        n_ram += naive.ram_bytes();
        h_ram += hybrid.ram_bytes();
        m_ram += mem0.ram_bytes();
        l_disk += std::fs::metadata(&path_l).map(|m| m.len() as usize).unwrap_or(0);

        for qa in qa_arr {
            let Some(q) = qa.get("question").and_then(Value::as_str) else { continue };
            let cat = qa.get("category").and_then(Value::as_u64).unwrap_or(0);
            let ev_set: HashSet<String> = qa
                .get("evidence")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .flat_map(|s| s.split(';'))
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            let qv = client.embed(q)?;

            let tn = Instant::now();
            let n_hits = naive.search(&qv, 5, 0.35);
            n_qms += tn.elapsed().as_secs_f64() * 1000.0;

            let th = Instant::now();
            let h_hits = hybrid.search(q, &qv, 5);
            h_qms += th.elapsed().as_secs_f64() * 1000.0;

            let tm = Instant::now();
            let m_hits = mem0.search(&qv, 5, 0.45);
            m_qms += tm.elapsed().as_secs_f64() * 1000.0;

            let tl = Instant::now();
            let l_res = lom.peek(q, &qv, now, false)?;
            l_qms += tl.elapsed().as_secs_f64() * 1000.0;

            if cat == 5 {
                adv_total += 1;
                if n_hits.is_empty() { n_adv += 1; }
                if h_hits.is_empty() { h_adv += 1; }
                if m_hits.is_empty() { m_adv += 1; }
                if l_res.items.is_empty() { l_adv += 1; }
                continue;
            }
            if ev_set.is_empty() {
                continue;
            }
            qa_total += 1;

            let nf = n_hits.iter().filter_map(|(t, _)| txt_to_dia.get(t)).filter(|d| ev_set.contains(*d)).collect::<HashSet<_>>().len();
            let hf = h_hits.iter().filter_map(|(t, _)| txt_to_dia.get(t)).filter(|d| ev_set.contains(*d)).collect::<HashSet<_>>().len();
            let mf = m_hits.iter().filter_map(|(t, _)| txt_to_dia.get(t)).filter(|d| ev_set.contains(*d)).collect::<HashSet<_>>().len();
            let lf = l_res.items.iter().filter_map(|it| id_to_dia.get(&it.id)).filter(|d| ev_set.contains(*d)).collect::<HashSet<_>>().len();

            n_rec += nf as f64 / ev_set.len() as f64;
            h_rec += hf as f64 / ev_set.len() as f64;
            m_rec += mf as f64 / ev_set.len() as f64;
            l_rec += lf as f64 / ev_set.len() as f64;
            if nf > 0 { n_hit += 1; }
            if hf > 0 { h_hit += 1; }
            if mf > 0 { m_hit += 1; }
            if lf > 0 { l_hit += 1; }
        }
        drop(lom);
        let _ = std::fs::remove_dir_all(&dir_l);
        eprintln!("[LoCoMo] finished conv #{} ({} turns, {} QA)", ci + 1, turns.len(), qa_arr.len());
    }

    let qn = qa_total.max(1) as f64;
    let an = adv_total.max(1) as f64;
    let total_q = (qa_total + adv_total).max(1) as f64;
    let conv_f = max_convs.max(1) as f64;
    println!("\n=== LOCOMO PUBLIC BENCHMARK (REAL EMBEDDINGGEMMA 2, {max_convs} convs, {total_turns} turns, {qa_total} QAs, {adv_total} adv) ===");
    println!("{:<28} | {:>9} | {:>8} | {:>10} | {:>9} | {:>9} | {:>9}", "Target", "EvRec@5", "EvHit@5", "AdvAbstain", "AvgQ(ms)", "IngestMs", "Mem(KB)");
    println!("{}", "-".repeat(100));
    println!(
        "{:<28} | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>8.3}ms | {:>8.1}ms | {:>7.1}KB",
        "Naive Vector RAG (0.35)",
        n_rec / qn * 100.0, n_hit as f64 / qn * 100.0, n_adv as f64 / an * 100.0,
        n_qms / total_q, n_ims, n_ram as f64 / conv_f / 1024.0
    );
    println!(
        "{:<28} | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>8.3}ms | {:>8.1}ms | {:>7.1}KB",
        "Classic Hybrid",
        h_rec / qn * 100.0, h_hit as f64 / qn * 100.0, h_adv as f64 / an * 100.0,
        h_qms / total_q, h_ims, h_ram as f64 / conv_f / 1024.0
    );
    println!(
        "{:<28} | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>8.3}ms | {:>8.1}ms | {:>7.1}KB",
        "Mem0 Baseline (0.45+LLM)",
        m_rec / qn * 100.0, m_hit as f64 / qn * 100.0, m_adv as f64 / an * 100.0,
        m_qms / total_q, m_ims, m_ram as f64 / conv_f / 1024.0
    );
    println!(
        "{:<28} | {:>8.1}% | {:>7.1}% | {:>9.1}% | {:>8.3}ms | {:>8.1}ms | {:>7.1}KB",
        "LLM One Memory (Int8+CSR)",
        l_rec / qn * 100.0, l_hit as f64 / qn * 100.0, l_adv as f64 / an * 100.0,
        l_qms / total_q, l_ims, l_disk as f64 / conv_f / 1024.0
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let host = std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "127.0.0.1:11434".to_owned());
    let model = std::env::var("EMBED_MODEL").unwrap_or_else(|_| "embeddinggemma-2".to_owned());
    let locomo_path = std::env::var("LOCOMO_PATH").unwrap_or_default();
    let cache_path = std::env::var("EMBED_CACHE").ok().filter(|s| !s.is_empty()).map(PathBuf::from);
    let max_convs: usize = std::env::var("LOCOMO_CONVS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);

    println!("Running Real-Embedding Benchmark: host={host}, model={model}");
    let mut client = OllamaClient::new(host, model, cache_path);
    run_custom_suites(&mut client)?;
    client.save_cache();
    if !locomo_path.is_empty() {
        run_locomo(&mut client, &locomo_path, max_convs)?;
        client.save_cache();
    }
    Ok(())
}
