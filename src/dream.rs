//! Sleep consolidation (`dream`) prompt contract and lenient JSON verdict parser.

use serde_json::{Value, json};

pub const DREAM_SYSTEM_PROMPT: &str = "\
You consolidate a cluster of long-term memories into fewer, cleaner statements.\n\
Rules:\n\
- Never invent facts that are not stated by the cluster.\n\
- When newer memories update or supersede older ones, keep only the latest truth.\n\
- Merge redundant fragments of the same schedule, project, or event into one concise statement.\n\
- Respond with ONE JSON object:\n\
  {\"action\": \"keep\"}  OR  {\"action\": \"replace\", \"ids\": [\"...\"], \"memories\": [\"...\"]}";

/// One memory trace formatted for a consolidation adjudicator prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct DreamMember {
    pub id: String,
    pub namespace: String,
    pub perspective: String,
    pub text: String,
    pub local_time: String,
    pub timezone: String,
    pub retrievability: f64,
}

/// Consolidation prompt request handed to an LLM or rule-based adjudicator.
#[derive(Clone, Debug, PartialEq)]
pub struct DreamRequest {
    pub current_time: String,
    pub members: Vec<DreamMember>,
}

impl DreamRequest {
    pub fn prompt(&self) -> String {
        let items: Vec<Value> = self
            .members
            .iter()
            .map(|m| {
                json!({
                    "id": m.id,
                    "namespace": m.namespace,
                    "perspective": m.perspective,
                    "text": m.text,
                    "time": m.local_time,
                    "R": (m.retrievability * 100.0).round() / 100.0,
                })
            })
            .collect();
        format!(
            "Current time: {}\nMemories:\n{}",
            self.current_time,
            serde_json::to_string_pretty(&items).unwrap_or_default()
        )
    }
}

/// Verdict returned by a dream adjudicator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DreamDecision {
    pub memories: Vec<String>,
    pub absorbed_ids: Vec<String>,
}

impl DreamDecision {
    pub fn keep() -> Self {
        Self { memories: Vec::new(), absorbed_ids: Vec::new() }
    }

    pub fn replace(memories: Vec<String>, absorbed_ids: Vec<String>) -> Self {
        Self { memories, absorbed_ids }
    }

    pub fn is_keep(&self) -> bool {
        self.memories.is_empty()
    }

    /// Leniently parses an LLM response containing a JSON object (tolerates Markdown fences & surrounding prose).
    pub fn parse(raw: &str) -> Option<Self> {
        let val = extract_json_object(raw)?;
        let action = val.get("action").and_then(Value::as_str).unwrap_or("").trim().to_ascii_lowercase();
        if action == "keep" {
            return Some(Self::keep());
        }
        if action == "replace" || val.get("memories").is_some() {
            let mems: Vec<String> = val
                .get("memories")?
                .as_array()?
                .iter()
                .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned))
                .collect();
            if mems.is_empty() {
                return None;
            }
            let ids: Vec<String> = val
                .get("ids")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| match v {
                            Value::String(s) => Some(s.trim().to_owned()),
                            Value::Number(n) => Some(n.to_string()),
                            _ => None,
                        })
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            return Some(Self::replace(mems, ids));
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DreamAction {
    Keep,
    Replace,
    Error,
}

impl DreamAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Replace => "replace",
            Self::Error => "error",
        }
    }
}

fn extract_json_object(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed)
        && v.is_object()
    {
        return Some(v);
    }
    let bytes = trimmed.as_bytes();
    let mut start = None;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0
                    && let Some(s) = start
                    && let Ok(v) = serde_json::from_str::<Value>(&trimmed[s..=i])
                    && v.is_object()
                {
                    return Some(v);
                }
            }
            _ => {}
        }
    }
    None
}
