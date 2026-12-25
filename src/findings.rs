use crate::error::{Result, UfscError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Every runnable target accepted by `ufsc verify <target>`.
pub const VERIFY_TARGETS: &[&str] = &[
    "harvest-art",
    "harvest-layout",
    "node-layout",
    "upright",
    "s15-fire",
    "dual",
    "grid-messages",
    "azo-neo",
    "diff",
    "clean",
    "crimp",
    "lock-tables",
    "malform-freebird",
    "all-public",
    "brine-qtwebkit",
    "brine-cef",
    "locus-cnc3",
    "locus-libcef",
    "golden-evtx",
    "golden-10586",
    "loyal-duet",
    "lock-left",
    "broad-silverlight",
    "brill-javafx",
    "rapid-step55",
    "bring-period",
    "s15-73671",
    "slim-stream",
    "s15-56849-vox",
    "hull-ue4",
    "sn-brother-green",
    "fond-dualcon",
    "locus-mirror",
    "breadth-screw",
    "moth-grid",
    "holdout",
];

#[derive(Deserialize)]
pub struct Finding {
    pub id: String,
    pub tier: String,
    series: Vec<String>,
    pub reproduce: Reproduce,
}

#[derive(Deserialize)]
pub struct Reproduce {
    pub runnable: bool,
    pub just_target: Option<String>,
    pub command: Option<String>,
    pub script: Option<String>,
    pub source_ids: Vec<String>,
}

#[derive(Deserialize)]
pub struct Series {
    pub id: String,
    pub slug: String,
    findings: BTreeSet<String>,
    connections: BTreeSet<String>,
}

#[derive(Deserialize)]
pub struct Connection {
    id: String,
    from: Vec<String>,
    to: Vec<String>,
    evidence: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TierCount {
    pub runnable: usize,
    pub total: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Coverage {
    pub total: TierCount,
    pub by_tier: BTreeMap<String, TierCount>,
}

impl Coverage {
    pub fn summary_line(&self) -> String {
        let mut parts = Vec::new();
        for tier in ["S", "A", "B", "C", "NULL"] {
            if let Some(c) = self.by_tier.get(tier) {
                parts.push(format!("{tier}: {}/{}", c.runnable, c.total));
            }
        }
        format!(
            "runnable {}, total: {}/{}",
            parts.join(", "),
            self.total.runnable,
            self.total.total
        )
    }
}

pub struct FindingsSet {
    pub findings: Vec<Finding>,
    pub connections: Vec<Connection>,
    pub series: Vec<Series>,
}

/// Check one JSON record against a schema definition, rejecting unsupported keywords.
pub fn schema_errors(value: &Value, schema: &Value, definition: &str) -> Result<Vec<String>> {
    let mut errors = Vec::new();
    let reference = Value::from(format!("#/$defs/{definition}"));
    let rules = Map::from_iter([("$ref".to_owned(), reference)]);
    check(value, &rules, schema, definition, &mut errors)?;
    Ok(errors)
}

fn unsupported(what: &str) -> UfscError {
    UfscError::InvalidFormat(format!("schema.json: unsupported {what}"))
}

fn rules(value: &Value) -> Result<&Map<String, Value>> {
    value.as_object().ok_or_else(|| unsupported("rule"))
}

fn passes(value: &Value, rule: &Value, schema: &Value) -> Result<bool> {
    let mut errors = Vec::new();
    check(value, rules(rule)?, schema, "", &mut errors)?;
    Ok(errors.is_empty())
}

fn check(
    value: &Value,
    rule_set: &Map<String, Value>,
    schema: &Value,
    at: &str,
    errors: &mut Vec<String>,
) -> Result<()> {
    for (keyword, rule) in rule_set {
        let failure = match keyword.as_str() {
            "title" | "description" | "then" => None,
            "$ref" => {
                let target = rule
                    .as_str()
                    .and_then(|r| schema.pointer(r.strip_prefix('#')?))
                    .ok_or_else(|| unsupported("reference"))?;
                check(value, rules(target)?, schema, at, errors)?;
                None
            }
            "type" => {
                let names = rule
                    .as_array()
                    .map_or(std::slice::from_ref(rule), Vec::as_slice);
                (!names.iter().any(|n| has_type(value, n))).then(|| format!("is not {rule}"))
            }
            "const" => (value != rule).then(|| format!("is not {rule}")),
            "enum" => (!rule.as_array().is_some_and(|r| r.contains(value)))
                .then(|| format!("{value} is not one of {rule}")),
            "pattern" => match value.as_str() {
                Some(text) if !matches_pattern(text, rule)? => {
                    Some(format!("{text:?} does not match {rule}"))
                }
                _ => None,
            },
            "minLength" => value
                .as_str()
                .filter(|s| (s.chars().count() as u64) < rule.as_u64().unwrap_or_default())
                .map(|_| "is empty".to_owned()),
            "minItems" => value
                .as_array()
                .filter(|a| (a.len() as u64) < rule.as_u64().unwrap_or_default())
                .map(|_| format!("needs at least {rule} item")),
            "uniqueItems" => value
                .as_array()
                .filter(|a| a.iter().enumerate().any(|(i, v)| a[..i].contains(v)))
                .map(|_| "has duplicates".to_owned()),
            "items" => {
                for (i, item) in value.as_array().into_iter().flatten().enumerate() {
                    check(item, rules(rule)?, schema, &format!("{at}[{i}]"), errors)?;
                }
                None
            }
            "required" => {
                if let Some(fields) = value.as_object() {
                    for key in rule
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                    {
                        if !fields.contains_key(key) {
                            errors.push(format!("{at}: {key} is missing"));
                        }
                    }
                }
                None
            }
            "properties" => {
                for (key, child) in rules(rule)? {
                    if let Some(field) = value.get(key) {
                        check(field, rules(child)?, schema, &format!("{at}.{key}"), errors)?;
                    }
                }
                None
            }
            "additionalProperties" => {
                let known = rule_set.get("properties").and_then(Value::as_object);
                for key in value.as_object().into_iter().flat_map(Map::keys) {
                    if !known.is_some_and(|k| k.contains_key(key)) {
                        errors.push(format!("{at}: {key} is not allowed"));
                    }
                }
                None
            }
            "allOf" => {
                for part in rule.as_array().into_iter().flatten() {
                    check(value, rules(part)?, schema, at, errors)?;
                }
                None
            }
            "if" => {
                if passes(value, rule, schema)? {
                    let then = rule_set.get("then").ok_or_else(|| unsupported("if"))?;
                    check(value, rules(then)?, schema, at, errors)?;
                }
                None
            }
            other => return Err(unsupported(other)),
        };
        errors.extend(failure.map(|f| format!("{at}: {f}")));
    }
    Ok(())
}

fn has_type(value: &Value, name: &Value) -> bool {
    match name.as_str() {
        Some("object") => value.is_object(),
        Some("array") => value.is_array(),
        Some("string") => value.is_string(),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("null") => value.is_null(),
        _ => false,
    }
}

fn matches_pattern(text: &str, pattern: &Value) -> Result<bool> {
    let word = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    };
    let snake = |s: &str| s.split('_').all(word);
    Ok(match pattern.as_str().unwrap_or_default() {
        "^[a-z0-9]+(_[a-z0-9]+)*$" => snake(text),
        "^(YT1|YT2|YT3|TW|SN|OT|ALL)/[A-Z0-9_]+$" => {
            text.split_once('/').is_some_and(|(channel, name)| {
                ["YT1", "YT2", "YT3", "TW", "SN", "OT", "ALL"].contains(&channel)
                    && !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            })
        }
        other => return Err(unsupported(&format!("pattern {other}"))),
    })
}

/// Name each kind of personal data found in a published file.
pub fn privacy_errors(text: &str) -> BTreeSet<&'static str> {
    let mut found = BTreeSet::new();
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let folders: Vec<_> = text.split(['/', '\\']).collect();
    if folders.iter().any(|f| ["Users", "home"].contains(f)) {
        found.insert("a personal path");
    }
    let is_email = |(name, host): (&str, &str)| {
        let host = host.split(|c| !word(c) && c != '-' && c != '.').next();
        name.ends_with(word) && host.is_some_and(|h| h.trim_end_matches('.').contains('.'))
    };
    if text
        .split_whitespace()
        .filter_map(|t| t.split_once('@'))
        .any(is_email)
    {
        found.insert("an email address");
    }
    if ["S-1-5-21-", "DESKTOP-", "LAPTOP-"]
        .iter()
        .any(|id| text.contains(id))
    {
        found.insert("a computer or account ID");
    }
    found
}

pub fn recipes(justfile: &str) -> BTreeSet<&str> {
    justfile
        .lines()
        .filter(|l| l.starts_with(|c: char| c.is_ascii_lowercase()) && !l.contains(":="))
        .filter_map(|l| l.split_once(':')?.0.split_whitespace().next())
        .collect()
}

fn repeated<'a>(what: &str, ids: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    ids.filter(|id| !seen.insert(*id))
        .map(|id| format!("{what} {id} is listed twice"))
        .collect()
}

impl FindingsSet {
    pub fn coverage(&self) -> Coverage {
        let mut cov = Coverage::default();
        for f in &self.findings {
            cov.total.total += 1;
            let entry = cov.by_tier.entry(f.tier.clone()).or_default();
            entry.total += 1;
            if f.reproduce.runnable {
                cov.total.runnable += 1;
                entry.runnable += 1;
            }
        }
        cov
    }

    pub fn reference_errors(
        &self,
        recipes: &BTreeSet<&str>,
        sources: &BTreeSet<&str>,
        script_exists: impl Fn(&str) -> bool,
    ) -> Vec<String> {
        let mut errors = repeated("finding", self.findings.iter().map(|f| f.id.as_str()));
        errors.extend(repeated(
            "connection",
            self.connections.iter().map(|c| c.id.as_str()),
        ));
        errors.extend(repeated(
            "series",
            self.series.iter().map(|s| s.id.as_str()),
        ));

        let series_ids: BTreeSet<_> = self.series.iter().map(|s| &s.id).collect();
        let mut findings_by_series = BTreeMap::<&String, BTreeSet<String>>::new();
        for finding in &self.findings {
            for series in &finding.series {
                findings_by_series
                    .entry(series)
                    .or_default()
                    .insert(finding.id.clone());
            }
        }
        let mut links_by_series = BTreeMap::<&String, BTreeSet<String>>::new();
        for link in &self.connections {
            for series in link.from.iter().chain(&link.to) {
                links_by_series
                    .entry(series)
                    .or_default()
                    .insert(link.id.clone());
            }
        }
        for series in findings_by_series.keys().chain(links_by_series.keys()) {
            if !series_ids.contains(series) {
                errors.push(format!("{series} is missing from series.jsonl"));
            }
        }
        for s in &self.series {
            let expected_slug = s.id.to_lowercase().replace('/', "_");
            if s.slug != expected_slug {
                errors.push(format!("{}: slug should be {expected_slug}", s.id));
            }
            let findings = findings_by_series.remove(&s.id).unwrap_or_default();
            let links = links_by_series.remove(&s.id).unwrap_or_default();
            if s.findings != findings {
                errors.push(format!("{}: findings should be {findings:?}", s.id));
            }
            if s.connections != links {
                errors.push(format!("{}: connections should be {links:?}", s.id));
            }
        }

        let ids: BTreeSet<_> = self.findings.iter().map(|f| &f.id).collect();
        for link in &self.connections {
            for id in link.evidence.iter().filter(|id| !ids.contains(id)) {
                errors.push(format!("{}: no finding {id}", link.id));
            }
        }

        for finding in &self.findings {
            let run = &finding.reproduce;
            if let Some(name) = run.just_target.as_deref().filter(|t| !recipes.contains(t)) {
                errors.push(format!("{}: no just recipe {name}", finding.id));
            }
            if run.runnable {
                if run.command.as_deref().is_none_or(|c| c.trim().is_empty()) {
                    errors.push(format!(
                        "{}: runnable finding requires a non-empty reproduce.command",
                        finding.id
                    ));
                }
                if run.just_target.is_none() && run.script.is_none() {
                    errors.push(format!(
                        "{}: runnable finding requires reproduce.just_target or reproduce.script",
                        finding.id
                    ));
                }
                if run.just_target.as_deref() == Some("verify") {
                    let target = run
                        .command
                        .as_deref()
                        .and_then(|c| c.strip_prefix("just verify "))
                        .and_then(|rest| rest.split_whitespace().next());
                    if !target.is_some_and(|t| VERIFY_TARGETS.contains(&t)) {
                        errors.push(format!(
                            "{}: unknown verify target in {:?}",
                            finding.id, run.command
                        ));
                    }
                }
                if let Some(script) = run.script.as_deref() {
                    if !script_exists(script) {
                        errors.push(format!(
                            "{}: reproduce.script {script} not found",
                            finding.id
                        ));
                    }
                }
            } else if run.just_target.is_some() || run.script.is_some() {
                errors.push(format!(
                    "{}: reproduce.runnable is false but just_target or script is set",
                    finding.id
                ));
            }
            for id in run
                .source_ids
                .iter()
                .filter(|id| !sources.contains(id.as_str()))
            {
                errors.push(format!("{}: no recording {id} in archive.json", finding.id));
            }
        }
        errors
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema() -> Value {
        serde_json::from_str(include_str!("../findings/schema.json")).unwrap()
    }

    fn finding() -> Value {
        json!({
            "id": "planted", "title": "Planted", "tier": "B", "status": "checked",
            "series": ["YT2/FEND"], "novelty": "new", "community_credits": [],
            "claim": "A planted claim.", "summary": "A planted summary.",
            "verification": {
                "independent_checks": ["Repeated."], "adversarial_attacks": [], "blind_tests": [],
                "controls": [], "witnesses": [], "key_metrics": []
            },
            "limits": ["One copy."],
            "reproduce": {
                "runnable": true,
                "just_target": "poem",
                "command": "just poem",
                "script": null,
                "source_ids": ["fend_5"]
            }
        })
    }

    fn errors(change: impl FnOnce(&mut Value)) -> usize {
        let mut value = finding();
        change(&mut value);
        schema_errors(&value, &schema(), "finding").unwrap().len()
    }

    #[test]
    fn schema_accepts_a_finding_and_rejects_each_fault() {
        assert_eq!(errors(|_| ()), 0);
        assert_eq!(errors(|f| f["tags"] = json!(["fourth_wall"])), 0);
        assert_eq!(
            errors(|f| {
                f["audit"] = json!({
                    "verdict": "accepted",
                    "calibrated_p_true": "99.0%",
                    "basis": "independent_new_code"
                });
            }),
            0
        );
        assert_eq!(
            errors(|f| {
                f["audit"] = json!({
                    "verdict": "maybe",
                    "calibrated_p_true": "50%",
                    "basis": "independent_new_code"
                });
            }),
            1
        );
        assert_eq!(errors(|f| f["tags"] = json!(["unknown_tag"])), 1);
        assert_eq!(errors(|f| f["tier"] = json!("D")), 1);
        assert_eq!(errors(|f| f["extra"] = json!(1)), 1);
        assert_eq!(errors(|f| f["limits"] = json!([])), 1);
        assert_eq!(errors(|f| f["series"] = json!(["FEND"])), 1);
        assert_eq!(errors(|f| f["claim"] = json!("")), 1);
        assert_eq!(errors(|f| f["status"] = json!("broken")), 1);
        assert_eq!(errors(|f| f["status"] = json!("final")), 1);
        assert_eq!(errors(|f| f["novelty"] = json!("community_known")), 1);
    }

    #[test]
    fn unknown_schema_keywords_are_an_error() {
        let schema = json!({"$defs": {"short": {"maxLength": 2}}});
        assert!(schema_errors(&json!("abc"), &schema, "short").is_err());
    }

    fn sample_set(series: &str, listed: &str, evidence: &str) -> FindingsSet {
        let mut planted = finding();
        planted["series"] = json!([series]);
        FindingsSet {
            findings: vec![serde_json::from_value(planted).unwrap()],
            connections: vec![serde_json::from_value(json!({
                "id": "link", "from": ["YT2/FEND"], "to": ["YT2/FEND"], "evidence": [evidence]
            }))
            .unwrap()],
            series: vec![serde_json::from_value(json!({
                "id": "YT2/FEND", "slug": "yt2_fend", "findings": [listed], "connections": ["link"]
            }))
            .unwrap()],
        }
    }

    #[test]
    fn references_and_reproduce_rules_must_hold() {
        let recipes = recipes(
            "set := 1\npoem *args:\n    @cargo run: x\nverify family *args:\n    @cargo run: x\n",
        );
        let sources = BTreeSet::from(["fend_5"]);
        let count = |set: FindingsSet| set.reference_errors(&recipes, &sources, |_| false).len();
        assert_eq!(count(sample_set("YT2/FEND", "planted", "planted")), 0);
        assert_eq!(count(sample_set("YT2/FEND", "missing", "planted")), 1);
        assert_eq!(count(sample_set("YT2/FEND", "planted", "missing")), 1);
        assert_eq!(count(sample_set("YT2/FOND", "planted", "planted")), 2);

        let valid = sample_set("YT2/FEND", "planted", "planted");
        assert_eq!(
            valid
                .reference_errors(&BTreeSet::new(), &sources, |_| false)
                .len(),
            1
        );
        assert_eq!(
            valid
                .reference_errors(&recipes, &BTreeSet::new(), |_| false)
                .len(),
            1
        );

        let mut bad_verify = sample_set("YT2/FEND", "planted", "planted");
        bad_verify.findings[0].reproduce.just_target = Some("verify".into());
        bad_verify.findings[0].reproduce.command = Some("just verify nonexistent".into());
        assert_eq!(count(bad_verify), 1);

        let mut missing_script = sample_set("YT2/FEND", "planted", "planted");
        missing_script.findings[0].reproduce.just_target = None;
        missing_script.findings[0].reproduce.script = Some("verifiers/missing.py".into());
        assert_eq!(count(missing_script), 1);
    }

    #[test]
    fn privacy_check_finds_personal_data_but_not_ordinary_text() {
        let path = ["", "Users", "someone", "a.txt"].join("/");
        let sid = ["account ", "S-1-5-", "21-1000"].concat();
        for text in [
            path.as_str(),
            "write to someone@example.com.",
            "host DESKTOP-ABC1234",
            sid.as_str(),
        ] {
            assert_eq!(privacy_errors(text).len(), 1, "{text}");
        }
        let ordinary = "users at home held out 5 of 10 blocks @ 180 Hz; app@home; desktop-class";
        assert!(privacy_errors(ordinary).is_empty());
    }
}
