//! Qwen4 surrounds tool calls with two vocabulary controls. The function
//! and parameter tags between them are plain text. Never interpret a tag
//! from ordinary assistant output as a request to execute a tool.
use crate::prompt::{self, Choice, spaced};
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value, json};
use std::fmt::Write;

pub(super) const CALL: u32 = 248058;
pub(super) const CLOSE: u32 = 248059;

pub(super) struct Tools {
    specs: Vec<Value>,
    choice: Choice,
}

fn function(spec: &Value) -> &Value {
    spec.get("function").unwrap_or(spec)
}

impl Tools {
    pub fn parse(b: &Value) -> Result<Self> {
        let mut names = Vec::new();
        let mut specs = Vec::new();
        if !b["tools"].is_null() {
            for t in b["tools"].as_array().context("tools must be a list")? {
                ensure!(
                    t["type"].is_null() || t["type"] == "function",
                    "only function tools are supported"
                );
                let f = function(t);
                let name = prompt::name(f)?.to_owned();
                ensure!(!names.contains(&name), "duplicate tool name");
                names.push(name);
                specs.push(if t["type"] == "function" && t["function"].is_object() {
                    t.clone()
                } else {
                    json!({"type":"function","function":f})
                });
            }
        }
        let choice = prompt::choice(b, &names)?;
        if choice == Choice::None {
            specs.clear();
        }
        Ok(Self { specs, choice })
    }

    pub fn enabled(&self) -> bool {
        !self.specs.is_empty()
    }

    pub fn initial(&self) -> Option<String> {
        match &self.choice {
            Choice::Named(name) => Some(format!("\n<function={name}>\n")),
            Choice::Required => Some(String::new()),
            _ => None,
        }
    }

    pub fn definitions(&self, out: &mut String) {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in &self.specs {
            out.push_str(&spaced(t));
            out.push('\n');
        }
        out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    }

    /// Convert a complete generated call. In particular, a truncated write
    /// request must never be reported to a client as a valid tool action.
    pub fn parse_call(&self, raw: &str) -> Option<Value> {
        let (name, mut rest) = raw.trim().strip_prefix("<function=")?.split_once('>')?;
        let name = name.trim();
        if let Choice::Named(selected) = &self.choice
            && selected != name
        {
            return None;
        }
        let spec = self
            .specs
            .iter()
            .map(function)
            .find(|f| f["name"] == name)?;
        let schema = &spec["parameters"];
        let mut args = Map::new();
        loop {
            let tail = rest.trim_start();
            if tail == "</function>" {
                break;
            }
            let (key, value) = tail.strip_prefix("<parameter=")?.split_once('>')?;
            let key = key.trim();
            if key.is_empty() || args.contains_key(key) {
                return None;
            }
            // A code snippet may itself contain a closing parameter tag.
            const END: &str = "</parameter>";
            let (at, _) = value.match_indices(END).find(|(i, _)| {
                let s = value[*i + END.len()..].trim_start();
                s.starts_with("<parameter=") || s.starts_with("</function>")
            })?;
            let value_text = &value[..at];
            let line = value_text.strip_prefix('\n').unwrap_or(value_text);
            let line = line.strip_suffix('\n').unwrap_or(line);
            args.insert(
                key.to_owned(),
                argument(line, &schema["properties"][key], schema),
            );
            rest = &value[at + END.len()..];
        }
        Some(json!({"name":name,"arguments":Value::Object(args).to_string()}))
    }
}

pub(super) fn history(call: &Value) -> Result<String> {
    let f = function(call);
    let name = prompt::name(f)?;
    let mut out = format!("\n<function={name}>\n");
    let parsed;
    let args = match &f["arguments"] {
        Value::Null => None,
        Value::String(s) if s.trim().is_empty() => None,
        Value::String(s) => {
            parsed = serde_json::from_str::<Value>(s).context("invalid arguments JSON")?;
            Some(&parsed)
        }
        other => Some(other),
    };
    if let Some(args) = args {
        for (key, value) in args
            .as_object()
            .context("tool arguments must be a JSON object")?
        {
            ensure!(
                !key.is_empty() && !key.contains(['<', '>', '\n', '\r']),
                "invalid parameter name"
            );
            writeln!(out, "<parameter={key}>")?;
            if let Some(s) = value.as_str() {
                out.push_str(s);
            } else {
                out.push_str(&spaced(value));
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n");
    Ok(out)
}

// The XML syntax carries no type information. A file named "123" is a
// string, even when it happens to be valid JSON. Follow local references
// only, with bounded recursion for cyclic schemas.
fn permits(schema: &Value, root: &Value, kind: &str, steps: &mut usize) -> bool {
    if *steps == 0 {
        return false;
    }
    *steps -= 1;
    let ty = &schema["type"];
    let is_kind = |v: &Value| match kind {
        "string" => v.is_string(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        "null" => v.is_null(),
        _ => false,
    };
    if ty == kind
        || ty.as_array().is_some_and(|a| a.iter().any(|v| v == kind))
        || schema.get("const").is_some_and(is_kind)
        || schema["enum"]
            .as_array()
            .is_some_and(|a| a.iter().any(is_kind))
    {
        return true;
    }
    if let Some(inner) = schema["$ref"]
        .as_str()
        .and_then(|s| s.strip_prefix('#'))
        .and_then(|s| root.pointer(s))
        && permits(inner, root, kind, steps)
    {
        return true;
    }
    ["oneOf", "anyOf", "allOf"].iter().any(|&field| {
        schema[field]
            .as_array()
            .is_some_and(|a| a.iter().any(|s| permits(s, root, kind, steps)))
    })
}

fn argument(text: &str, schema: &Value, root: &Value) -> Value {
    let raw = match text.trim() {
        "True" => "true",
        "False" => "false",
        "None" => "null",
        s => s,
    };
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return Value::String(text.to_owned());
    };
    let allowed = |kind| permits(schema, root, kind, &mut 32);
    let structured = (v.is_array() && allowed("array"))
        || (v.is_object() && allowed("object"))
        || (v.is_null() && allowed("null"));
    if v.is_string() || (allowed("string") && !structured) {
        Value::String(text.to_owned())
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip_tool_arguments() {
        let t=Tools::parse(&json!({"tools":[{"type":"function","function":{"name":"write","parameters":{
            "properties":{"file":{"type":"string"},"content":{"type":"string"},"tag":{"$ref":"#/$defs/name"},"opt":{"anyOf":[{"type":"string"},{"type":"null"}]}},
            "$defs":{"name":{"type":"string"}}}}}]})).unwrap();
        let args = json!({"file":"42","content":"<tag>\n  </parameter>\n</tag>\n","tag":"true","opt":null,"n":42,"opts":{"overwrite":true}});
        let raw =
            history(&json!({"function":{"name":"write","arguments":args.to_string()}})).unwrap();
        let out = t.parse_call(&raw).unwrap();
        assert_eq!(out["name"], "write");
        assert_eq!(
            serde_json::from_str::<Value>(out["arguments"].as_str().unwrap()).unwrap(),
            args
        );
        assert!(
            t.parse_call(raw.trim_end_matches("</function>\n"))
                .is_none()
        );
        assert!(t.parse_call("<function=exec>\n</function>").is_none());
    }
    #[test]
    fn named_calls_must_be_offered() {
        let mut b = json!({"tools":[{"name":"read"}],"tool_choice":{"type":"function","function":{"name":"write"}}});
        assert!(Tools::parse(&b).is_err());
        b["tool_choice"]["function"]["name"] = json!("read");
        let t = Tools::parse(&b).unwrap();
        assert_eq!(t.initial().as_deref(), Some("\n<function=read>\n"));
        assert!(
            t.parse_call("<function=read>\n<parameter=file>\nfoo")
                .is_none()
        );
    }
}
