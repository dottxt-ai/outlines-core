//! Parser generates a regular expression described by a JSON schema.

use std::num::NonZeroU64;

use regex::escape;
use serde_json::{json, Value};

use crate::json_schema::types;
use crate::{Error, Result};

pub(crate) struct Parser<'a> {
    root: &'a Value,
    whitespace_pattern: &'a str,
    recursion_depth: usize,
    max_recursion_depth: usize,
}

impl<'a> Parser<'a> {
    // Max recursion depth defaults at level 3.
    // Defining recursion depth higher than that should be done cautiously, since
    // each +1 step on the depth blows up regex's size exponentially.
    //
    // For example, for simple referential json schema level 5 will produce regex size over 700K,
    // which seems counterproductive and likely to introduce performance issues.
    // It also breaks even `regex` sensible defaults with `CompiledTooBig` error.
    pub fn new(root: &'a Value) -> Self {
        Self {
            root,
            whitespace_pattern: types::WHITESPACE,
            recursion_depth: 0,
            max_recursion_depth: 3,
        }
    }

    pub fn with_whitespace_pattern(self, whitespace_pattern: &'a str) -> Self {
        Self {
            whitespace_pattern,
            ..self
        }
    }

    pub fn with_max_recursion_depth(self, max_recursion_depth: usize) -> Self {
        Self {
            max_recursion_depth,
            ..self
        }
    }

    #[allow(clippy::wrong_self_convention)]
    pub fn to_regex(&mut self, json: &Value) -> Result<String> {
        match json {
            Value::Object(obj) if obj.is_empty() => self.parse_empty_object(),
            Value::Object(obj) if obj.contains_key("properties") => self.parse_properties(obj),
            Value::Object(obj) if obj.contains_key("allOf") => self.parse_all_of(obj),
            Value::Object(obj) if obj.contains_key("anyOf") => self.parse_any_of(obj),
            Value::Object(obj) if obj.contains_key("oneOf") => self.parse_one_of(obj),
            Value::Object(obj) if obj.contains_key("prefixItems") => self.parse_prefix_items(obj),
            Value::Object(obj) if obj.contains_key("enum") => self.parse_enum(obj),
            Value::Object(obj) if obj.contains_key("const") => self.parse_const(obj),
            Value::Object(obj) if obj.contains_key("$ref") => self.parse_ref(obj),
            Value::Object(obj) if obj.contains_key("type") => self.parse_type(obj),
            json => Err(Error::UnsupportedJsonSchema(Box::new(json.clone()))),
        }
    }

    fn parse_empty_object(&mut self) -> Result<String> {
        // JSON Schema Spec: Empty object means unconstrained, any json type is legal
        let types = [
            json!({"type": "boolean"}),
            json!({"type": "null"}),
            json!({"type": "number"}),
            json!({"type": "integer"}),
            json!({"type": "string"}),
            json!({"type": "array"}),
            json!({"type": "object"}),
        ];
        let regex = types
            .iter()
            .try_fold(Vec::with_capacity(types.len()), |mut acc, object| {
                self.to_regex(object).map(|string| {
                    acc.push(format!("({})", string));
                    acc
                })
            })?
            .join("|");
        Ok(regex)
    }

    fn parse_properties(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        let mut regex = String::from(r"\{");

        let properties = obj
            .get("properties")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::PropertiesNotFound)?;

        let required_properties = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_str).collect::<Vec<_>>())
            .unwrap_or_default();

        let is_required: Vec<bool> = properties
            .keys()
            .map(|item| required_properties.contains(&item.as_str()))
            .collect();

        if is_required.iter().any(|&x| x) {
            let last_required_pos = is_required
                .iter()
                .enumerate()
                .filter(|&(_, &value)| value)
                .map(|(i, _)| i)
                .max()
                .unwrap();

            for (i, (name, value)) in properties.iter().enumerate() {
                let mut subregex =
                    format!(r#"{0}"{1}"{0}:{0}"#, self.whitespace_pattern, escape(name));
                subregex += &mut match self.to_regex(value) {
                    Ok(regex) => regex,
                    Err(e) if e.is_recursion_limit() => continue,
                    Err(e) => return Err(e),
                };
                match i {
                    i if i < last_required_pos => {
                        subregex = format!("{}{},", subregex, self.whitespace_pattern)
                    }
                    i if i > last_required_pos => {
                        subregex = format!("{},{}", self.whitespace_pattern, subregex)
                    }
                    _ => (),
                }
                regex += &if is_required[i] {
                    subregex
                } else {
                    format!("({})?", subregex)
                };
            }
        } else {
            let mut property_subregexes = Vec::new();
            for (name, value) in properties.iter() {
                let mut subregex =
                    format!(r#"{0}"{1}"{0}:{0}"#, self.whitespace_pattern, escape(name));
                subregex += &mut match self.to_regex(value) {
                    Ok(regex) => regex,
                    Err(e) if e.is_recursion_limit() => continue,
                    Err(e) => return Err(e),
                };
                property_subregexes.push(subregex);
            }

            let mut possible_patterns = Vec::new();
            for i in 0..property_subregexes.len() {
                let mut pattern = String::new();
                for subregex in &property_subregexes[..i] {
                    pattern += &format!("({}{},)?", subregex, self.whitespace_pattern);
                }
                pattern += &property_subregexes[i];
                possible_patterns.push(pattern);
            }

            regex += &format!("({})?", possible_patterns.join("|"));
        }

        regex += &format!("{}\\}}", self.whitespace_pattern);
        Ok(regex)
    }

    fn parse_all_of(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        match obj.get("allOf") {
            Some(Value::Array(all_of)) => {
                let subregexes: Result<Vec<String>> =
                    all_of.iter().map(|t| self.to_regex(t)).collect();

                let subregexes = subregexes?;
                let combined_regex = subregexes.join("");

                Ok(format!(r"({})", combined_regex))
            }
            _ => Err(Error::AllOfMustBeAnArray),
        }
    }

    fn parse_any_of(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        match obj.get("anyOf") {
            Some(Value::Array(any_of)) => {
                let subregexes: Result<Vec<String>> =
                    any_of.iter().map(|t| self.to_regex(t)).collect();

                let subregexes = subregexes?;

                Ok(format!(r"({})", subregexes.join("|")))
            }
            _ => Err(Error::AnyOfMustBeAnArray),
        }
    }

    fn parse_one_of(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        match obj.get("oneOf") {
            Some(Value::Array(one_of)) => {
                let subregexes: Result<Vec<String>> =
                    one_of.iter().map(|t| self.to_regex(t)).collect();

                let subregexes = subregexes?;
                let xor_patterns: Vec<String> = subregexes
                    .into_iter()
                    .map(|subregex| format!(r"(?:{})", subregex))
                    .collect();

                Ok(format!(r"({})", xor_patterns.join("|")))
            }
            _ => Err(Error::OneOfMustBeAnArray),
        }
    }

    fn parse_prefix_items(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        let Some(Value::Array(prefix)) = obj.get("prefixItems") else {
            return Err(Error::PrefixItemsMustBeAnArray);
        };
        if prefix.is_empty() {
            return Err(Error::UnsupportedJsonSchema(Box::new(Value::Object(
                obj.clone(),
            ))));
        }
        // JSON Schema integer keywords also accept whole numbers such as 1.0.
        let bound = |value: &Value| {
            value.as_u64().or_else(|| {
                value
                    .as_f64()
                    .filter(|x| *x >= 0.0 && x.fract() == 0.0)
                    .map(|x| x as u64)
            })
        };
        let min = obj.get("minItems").and_then(bound).unwrap_or(0);
        let mut max = obj.get("maxItems").and_then(bound);
        let items = obj.get("items");
        // A false schema forbids that position and every longer array.
        let limit = prefix
            .iter()
            .position(|item| item == false)
            .or_else(|| (items == Some(&Value::Bool(false))).then_some(prefix.len()));
        if let Some(limit) = limit {
            max = Some(max.unwrap_or(u64::MAX).min(limit as u64));
        }
        if max.is_some_and(|max| min > max) {
            return Err(Error::UnsatisfiableArrayBounds);
        }

        let ws = self.whitespace_pattern;
        let mut pattern = format!(r"\[{ws}");
        let mut optional = Vec::new();
        for (i, schema) in prefix.iter().enumerate() {
            if max == Some(i as u64) {
                break;
            }
            let item = match schema {
                Value::Bool(true) => self.unconstrained_array_item(obj)?,
                _ => self.to_regex(schema)?,
            };
            let part = if i == 0 {
                format!("(?:{item})")
            } else {
                format!("{ws},{ws}(?:{item})")
            };
            if (i as u64) < min {
                pattern.push_str(&part);
            } else {
                optional.push(part);
            }
        }

        let len = prefix.len() as u64;
        if max.is_none_or(|max| max > len) {
            let tail = match items {
                None | Some(Value::Bool(true)) => self.unconstrained_array_item(obj)?,
                Some(schema) => self.to_regex(schema)?,
            };
            let lower = min.saturating_sub(len);
            let upper = max.map(|max| max - len);
            // Python re reserves u32::MAX as its unbounded repetition sentinel.
            if lower >= u64::from(u32::MAX) || upper.is_some_and(|n| n >= u64::from(u32::MAX)) {
                return Err(Error::UnsupportedNumericBound(Box::from(
                    "array repetition count",
                )));
            }
            let upper = upper.map(|n| n.to_string()).unwrap_or_default();
            // Extra items can only follow the complete prefix.
            let last = optional.last_mut().unwrap_or(&mut pattern);
            last.push_str(&format!("({ws},{ws}({tail})){{{lower},{upper}}}"));
        }
        if !optional.is_empty() {
            pattern.push_str(&format!("(?:{})?", Self::nonempty_prefix(&optional)));
        }
        Ok(format!(r"{pattern}{ws}\]"))
    }

    // Split by regex size, not item count. This keeps nesting shallow for long
    // tuples and avoids duplicating a large nested schema at each level.
    fn nonempty_prefix(parts: &[String]) -> String {
        let mut remaining = parts.iter().map(String::len).sum::<usize>().div_ceil(2);
        let pivot = parts
            .iter()
            .position(|part| {
                remaining = remaining.saturating_sub(part.len());
                remaining == 0
            })
            .expect("nonempty prefix");
        let (before, rest) = parts.split_at(pivot);
        // Either stop before the pivot, or include everything through it and
        // optionally take a prefix of the remaining items.
        let mut pattern = before.concat();
        pattern.push_str(&rest[0]);
        if rest.len() > 1 {
            pattern.push_str(&format!("(?:{})?", Self::nonempty_prefix(&rest[1..])));
        }
        if before.is_empty() {
            pattern
        } else {
            format!("(?:{}|{pattern})", Self::nonempty_prefix(before))
        }
    }

    fn parse_enum(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        match obj.get("enum") {
            Some(Value::Array(enum_values)) => {
                let choices: Result<Vec<String>> = enum_values
                    .iter()
                    .map(|choice| self.parse_const_value(choice))
                    .collect();

                let choices = choices?;
                Ok(format!(r"({})", choices.join("|")))
            }
            _ => Err(Error::EnumMustBeAnArray),
        }
    }

    fn parse_const(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        if let Some(const_value) = obj.get("const") {
            self.parse_const_value(const_value)
        } else {
            Err(Error::ConstKeyNotFound)
        }
    }

    fn parse_const_value(&self, value: &Value) -> Result<String> {
        match value {
            Value::Array(array_values) => {
                let inner_regex = array_values
                    .iter()
                    .map(|value| self.parse_const_value(value))
                    .collect::<Result<Vec<String>>>()?
                    .join(format!("{0},{0}", self.whitespace_pattern).as_str());
                Ok(format!(r"\[{0}{inner_regex}{0}\]", self.whitespace_pattern))
            }
            Value::Object(obj) => {
                let inner_regex = obj
                    .iter()
                    .map(|(key, value)| {
                        self.parse_const_value(value).map(|value_regex| {
                            format!(r#""{key}"{0}:{0}{value_regex}"#, self.whitespace_pattern)
                        })
                    })
                    .collect::<Result<Vec<String>>>()?
                    .join(format!("{0},{0}", self.whitespace_pattern).as_str());
                Ok(format!(
                    r"\{{{0}{inner_regex}{0}\}}",
                    self.whitespace_pattern
                ))
            }
            _ => {
                let json_string = serde_json::to_string(value)?;
                Ok(regex::escape(&json_string))
            }
        }
    }

    fn parse_ref(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        if self.recursion_depth > self.max_recursion_depth {
            return Err(Error::RefRecursionLimitReached(self.max_recursion_depth));
        }
        self.recursion_depth += 1;
        let ref_path = obj["$ref"]
            .as_str()
            .ok_or_else(|| Error::RefMustBeAString)?;

        let parts: Vec<&str> = ref_path.split('#').collect();

        let result = match parts.as_slice() {
            [fragment] | ["", fragment] => {
                let path_parts: Vec<&str> =
                    fragment.split('/').filter(|&s| !s.is_empty()).collect();
                let referenced_schema = Self::resolve_local_ref(self.root, &path_parts)?;
                self.to_regex(referenced_schema)
            }
            [base, fragment] => {
                if let Some(id) = self.root["$id"].as_str() {
                    if *base == id || base.is_empty() {
                        let path_parts: Vec<&str> =
                            fragment.split('/').filter(|&s| !s.is_empty()).collect();
                        let referenced_schema = Self::resolve_local_ref(self.root, &path_parts)?;
                        return self.to_regex(referenced_schema);
                    }
                }
                Err(Error::ExternalReferencesNotSupported(Box::from(ref_path)))
            }
            _ => Err(Error::InvalidReferenceFormat(Box::from(ref_path))),
        };
        self.recursion_depth -= 1;
        result
    }

    fn parse_type(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        match obj.get("type") {
            Some(Value::String(instance_type)) => self.parse_type_string(instance_type, obj),
            Some(Value::Array(instance_types)) => self.parse_type_array(instance_types, obj),
            _ => Err(Error::TypeMustBeAStringOrArray),
        }
    }

    fn parse_type_array(
        &mut self,
        instance_types: &[serde_json::Value],
        obj: &serde_json::Map<String, Value>,
    ) -> Result<String> {
        let xor_patterns = instance_types
            .iter()
            .map(|instance_type| match instance_type.as_str() {
                Some(instance_type) => {
                    let sub_regex = self.parse_type_string(instance_type, obj)?;

                    Ok(format!(r"(?:{})", sub_regex))
                }
                None => Err(Error::TypeMustBeAStringOrArray),
            })
            .collect::<Result<Vec<String>>>()?
            .join("|");

        Ok(format!(r"({})", xor_patterns))
    }

    fn parse_type_string(
        &mut self,
        instance_type: &str,
        obj: &serde_json::Map<String, Value>,
    ) -> Result<String> {
        match instance_type {
            "string" => self.parse_string_type(obj),
            "number" => self.parse_number_type(obj),
            "integer" => self.parse_integer_type(obj),
            "array" => self.parse_array_type(obj),
            "object" => self.parse_object_type(obj),
            "boolean" => self.parse_boolean_type(),
            "null" => self.parse_null_type(),
            _ => Err(Error::UnsupportedType(Box::from(instance_type))),
        }
    }

    fn parse_boolean_type(&mut self) -> Result<String> {
        let format_type = types::JsonType::Boolean;
        Ok(format_type.to_regex().to_string())
    }

    fn parse_null_type(&mut self) -> Result<String> {
        let format_type = types::JsonType::Null;
        Ok(format_type.to_regex().to_string())
    }

    fn parse_string_type(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        if obj.contains_key("maxLength") || obj.contains_key("minLength") {
            let max_items = obj.get("maxLength");
            let min_items = obj.get("minLength");

            match (min_items, max_items) {
                (Some(min), Some(max)) if min.as_f64() > max.as_f64() => {
                    return Err(Error::MaxBoundError)
                }
                _ => {}
            }

            let formatted_max = max_items
                .and_then(Value::as_u64)
                .map_or("".to_string(), |n| format!("{}", n));
            let formatted_min = min_items
                .and_then(Value::as_u64)
                .map_or("0".to_string(), |n| format!("{}", n));

            Ok(format!(
                r#""{}{{{},{}}}""#,
                types::STRING_INNER,
                formatted_min,
                formatted_max,
            ))
        } else if let Some(pattern) = obj.get("pattern").and_then(Value::as_str) {
            if pattern.starts_with('^') && pattern.ends_with('$') {
                Ok(format!(r#"("{}")"#, &pattern[1..pattern.len() - 1]))
            } else {
                Ok(format!(r#"("{}")"#, pattern))
            }
        } else if let Some(format) = obj.get("format").and_then(Value::as_str) {
            match types::FormatType::from_str(format) {
                Some(format_type) => Ok(format_type.to_regex().to_string()),
                None => Err(Error::StringTypeUnsupportedFormat(Box::from(format))),
            }
        } else {
            Ok(types::JsonType::String.to_regex().to_string())
        }
    }

    fn unsupported_numeric_bound(obj: &serde_json::Map<String, Value>) -> Option<&'static str> {
        ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]
            .into_iter()
            .find(|&key| obj.contains_key(key))
    }

    fn parse_number_type(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        if let Some(keyword) = Self::unsupported_numeric_bound(obj) {
            return Err(Error::UnsupportedNumericBound(Box::from(keyword)));
        }

        let bounds = [
            "minDigitsInteger",
            "maxDigitsInteger",
            "minDigitsFraction",
            "maxDigitsFraction",
            "minDigitsExponent",
            "maxDigitsExponent",
        ];

        let has_bounds = bounds.iter().any(|&key| obj.contains_key(key));

        if has_bounds {
            let (min_digits_integer, max_digits_integer) = Self::validate_quantifiers(
                obj.get("minDigitsInteger").and_then(Value::as_u64),
                obj.get("maxDigitsInteger").and_then(Value::as_u64),
                1,
            )?;

            let (min_digits_fraction, max_digits_fraction) = Self::validate_quantifiers(
                obj.get("minDigitsFraction").and_then(Value::as_u64),
                obj.get("maxDigitsFraction").and_then(Value::as_u64),
                0,
            )?;

            let (min_digits_exponent, max_digits_exponent) = Self::validate_quantifiers(
                obj.get("minDigitsExponent").and_then(Value::as_u64),
                obj.get("maxDigitsExponent").and_then(Value::as_u64),
                0,
            )?;

            let integers_quantifier = match (min_digits_integer, max_digits_integer) {
                (Some(min), Some(max)) => format!("{{{},{}}}", min, max),
                (Some(min), None) => format!("{{{},}}", min),
                (None, Some(max)) => format!("{{1,{}}}", max),
                (None, None) => "*".to_string(),
            };

            let fraction_quantifier = match (min_digits_fraction, max_digits_fraction) {
                (Some(min), Some(max)) => format!("{{{},{}}}", min, max),
                (Some(min), None) => format!("{{{},}}", min),
                (None, Some(max)) => format!("{{0,{}}}", max),
                (None, None) => "+".to_string(),
            };

            let exponent_quantifier = match (min_digits_exponent, max_digits_exponent) {
                (Some(min), Some(max)) => format!("{{{},{}}}", min, max),
                (Some(min), None) => format!("{{{},}}", min),
                (None, Some(max)) => format!("{{0,{}}}", max),
                (None, None) => "+".to_string(),
            };

            Ok(format!(
                r"((-)?(0|[1-9][0-9]{}))(\.[0-9]{})?([eE][+-][0-9]{})?",
                integers_quantifier, fraction_quantifier, exponent_quantifier
            ))
        } else {
            let format_type = types::JsonType::Number;
            Ok(format_type.to_regex().to_string())
        }
    }

    fn parse_integer_type(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        if let Some(keyword) = Self::unsupported_numeric_bound(obj) {
            return Err(Error::UnsupportedNumericBound(Box::from(keyword)));
        }

        if obj.contains_key("minDigits") || obj.contains_key("maxDigits") {
            let (min_digits, max_digits) = Self::validate_quantifiers(
                obj.get("minDigits").and_then(Value::as_u64),
                obj.get("maxDigits").and_then(Value::as_u64),
                1,
            )?;

            let quantifier = match (min_digits, max_digits) {
                (Some(min), Some(max)) => format!("{{{},{}}}", min, max),
                (Some(min), None) => format!("{{{},}}", min),
                (None, Some(max)) => format!("{{0,{}}}", max),
                (None, None) => "*".to_string(),
            };

            Ok(format!(r"(-)?(0|[1-9][0-9]{})", quantifier))
        } else {
            let format_type = types::JsonType::Integer;
            Ok(format_type.to_regex().to_string())
        }
    }

    fn parse_object_type(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        let min_properties = obj.get("minProperties").and_then(|v| v.as_u64());
        let max_properties = obj.get("maxProperties").and_then(|v| v.as_u64());

        let num_repeats = Self::get_num_items_pattern(min_properties, max_properties);

        if num_repeats.is_none() {
            return Ok(format!(r"\{{{}\}}", self.whitespace_pattern));
        }

        let allow_empty = if min_properties.unwrap_or(0) == 0 {
            "?"
        } else {
            ""
        };

        let additional_properties = obj.get("additionalProperties");

        let value_pattern = match additional_properties {
            None | Some(&Value::Bool(true)) => {
                let mut legal_types = vec![
                    json!({"type": "string"}),
                    json!({"type": "number"}),
                    json!({"type": "boolean"}),
                    json!({"type": "null"}),
                ];

                let depth = obj.get("depth").and_then(|v| v.as_u64()).unwrap_or(2);
                if depth > 0 {
                    legal_types.push(json!({"type": "object", "depth": depth - 1}));
                    legal_types.push(json!({"type": "array", "depth": depth - 1}));
                }

                let any_of = json!({"anyOf": &legal_types});
                self.to_regex(&any_of)?
            }
            Some(props) => self.to_regex(props)?,
        };

        let key_value_pattern = format!(
            "{}{1}:{1}{value_pattern}",
            types::STRING,
            self.whitespace_pattern,
        );
        let key_value_successor_pattern =
            format!("{0},{0}{key_value_pattern}", self.whitespace_pattern,);
        let multiple_key_value_pattern =
            format!("({key_value_pattern}({key_value_successor_pattern}){{0,}}){allow_empty}");

        let res = format!(
            r"\{{{0}{1}{0}\}}",
            self.whitespace_pattern, multiple_key_value_pattern
        );

        Ok(res)
    }

    fn parse_array_type(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        let num_repeats = Self::get_num_items_pattern(
            obj.get("minItems").and_then(Value::as_u64),
            obj.get("maxItems").and_then(Value::as_u64),
        )
        .unwrap_or_else(|| String::from(""));

        if num_repeats.is_empty() {
            return Ok(format!(r"\[{0}\]", self.whitespace_pattern));
        }

        let allow_empty = if obj.get("minItems").and_then(Value::as_u64).unwrap_or(0) == 0 {
            "?"
        } else {
            ""
        };

        let items_regex = match obj.get("items") {
            Some(items) => self.to_regex(items)?,
            None => self.unconstrained_array_item(obj)?,
        };
        Ok(format!(
            r"\[{0}(({1})(,{0}({1})){2}){3}{0}\]",
            self.whitespace_pattern, items_regex, num_repeats, allow_empty
        ))
    }

    fn unconstrained_array_item(&mut self, obj: &serde_json::Map<String, Value>) -> Result<String> {
        let mut legal_types = vec![
            json!({"type": "boolean"}),
            json!({"type": "null"}),
            json!({"type": "number"}),
            json!({"type": "integer"}),
            json!({"type": "string"}),
        ];

        let depth = obj.get("depth").and_then(Value::as_u64).unwrap_or(2);
        if depth > 0 {
            legal_types.push(json!({"type": "object", "depth": depth - 1}));
            legal_types.push(json!({"type": "array", "depth": depth - 1}));
        }

        let regexes: Result<Vec<String>> = legal_types.iter().map(|t| self.to_regex(t)).collect();

        Ok(regexes?.join("|"))
    }

    fn resolve_local_ref<'b>(schema: &'b Value, path_parts: &[&str]) -> Result<&'b Value> {
        let mut current = schema;
        for &part in path_parts {
            current = current
                .get(part)
                .ok_or_else(|| Error::InvalidRefecencePath(Box::from(part)))?;
        }
        Ok(current)
    }

    fn validate_quantifiers(
        min_bound: Option<u64>,
        max_bound: Option<u64>,
        start_offset: u64,
    ) -> Result<(Option<NonZeroU64>, Option<NonZeroU64>)> {
        let min_bound = min_bound.map(|n| NonZeroU64::new(n.saturating_sub(start_offset)));
        let max_bound = max_bound.map(|n| NonZeroU64::new(n.saturating_sub(start_offset)));

        if let (Some(min), Some(max)) = (min_bound, max_bound) {
            if max < min {
                return Err(Error::MaxBoundError);
            }
        }

        Ok((min_bound.flatten(), max_bound.flatten()))
    }

    fn get_num_items_pattern(min_items: Option<u64>, max_items: Option<u64>) -> Option<String> {
        let min_items = min_items.unwrap_or(0);

        match max_items {
            None => Some(format!("{{{},}}", min_items.saturating_sub(1))),
            Some(max_items) => {
                if max_items < 1 {
                    None
                } else {
                    Some(format!(
                        "{{{},{}}}",
                        min_items.saturating_sub(1),
                        max_items.saturating_sub(1)
                    ))
                }
            }
        }
    }
}
