//! Parser generates a regular expression described by a JSON schema.

use std::num::NonZeroU64;

use regex::escape;
use serde_json::{json, Map, Value};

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
            // Contradictory `$ref` intersections. User schemas do not produce this
            // key; a written empty `enum` still goes through `parse_enum`.
            Value::Object(obj) if is_unsatisfiable(obj) => Ok(r"(\b\B)".to_string()),
            // Draft 2020-12: a schema with `$ref` also applies sibling keywords.
            // Dispatch would otherwise ignore `$ref` whenever `properties`, `allOf`,
            // `anyOf`, `oneOf`, `prefixItems`, `enum`, or `const` is present, and
            // `parse_ref` drops every sibling. Build the intersection first.
            // `allOf` is not used for that intersection: this compiler concatenates
            // `allOf` branches instead of intersecting them.
            Value::Object(obj) if obj.contains_key("$ref") && has_validation_siblings(obj) => {
                self.parse_ref_with_siblings(obj)
            }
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
            // Literal `pattern` folded with length bounds. Only `$ref` intersection
            // inserts this key, and only after removing `type`, so ordinary string
            // schemas still take `parse_type`.
            Value::Object(obj) if obj.contains_key(COMPILED_REGEX_KEYWORD) => obj
                .get(COMPILED_REGEX_KEYWORD)
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .ok_or_else(|| Error::UnsupportedJsonSchema(Box::new(Value::Object(obj.clone())))),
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
        match obj.get("prefixItems") {
            Some(Value::Array(prefix_items)) => {
                let element_patterns: Result<Vec<String>> =
                    prefix_items.iter().map(|t| self.to_regex(t)).collect();

                let element_patterns = element_patterns?;

                let comma_split_pattern = format!("{0},{0}", self.whitespace_pattern);
                let tuple_inner = element_patterns.join(&comma_split_pattern);

                Ok(format!(r"\[{0}{tuple_inner}{0}\]", self.whitespace_pattern))
            }
            _ => Err(Error::PrefixItemsMustBeAnArray),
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

    /// Compile `$ref` together with sibling keywords as an intersection.
    ///
    /// One ref hop consumes one unit of recursion depth, matching `parse_ref`.
    /// When the resolved target is itself a `$ref`, compiling the merged schema
    /// follows that next hop and stops with [`Error::RefRecursionLimitReached`].
    fn parse_ref_with_siblings(&mut self, obj: &Map<String, Value>) -> Result<String> {
        if self.recursion_depth > self.max_recursion_depth {
            return Err(Error::RefRecursionLimitReached(self.max_recursion_depth));
        }
        self.recursion_depth += 1;
        let result = self.compose_ref_with_siblings(obj);
        self.recursion_depth -= 1;
        result
    }

    fn compose_ref_with_siblings(&mut self, obj: &Map<String, Value>) -> Result<String> {
        let ref_path = obj
            .get("$ref")
            .and_then(Value::as_str)
            .ok_or(Error::RefMustBeAString)?;
        let target = Self::locate_ref(self.root, ref_path)?.clone();
        let siblings = Value::Object(validation_siblings(obj));
        let merged = self.intersect_values(&target, &siblings)?;
        self.to_regex(&merged)
    }

    fn locate_ref<'b>(root: &'b Value, ref_path: &str) -> Result<&'b Value> {
        let parts: Vec<&str> = ref_path.split('#').collect();
        match parts.as_slice() {
            [fragment] | ["", fragment] => {
                let path_parts: Vec<&str> = fragment
                    .split('/')
                    .filter(|part| !part.is_empty())
                    .collect();
                Self::resolve_local_ref(root, &path_parts)
            }
            [base, fragment] => {
                if let Some(id) = root.get("$id").and_then(Value::as_str) {
                    if *base == id || base.is_empty() {
                        let path_parts: Vec<&str> = fragment
                            .split('/')
                            .filter(|part| !part.is_empty())
                            .collect();
                        return Self::resolve_local_ref(root, &path_parts);
                    }
                }
                Err(Error::ExternalReferencesNotSupported(Box::from(ref_path)))
            }
            _ => Err(Error::InvalidReferenceFormat(Box::from(ref_path))),
        }
    }

    fn intersect_values(&mut self, base: &Value, overlay: &Value) -> Result<Value> {
        match (base, overlay) {
            (Value::Bool(false), _) | (_, Value::Bool(false)) => Ok(impossible_schema()),
            (Value::Bool(true), other) | (other, Value::Bool(true)) => self.simplify(other),
            (Value::Object(base_obj), Value::Object(overlay_obj)) => {
                self.intersect_objects(base_obj, overlay_obj)
            }
            _ => Err(Error::UnsupportedJsonSchema(Box::new(base.clone()))),
        }
    }

    fn simplify(&mut self, schema: &Value) -> Result<Value> {
        match schema {
            Value::Bool(true) => Ok(schema.clone()),
            Value::Bool(false) => Ok(impossible_schema()),
            Value::Object(obj) if is_unconstrained(obj) => Ok(schema.clone()),
            Value::Object(obj) if has_array_keyword(obj, "allOf") => self.fold_all_of(obj),
            Value::Object(obj) if has_array_keyword(obj, "anyOf") => {
                self.distribute_one(obj, "anyOf")
            }
            Value::Object(obj) if has_array_keyword(obj, "oneOf") => {
                self.distribute_one(obj, "oneOf")
            }
            Value::Object(obj) => Ok(reconcile(obj.clone())),
            other => Ok(other.clone()),
        }
    }

    fn intersect_objects(
        &mut self,
        base: &Map<String, Value>,
        overlay: &Map<String, Value>,
    ) -> Result<Value> {
        if is_unconstrained(base) {
            return self.simplify(&Value::Object(overlay.clone()));
        }
        if is_unconstrained(overlay) {
            return self.simplify(&Value::Object(base.clone()));
        }
        if let (Some(base_ref), Some(overlay_ref)) = (base.get("$ref"), overlay.get("$ref")) {
            if base_ref != overlay_ref {
                return self.intersect_distinct_refs(base, overlay);
            }
        }
        if has_array_keyword(base, "allOf") || has_array_keyword(overlay, "allOf") {
            return self.fold_conjuncts(base, overlay);
        }
        if has_array_keyword(base, "anyOf") || has_array_keyword(overlay, "anyOf") {
            return self.distribute_union(base, overlay, "anyOf");
        }
        if has_array_keyword(base, "oneOf") || has_array_keyword(overlay, "oneOf") {
            return self.distribute_union(base, overlay, "oneOf");
        }
        self.merge_keywords(base, overlay)
    }

    /// Resolve `overlay`'s `$ref` one hop and intersect that schema with `base`.
    ///
    /// A schema object can hold only one `$ref`. Parallel references are reduced
    /// here so the remaining `$ref` is followed by [`Self::parse_ref_with_siblings`].
    fn intersect_distinct_refs(
        &mut self,
        base: &Map<String, Value>,
        overlay: &Map<String, Value>,
    ) -> Result<Value> {
        if self.recursion_depth > self.max_recursion_depth {
            return Err(Error::RefRecursionLimitReached(self.max_recursion_depth));
        }
        let ref_path = overlay
            .get("$ref")
            .and_then(Value::as_str)
            .ok_or(Error::RefMustBeAString)?
            .to_owned();

        self.recursion_depth += 1;
        let resolved = match Self::locate_ref(self.root, &ref_path) {
            Ok(value) => value.clone(),
            Err(err) => {
                self.recursion_depth -= 1;
                return Err(err);
            }
        };
        let mut overlay_rest = overlay.clone();
        overlay_rest.remove("$ref");
        let resolved = self.intersect_values(&resolved, &Value::Object(overlay_rest));
        let result = match resolved {
            Ok(schema) => self.intersect_values(&Value::Object(base.clone()), &schema),
            Err(err) => Err(err),
        };
        self.recursion_depth -= 1;
        result
    }

    fn fold_all_of(&mut self, obj: &Map<String, Value>) -> Result<Value> {
        let mut acc = Value::Bool(true);
        for part in conjuncts(obj) {
            acc = self.intersect_values(&acc, &part)?;
        }
        Ok(acc)
    }

    fn fold_conjuncts(
        &mut self,
        base: &Map<String, Value>,
        overlay: &Map<String, Value>,
    ) -> Result<Value> {
        let mut acc = Value::Bool(true);
        for part in conjuncts(base).into_iter().chain(conjuncts(overlay)) {
            acc = self.intersect_values(&acc, &part)?;
        }
        Ok(acc)
    }

    fn distribute_one(&mut self, obj: &Map<String, Value>, keyword: &str) -> Result<Value> {
        let branches = self.union_parts(obj, keyword)?;
        let mut out = Map::new();
        out.insert(keyword.to_string(), Value::Array(branches));
        Ok(Value::Object(out))
    }

    fn distribute_union(
        &mut self,
        base: &Map<String, Value>,
        overlay: &Map<String, Value>,
        keyword: &str,
    ) -> Result<Value> {
        let left = self.union_parts(base, keyword)?;
        let right = self.union_parts(overlay, keyword)?;
        let mut combined = Vec::with_capacity(left.len().saturating_mul(right.len()));
        for left_schema in &left {
            for right_schema in &right {
                combined.push(self.intersect_values(left_schema, right_schema)?);
            }
        }
        let mut out = Map::new();
        out.insert(keyword.to_string(), Value::Array(combined));
        Ok(Value::Object(out))
    }

    fn union_parts(&mut self, obj: &Map<String, Value>, keyword: &str) -> Result<Vec<Value>> {
        let Some(Value::Array(branches)) = obj.get(keyword) else {
            return Ok(vec![Value::Object(obj.clone())]);
        };
        let branches = branches.clone();
        let mut rest = obj.clone();
        rest.remove(keyword);
        let rest_schema = Value::Object(rest);
        let mut out = Vec::with_capacity(branches.len());
        for branch in branches {
            out.push(self.intersect_values(&rest_schema, &branch)?);
        }
        Ok(out)
    }

    fn merge_keywords(
        &mut self,
        base: &Map<String, Value>,
        overlay: &Map<String, Value>,
    ) -> Result<Value> {
        let mut out = base.clone();
        for (key, overlay_value) in overlay {
            if is_annotation_keyword(key) {
                continue;
            }
            if key == "$ref" {
                match out.get("$ref") {
                    Some(existing) if existing == overlay_value => {}
                    Some(_) => {
                        // Distinct `$ref`s are reduced in `intersect_objects`.
                    }
                    None => {
                        out.insert(key.clone(), overlay_value.clone());
                    }
                }
                continue;
            }
            if let Some(existing) = out.get(key).cloned() {
                match self.merge_keyword(key, &existing, overlay_value)? {
                    KeywordMerge::Value(value) => {
                        out.insert(key.clone(), value);
                    }
                    KeywordMerge::Impossible => return Ok(impossible_schema()),
                }
            } else {
                out.insert(key.clone(), overlay_value.clone());
            }
        }
        Ok(reconcile(out))
    }

    fn merge_keyword(&mut self, key: &str, base: &Value, overlay: &Value) -> Result<KeywordMerge> {
        match key {
            "properties" => Ok(KeywordMerge::Value(self.merge_properties(base, overlay)?)),
            "required" => Ok(KeywordMerge::Value(union_string_arrays(base, overlay))),
            "additionalProperties" => Ok(KeywordMerge::Value(
                self.merge_additional_properties(base, overlay)?,
            )),
            "type" => Ok(merge_types(base, overlay)),
            "enum" => Ok(intersect_enum(base, overlay)),
            "const" => Ok(if base == overlay {
                KeywordMerge::Value(base.clone())
            } else {
                KeywordMerge::Impossible
            }),
            "minLength" | "minItems" | "minProperties" | "minDigits" | "minDigitsInteger"
            | "minDigitsFraction" | "minDigitsExponent" => {
                Ok(KeywordMerge::Value(tighter_bound(base, overlay, true)))
            }
            "maxLength" | "maxItems" | "maxProperties" | "maxDigits" | "maxDigitsInteger"
            | "maxDigitsFraction" | "maxDigitsExponent" => {
                Ok(KeywordMerge::Value(tighter_bound(base, overlay, false)))
            }
            "items" => Ok(KeywordMerge::Value(self.intersect_values(base, overlay)?)),
            "prefixItems" => self.merge_prefix_items(base, overlay),
            // The string compiler keeps a single `pattern` or `format`. Prefer the
            // referenced schema when both sides set the same key. A sibling-only
            // value is inserted by the caller. Length bounds still win over a
            // non-literal pattern or a `format` inside `parse_string_type`.
            "pattern" | "format" => Ok(KeywordMerge::Value(base.clone())),
            _ => {
                if base == overlay {
                    Ok(KeywordMerge::Value(base.clone()))
                } else if base.is_object() && overlay.is_object() {
                    Ok(KeywordMerge::Value(self.intersect_values(base, overlay)?))
                } else {
                    Ok(KeywordMerge::Value(overlay.clone()))
                }
            }
        }
    }

    fn merge_properties(&mut self, base: &Value, overlay: &Value) -> Result<Value> {
        let Some(base_obj) = base.as_object() else {
            return Ok(overlay.clone());
        };
        let Some(overlay_obj) = overlay.as_object() else {
            return Ok(base.clone());
        };
        let mut out = base_obj.clone();
        for (name, schema) in overlay_obj {
            if let Some(existing) = out.get(name).cloned() {
                out.insert(name.clone(), self.intersect_values(&existing, schema)?);
            } else {
                out.insert(name.clone(), schema.clone());
            }
        }
        Ok(Value::Object(out))
    }

    fn merge_additional_properties(&mut self, base: &Value, overlay: &Value) -> Result<Value> {
        match (base, overlay) {
            (Value::Bool(false), _) | (_, Value::Bool(false)) => Ok(Value::Bool(false)),
            (Value::Bool(true), other) | (other, Value::Bool(true)) => Ok(other.clone()),
            _ => self.intersect_values(base, overlay),
        }
    }

    fn merge_prefix_items(&mut self, base: &Value, overlay: &Value) -> Result<KeywordMerge> {
        match (base.as_array(), overlay.as_array()) {
            (Some(base_items), Some(overlay_items)) if base_items.len() == overlay_items.len() => {
                let mut merged = Vec::with_capacity(base_items.len());
                for (left, right) in base_items.iter().zip(overlay_items.iter()) {
                    merged.push(self.intersect_values(left, right)?);
                }
                Ok(KeywordMerge::Value(Value::Array(merged)))
            }
            (Some(_), Some(_)) => Ok(KeywordMerge::Impossible),
            _ => Ok(KeywordMerge::Value(overlay.clone())),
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

        if let Some(items) = obj.get("items") {
            let items_regex = self.to_regex(items)?;
            Ok(format!(
                r"\[{0}(({1})(,{0}({1})){2}){3}{0}\]",
                self.whitespace_pattern, items_regex, num_repeats, allow_empty
            ))
        } else {
            // parse unconstrained object case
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

            let regexes: Result<Vec<String>> =
                legal_types.iter().map(|t| self.to_regex(t)).collect();

            let regexes = regexes?;
            let regexes_joined = regexes.join("|");

            Ok(format!(
                r"\[{0}(({1})(,{0}({1})){2}){3}{0}\]",
                self.whitespace_pattern, regexes_joined, num_repeats, allow_empty
            ))
        }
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

const UNSATISFIABLE_KEYWORD: &str = "x-outlines-internal-unsatisfiable";
const COMPILED_REGEX_KEYWORD: &str = "x-outlines-internal-regex";

const ANNOTATION_KEYWORDS: &[&str] = &[
    "$anchor",
    "$comment",
    "$defs",
    "$dynamicAnchor",
    "$id",
    "$schema",
    "default",
    "definitions",
    "deprecated",
    "description",
    "examples",
    "readOnly",
    "title",
    "writeOnly",
];

const TYPE_ORDER: &[&str] = &[
    "string", "number", "integer", "boolean", "null", "array", "object",
];

enum KeywordMerge {
    Value(Value),
    Impossible,
}

fn impossible_schema() -> Value {
    let mut obj = Map::new();
    obj.insert(UNSATISFIABLE_KEYWORD.to_string(), Value::Bool(true));
    Value::Object(obj)
}

fn is_unsatisfiable(obj: &Map<String, Value>) -> bool {
    obj.get(UNSATISFIABLE_KEYWORD) == Some(&Value::Bool(true))
}

fn is_annotation_keyword(key: &str) -> bool {
    ANNOTATION_KEYWORDS.contains(&key)
}

fn has_validation_siblings(obj: &Map<String, Value>) -> bool {
    obj.keys()
        .any(|key| key != "$ref" && !is_annotation_keyword(key))
}

fn is_unconstrained(obj: &Map<String, Value>) -> bool {
    obj.keys().all(|key| is_annotation_keyword(key))
}

fn has_array_keyword(obj: &Map<String, Value>, key: &str) -> bool {
    matches!(obj.get(key), Some(Value::Array(_)))
}

fn validation_siblings(obj: &Map<String, Value>) -> Map<String, Value> {
    obj.iter()
        .filter(|(key, _)| key.as_str() != "$ref" && !is_annotation_keyword(key))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn conjuncts(obj: &Map<String, Value>) -> Vec<Value> {
    let mut rest = obj.clone();
    let all_of = rest.remove("allOf");
    let mut parts = Vec::new();
    if !is_unconstrained(&rest) {
        parts.push(Value::Object(rest));
    }
    if let Some(Value::Array(branches)) = all_of {
        parts.extend(branches);
    }
    if parts.is_empty() {
        parts.push(Value::Object(Map::new()));
    }
    parts
}

fn union_string_arrays(base: &Value, overlay: &Value) -> Value {
    let mut out = Vec::new();
    for source in [base, overlay] {
        let Some(items) = source.as_array() else {
            continue;
        };
        for item in items {
            let Some(text) = item.as_str() else {
                continue;
            };
            if !out.iter().any(|existing: &String| existing == text) {
                out.push(text.to_string());
            }
        }
    }
    Value::Array(out.into_iter().map(Value::String).collect())
}

fn tighter_bound(base: &Value, overlay: &Value, lower: bool) -> Value {
    match (base.as_u64(), overlay.as_u64()) {
        (Some(base_bound), Some(overlay_bound)) => {
            let bound = if lower {
                base_bound.max(overlay_bound)
            } else {
                base_bound.min(overlay_bound)
            };
            Value::from(bound)
        }
        _ => overlay.clone(),
    }
}

fn parse_type_list(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::String(instance_type) => Some(vec![instance_type.clone()]),
        Value::Array(items) => items
            .iter()
            .map(|item| item.as_str().map(str::to_string))
            .collect(),
        _ => None,
    }
}

fn expand_types(types: &[String]) -> Vec<String> {
    let mut expanded = types.to_vec();
    if expanded.iter().any(|name| name == "number")
        && !expanded.iter().any(|name| name == "integer")
    {
        expanded.push("integer".to_string());
    }
    expanded
}

fn merge_types(base: &Value, overlay: &Value) -> KeywordMerge {
    let Some(base_types) = parse_type_list(base) else {
        return KeywordMerge::Value(overlay.clone());
    };
    let Some(overlay_types) = parse_type_list(overlay) else {
        return KeywordMerge::Value(base.clone());
    };
    let base_types = expand_types(&base_types);
    let overlay_types = expand_types(&overlay_types);
    let mut intersection: Vec<&str> = TYPE_ORDER
        .iter()
        .copied()
        .filter(|name| {
            base_types.iter().any(|base_name| base_name == name)
                && overlay_types
                    .iter()
                    .any(|overlay_name| overlay_name == name)
        })
        .collect();
    if intersection.contains(&"number") {
        intersection.retain(|name| *name != "integer");
    }
    match intersection.len() {
        0 => KeywordMerge::Impossible,
        1 => KeywordMerge::Value(Value::String(intersection[0].to_string())),
        _ => KeywordMerge::Value(Value::Array(
            intersection
                .into_iter()
                .map(|name| Value::String(name.to_string()))
                .collect(),
        )),
    }
}

fn intersect_enum(base: &Value, overlay: &Value) -> KeywordMerge {
    match (base.as_array(), overlay.as_array()) {
        (Some(base_items), Some(overlay_items)) => {
            let filtered: Vec<Value> = base_items
                .iter()
                .filter(|item| overlay_items.contains(item))
                .cloned()
                .collect();
            if filtered.is_empty() {
                KeywordMerge::Impossible
            } else {
                KeywordMerge::Value(Value::Array(filtered))
            }
        }
        _ => KeywordMerge::Value(overlay.clone()),
    }
}

fn value_matches_type(value: &Value, name: &str) -> bool {
    match name {
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value
            .as_f64()
            .is_some_and(|number| number.is_finite() && number.fract() == 0.0),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => true,
    }
}

fn value_matches_types(value: &Value, type_value: &Value) -> bool {
    let Some(types) = parse_type_list(type_value) else {
        return true;
    };
    types.iter().any(|name| value_matches_type(value, name))
}

fn enum_value_rejected(obj: &Map<String, Value>, value: &Value) -> bool {
    if let Some(type_value) = obj.get("type") {
        if !value_matches_types(value, type_value) {
            return true;
        }
    }
    let Some(text) = value.as_str() else {
        return false;
    };
    let len = text.chars().count() as u64;
    if let Some(min_length) = obj.get("minLength").and_then(Value::as_u64) {
        if len < min_length {
            return true;
        }
    }
    if let Some(max_length) = obj.get("maxLength").and_then(Value::as_u64) {
        if len > max_length {
            return true;
        }
    }
    false
}

/// Apply constraints the compiler would otherwise drop because only one keyword
/// is dispatched (`enum` wins over `type` / lengths; `additionalProperties:
/// false` is not a schema the object compiler can compile on its own).
fn reconcile(mut obj: Map<String, Value>) -> Value {
    if let Some(const_value) = obj.get("const").cloned() {
        if enum_value_rejected(&obj, &const_value) {
            return impossible_schema();
        }
        if let Some(items) = obj.get("enum").and_then(Value::as_array) {
            if !items.iter().any(|item| item == &const_value) {
                return impossible_schema();
            }
            obj.insert("enum".to_string(), Value::Array(vec![const_value]));
            obj.remove("const");
        }
    }
    if let Some(items) = obj.get("enum").and_then(Value::as_array).cloned() {
        let filtered: Vec<Value> = items
            .into_iter()
            .filter(|item| !enum_value_rejected(&obj, item))
            .collect();
        if filtered.is_empty() {
            return impossible_schema();
        }
        obj.insert("enum".to_string(), Value::Array(filtered));
    }
    // `additionalProperties: false` with no declared properties is an empty object.
    // The object compiler treats boolean `false` as a nested schema and rejects it.
    if obj.get("additionalProperties") == Some(&Value::Bool(false))
        && !obj.contains_key("properties")
    {
        obj.insert("properties".to_string(), Value::Object(Map::new()));
        obj.remove("additionalProperties");
    }
    if let Some(folded) = fold_literal_pattern_into_length(&obj) {
        return folded;
    }
    Value::Object(obj)
}

/// Fold a literal `pattern` into `minLength` / `maxLength` on a `$ref` intersection.
///
/// `parse_string_type` emits length bounds and ignores `pattern` and `format`.
/// Changing that order would change schemas that do not use `$ref`. A literal can
/// be combined with the bounds in this compiler's own reading: `^lit$` and an
/// unanchored literal are the whole string, and `^lit` is a prefix. Any other
/// pattern, and every `format`, is left for `parse_string_type`.
fn fold_literal_pattern_into_length(obj: &Map<String, Value>) -> Option<Value> {
    if obj.get("type").and_then(Value::as_str) != Some("string") {
        return None;
    }
    if [
        "$ref",
        "properties",
        "allOf",
        "anyOf",
        "oneOf",
        "prefixItems",
        "enum",
        "const",
    ]
    .iter()
    .any(|key| obj.contains_key(*key))
    {
        return None;
    }
    let pattern = obj.get("pattern").and_then(Value::as_str)?;
    let bounds = string_length_bounds(obj)?;
    let kind = anchored_literal(pattern)?;
    Some(compile_literal_length(obj, &kind, bounds))
}

struct LengthBounds {
    min: u64,
    max: Option<u64>,
}

fn string_length_bounds(obj: &Map<String, Value>) -> Option<LengthBounds> {
    if !obj.contains_key("minLength") && !obj.contains_key("maxLength") {
        return None;
    }
    let min = match obj.get("minLength") {
        Some(value) => value.as_u64()?,
        None => 0,
    };
    let max = match obj.get("maxLength") {
        Some(value) => Some(value.as_u64()?),
        None => None,
    };
    // `min > max` is `MaxBoundError` in `parse_string_type`. Leave the keys.
    if max.is_some_and(|max| max < min) {
        return None;
    }
    Some(LengthBounds { min, max })
}

enum AnchoredLiteral<'a> {
    Exact(&'a str),
    Prefix(&'a str),
}

fn anchored_literal(pattern: &str) -> Option<AnchoredLiteral<'_>> {
    let (anchored_start, rest) = match pattern.strip_prefix('^') {
        Some(rest) => (true, rest),
        None => (false, pattern),
    };
    let (anchored_end, body) = match rest.strip_suffix('$') {
        Some(body) => (true, body),
        None => (false, rest),
    };
    // `parse_string_type` only strips anchors when both are present, so a
    // trailing `$` on its own is not a literal suffix.
    if anchored_end && !anchored_start {
        return None;
    }
    if !is_embedded_literal(body) {
        return None;
    }
    if anchored_start && !anchored_end {
        Some(AnchoredLiteral::Prefix(body))
    } else {
        Some(AnchoredLiteral::Exact(body))
    }
}

fn is_regex_metachar(ch: char) -> bool {
    matches!(
        ch,
        '.' | '^' | '$' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\'
    )
}

fn is_embedded_literal(text: &str) -> bool {
    text.chars()
        .all(|ch| (ch.is_ascii_graphic() || ch == ' ') && ch != '"' && !is_regex_metachar(ch))
}

fn compile_literal_length(
    obj: &Map<String, Value>,
    kind: &AnchoredLiteral<'_>,
    bounds: LengthBounds,
) -> Value {
    match literal_length_regex(kind, bounds) {
        Some(regex) => schema_with_compiled_regex(obj, regex),
        None => impossible_schema(),
    }
}

fn literal_length_regex(kind: &AnchoredLiteral<'_>, bounds: LengthBounds) -> Option<String> {
    let literal = match kind {
        AnchoredLiteral::Exact(text) | AnchoredLiteral::Prefix(text) => text,
    };
    let len = u64::try_from(literal.chars().count()).unwrap_or(u64::MAX);
    if bounds.max.is_some_and(|max| len > max) {
        return None;
    }
    let escaped = escape(literal);
    match kind {
        AnchoredLiteral::Exact(_) => {
            if len < bounds.min {
                None
            } else {
                Some(format!(r#"("{escaped}")"#))
            }
        }
        AnchoredLiteral::Prefix(_) => {
            let min_rest = bounds.min.saturating_sub(len);
            let max_rest = bounds.max.map(|max| max - len);
            if min_rest == 0 && max_rest == Some(0) {
                return Some(format!(r#"("{escaped}")"#));
            }
            let quantifier = match max_rest {
                Some(max) => format!("{{{},{}}}", min_rest, max),
                None => format!("{{{},}}", min_rest),
            };
            Some(format!(r#""{escaped}{}{quantifier}""#, types::STRING_INNER))
        }
    }
}

fn schema_with_compiled_regex(obj: &Map<String, Value>, regex: String) -> Value {
    let mut out = obj.clone();
    for key in ["type", "minLength", "maxLength", "pattern", "format"] {
        out.remove(key);
    }
    out.insert(COMPILED_REGEX_KEYWORD.to_string(), Value::String(regex));
    Value::Object(out)
}
