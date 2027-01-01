//! Static collection of regular expressions for JSON and format types used
//! in generating a regular expression string based on a given JSON schema.

// allow `\"`, `\\`, or any character which isn't a control sequence
pub static STRING_INNER: &str = r#"([^"\\\x00-\x1F\x7F-\x9F]|\\["\\/bfnrt])"#;
pub static STRING: &str = r#""([^"\\\x00-\x1F\x7F-\x9F]|\\["\\/bfnrt])*""#;
pub static INTEGER: &str = r#"(-)?(0|[1-9][0-9]*)"#;
pub static NUMBER: &str = r#"((-)?(0|[1-9][0-9]*))(\.[0-9]+)?([eE][+-][0-9]+)?"#;
pub static BOOLEAN: &str = r#"(true|false)"#;
pub static NULL: &str = r#"null"#;

/// Default whitespace pattern used for generating a regular expression from JSON schema.
///
/// It's being imposed since letting the model choose the number of white spaces and
/// new lines led to pathological behaviors, especially for small models,
/// see [example](https://github.com/dottxt-ai/outlines/issues/484)
pub static WHITESPACE: &str = r#"[ ]?"#;

/// Supported JSON types.
#[derive(Debug, PartialEq)]
pub enum JsonType {
    String,
    Integer,
    Number,
    Boolean,
    Null,
}

impl JsonType {
    pub fn to_regex(&self) -> &'static str {
        match self {
            JsonType::String => STRING,
            JsonType::Integer => INTEGER,
            JsonType::Number => NUMBER,
            JsonType::Boolean => BOOLEAN,
            JsonType::Null => NULL,
        }
    }
}

// https://www.iso.org/obp/ui/#iso:std:iso:8601:-1:ed-1:v1:en and https://stackoverflow.com/questions/3143070/regex-to-match-an-iso-8601-datetime-string
// The time offset accepts either `Z` or a numeric `(+|-)HH:MM` offset per
// RFC3339 section 5.6 (https://datatracker.ietf.org/doc/html/rfc3339#section-5.6).
// The offset is kept optional so that previously-accepted offset-less strings
// such as `2021-01-01T00:00:00` continue to match.
pub static DATE_TIME: &str = r#""(-?(?:[1-9][0-9]*)?[0-9]{4})-(1[0-2]|0[1-9])-(3[01]|0[1-9]|[12][0-9])T(2[0-3]|[01][0-9]):([0-5][0-9]):([0-5][0-9])(\.[0-9]{3})?(Z|[+-](2[0-3]|[01][0-9]):[0-5][0-9])?""#;
// The day range is constrained per-month so that impossible dates such as
// `2022-02-31` or `2022-04-31` cannot be generated. Leap years are intentionally
// not validated: February always allows up to the 29th, so `2021-02-29` (not a
// leap year) is still accepted. Full leap-year handling would require a much
// larger regex (and longer compilation), so that distinction is left to the model.
// RFC3339 is itself ambiguous on this point, see
// https://datatracker.ietf.org/doc/html/rfc3339#section-5.6
pub static DATE: &str = r#""(?:\d{4})-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])|(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)|02-(?:0[1-9]|1[0-9]|2[0-9]))""#;
pub static TIME: &str = r#""(2[0-3]|[01][0-9]):([0-5][0-9]):([0-5][0-9])(\\.[0-9]+)?(Z)?""#;
// https://datatracker.ietf.org/doc/html/rfc9562 and https://stackoverflow.com/questions/136505/searching-for-uuids-in-text-with-regex
pub static UUID: &str = r#""[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}""#;
// RFC 3986, Appendix A. URI components share unreserved, sub-delims and pct-encoded.
macro_rules! uri_char {
    ($extra:literal) => {
        concat!(
            r"(?:[A-Za-z0-9._~!$&'()*+,;=",
            $extra,
            r"-]|%[0-9A-Fa-f]{2})"
        )
    };
}

macro_rules! uri_ipv6 {
    () => {
        concat!(
            // IPv6address with an ls32 suffix, factored across its seven alternatives.
            r"(?:(?:(?:[0-9A-Fa-f]{1,4}:){6}",
            r"|::(?:[0-9A-Fa-f]{1,4}:){5}",
            r"|(?:[0-9A-Fa-f]{1,4})?::(?:[0-9A-Fa-f]{1,4}:){4}",
            r"|(?:(?:[0-9A-Fa-f]{1,4}:){0,1}[0-9A-Fa-f]{1,4})?::(?:[0-9A-Fa-f]{1,4}:){3}",
            r"|(?:(?:[0-9A-Fa-f]{1,4}:){0,2}[0-9A-Fa-f]{1,4})?::(?:[0-9A-Fa-f]{1,4}:){2}",
            r"|(?:(?:[0-9A-Fa-f]{1,4}:){0,3}[0-9A-Fa-f]{1,4})?::[0-9A-Fa-f]{1,4}:",
            r"|(?:(?:[0-9A-Fa-f]{1,4}:){0,4}[0-9A-Fa-f]{1,4})?::)",
            // ls32: h16 ":" h16 / IPv4address (decimal octets 0–255).
            r"(?:[0-9A-Fa-f]{1,4}:[0-9A-Fa-f]{1,4}|",
            r"(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}",
            r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9]))",
            // Remaining alternatives end in a single h16 or the compression marker.
            r"|(?:(?:[0-9A-Fa-f]{1,4}:){0,5}[0-9A-Fa-f]{1,4})?::[0-9A-Fa-f]{1,4}",
            r"|(?:(?:[0-9A-Fa-f]{1,4}:){0,6}[0-9A-Fa-f]{1,4})?::)",
        )
    };
}

/// RFC 3986 generic URI syntax (not scheme-specific validation).
/// <https://www.rfc-editor.org/rfc/rfc3986#appendix-A>
pub static URI: &str = concat!(
    r#""[A-Za-z][A-Za-z0-9+.-]*:"#,
    // hier-part: "//" authority path-abempty
    r"(?://(?:",
    uri_char!(":"),
    r"*@)?",
    // host: IP-literal or reg-name (the latter also covers IPv4address).
    r"(?:\[(?:",
    uri_ipv6!(),
    r"|[vV][0-9A-Fa-f]+\.[A-Za-z0-9._~!$&'()*+,;=:-]+)\]|",
    uri_char!(""),
    r"*)(?::[0-9]*)?(?:/",
    uri_char!(":@"),
    r"*)*",
    // Other hier-parts: path-absolute, path-rootless, path-empty
    r"|(?:/?",
    uri_char!(":@"),
    r"+(?:/",
    uri_char!(":@"),
    r"*)*|/)?)",
    // query and fragment
    r"(?:\?",
    uri_char!(":@/?"),
    r"*)?(?:#",
    uri_char!(":@/?"),
    r#"*)?""#,
);
// https://www.rfc-editor.org/rfc/rfc5322 and https://stackoverflow.com/questions/13992403/regex-validation-of-email-addresses-according-to-rfc5321-rfc5322
pub static EMAIL: &str = r#""(?:[a-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[a-z0-9!#$%&'*+/=?^_`{|}~-]+)*|"(?:[\x01-\x08\x0b\x0c\x0e-\x1f\x21\x23-\x5b\x5d-\x7f]|\\[\x01-\x09\x0b\x0c\x0e-\x7f])*")@(?:(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z0-9](?:[a-z0-9-]*[a-z0-9])?|\[(?:(?:(2(5[0-5]|[0-4][0-9])|1[0-9][0-9]|[1-9]?[0-9]))\.){3}(?:(2(5[0-5]|[0-4][0-9])|1[0-9][0-9]|[1-9]?[0-9])|[a-z0-9-]*[a-z0-9]:(?:[\x01-\x08\x0b\x0c\x0e-\x1f\x21-\x5a\x53-\x7f]|\\[\x01-\x09\x0b\x0c\x0e-\x7f])+)\])""#;

/// Supported format type of the `JsonType::String`.
#[derive(Debug, PartialEq)]
pub enum FormatType {
    DateTime,
    Date,
    Time,
    Uuid,
    Uri,
    Email,
}

impl FormatType {
    pub fn to_regex(&self) -> &'static str {
        match self {
            FormatType::DateTime => DATE_TIME,
            FormatType::Date => DATE,
            FormatType::Time => TIME,
            FormatType::Uuid => UUID,
            FormatType::Uri => URI,
            FormatType::Email => EMAIL,
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<FormatType> {
        match s {
            "date-time" => Some(FormatType::DateTime),
            "date" => Some(FormatType::Date),
            "time" => Some(FormatType::Time),
            "uuid" => Some(FormatType::Uuid),
            "uri" => Some(FormatType::Uri),
            "email" => Some(FormatType::Email),
            _ => None,
        }
    }
}
