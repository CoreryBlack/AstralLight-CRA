/// Conservative lexical index, not a Lean parser or an inventory of all declarations.
pub(super) fn find(source: &str) -> impl Iterator<Item = (usize, &str, &str)> {
    let mut lexer = Lexer::default();
    source.lines().enumerate().filter_map(move |(index, line)| {
        let command_start = lexer.clear() && !line.starts_with(char::is_whitespace);
        lexer.scan(line.as_bytes());
        if !command_start {
            return None;
        }
        declaration(line).map(|(kind, name)| (index + 1, kind, name))
    })
}

fn declaration(mut text: &str) -> Option<(&str, &str)> {
    if let Some(mut attributes) = text.strip_prefix("@[") {
        let mut depth = 1;
        while let Some((index, next)) = attributes
            .char_indices()
            .find(|&(_, c)| matches!(c, '[' | ']'))
        {
            depth += if next == '[' { 1 } else { -1 };
            attributes = attributes.get(index + 1..)?;
            if depth == 0 {
                break;
            }
        }
        if depth != 0 {
            return None;
        }
        text = attributes.trim_start();
    }
    loop {
        let (word, rest) = text.split_once(char::is_whitespace)?;
        match word {
            "theorem" | "lemma" => return identifier(rest.trim_start()).map(|name| (word, name)),
            "protected" | "private" | "noncomputable" | "public" | "local" | "scoped" => {
                text = rest.trim_start()
            }
            _ => return None,
        }
    }
}

fn identifier(text: &str) -> Option<&str> {
    let mut escaped = false;
    let mut end = 0;
    for (index, ch) in text.char_indices() {
        if escaped {
            if ch == '»' {
                escaped = false;
            }
        } else if ch == '«' {
            escaped = true;
        } else if ch.is_whitespace() || "(){}[]:⦃⦄;=\"/".contains(ch) {
            break;
        }
        end = index + ch.len_utf8();
    }
    let name = &text[..end];
    (!escaped && name.starts_with(|ch: char| ch.is_alphabetic() || matches!(ch, '_' | '«')))
        .then_some(name)
}

#[derive(Default)]
struct Lexer {
    depth: usize,
    string: bool,
    quoted_identifier: bool,
}

impl Lexer {
    fn clear(&self) -> bool {
        self.depth == 0 && !self.string && !self.quoted_identifier
    }

    fn scan(&mut self, mut rest: &[u8]) {
        while let Some(&first) = rest.first() {
            let count = if self.depth > 0 {
                if rest.starts_with(b"/-") {
                    self.depth += 1;
                    2
                } else if rest.starts_with(b"-/") {
                    self.depth -= 1;
                    2
                } else {
                    1
                }
            } else if self.string {
                match first {
                    b'\\' => rest.len().min(2),
                    b'"' => {
                        self.string = false;
                        1
                    }
                    _ => 1,
                }
            } else if self.quoted_identifier {
                if rest.starts_with("»".as_bytes()) {
                    self.quoted_identifier = false;
                    2
                } else {
                    1
                }
            } else if rest.starts_with(b"--") {
                break;
            } else if rest.starts_with(b"/-") {
                self.depth = 1;
                2
            } else if rest.starts_with("«".as_bytes()) {
                self.quoted_identifier = true;
                2
            } else if rest.starts_with(b"'\"'") {
                3
            } else if rest.starts_with(b"'\\\"'") {
                4
            } else if first == b'"' {
                self.string = true;
                1
            } else {
                1
            };
            rest = &rest[count..];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexes_source_locations_and_preserves_surface_names() {
        let source = "namespace Math\ntheorem main₁ (x : Nat) : x = x := rfl\n@[simp, foo [1]] protected lemma A.«two words» : True := trivial\nprivate theorem hidden: True := trivial\nend Math\n";
        assert_eq!(
            find(source).collect::<Vec<_>>(),
            [
                (2, "theorem", "main₁"),
                (3, "lemma", "A.«two words»"),
                (4, "theorem", "hidden")
            ]
        );
    }

    #[test]
    fn ignores_comments_strings_and_non_top_level_lookalikes() {
        let source = "/- outer\nlemma fake : False\n/- nested -/\ntheorem still_fake : False\n-/\n-- theorem also_fake : False\ndef str := \"multiline\ntheorem fake_in_string : False\n\"\ndef char := '\"'\n  theorem indented : False\nlemma real : True := trivial\n";
        assert_eq!(find(source).collect::<Vec<_>>(), [(12, "lemma", "real")]);
    }
}
