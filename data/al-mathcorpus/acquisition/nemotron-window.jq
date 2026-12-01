# Read raw JSONL with -R -n. Skip the leading fragment at a nonzero offset,
# and hold back the last line because the byte range may cut through it.
def present: type == "string" and test("\\S");
def traceable: type == "string" and test("^https?://[^/]+/");
def candidate:
  (.data_source == "AoPS" and .license == "cc-by-4.0" or
   .data_source == "StackExchange-Math" and .license == "cc-by-sa-4.0") and
  .tool_usage == "without Python TIR" and .tools == [] and
  .changed_answer_to_majority == false and
  (.uuid | present) and
  (.problem | present) and (.expected_answer | present) and
  (.messages | type == "array" and map(.role) == ["user", "assistant"] and
    (.[1].content | present) and (.[1].reasoning_content | present));

foreach inputs as $line ({previous: null, line: 0, row: null};
  .row = (if .previous == null or ($offset > 0 and .line == 1) then null
          else .previous | fromjson end) |
  .previous = $line | .line += 1;
  .row | select(. != null) | {
    data_source, license, tool_usage, source_offset_bytes: $offset,
    candidate: (if candidate then {
      uuid, data_source, license, url, user_name, user_url, tool_usage,
      changed_answer_to_majority, problem, expected_answer,
      reasoning: .messages[1].reasoning_content,
      response: .messages[1].content,
      provenance_status: (if (.url | traceable) then "source_url_available" else "quarantined_missing_source_url" end),
      review_status: "candidate_unverified"
    } else null end)
  })
