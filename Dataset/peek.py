import json

with open("candidates.jsonl", "r", encoding="utf-8") as f:
    first_line = f.readline()
    parsed_json = json.loads(first_line)
    print(json.dumps(parsed_json, indent=2))