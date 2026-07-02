import json

# Check what fraction of the FULL candidate pool (not just your top 100)
# satisfies the logistics criteria - this tells you whether 6/100 reflects
# the dataset's reality or a ranking-logic issue.

path = "Dataset/candidates.jsonl"
total = 0
matches = 0

try:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            cand = json.loads(line)
            profile = cand.get("profile") or {}
            signals = cand.get("redrob_signals") or {}
            location = (profile.get("location") or "").lower()
            notice = signals.get("notice_period_days", 90)
            if notice <= 30 and any(city in location for city in ["pune", "noida", "gurgaon", "gurugram", "delhi"]):
                matches += 1

    pct = (matches / total * 100) if total else 0
    print(f"Candidates meeting BOTH logistics criteria (sub-30d notice + preferred city): {matches} / {total} ({pct:.2f}%)")
    print(f"\nIf this percentage is also low (~5-10%), your 6/100 finalists is proportionate to the dataset.")
    print(f"If this percentage is much higher (~20-30%+), your ranker may be under-weighting logistics fit.")
except FileNotFoundError:
    print(f"Run this on your own machine where Dataset/candidates.jsonl exists - I don't have access to your dataset file here.")