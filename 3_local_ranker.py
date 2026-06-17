import json
import csv
import chromadb
import math

# --- 1. Setup Local Vector Database ---
chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection = chroma_client.get_or_create_collection(name="datathon_candidates")

# --- 2. The Job Target ---
job_description = """
Role: Senior AI Engineer — Founding Team
Requirements: 5-9 years experience. Deep technical depth in modern ML systems (embeddings, retrieval, ranking, LLMs) combined with a scrappy product-engineering attitude. Must have production experience with embeddings-based retrieval, vector databases, and evaluation frameworks (NDCG, MRR, A/B). Strong Python.
"""

# --- 3. Fetch Top Candidates from ChromaDB ---
print("Fetching semantic matches from Vector Database...")
# We fetch 200 to give ourselves room to filter out bad behavioral signals
search_results = collection.query(
    query_texts=[job_description],
    n_results=200 
)

# --- 4. Load Raw Data to get Behavioral Signals ---
print("Loading raw candidate data for behavioral analysis...")
candidate_lookup = {}
with open("Dataset/candidates.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            cand = json.loads(line)
            candidate_lookup[cand["candidate_id"]] = cand

# --- 5. Scoring & Reasoning Logic ---
scored_candidates = []

print("Applying local ranking multipliers...")
for idx, cand_id in enumerate(search_results['ids'][0]):
    # ChromaDB distance (lower is better, typically 0.0 to 2.0). 
    # We convert it to a base similarity score (0 to 100).
    distance = search_results['distances'][0][idx]
    base_semantic_score = max(0, 100 - (distance * 50)) 
    
    cand_data = candidate_lookup[cand_id]
    profile = cand_data.get("profile", {})
    signals = cand_data.get("redrob_signals", {})
    history = cand_data.get("career_history", [])
    
    # Extract key stats
    yoe = profile.get("years_of_experience", 0)
    github_score = signals.get("github_activity_score", 0)
    interview_rate = signals.get("interview_completion_rate", 0.0)
    response_rate = signals.get("recruiter_response_rate", 0.0)
    
    # 1. Experience Check (Target: 5-9 years)
    exp_multiplier = 1.0
    if yoe < 4:
        exp_multiplier = 0.5 # Too junior
    elif yoe > 12:
        exp_multiplier = 0.8 # Overqualified / flight risk
        
    # 2. The "Trap" Check (Irrelevant titles)
    trap_penalty = 1.0
    recent_title = history[0].get("title", "").lower() if history else ""
    if "marketing" in recent_title or "hr" in recent_title or "sales" in recent_title:
        trap_penalty = 0.1 # Severe penalty for keyword stuffers
        
    # 3. Behavioral Multiplier (GitHub & Recruiter Engagement)
    # As per redrob_signals_doc, active candidates are better.
    behavior_multiplier = 1.0
    if github_score < 0: 
        behavior_multiplier -= 0.2
    if response_rate < 0.2:
        behavior_multiplier -= 0.3
    if interview_rate < 0.5:
        behavior_multiplier -= 0.2
        
    # Calculate Final Float Score
    final_score = base_semantic_score * exp_multiplier * trap_penalty * behavior_multiplier
    
    # 4. Generate Dynamic Reasoning
    reasoning = f"Semantic match score of {base_semantic_score:.1f}. "
    if trap_penalty < 1.0:
        reasoning += f"However, recent title '{recent_title}' suggests keyword-stuffing rather than actual engineering experience. "
    elif yoe < 4:
        reasoning += f"Falls short of the 5-9 year requirement with only {yoe} years of experience. "
    else:
        reasoning += f"Strong fit with {yoe} years of experience. "
        
    if behavior_multiplier < 1.0:
        reasoning += f"Behavioral signals are concerning (Response Rate: {response_rate}, Interview Rate: {interview_rate})."
    else:
        reasoning += f"Excellent behavioral signals including a GitHub score of {github_score}."

    scored_candidates.append({
        "candidate_id": cand_id,
        "score": round(final_score, 4),
        "reasoning": reasoning
    })

# --- 6. Sort and Format Exactly to Submission Spec ---
# Sort by score descending
scored_candidates = sorted(scored_candidates, key=lambda x: x["score"], reverse=True)

# Keep ONLY the Top 100
final_top_100 = scored_candidates[:100]

# Add the 'rank' column (1 to 100)
for rank, cand in enumerate(final_top_100, start=1):
    cand["rank"] = rank

# Reorder dictionary keys to match exact spec: candidate_id, rank, score, reasoning
submission_data = []
for cand in final_top_100:
    submission_data.append({
        "candidate_id": cand["candidate_id"],
        "rank": cand["rank"],
        "score": cand["score"],
        "reasoning": cand["reasoning"]
    })

# Write to CSV
with open("Dataset/submission.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
    writer.writeheader()
    writer.writerows(submission_data)

print("\n✅ Saved 100 perfectly formatted candidates to Dataset/submission.csv!")