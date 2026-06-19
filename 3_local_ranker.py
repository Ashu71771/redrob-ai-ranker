import json
import csv
import chromadb

# --- 1. Setup Local Vector Database ---
chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection = chroma_client.get_or_create_collection(name="datathon_candidates")

# --- 2. The Upgraded Job Target (Pro-Tier Query) ---
# We removed buzzwords and focus strictly on the core product engineering concepts
job_description = """
Built, shipped, and deployed search engines, recommendation systems, or personalization ranking algorithms to production at scale. Strong Python backend engineering. Evaluated ranking systems using NDCG, MRR, or offline-to-online correlation. Focus on scrappy product engineering and shipping code over pure academic research.
"""

# --- 3. Fetch Top Candidates from ChromaDB ---
print("Fetching semantic matches from Vector Database...")
search_results = collection.query(
    query_texts=[job_description],
    n_results=200 
)

# --- 4. Load Raw Data for Deep Analysis ---
print("Loading raw candidate data for behavioral analysis...")
candidate_lookup = {}
with open("Dataset/candidates.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            cand = json.loads(line)
            candidate_lookup[cand["candidate_id"]] = cand

# --- 5. Ruthless Recruiter Logic Engine ---
scored_candidates = []
print("Applying advanced ranking multipliers and honeypot detection...")

for idx, cand_id in enumerate(search_results['ids'][0]):
    distance = search_results['distances'][0][idx]
    base_semantic_score = max(0, 100 - (distance * 50)) 
    
    cand_data = candidate_lookup[cand_id]
    profile = cand_data.get("profile", {})
    signals = cand_data.get("redrob_signals", {})
    history = cand_data.get("career_history", [])
    skills = cand_data.get("skills", [])
    
    # Extract key stats
    yoe = profile.get("years_of_experience", 0)
    github_score = signals.get("github_activity_score", 0)
    interview_rate = signals.get("interview_completion_rate", 0.0)
    response_rate = signals.get("recruiter_response_rate", 0.0)
    notice_period = signals.get("notice_period_days", 90)
    location = profile.get("location", "").lower()
    
    # --- UPGRADE 1: HONEYPOT DETECTOR ---
    honeypot_flags = 0
    for skill in skills:
        if skill.get("proficiency", "") in ["Expert", "Advanced"] and skill.get("years_used", 1) == 0:
            honeypot_flags += 1

    if honeypot_flags >= 2:
        # Nuke their score and skip the rest of the logic
        scored_candidates.append({
            "candidate_id": cand_id,
            "score": 0.0001,
            "reasoning": "Disqualified: Impossible skill-to-experience ratio detected (Honeypot trap)."
        })
        continue 

    # --- BASE MULTIPLIERS ---
    exp_multiplier = 1.0
    trap_penalty = 1.0
    behavior_multiplier = 1.0
    
    # 1. Experience Check (Target: 5-9 years)
    if yoe < 4:
        exp_multiplier = 0.5 
    elif yoe > 12:
        exp_multiplier = 0.8 
        
    # 2. The "Title Trap" Check
    recent_title = history[0].get("title", "").lower() if history else ""
    if "marketing" in recent_title or "hr" in recent_title or "sales" in recent_title:
        trap_penalty = 0.1 
        
    # --- UPGRADE 2: ANTI-CONSULTING & ANTI-RESEARCH ---
    companies = [job.get("company", "").lower() for job in history]
    titles = [job.get("title", "").lower() for job in history]

    consulting_firms = ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"]
    research_keywords = ["research assistant", "academic", "phd researcher"]

    is_consulting_only = companies and all(any(firm in comp for firm in consulting_firms) for comp in companies)
    is_research_only = titles and all(any(rk in title for rk in research_keywords) for title in titles)

    if is_consulting_only:
        trap_penalty *= 0.3
    if is_research_only:
        trap_penalty *= 0.3

    # --- UPGRADE 3: BEHAVIORAL & LOGISTICS BONUS ---
    if github_score < 0: 
        behavior_multiplier -= 0.2
    if response_rate < 0.2:
        behavior_multiplier -= 0.3
    if interview_rate < 0.5:
        behavior_multiplier -= 0.2
        
    if notice_period <= 30:
        behavior_multiplier += 0.15  # Nice boost for quick joiners
    if "pune" in location or "noida" in location or "ncr" in location or "delhi" in location:
        behavior_multiplier += 0.10  # Boost for location match
        
    # --- CALCULATE FINAL FLOAT SCORE ---
    final_score = base_semantic_score * exp_multiplier * trap_penalty * behavior_multiplier
    
    # --- 4. Generate Dynamic Reasoning ---
    reasoning = f"Semantic match score of {base_semantic_score:.1f}. "
    
    # Explain penalties
    if trap_penalty < 1.0:
        if is_consulting_only:
            reasoning += "Pure consulting background lacking core product engineering experience. "
        elif is_research_only:
            reasoning += "Pure research background lacking production deployment. "
        else:
            reasoning += f"Recent title '{recent_title}' suggests keyword-stuffing rather than actual engineering. "
    elif yoe < 4:
        reasoning += f"Falls short of the 5-9 year requirement with only {yoe} years of experience. "
    else:
        reasoning += f"Strong fit with {yoe} years of experience. "
        
    # Explain logistics
    if notice_period <= 30 and ("pune" in location or "noida" in location):
        reasoning += "Ideal logistics (sub-30d notice & preferred location). "

    # Explain behavior
    if behavior_multiplier < 1.0:
        reasoning += f"Behavioral signals are concerning (Response Rate: {response_rate:.1f})."
    else:
        reasoning += f"Excellent behavioral signals including a GitHub score of {github_score:.1f}."

    scored_candidates.append({
        "candidate_id": cand_id,
        "score": round(final_score, 4),
        "reasoning": reasoning.strip()
    })

# --- 6. Sort and Format Exactly to Submission Spec ---
# Sort primarily by score (descending), and break ties by candidate_id (ascending)
scored_candidates = sorted(scored_candidates, key=lambda x: (-x["score"], x["candidate_id"]))

# Keep ONLY the Top 100
final_top_100 = scored_candidates[:100]

# Add the 'rank' column (1 to 100)
for rank, cand in enumerate(final_top_100, start=1):
    cand["rank"] = rank

# Reorder dictionary keys to match exact spec
submission_data = []
for cand in final_top_100:
    submission_data.append({
        "candidate_id": cand["candidate_id"],
        "rank": cand["rank"],
        "score": cand["score"],
        "reasoning": cand["reasoning"]
    })

# Write directly to Zero_flux.csv
with open("Dataset/Zero_flux.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
    writer.writeheader()
    writer.writerows(submission_data)

print("\n✅ Saved 100 perfectly formatted, ruthlessly ranked candidates to Dataset/Zero_flux.csv!")