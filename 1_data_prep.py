import json

def format_candidate_for_ai(candidate):
    """
    Takes the raw JSON of a candidate and flattens the most important parts 
    into a single text document for the Vector Database.
    """
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    history = candidate.get("career_history", [])
    signals = candidate.get("redrob_signals", {})
    
    # Extract basic text
    name = profile.get("anonymized_name", "Unknown")
    summary = profile.get("summary", "")
    
    # Extract and format skills (only taking intermediate/advanced to filter noise)
    top_skills = [s["name"] for s in skills if s.get("proficiency") in ["intermediate", "advanced"]]
    skills_str = ", ".join(top_skills)
    
    # Extract recent experience
    recent_roles = []
    for role in history[:2]: # Grab the last 2 jobs
        recent_roles.append(f"{role.get('title')} at {role.get('company')} ({role.get('duration_months')} months)")
    roles_str = " | ".join(recent_roles)
    
    # Build the AI Document String
    # We write this exactly how we want the LLM and Embedding model to read it
    ai_document = (
        f"Candidate: {name}\n"
        f"Experience: {profile.get('years_of_experience', 0)} years\n"
        f"Summary: {summary}\n"
        f"Top Skills: {skills_str}\n"
        f"Recent Roles: {roles_str}\n"
        f"Behavioral Signals: GitHub Activity Score is {signals.get('github_activity_score', 0)}/10. "
        f"Interview Completion Rate is {signals.get('interview_completion_rate', 0) * 100}%."
    )
    
    return {
        "id": candidate["candidate_id"],
        "search_text": ai_document,
        "raw_json": candidate # We keep the raw data for Step 3 (The LLM Recruiter)
    }

# Process the whole file
processed_candidates = []
with open("Dataset/candidates.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        # Some empty lines might exist, so we skip them
        if line.strip():
            candidate_data = json.loads(line)
            processed_candidates.append(format_candidate_for_ai(candidate_data))

print(f"Successfully processed {len(processed_candidates)} candidates!")
print("\n--- Example AI Document for Vector Search ---")
print(processed_candidates[0]["search_text"])