import json
import chromadb

print("Starting ChromaDB...")
chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection = chroma_client.get_or_create_collection(name="datathon_candidates")

def format_candidate_for_ai(candidate):
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    history = candidate.get("career_history", [])
    signals = candidate.get("redrob_signals", {})
    
    top_skills = [s["name"] for s in skills if s.get("proficiency") in ["intermediate", "advanced"]]
    roles_str = " | ".join([f"{r.get('title')} at {r.get('company')}" for r in history[:2]])
    
    ai_document = (
        f"Candidate: {profile.get('anonymized_name', 'Unknown')}\n"
        f"Experience: {profile.get('years_of_experience', 0)} years\n"
        f"Summary: {profile.get('summary', '')}\n"
        f"Top Skills: {', '.join(top_skills)}\n"
        f"Recent Roles: {roles_str}\n"
        f"Behavioral Signals: GitHub Activity {signals.get('github_activity_score', 0)}/10. "
        f"Interview Rate {signals.get('interview_completion_rate', 0)}."
    )
    return {"id": candidate["candidate_id"], "text": ai_document}

print("Loading 500 candidates for the MVP...")
documents = []
ids = []

# Notice the updated path here!
with open("Dataset/candidates.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if line.strip():
            parsed = format_candidate_for_ai(json.loads(line))
            documents.append(parsed["text"])
            ids.append(parsed["id"])

if collection.count() == 0:
    print(f"Embedding and storing {len(documents)} candidates... Grab a coffee ☕")
    
    # We must insert in batches because ChromaDB has a 5,461 item limit per batch
    batch_size = 5000 
    
    for i in range(0, len(documents), batch_size):
        end_index = min(i + batch_size, len(documents))
        print(f"Saving batch: Candidates {i} to {end_index}...")
        
        collection.add(
            documents=documents[i:end_index],
            ids=ids[i:end_index]
        )
        print(f"✅ Batch saved securely to disk!")
else:
    print(f"Database already has {collection.count()} candidates loaded!")

# --- THE TEST SEARCH ---
test_job_description = "Looking for a backend engineer with Python, data pipelines, and AWS experience."

print("\n--- Running Semantic Search ---")
results = collection.query(
    query_texts=[test_job_description],
    n_results=5 
)

print(f"\nTop Match ID: {results['ids'][0][0]}")
print(f"Distance Score: {results['distances'][0][0]}") 
print("Document Preview:")
print(results['documents'][0][0][:250] + "...")