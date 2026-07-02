import json
import chromadb

# --- 1. Setup Local Vector Database ---
chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection = chroma_client.get_or_create_collection(name="datathon_candidates")

# --- 2. Ensemble of differently-phrased queries ---
# Each query targets a different way a strong candidate's profile might be
# phrased, so we don't miss people who never use JD-style keywords.
queries = {
    "technical": (
        "Built, shipped, and deployed search engines, recommendation systems, "
        "or personalization ranking algorithms to production at scale. "
        "Strong Python backend engineering."
    ),
    "evaluation": (
        "Designed and ran offline and online evaluation frameworks for ranking "
        "or recommendation systems using NDCG, MRR, MAP, or A/B testing."
    ),
    "outcome": (
        "Built and launched a product feature used by real users that matched, "
        "searched, or recommended items to people at scale, such as feed ranking, "
        "marketplace matching, ad ranking, or content personalization."
    ),
    "embeddings_infra": (
        "Operated embedding-based retrieval or vector search infrastructure in "
        "production, handling index refresh, retrieval quality regression, or "
        "hybrid search with vector databases."
    ),
}

N_PER_QUERY = 150
# Kept at 150, not pushed to 2500/query. A much larger pool (~10k candidate
# instances) doesn't meaningfully reduce the risk of missing a non-keyword
# "unicorn" once you're past a few hundred per query -- semantic distance
# degrades fast past that point, so the extra ~9,000 candidates are mostly
# noise for Stage 2 to wade through, not hidden gems. If you want to push
# this higher, validate first that the *additional* candidates beyond ~150
# per query actually look JD-relevant by eye, rather than assuming more
# recall is free.

print("Running ensemble retrieval across", len(queries), "query variants...")

per_query_results = {}
all_ids = set()
# best_distance[cand_id] = lowest (best) distance seen for that candidate
# across all queries it was retrieved by
best_distance = {}

for key, text in queries.items():
    res = collection.query(query_texts=[text], n_results=N_PER_QUERY)
    per_query_results[key] = res

    ids = res["ids"][0]
    distances = res["distances"][0]

    for cand_id, dist in zip(ids, distances):
        all_ids.add(cand_id)
        if cand_id not in best_distance or dist < best_distance[cand_id]:
            best_distance[cand_id] = dist

    print(f"  query='{key}': retrieved {len(ids)} candidates")

print(f"\nUnion pool size (deduped across {len(queries)} queries): {len(all_ids)}")

# --- 3. Persist the retrieval pool + best distances for Stage 2 ---
# 3_local_ranker.py reads this instead of calling collection.query() itself,
# so retrieval and ranking stay cleanly separated (and Stage 2 stays fast).
retrieval_output = {
    "candidate_ids": sorted(all_ids),
    "best_distance": best_distance,
}

with open("Dataset/retrieval_pool.json", "w", encoding="utf-8") as f:
    json.dump(retrieval_output, f)

print("Saved retrieval pool to Dataset/retrieval_pool.json")