import json
import csv

# --- 1. Load the ensemble retrieval pool (produced by 2_retrieval.py) ---
print("Loading retrieval pool...")
with open("Dataset/retrieval_pool.json", "r", encoding="utf-8") as f:
    retrieval_data = json.load(f)

candidate_ids = retrieval_data["candidate_ids"]
best_distance = retrieval_data["best_distance"]  # cand_id -> min distance across queries

# --- 2. Load Raw Data for Deep Analysis ---
print("Loading raw candidate data for behavioral analysis...")
candidate_lookup = {}
with open("Dataset/candidates.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            cand = json.loads(line)
            candidate_lookup[cand["candidate_id"]] = cand

# --- Title-description mismatch lookup (defined once, outside the loop) ---
TITLE_KEYWORD_FAMILIES = {
    "engineer": ["engineer", "develop", "built", "shipped", "code", "pipeline", "system", "infrastructure",
                 "model", "api", "deploy", "architecture"],
    "analyst": ["analy", "data", "report", "dashboard", "metric", "insight", "sql"],
    "manager": ["manage", "team", "stakeholder", "lead", "strategy", "oversee", "led", "owned"],
    "scientist": ["model", "experiment", "research", "data", "statistic", "analysis"],
    "marketing": ["marketing", "campaign", "brand", "content", "seo", "social media"],
    "hr": ["hiring", "recruit", "employee", "hr", "onboarding", "talent"],
    "accountant": ["accounting", "gaap", "tax", "audit", "ledger", "financial reporting", "close cycle"],
    "designer": ["design", "ux", "ui", "prototype", "figma", "wireframe"],
}


def detect_title_family(title_text):
    for family in TITLE_KEYWORD_FAMILIES:
        if family in title_text:
            return family
    return None


# --- 3. Ruthless Recruiter Logic Engine ---
scored_candidates = []
print(f"Applying advanced ranking multipliers and honeypot detection to {len(candidate_ids)} candidates...")

for cand_id in candidate_ids:
    distance = best_distance[cand_id]
    base_semantic_score = max(0, 100 - (distance * 50))

    cand_data = candidate_lookup.get(cand_id)
    if cand_data is None:
        # Defensive: candidate_id from the index not present in the jsonl dump.
        continue

    # Robust Null-Handling: Safely parse fields that might explicitly be `null` in the JSON
    profile = cand_data.get("profile") or {}
    signals = cand_data.get("redrob_signals") or {}
    history = cand_data.get("career_history") or []
    skills = cand_data.get("skills") or []

    # Extract key stats
    yoe = profile.get("years_of_experience", 0)
    github_score = signals.get("github_activity_score", 0)
    interview_rate = signals.get("interview_completion_rate", 0.0)
    response_rate = signals.get("recruiter_response_rate", 0.0)
    notice_period = signals.get("notice_period_days", 90)
    location = profile.get("location", "").lower()

    # --- HONEYPOT DETECTOR ---
    # FIX: schema uses lowercase proficiency values ("expert"/"advanced", not
    # "Expert"/"Advanced") and the duration field is `duration_months`, not
    # `years_used`. The previous version never matched real data because of
    # this mismatch -- it was silently a no-op. Confirmed against
    # candidate_schema.json and sample_candidates.json.
    honeypot_flags = 0
    for skill in skills:
        proficiency = skill.get("proficiency", "").lower()
        duration_months = skill.get("duration_months", -1)
        if proficiency in ["expert", "advanced"] and duration_months <= 2:
            honeypot_flags += 1

    if honeypot_flags >= 2:
        scored_candidates.append({
            "candidate_id": cand_id,
            "score": 0.0001,
            "reasoning": "Disqualified: impossible skill-to-experience ratio detected (honeypot trap)."
        })
        continue
    elif honeypot_flags == 1:
        # FIX: previously hardcoded to score=1.0 with "heavily penalized" text,
        # which could land near the top of the ranking despite the text saying
        # otherwise. Now scaled proportionately off the candidate's own semantic
        # score, so the penalty is real and the reasoning tone matches the rank.
        final_score = base_semantic_score * 0.15
        scored_candidates.append({
            "candidate_id": cand_id,
            "score": round(final_score, 4),
            "reasoning": (
                "Heavily penalized: one claimed skill shows an impossible "
                "experience-to-proficiency ratio (possible honeypot)."
            )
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

    # --- ANTI-CONSULTING & ANTI-RESEARCH ---
    companies = [job.get("company", "").lower() for job in history]
    titles = [job.get("title", "").lower() for job in history]
    industries = [job.get("industry", "") for job in history]

    # UPGRADE: candidate_schema.json confirms every career_history entry has
    # an explicit `industry` field (e.g. "IT Services", "Food Delivery",
    # "AI/ML"). This is more robust than matching company names against a
    # hardcoded list -- it catches IT-services firms outside our list, and
    # doesn't require us to maintain that list as the dataset grows.
    services_industries = ["it services"]
    is_consulting_only = bool(industries) and all(ind.lower() in services_industries for ind in industries)

    research_keywords = ["research assistant", "academic", "phd researcher", "research scientist", "research fellow"]
    # Loose signal that a title reflects industry/production work rather than
    # a pure research role. Tune this list once you've seen more real title
    # strings in the full dataset -- this is a heuristic, not a definitive
    # taxonomy.
    production_title_keywords = ["engineer", "developer", "architect", "lead", "founder", "consultant"]

    has_research_title = bool(titles) and any(any(rk in title for rk in research_keywords) for title in titles)
    has_production_title = bool(titles) and any(any(pk in title for pk in production_title_keywords) for title in titles)
    is_research_only = has_research_title and not has_production_title

    if is_consulting_only:
        trap_penalty *= 0.3
    if is_research_only:
        trap_penalty *= 0.3

    # --- UPGRADE: TITLE-DESCRIPTION MISMATCH CHECK ---
    # Verified against real sample data (sample_candidates.json): a recurring
    # pattern is a job's `description` text being about a totally different
    # profession than its `title` -- e.g. title "Business Analyst" with a
    # description about mechanical engineering / CAD / FEA. This is distinct
    # from simple duplicate descriptions across roles, which we found is NOT
    # a reliable trap signal on its own -- some strong candidates (e.g. a
    # Recommendation Systems Engineer with a consistent ranking/ML career)
    # legitimately have near-identical description text reused across
    # consecutive, topically-related roles. The mismatch is the real signal,
    # not the duplication.
    #
    # We check this on the candidate's most recent (current/first-listed) role
    # only, since that's the one most likely to be read as "what they do now."
    title_description_mismatch = False
    if history:
        most_recent_job = history[0]
        recent_title_text = most_recent_job.get("title", "").lower()
        recent_description_text = most_recent_job.get("description", "").lower()

        title_family = detect_title_family(recent_title_text)
        if title_family:
            family_keywords = TITLE_KEYWORD_FAMILIES[title_family]
            keyword_hits = sum(1 for kw in family_keywords if kw in recent_description_text)
            # If the title clearly belongs to a known family but the
            # description shares none of that family's vocabulary, AND the
            # description matches a *different* family's vocabulary instead,
            # flag it as a likely mismatch (corrupted or synthetic profile).
            if keyword_hits == 0:
                other_family_match = any(
                    family_keywords_check and family != title_family and
                    sum(1 for kw in family_keywords_check if kw in recent_description_text) >= 2
                    for family, family_keywords_check in TITLE_KEYWORD_FAMILIES.items()
                )
                if other_family_match:
                    title_description_mismatch = True

    if title_description_mismatch:
        trap_penalty *= 0.2

    # --- UPGRADE: IDEAL-PROFILE CONJUNCTIVE BONUS ---
    # The JD explicitly frames the target as a narrow, conjunctive profile
    # ("we'd rather see 10 great matches than 1000 maybes") rather than a
    # checklist where partial credit adds up linearly. This bonus only
    # activates when several core dimensions align together, so a strong
    # all-round match is rewarded more than the sum of independent small
    # bonuses would give it -- pulling true positives further toward the
    # top of the ranking, which is what NDCG@10 rewards.
    ideal_profile_points = 0

    # Dimension 1: YOE in the JD's stated sweet spot (5-9, "ideal" 6-8)
    if 6 <= yoe <= 8:
        ideal_profile_points += 1

    # Dimension 2: currently at a product company, not pure IT services
    current_industry = profile.get("current_industry", "").lower()
    if current_industry and current_industry != "it services":
        ideal_profile_points += 1

    # Dimension 3: explicit core ranking/ML skill match (reuses core_matches,
    # computed below -- see note at its definition)

    # Dimension 4: located in or willing to relocate to a preferred location
    willing_to_relocate = signals.get("willing_to_relocate", False)
    # (preferred_locations list is defined further below where it's first used;
    # re-declared here so this dimension can be computed at this point)
    _preferred_locations_check = ["pune", "noida", "gurgaon", "gurugram", "delhi"]
    if any(loc in location for loc in _preferred_locations_check) or willing_to_relocate:
        ideal_profile_points += 1

    # Dimension 5: signal of having shipped something at real scale, read
    # loosely from the most recent role's description text
    scale_keywords = ["scale", "production", "real users", "shipped", "launched", "millions", "deployed"]
    recent_description_lower = history[0].get("description", "").lower() if history else ""
    if any(kw in recent_description_lower for kw in scale_keywords):
        ideal_profile_points += 1

    # --- JOB HOPPER PENALTY ---
    num_jobs = len(history)
    if num_jobs > 0 and yoe > 3:
        avg_tenure = yoe / num_jobs
        if avg_tenure < 0.8:  # Less than ~9 months average tenure
            trap_penalty *= 0.7

    # --- DETERMINISTIC CORE SKILL BONUS ---
    core_ai_skills = ["python", "recommendation", "search", "ranking", "machine learning", "nlp"]
    candidate_skill_names = [s.get("name", "").lower() for s in skills]
    core_matches = sum(1 for cs in core_ai_skills if any(cs in sn for sn in candidate_skill_names))
    if core_matches >= 2:
        behavior_multiplier += 0.10
        ideal_profile_points += 1  # Dimension 3 of the ideal-profile bonus

    # --- IDEAL-PROFILE CONJUNCTIVE BONUS (applied) ---
    # Only kicks in when 3+ of the 5 dimensions align together, so it rewards
    # genuine all-round fit rather than stacking with the independent
    # bonuses below in a way that lets logistics alone push a mediocre
    # candidate to the top.
    ideal_profile_bonus = 0.0
    if ideal_profile_points >= 4:
        ideal_profile_bonus = 0.35
    elif ideal_profile_points == 3:
        ideal_profile_bonus = 0.15
    behavior_multiplier += ideal_profile_bonus

    # --- BEHAVIORAL & LOGISTICS BONUS ---
    if github_score < 0:
        behavior_multiplier -= 0.2
    if response_rate < 0.2:
        behavior_multiplier -= 0.3
    if interview_rate < 0.5:
        behavior_multiplier -= 0.2

    if notice_period <= 30:
        behavior_multiplier += 0.20  # Nice boost for quick joiners

    preferred_locations = ["pune", "noida", "gurgaon", "gurugram", "delhi"]
    welcome_locations = ["hyderabad", "mumbai"]  # JD explicitly welcomes these, lower priority than preferred

    if any(loc in location for loc in preferred_locations):
        behavior_multiplier += 0.20  # Boost for preferred location match
    elif any(loc in location for loc in welcome_locations):
        behavior_multiplier += 0.10  # Smaller boost: JD welcomes but doesn't prefer

    # Cap the upside so logistics/bonus stacking can't outweigh a real fit
    # gap reflected in exp_multiplier/trap_penalty. Floor stays at 0.
    behavior_multiplier = max(0.0, min(behavior_multiplier, 1.6))

    # --- CALCULATE FINAL FLOAT SCORE ---
    final_score = base_semantic_score * exp_multiplier * trap_penalty * behavior_multiplier

    # --- Generate Dynamic Reasoning ---
    reasoning = f"Semantic match score of {base_semantic_score:.1f}. "

    penalty_reasons = []
    if is_consulting_only:
        penalty_reasons.append("Pure IT-services background (all roles tagged 'IT Services' industry) lacking core product engineering experience.")
    if is_research_only:
        penalty_reasons.append("Pure research background lacking production deployment.")
    if title_description_mismatch:
        penalty_reasons.append(f"Most recent role's description doesn't match the stated title ('{recent_title}'), suggesting a corrupted or inconsistent profile.")
    if trap_penalty <= 0.1:  # title trap path (marketing/HR/sales title)
        penalty_reasons.append(f"Recent title '{recent_title}' suggests keyword-stuffing rather than actual engineering.")
    if num_jobs > 0 and yoe > 3 and (yoe / num_jobs) < 0.8:
        penalty_reasons.append(f"Job hopping concern: {num_jobs} roles in {yoe} years (avg tenure < 1 yr).")

    if yoe < 4:
        penalty_reasons.append(f"Falls short of the 5-9 year requirement with only {yoe} years of experience.")
    elif yoe > 12:
        penalty_reasons.append(f"At {yoe} years, experience level exceeds the target band; senior-rate expectations may not fit a founding-team role.")

    if penalty_reasons:
        reasoning += " ".join(penalty_reasons) + " "
    elif ideal_profile_points >= 3:
        reasoning += f"Strong all-round fit: {ideal_profile_points}/5 ideal-profile signals aligned (YOE, product-company background, core skills, location/relocation, scale signal). "
    else:
        reasoning += f"Strong fit with {yoe} years of experience. "

    # Explain explicit skills
    if core_matches >= 2:
        reasoning += "Verified explicit core AI/Backend skills. "

    # Explain logistics
    if notice_period <= 30 and any(loc in location for loc in preferred_locations):
        reasoning += "Ideal logistics (sub-30d notice & preferred location). "
    elif notice_period <= 30 and any(loc in location for loc in welcome_locations):
        reasoning += "Good logistics (sub-30d notice, welcomed though not preferred location). "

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

# --- 4. Sort and Format Exactly to Submission Spec ---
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

print("\nSaved 100 ranked candidates to Dataset/Zero_flux.csv")