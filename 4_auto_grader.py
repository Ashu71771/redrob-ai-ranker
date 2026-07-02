import pandas as pd

def evaluate_submission(csv_path):
    print(f"--- Running Local Auto-Grader on {csv_path} ---\n")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Failed to read CSV: {e}")
        return

    reasonings = df['reasoning'].tolist()
    scores = df['score'].tolist()

    # Metrics to track
    avg_final_score = sum(scores) / len(scores)
    
    # Keyword hunters (Positive Signals)
    ideal_logistics_count = sum(1 for r in reasonings if "Ideal logistics" in r)
    good_logistics_count = sum(1 for r in reasonings if "Good logistics" in r)
    core_skills_count = sum(1 for r in reasonings if "Verified explicit core" in r)
    
    # Penalty checks (Negative Signals - Lower is better)
    consulting_count = sum(1 for r in reasonings if "Pure consulting" in r)
    research_count = sum(1 for r in reasonings if "Pure research" in r)
    hopper_count = sum(1 for r in reasonings if "Job hopping concern" in r)
    trap_count = sum(1 for r in reasonings if "suggests keyword-stuffing" in r)
    
    # We catch both the "Disqualified" and "Heavily penalized" honeypot variants here
    honeypot_count = sum(1 for r in reasonings if "impossible" in r.lower()) 
    behavioral_concern = sum(1 for r in reasonings if "Behavioral signals are concerning" in r)

    # --- CALCULATE ESTIMATED HACKATHON SCORE (Out of 100) ---
    # Start with a base score based on your raw match average
    grade = min(avg_final_score, 100)
    
    # Add bonuses for hitting business objectives (Max +25 points)
    grade += (ideal_logistics_count * 0.20) 
    grade += (good_logistics_count * 0.10) 
    grade += (core_skills_count * 0.10)
    
    # Subtract massive penalties for falling into traps
    grade -= (consulting_count * 2)
    grade -= (research_count * 2)
    grade -= (hopper_count * 1)
    grade -= (trap_count * 5)
    grade -= (honeypot_count * 20) # Honeypots completely destroy your score
    grade -= (behavioral_concern * 0.5)

    # Clamp grade between 0 and 100
    grade = max(0, min(100, grade))

    print(f"🏆 ESTIMATED HACKATHON GRADE: {grade:.2f} / 100\n")
    
    print("📊 Portfolio Breakdown (Top 100 Candidates):")
    print(f"✅ Ideal Logistics (Preferred Location + Quick Join): {ideal_logistics_count}")
    print(f"✅ Good Logistics (Welcome Location + Quick Join): {good_logistics_count}")
    print(f"✅ Explicit verified AI/Backend skills: {core_skills_count}")
    print(f"❌ Keyword Stuffers / Title Traps (Should be 0): {trap_count}")
    print(f"❌ Honeypots included (Should be 0): {honeypot_count}")
    print(f"⚠️ High-risk job hoppers included: {hopper_count}")
    print(f"⚠️ Poor behavioral signals included: {behavioral_concern}")
    print(f"⚠️ Pure consulting backgrounds included: {consulting_count}")
    print(f"⚠️ Pure research backgrounds included: {research_count}")

# Ensure this points to the exact path of your final CSV
evaluate_submission("Dataset/Zero_flux.csv")