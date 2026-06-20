import json
from pathlib import Path

def main():
    sample_path = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack/data/sample_candidates.json")
    with open(sample_path, "r", encoding="utf-8") as f:
        candidates = json.load(f)
        
    all_skills = set()
    for cand in candidates:
        for s in cand.get("skills", []):
            if isinstance(s, dict):
                all_skills.add(s.get("name"))
            else:
                all_skills.add(str(s))
                
    print("Unique skills in sample candidates:")
    for skill in sorted(all_skills):
        print(f" - {skill}")

if __name__ == "__main__":
    main()
