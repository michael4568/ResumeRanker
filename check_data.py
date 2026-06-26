import json

data = json.load(open(r'outputs/top_100_summary.json', 'r', encoding='utf-8'))
for d in data[:5]:
    print(f"ID: {d['candidate_id']}")
    print(f"  Name: {d['anonymized_name']}")
    print(f"  Title: {d['headline']}")  
    print(f"  Company: {d['current_company']}")
    print(f"  YOE: {d['years_of_experience']}")
    print(f"  Skills: {d['top_skills'][:6]}")
    print(f"  GitHub: {d.get('github_activity_score', 'N/A')}")
    print()
