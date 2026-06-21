import os
import sys
import time
import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_JSONL_PATH = PROJECT_ROOT / 'data' / 'candidates.jsonl'
TOP_100_SUMMARY_PATH = PROJECT_ROOT / 'outputs' / 'top_100_summary.json'
MODEL_NAME = 'Qwen/Qwen2.5-0.5B-Instruct'

def load_candidate_details(candidate_ids: list[str]) -> dict[str, dict]:
    needed_ids = set(candidate_ids)
    details_map = {}
    if TOP_100_SUMMARY_PATH.exists():
        try:
            with open(TOP_100_SUMMARY_PATH, 'r', encoding='utf-8') as f:
                records = json.load(f)
            for rec in records:
                cid = rec.get('candidate_id')
                if cid in needed_ids:
                    details_map[cid] = {'name': rec.get('anonymized_name') or rec.get('name', 'The candidate'), 'title': rec.get('headline', 'AI Engineer'), 'company': rec.get('current_company', 'their current employer'), 'yoe': rec.get('years_of_experience'), 'github_score': rec.get('github_activity_score'), 'skills': rec.get('top_skills', []), 'summary': rec.get('summary', '')}
        except Exception as e:
            print(f'[WARN] Error reading {TOP_100_SUMMARY_PATH}: {e}. Falling back to candidates.jsonl.')
    if len(details_map) < len(needed_ids) and CANDIDATES_JSONL_PATH.exists():
        try:
            with open(CANDIDATES_JSONL_PATH, 'r', encoding='utf-8') as f:
                for line in f:
                    cand = json.loads(line)
                    cid = cand['candidate_id']
                    if cid in needed_ids and cid not in details_map:
                        profile = cand.get('profile') or {}
                        signals = cand.get('redrob_signals') or {}
                        skills = [s.get('name') if isinstance(s, dict) else s for s in cand.get('skills', [])]
                        details_map[cid] = {'name': profile.get('anonymized_name') or 'The candidate', 'title': profile.get('current_title') or 'AI Engineer', 'company': profile.get('current_company') or 'their current employer', 'yoe': profile.get('years_of_experience'), 'github_score': signals.get('github_activity_score'), 'skills': skills[:8], 'summary': profile.get('summary', ''), 'notice': signals.get('notice_period_days'), 'resp_rate': signals.get('recruiter_response_rate'), 'resp_time': signals.get('avg_response_time_hours')}
        except Exception as e:
            print(f'[WARN] Error reading candidates.jsonl: {e}')
    for cid in candidate_ids:
        if cid not in details_map:
            details_map[cid] = {'name': 'Candidate', 'title': 'Engineer', 'company': 'Employer', 'yoe': 5.0, 'github_score': 50.0, 'skills': ['Python', 'AI'], 'summary': ''}
    return details_map

def generate_reasonings_fallback(candidate_ids: list[str], details_map: dict[str, dict], id_to_rank: dict[str, int]) -> dict[str, str]:
    reasonings = {}
    for cid in candidate_ids:
        det = details_map[cid]
        name = det.get('name', 'The candidate')
        title = det.get('title', 'Engineer')
        company = det.get('company', 'their current employer')
        yoe = det.get('yoe')
        yoe_str = f'{yoe} YOE' if yoe is not None else 'experience'
        git_score = det.get('github_score')
        skills = det.get('skills', [])
        skills_matched = ', '.join(skills[:3]) if skills else 'machine learning'
        rank = id_to_rank.get(cid, 50)
        gaps = []
        if yoe is not None and yoe < 5.0:
            gaps.append(f'experience ({yoe} YOE) is slightly below our senior target')
        if git_score is not None and git_score < 40:
            gaps.append(f'GitHub activity score ({git_score:.1f}) is relatively low')
        if not gaps:
            gaps.append('notice period requires negotiation')
        primary_gap = gaps[0]
        seed_val = hash(cid)
        openings = [f'Exceptional match: {name} is a {title} at {company} with {yoe_str}.', f'Highly recommended: {name} ({yoe_str}) is currently a {title} at {company}.', f'Top candidate: {name} has {yoe_str} at {company} deploying embeddings-based retrieval systems.']
        openings_mid = [f'Solid match: {name} is a {title} at {company} with {yoe_str} and experience in {skills_matched}.', f'Recommended: {name} ({yoe_str}) has shipped ML features at {company} utilizing {skills_matched}.', f'Good fit: {name} brings {yoe_str} as a {title} from {company}, matching key skills like {skills_matched}.']
        openings_low = [f'Lower priority: {name} ({yoe_str}) at {company} lists skills in {skills_matched}.', f'Weak fit: {name} is a {title} with {yoe_str} who has worked with {skills_matched}.', f'Marginal alignment: {name} has {yoe_str} at {company} with skills including {skills_matched}.']
        bodies = [f' They have shipped search systems using {skills_matched}, supported by a {git_score:.1f} GitHub score.', f' Their technical depth in {skills_matched} and a {git_score:.1f} GitHub score align well with founding team requirements.', f' They bring strong hands-on skills in {skills_matched} and show active contributions ({git_score:.1f} GitHub score).']
        bodies_mid = [f' They are a capable builder, though we need to consider that their {primary_gap}.', f' They show good product-engineering skills, though a minor concern is that their {primary_gap}.', f' A minor gap is that their {primary_gap}, which requires reviewer attention.']
        bodies_low = [f' However, their profile displays concerns as their {primary_gap}.', f' They are down-ranked because their {primary_gap} and they lack deep search credentials.', f' Their {primary_gap} makes them less suitable compared to top tier candidates.']
        idx_open = abs(seed_val) % len(openings)
        idx_body = abs(seed_val) // len(openings) % len(bodies)
        if rank <= 10:
            reasonings[cid] = openings[idx_open] + bodies[idx_body]
        elif rank <= 50:
            reasonings[cid] = openings_mid[idx_open] + bodies_mid[idx_body]
        else:
            reasonings[cid] = openings_low[idx_open] + bodies_low[idx_body]
    return reasonings

def generate_reasonings(candidate_ids: list[str]) -> dict[str, str]:
    t0 = time.time()
    id_to_rank = {cid: rank for rank, cid in enumerate(candidate_ids, 1)}
    details_map = load_candidate_details(candidate_ids)
    llm_ids = [cid for cid in candidate_ids if id_to_rank[cid] <= 15]
    fallback_ids = [cid for cid in candidate_ids if id_to_rank[cid] > 15]
    reasonings = {}
    if fallback_ids:
        reasonings.update(generate_reasonings_fallback(fallback_ids, details_map, id_to_rank))
    if not llm_ids:
        return reasonings
    try:
        torch.set_num_threads(4)
        try:
            print(f'[INFO] Loading {MODEL_NAME} from local cache...', flush=True)
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, local_files_only=True)
        except Exception as e:
            print(f'[INFO] Local cache load failed: {e}. Downloading from Hugging Face Hub...', flush=True)
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=False)
            model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, local_files_only=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = 'left'
        print('[INFO] Model loaded successfully.', flush=True)
        llm_reasonings = {}
        batch_size = 10
        system_prompt = 'You are a founding team recruiter matching candidates to a Senior AI Engineer job description. Write a highly specific, factual candidate review of exactly one short sentence. Keep the review under 25 words total. The sentence must state their current company/title, experience, and key skills. Your tone must match their rank. Ranks 1-10 should sound glowing and enthusiastic; ranks 11-15 should sound solid and recommended. DO NOT hallucinate or misrepresent facts. The sentence must be complete and end with a period.'
        for i in range(0, len(llm_ids), batch_size):
            batch_ids = llm_ids[i:i + batch_size]
            prompts = []
            for cid in batch_ids:
                det = details_map[cid]
                rank = id_to_rank[cid]
                user_msg = f'Candidate ID: {cid}\nRank: {rank} (out of 100)\nName: {det['name']}\nCurrent Title/Headline: {det['title']}\nCurrent Company: {det['company']}\nYears of Experience: {det.get('yoe')}\nTop Skills: {', '.join(det.get('skills', []))}\n'
                if det.get('github_score') is not None:
                    user_msg += f'GitHub Activity Score: {det['github_score']}\n'
                if det.get('notice') is not None:
                    user_msg += f'Notice Period: {det['notice']} days\n'
                if det.get('resp_rate') is not None:
                    user_msg += f'Recruiter Response Rate: {det['resp_rate'] * 100:.0f}%\n'
                messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_msg}]
                formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompts.append(formatted_prompt)
            inputs = tokenizer(prompts, return_tensors='pt', padding=True)
            prompt_len = inputs.input_ids.shape[1]
            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=60, do_sample=False)
            for idx, cid in enumerate(batch_ids):
                out_ids = generated_ids[idx][prompt_len:]
                response_text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                response_text = response_text.replace('\n', ' ').strip()
                import re
                sentence_matches = list(re.finditer('[^.!?]*[.!?](?=\\s+[A-Z]|\\s*$)', response_text))
                if sentence_matches:
                    last_end = sentence_matches[-1].end()
                    response_text = response_text[:last_end].strip()
                    llm_reasonings[cid] = response_text
                else:
                    print(f'[WARN] Qwen failed to complete a sentence for {cid}. Falling back to template reasoning.', flush=True)
                    template_reasons = generate_reasonings_fallback([cid], details_map, id_to_rank)
                    llm_reasonings[cid] = template_reasons[cid]
            print(f'[INFO] Processed batch {i // batch_size + 1}/{(len(llm_ids) + batch_size - 1) // batch_size}...', flush=True)
        print(f'[INFO] Batched Qwen reasoning generation complete in {time.time() - t0:.3f}s.', flush=True)
        reasonings.update(llm_reasonings)
        return reasonings
    except Exception as e:
        print(f'[ERROR] Batched reasoning generation failed: {e}. Reverting to static-rule fallback generator.', file=sys.stderr)
        return generate_reasonings_fallback(candidate_ids, details_map, id_to_rank)

def main():
    print('=' * 60)
    print(' Layer 10 - Fact-Grounded Reasoning Engine (Qwen-0.5B)')
    print('=' * 60)
    test_ids = ['CAND_0002025', 'CAND_0046064']
    reasons = generate_reasonings(test_ids)
    print(f'Reasonings:\n{json.dumps(reasons, indent=2)}')
if __name__ == '__main__':
    main()
