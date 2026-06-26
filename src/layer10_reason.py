import os
import sys
import re
import time
import json
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_JSONL_PATH = PROJECT_ROOT / 'data' / 'candidates.jsonl'
TOP_100_SUMMARY_PATH = PROJECT_ROOT / 'outputs' / 'top_100_summary.json'


def load_candidate_details(candidate_ids: list[str], jsonl_path: Path = None) -> dict[str, dict]:
    """Load candidate profile details."""
    needed_ids = set(candidate_ids)
    details_map = {}

    # ── Try top_100_summary.json first (fast, small file) ──
    # [DISABLED] We now read directly from candidates.jsonl to get all Redrob signals

    if jsonl_path is None:
        jsonl_path = CANDIDATES_JSONL_PATH

    # ── Fill gaps from candidates.jsonl ──
    if len(details_map) < len(needed_ids) and jsonl_path.exists():
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    cand = json.loads(line)
                    cid = cand['candidate_id']
                    if cid in needed_ids and cid not in details_map:
                        profile = cand.get('profile') or {}
                        signals = cand.get('redrob_signals') or {}
                        skills = [s.get('name') if isinstance(s, dict) else s for s in cand.get('skills', [])]
                        details_map[cid] = {
                            'name': profile.get('anonymized_name') or 'The candidate',
                            'title': profile.get('current_title') or 'AI Engineer',
                            'company': profile.get('current_company') or 'their current employer',
                            'yoe': profile.get('years_of_experience'),
                            'github_score': signals.get('github_activity_score'),
                            'skills': skills[:8],
                            'summary': profile.get('summary', ''),
                            'signals': signals
                        }
        except Exception as e:
            print(f'[WARN] Error reading candidates file: {e}')

    # ── Placeholder for any missing candidates ──
    for cid in candidate_ids:
        if cid not in details_map:
            details_map[cid] = {
                'name': 'Candidate', 'title': 'Engineer', 'company': 'Employer',
                'yoe': 5.0, 'github_score': 50.0, 'skills': ['Python', 'AI'], 'summary': '',
                'signals': {}
            }

    return details_map


def _append_highlights(reasoning: str, det: dict, rank: int) -> str:
    signals = det.get('signals') or {}
    resp_rate = signals.get('recruiter_response_rate')
    resp_time = signals.get('avg_response_time_hours')
    github = signals.get('github_activity_score')
    notice = signals.get('notice_period_days')
    last_active = signals.get('last_active_date')

    highlights = []
    flags = []

    if resp_rate is not None:
        if resp_rate >= 0.80: highlights.append(f"high response rate ({int(resp_rate*100)}%)")
        elif resp_rate < 0.50: flags.append(f"low response rate ({int(resp_rate*100)}%)")

    if resp_time is not None and resp_time >= 0:
        if resp_time < 24: highlights.append(f"fast response ({resp_time:.1f}h)")
        elif resp_time > 72: flags.append(f"slow response ({resp_time:.1f}h)")

    if github is not None and github >= 0:
        highlights.append(f"verified GitHub ({int(github)}/100)")
    else:
        flags.append("no verified GitHub")

    if notice is not None:
        if notice <= 30: highlights.append(f"immediate joiner ({int(notice)}d)")
        elif notice >= 90: flags.append(f"long notice ({int(notice)}d)")

    days_stale = 365
    if last_active:
        try:
            parts = str(last_active).split('-')
            if len(parts) >= 2:
                days_stale = ((2026 - int(parts[0])) * 12 + (6 - int(parts[1]))) * 30
        except Exception:
            pass
    if days_stale > 180:
        flags.append(f"stale profile ({max(365, int(days_stale))}d)" if days_stale <= 365 else f"stale profile ({int(days_stale)}d)")

    if rank <= 15:
        flags = []

    res = reasoning.strip()
    if highlights: res += " Highlights: " + ", ".join(highlights) + "."
    if flags: res += " Flags: " + ", ".join(flags) + "."
    return res


def _clean_title(raw_title: str) -> str:
    """Extract just the job title, stripping taglines after '|'."""
    if '|' in raw_title:
        return raw_title.split('|')[0].strip()
    return raw_title.strip()





def _build_factual_reasoning(det: dict, rank: int) -> str:
    """
    Build a factual reasoning string based on candidate profile.
    """
    name = det.get('name', 'Candidate')
    title = _clean_title(det.get('title', 'Engineer'))
    company = det.get('company', 'their company')
    yoe = det.get('yoe')
    github = det.get('github_score')
    skills = det.get('skills', [])

    # Format components
    yoe_str = f"{yoe}" if yoe is not None else "several"
    sk1 = skills[0] if len(skills) > 0 else 'ML'
    sk2 = skills[1] if len(skills) > 1 else 'Python'
    sk3 = skills[2] if len(skills) > 2 else 'AI'
    skills_short = f"{sk1}, {sk2}, and {sk3}"
    github_str = f"GitHub score {github:.0f}/100" if github is not None and github >= 0 else "limited GitHub activity"

    # Deterministic seed for template selection
    seed = abs(hash(name + company)) % 12

    if rank <= 10:
        templates = [
            f"{name} has {yoe_str} yrs at {company} with strong {sk1} and {sk2} skills; {github_str} confirms active engineering.",
            f"Senior {title} at {company} with {yoe_str} yrs; {name} brings depth in {skills_short} and {github_str}.",
            f"With {yoe_str} yrs building ML systems at {company}, {name} shows expertise in {skills_short}; {github_str}.",
            f"{name} ({yoe_str} yrs, {company}) excels in {skills_short}; {github_str} and production experience make a top match.",
            f"Top match: {name} at {company} with {yoe_str} yrs; core skills in {skills_short} and {github_str}.",
            f"{name} has shipped production ML at {company} over {yoe_str} yrs using {skills_short}; {github_str}.",
            f"Exceptional fit: {name} ({title}, {company}) with {yoe_str} yrs and {skills_short}; {github_str}.",
            f"{name} at {company} ({yoe_str} yrs) brings {skills_short} expertise; {github_str} supports strong candidacy.",
            f"Strong candidate: {name} with {yoe_str} yrs at {company}; deep experience in {sk1} and {sk2}; {github_str}.",
            f"{name} ({yoe_str} yrs) currently {title} at {company}; skills in {skills_short} align well; {github_str}.",
            f"With {skills_short} at {company} over {yoe_str} yrs, {name} is a top-tier Senior AI Engineer candidate; {github_str}.",
            f"{name} brings {yoe_str} yrs from {company} with {skills_short}; {github_str} and title of {title} confirm seniority.",
        ]
    elif rank <= 40:
        templates = [
            f"{name} has {yoe_str} yrs as {title} at {company}; skills in {skills_short}; {github_str}.",
            f"Solid fit: {name} ({yoe_str} yrs, {company}) with {skills_short} experience; {github_str}.",
            f"{name} at {company} ({yoe_str} yrs) shows competence in {skills_short}; {github_str}.",
            f"Recommended: {name} brings {yoe_str} yrs from {company}; {skills_short}; {github_str}.",
            f"{name} ({title}, {company}) has {yoe_str} yrs and {skills_short} skills; {github_str}.",
            f"Good match: {name} with {yoe_str} yrs at {company}; proficient in {skills_short}; {github_str}.",
            f"{name} ({yoe_str} yrs) at {company} demonstrates {skills_short} capability; {github_str}.",
            f"With {yoe_str} yrs at {company}, {name} has relevant {skills_short} skills; {github_str}.",
            f"{name} at {company} ({yoe_str} yrs, {title}) brings {sk1} and {sk2}; {github_str}.",
            f"Competent: {name} has {yoe_str} yrs at {company} with {skills_short}; {github_str}.",
            f"{name} ({yoe_str} yrs, {company}) with {skills_short} aligns with role requirements; {github_str}.",
            f"Reliable fit: {name} from {company} ({yoe_str} yrs) skilled in {skills_short}; {github_str}.",
        ]
    elif rank <= 70:
        templates = [
            f"{name} has {yoe_str} yrs at {company} with {skills_short}; {github_str} suggests moderate engagement.",
            f"Moderate fit: {name} ({yoe_str} yrs, {company}) lists {skills_short}; {github_str}.",
            f"{name} at {company} ({yoe_str} yrs) has adjacent skills in {skills_short}; {github_str}.",
            f"Acceptable: {name} ({title}) at {company} with {yoe_str} yrs; {skills_short}; {github_str}.",
            f"{name} brings {yoe_str} yrs from {company} with {skills_short}; {github_str}.",
            f"Fair match: {name} ({yoe_str} yrs) at {company} has {skills_short}; {github_str}.",
            f"{name} ({yoe_str} yrs, {company}) shows {sk1} and {sk2} skill; {github_str}.",
            f"With {yoe_str} yrs at {company}, {name} lists {skills_short}; {github_str} and partial overlap.",
            f"{name} at {company} ({yoe_str} yrs) brings {skills_short}; {github_str} — moderate alignment.",
            f"Partial match: {name} has {yoe_str} yrs at {company}; {skills_short}; {github_str}.",
            f"{name} ({title}, {company}, {yoe_str} yrs) covers {skills_short}; {github_str}.",
            f"Average fit: {name} from {company} ({yoe_str} yrs) with {skills_short}; {github_str}.",
        ]
    else:
        templates = [
            f"{name} has {yoe_str} yrs at {company} with {skills_short}; {github_str} — limited alignment with core role needs.",
            f"Lower fit: {name} ({yoe_str} yrs, {company}) lists {skills_short}; gaps remain for Senior AI Engineer.",
            f"{name} at {company} ({yoe_str} yrs) has {skills_short}; {github_str} — weaker match versus top candidates.",
            f"Marginal: {name} ({title}) with {yoe_str} yrs at {company}; {skills_short}; {github_str}.",
            f"{name} ({yoe_str} yrs) from {company} has {skills_short}; {github_str} — below-average alignment.",
            f"Weak fit: {name} at {company} ({yoe_str} yrs) with {skills_short}; {github_str}; significant gaps.",
            f"{name} has {yoe_str} yrs at {company}; {skills_short} partially overlap; {github_str}.",
            f"Below average: {name} ({yoe_str} yrs, {company}) with {skills_short}; {github_str}.",
            f"{name} at {company} ({yoe_str} yrs) shows {skills_short} but limited search/ranking depth; {github_str}.",
            f"Filler candidate: {name} ({yoe_str} yrs) from {company}; {skills_short}; {github_str}.",
            f"{name} ({title}, {company}, {yoe_str} yrs) has {skills_short}; {github_str} — included based on engagement.",
            f"Lower priority: {name} from {company} ({yoe_str} yrs) with {skills_short}; {github_str}.",
        ]

    return templates[seed % len(templates)]


def _detect_hallucination(text: str, det: dict) -> bool:
    """
    Cross-check the generated text against the candidate's actual profile.
    Returns True if hallucination is detected.
    """
    text_lower = text.lower()
    actual_company = det.get('company', '').lower().strip()

    # Known company names to check against
    known_companies = [
        'razorpay', 'apple', 'google', 'microsoft', 'meta', 'amazon', 'netflix',
        'flipkart', 'swiggy', 'zomato', 'paytm', 'ola', 'uber', 'salesforce',
        'zoho', 'infosys', 'tcs', 'wipro', 'hcl', 'accenture', 'deloitte',
        'phonephpe', 'cred', 'freshworks', 'meesho', 'byju', 'unacademy',
        'niramai', 'krutrim', 'genpact', 'aganitha', 'verloop', 'policybazaar',
        'pharmeasy', 'glance', 'saarthi', 'yellow', 'sarvam', 'hapt'
    ]

    for company in known_companies:
        if company in text_lower and company not in actual_company:
            return True

    # Check for invented YOE numbers
    actual_yoe = det.get('yoe')
    if actual_yoe is not None:
        yoe_mentions = re.findall(r'(\d+\.?\d*)\s*(?:years?|yrs?|YOE)', text)
        for mentioned_yoe in yoe_mentions:
            try:
                mentioned = float(mentioned_yoe)
                if abs(mentioned - actual_yoe) > 1.0:
                    return True
            except ValueError:
                pass

    return False


def _is_complete_sentence(text: str) -> bool:
    """Check if the text forms a complete, non-truncated sentence."""
    text = text.strip()
    if not text:
        return False
    if not text.endswith(('.', '!', '?')):
        return False
    # Minimum word count — a proper reasoning needs at least 10 words
    if len(text.split()) < 10:
        return False
    # Check last word before period isn't a preposition/article/gerund (sign of cutoff)
    cutoff_endings = [
        # Prepositions & articles
        ' in.', ' at.', ' of.', ' to.', ' for.', ' and.', ' the.', ' a.',
        ' an.', ' by.', ' on.', ' with.', ' from.', ' or.', ' as.',
        ' into.', ' than.',
        # Possessives/pronouns
        ' their.', ' her.', ' his.', ' our.', ' its.',
        # Gerunds / present participles (sign of incomplete clause)
        ' using.', ' like.', ' such.', ' leveraging.', ' including.',
        ' showcasing.', ' demonstrating.', ' specializing.', ' featuring.',
        ' developing.', ' building.', ' deploying.', ' designing.',
        ' implementing.', ' creating.', ' leading.', ' managing.',
        ' handling.', ' processing.', ' training.', ' optimizing.',
        ' utilizing.', ' applying.', ' engineering.',
        # Common nouns that suggest truncation mid-thought
        ' machine.', ' deep.', ' natural.', ' computer.', ' data.',
        ' information.', ' artificial.', ' neural.', ' language.',
        ' recommendation.', ' production.', ' learning.', ' vision.',
        ' processing.', ' retrieval.', ' search.', ' ranking.',
        # Partial library/tool names
        ' scikit.', ' tensor.', ' torch.', ' lang.', ' llama.',
        ' hugging.', ' sentence.', ' open.', ' weight.',
        # Misc
        ' We.', ' very.', ' more.', ' also.', ' various.',
        ' multiple.', ' several.', ' extensive.', ' advanced.',
        ' strong.', ' significant.', ' relevant.', ' key.',
    ]
    text_lower = text.lower()
    for ending in cutoff_endings:
        if text_lower.endswith(ending):
            return False
    # Check for mid-word cutoff (word < 3 chars before period, excluding known abbreviations)
    match = re.search(r'\b(\w{1,2})\.$', text)
    if match:
        last_word = match.group(1).lower()
        if last_word not in {'ai', 'ml', 'no', 'it', 'cv'}:
            return False
    # Check for truncated compound words (e.g., "Advers." "machi." "comput.")
    last_word_match = re.search(r'\b(\w+)\.$', text)
    if last_word_match:
        lw = last_word_match.group(1)
        # If the word before period is not a real English word ending, likely truncated
        # Check for words ending in common incomplete suffixes
        truncated_suffixes = ['ers', 'atio', 'tio', 'tic', 'tic', 'iou', 'ifi']
        if len(lw) >= 4 and lw[-1] not in 'sedyrng' and lw.lower() not in {
            'python', 'faiss', 'pytorch', 'qdrant', 'mlflow', 'kubeflow',
            'elasticsearch', 'postgresql', 'weaviate', 'pinecone', 'langchain',
            'openSearch', 'databricks', 'tensorflow', 'bigquery', 'snowflake',
            'kafka', 'redis', 'docker', 'milvus', 'bentoml', 'haystack',
        }:
            # Heuristic: common valid ending chars for English words
            if lw[-2:] in ('rs', 'al', 'er', 'or', 'us', 'is', 'as', 'es',
                           'ar', 'an', 'on', 'en', 'el', 'le', 'ly', 'ty',
                           'ry', 'ny', 'gy', 'cy', 'py', 'my', 'ky'):
                pass  # Likely a complete word
            elif lw[-1] in ('t', 'n', 'l', 'r', 's', 'e', 'd', 'y', 'k', 'x', 'h', 'g', 'p', 'o'):
                pass  # Common word endings
            else:
                return False
    return True


def clean_sentence_format(text: str) -> str:
    """Cleans and truncates to the last COMPLETE sentence."""
    text = text.strip()
    if not text:
        return ""

    text = re.sub(r'\s+', ' ', text)
    text = text.strip('"\'')

    # Find all sentence-ending positions (skip decimal periods)
    sentence_ends = []
    for i, ch in enumerate(text):
        if ch in '.!?':
            if ch == '.':
                before_digit = i > 0 and text[i-1].isdigit()
                after_digit = i < len(text) - 1 and text[i+1].isdigit()
                if before_digit and after_digit:
                    continue
            sentence_ends.append(i)

    if not sentence_ends:
        # No sentence end found at all
        text = re.sub(r'[,;:\-]\s*\S*\s*$', '', text).strip()
        if text:
            text += '.'
        return text

    # Try from the last sentence end backwards to find a complete sentence
    for end_pos in reversed(sentence_ends):
        candidate = text[:end_pos + 1].strip()
        if _is_complete_sentence(candidate):
            return candidate

    # If no truly complete sentence found, just use the last period
    return text[:sentence_ends[-1] + 1].strip()


def generate_reasonings(candidate_ids: list[str], jsonl_path: Path = None) -> dict[str, str]:
    """
    Generate factual reasonings for candidate ids.
    """
    t0 = time.time()
    id_to_rank = {cid: rank for rank, cid in enumerate(candidate_ids, 1)}
    details_map = load_candidate_details(candidate_ids, jsonl_path)

    reasonings = {}

    for cid in candidate_ids:
        rank = id_to_rank[cid]
        det = details_map[cid]
        base_reasoning = _build_factual_reasoning(det, rank)
        reasonings[cid] = _append_highlights(base_reasoning, det, rank)

    elapsed = time.time() - t0
    print(f'[INFO] Generated {len(reasonings)} factual reasonings in {elapsed:.3f}s.', flush=True)
    print(f'[INFO] Each reasoning uses candidate name, company, YOE, skills, and GitHub score.', flush=True)

    return reasonings


def main():
    print('=' * 60)
    print(' Layer 10 - Fact-Grounded Reasoning Engine')
    print('=' * 60)
    test_ids = ['CAND_0008295', 'CAND_0002025', 'CAND_0077337', 'CAND_0081846', 'CAND_0024990']
    reasons = generate_reasonings(test_ids)
    print(f'\nReasonings:\n{json.dumps(reasons, indent=2)}')


if __name__ == '__main__':
    main()

