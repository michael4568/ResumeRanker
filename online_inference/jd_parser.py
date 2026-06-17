import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Any, Tuple

WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


# ----------------------------
# Text cleanup
# ----------------------------

def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize(text: str) -> str:
    text = clean_text(text).lower()
    text = text.replace("…", "")
    text = text.replace("..", "")
    text = text.replace("—", " ")
    text = text.replace("–", " ")
    text = text.replace('"', "")
    text = text.replace("'", "")
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ----------------------------
# DOCX paragraph extraction
# ----------------------------

def extract_docx_paragraphs(docx_path: str) -> List[str]:
    with zipfile.ZipFile(docx_path) as z:
        xml = z.read("word/document.xml")

    root = ET.fromstring(xml)
    paragraphs = []

    for p in root.iter(f"{WORD_NS}p"):
        parts = []
        for node in p.iter(f"{WORD_NS}t"):
            if node.text:
                parts.append(node.text)
        para = clean_text("".join(parts))
        if para:
            paragraphs.append(para)

    return paragraphs


# ----------------------------
# Section detection
# ----------------------------

SECTION_RULES: List[Tuple[str, List[str]]] = [
    ("overview", [
        "lets be honest about this role",
        "what youd actually be doing",
        "we need someone who is simultaneously comfortable",
        "deep technical depth in modern ml systems",
        "scrappy productengineering attitude",
    ]),
    ("first_90_days", [
        "in practical terms your first 90 days will probably look like",
        "weeks 1-3",
        "weeks 4-8",
        "weeks 9-12",
    ]),
    ("experience_band", [
        "what we mean by 5-9 years",
        "5-9 years",
    ]),
    ("must_have", [
        "things you absolutely need",
        "production experience with embeddingsbased retrieval systems",
        "strong python",
        "hands-on experience designing evaluation frameworks",
    ]),
    ("nice_to_have", [
        "things wed like you to have but wont reject you for",
        "llm finetuning experience",
        "experience with learningtorank models",
        "prior exposure to hr-tech",
    ]),
    ("disqualifiers", [
        "things we explicitly do not want",
        "titlechasers",
        "framework enthusiasts",
        "people who have only worked at consulting firms",
        "people whose primary expertise is computer vision",
        "closedsource proprietary systems",
    ]),
    ("location_logistics", [
        "on location comp and logistics",
        "notice period",
        "location",
    ]),
    ("culture", [
        "the vibe check",
        "async-first",
        "we disagree openly and decide quickly",
        "move fast and break things",
    ]),
    ("ideal_candidate", [
        "how to read between the lines",
        "the ideal candidate were imagining is roughly",
    ]),
    ("final_note", [
        "final note for the participants of the redrob hackathon",
        "the right answer to this jd is not",
        "your ranking system should also weigh behavioral signals",
    ]),
]


def detect_section(paragraph: str, current_section: str) -> str:
    p = normalize(paragraph)

    # Strong heading-style matches
    for section_name, triggers in SECTION_RULES:
        for trig in triggers:
            if trig in p:
                return section_name

    # If the paragraph is a short standalone heading-like line, keep current
    # otherwise, do not switch.
    return current_section


def is_heading_like(paragraph: str) -> bool:
    p = normalize(paragraph)
    if len(p.split()) <= 10 and not p.endswith("."):
        return True
    return False


# ----------------------------
# Metadata extraction
# ----------------------------

def extract_role_and_company(paragraphs: List[str]) -> Dict[str, str]:
    joined = " ".join(paragraphs[:10])
    role = ""
    company = ""

    m = re.search(r"job description:\s*(.+?)\s*—", joined, re.I)
    if m:
        role = clean_text(m.group(1))

    if re.search(r"\bRedrob AI\b", joined, re.I):
        company = "Redrob AI"

    if not role and re.search(r"\bSenior AI Engineer\b", joined, re.I):
        role = "Senior AI Engineer"

    return {"role": role, "company": company}


def parse_experience_range(text: str) -> Dict[str, Any]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*years", text, re.I)
    if not m:
        return {}

    return {
        "min_years": float(m.group(1)),
        "max_years": float(m.group(2)),
        "soft_range": True,
    }


# ----------------------------
# Structured field extraction
# ----------------------------

def extract_structured_fields(sections: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    fields = {
        "required_skills": [],
        "preferred_skills": [],
        "disqualifiers": [],
        "culture_signals": [],
        "behavioral_preferences": [],
    }

    must_have = sections.get("must_have", {}).get("text", "")
    nice_to_have = sections.get("nice_to_have", {}).get("text", "")
    disqual = sections.get("disqualifiers", {}).get("text", "")
    culture = sections.get("culture", {}).get("text", "") + "\n" + sections.get("ideal_candidate", {}).get("text", "")
    final_note = sections.get("final_note", {}).get("text", "") + "\n" + sections.get("location_logistics", {}).get("text", "")

    required_patterns = [
        "embeddings-based retrieval systems",
        "vector databases",
        "hybrid search",
        "strong python",
        "evaluation frameworks for ranking systems",
        "learning-to-rank",
    ]

    preferred_patterns = [
        "llm fine-tuning",
        "learning-to-rank models",
        "distributed systems",
        "large-scale inference optimization",
        "open-source contributions",
        "hr-tech",
        "recruiting tech",
        "marketplace products",
    ]

    disqual_patterns = [
        "pure research",
        "research-only roles",
        "langchain",
        "consulting firms",
        "computer vision",
        "speech",
        "robotics",
        "closed-source proprietary systems",
        "title-chasers",
        "framework enthusiasts",
    ]

    culture_patterns = [
        "async-first",
        "write a lot",
        "disagree openly and decide quickly",
        "move fast and break things",
        "stable, mature codebase",
        "tilt slightly toward shipper",
    ]

    behavior_patterns = [
        "notice period",
        "recruiter response rate",
        "active on redrob platform",
        "platform activity",
    ]

    for pat in required_patterns:
        if re.search(re.escape(pat), must_have, re.I):
            fields["required_skills"].append(pat)

    for pat in preferred_patterns:
        if re.search(re.escape(pat), nice_to_have, re.I):
            fields["preferred_skills"].append(pat)

    for pat in disqual_patterns:
        if re.search(re.escape(pat), disqual, re.I):
            fields["disqualifiers"].append(pat)

    for pat in culture_patterns:
        if re.search(re.escape(pat), culture, re.I):
            fields["culture_signals"].append(pat)

    for pat in behavior_patterns:
        if re.search(re.escape(pat), final_note, re.I):
            fields["behavioral_preferences"].append(pat)

    # dedupe preserving order
    for key in fields:
        seen = set()
        new_list = []
        for item in fields[key]:
            if item not in seen:
                seen.add(item)
                new_list.append(item)
        fields[key] = new_list

    return fields


# ----------------------------
# Main parser
# ----------------------------

def parse_jd_docx(docx_path: str) -> Dict[str, Any]:
    paragraphs = extract_docx_paragraphs(docx_path)

    meta = extract_role_and_company(paragraphs)
    experience = parse_experience_range(" ".join(paragraphs))

    sections: Dict[str, List[str]] = {"preamble": []}
    current_section = "preamble"

    for para in paragraphs:
        new_section = detect_section(para, current_section)

        # If a line looks like a heading and clearly matches one of our known sections,
        # move to that section.
        if new_section != current_section:
            current_section = new_section
            sections.setdefault(current_section, [])

        sections[current_section].append(para)

    structured_sections: Dict[str, Dict[str, Any]] = {}
    for sec_name, paras in sections.items():
        text = "\n".join(clean_text(p) for p in paras if clean_text(p))
        structured_sections[sec_name] = {
            "paragraphs": paras,
            "text": text,
        }

    parsed = {
        "doc_type": "job_description",
        "source_file": Path(docx_path).name,
        "metadata": {
            **meta,
            **experience,
        },
        "role_summary": {
            "title": meta.get("role", ""),
            "company": meta.get("company", ""),
            "location": "Pune/Noida hybrid",
            "employment_type": "Full-time",
            "experience_range": experience,
        },
        "sections": structured_sections,
    }

    parsed["structured_fields"] = extract_structured_fields(structured_sections)
    return parsed


# ----------------------------
# Chunk builder
# ----------------------------

def build_embedding_chunks(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    chunks = []
    meta = parsed.get("metadata", {})

    for section_name, section_data in parsed["sections"].items():
        text = section_data["text"].strip()
        if not text:
            continue

        chunks.append({
            "chunk_id": f"{parsed['source_file']}::{section_name}",
            "doc_type": parsed["doc_type"],
            "section": section_name,
            "title": section_name.replace("_", " ").title(),
            "text": text,
            "metadata": {
                "role": meta.get("role", ""),
                "company": meta.get("company", ""),
                "min_years": meta.get("min_years"),
                "max_years": meta.get("max_years"),
                "soft_range": meta.get("soft_range", False),
            }
        })

    return chunks


# ----------------------------
# Saving outputs
# ----------------------------

def save_outputs(parsed: Dict[str, Any], chunks: List[Dict[str, Any]], out_dir: str) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    (out_path / "parsed_jd.json").write_text(
        json.dumps(parsed, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    (out_path / "embedding_chunks.json").write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    report = []
    report.append("PARSED JOB DESCRIPTION REPORT")
    report.append("=" * 60)
    report.append(f"Source file: {parsed['source_file']}")
    report.append(f"Title: {parsed['role_summary'].get('title', '')}")
    report.append(f"Company: {parsed['role_summary'].get('company', '')}")
    report.append(f"Location: {parsed['role_summary'].get('location', '')}")
    report.append(f"Employment Type: {parsed['role_summary'].get('employment_type', '')}")
    report.append(f"Experience Range: {parsed['role_summary'].get('experience_range', {})}")
    report.append("")
    report.append("STRUCTURED FIELDS")
    report.append("-" * 60)
    report.append(json.dumps(parsed.get("structured_fields", {}), indent=2, ensure_ascii=False))
    report.append("")
    report.append("SECTIONS")
    report.append("-" * 60)

    for name, sec in parsed["sections"].items():
        report.append(f"\n[{name}]")
        report.append(sec["text"] if sec["text"] else "(empty)")

    (out_path / "parsed_jd_report.txt").write_text("\n".join(report), encoding="utf-8")

    sections_dir = out_path / "sections"
    sections_dir.mkdir(exist_ok=True)
    for name, sec in parsed["sections"].items():
        (sections_dir / f"{name}.txt").write_text(sec["text"], encoding="utf-8")

    print("\nSAVED FILES")
    print("-----------")
    print("parsed_jd.json")
    print("embedding_chunks.json")
    print("parsed_jd_report.txt")
    print("sections/*.txt")

    print("\nROLE SUMMARY")
    print(json.dumps(parsed["role_summary"], indent=2, ensure_ascii=False))

    print("\nSTRUCTURED FIELDS")
    print(json.dumps(parsed["structured_fields"], indent=2, ensure_ascii=False))

    print(f"\nTOTAL SECTIONS: {len(parsed['sections'])}")
    print(f"TOTAL CHUNKS: {len(chunks)}")

    print("\nALL CHUNK IDS")
    for c in chunks:
        print("-", c["chunk_id"])


def main():
    docx_path = r"C:\Users\rasha\OneDrive\Desktop\RedRobHack\data\raw\job_description.docx"
    out_dir = r"C:\Users\rasha\OneDrive\Desktop\RedRobHack\parsed_outputs"

    parsed = parse_jd_docx(docx_path)
    chunks = build_embedding_chunks(parsed)
    save_outputs(parsed, chunks, out_dir)


if __name__ == "__main__":
    main()