import re
import spacy
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from docx import Document
from spacy.matcher import DependencyMatcher


def get_docx_text(path):
    """
    Extract plain text from a .docx file.
    Returns a list of paragraphs.
    """
    WORD_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    PARA = WORD_NAMESPACE + "p"
    TEXT = WORD_NAMESPACE + "t"

    paragraphs = []

    with zipfile.ZipFile(path) as document:
        xml_content = document.read("word/document.xml")

    tree = ET.XML(xml_content)
    for paragraph in tree.iter(PARA):
        texts = [node.text for node in paragraph.iter(TEXT) if node.text]
        if texts:
            paragraphs.append("".join(texts).strip())

    return paragraphs


def parse_jd_intents(file_path):
    """
    Reads the actual JD .docx and extracts:
    - experience range
    - technical block
    - cultural block
    - full text
    """
    paragraphs = get_docx_text(file_path)
    full_text = "\n".join(paragraphs)

    exp_match = re.search(
        r"(\d+)\s*(?:-|–|to)\s*(\d+)\s*years",
        full_text,
        re.IGNORECASE,
    )
    exp_min = int(exp_match.group(1)) if exp_match else None
    exp_max = int(exp_match.group(2)) if exp_match else None

    technical_block = []
    cultural_block = []
    current_section = "cultural"

    for para in paragraphs:
        para_lower = para.lower()

        if any(header in para_lower for header in [
            "what you'd actually be doing",
            "skills inventory",
            "absolutely need",
            "like you to have",
            "technical requirements",
            "required skills",
            "must have",
        ]):
            current_section = "technical"

        elif any(header in para_lower for header in [
            "honest about this role",
            "what we mean by",
            "explicitly do not want",
            "on location, comp",
            "vibe check",
            "read between the lines",
            "culture",
            "behavioral",
            "logistics",
        ]):
            current_section = "cultural"

        elif "final note for the participants" in para_lower:
            break

        if current_section == "technical" and para.strip():
            technical_block.append(para.strip())
        elif current_section == "cultural" and para.strip():
            cultural_block.append(para.strip())

    return {
        "technical_text": "\n".join(technical_block),
        "cultural_text": "\n".join(cultural_block),
        "experience_bounds": (exp_min, exp_max),
        "full_text": full_text,
    }


def build_archetype_matcher():
    """
    Detects action-oriented 'shipper' language.
    """
    nlp = spacy.load("en_core_web_sm")
    matcher = DependencyMatcher(nlp.vocab)

    shipper_pattern = [
        {
            "RIGHT_ID": "anchor_verb",
            "RIGHT_ATTRS": {
                "POS": "VERB",
            },
        },
        {
            "LEFT_ID": "anchor_verb",
            "REL_OP": ">",
            "RIGHT_ID": "technical_object",
            "RIGHT_ATTRS": {
                "DEP": {"IN": ["dobj", "pobj", "obj"]},
                "POS": {"IN": ["NOUN", "PROPN"]},
            },
        },
    ]

    matcher.add("SHIPPER_ARCHETYPE", [shipper_pattern])
    return nlp, matcher


def calculate_shipper_density(text, nlp, matcher):
    doc = nlp(text)
    matches = matcher(doc)
    return len(matches)


def save_outputs(output_dir, jd_data, shipper_score):
    output_dir.mkdir(exist_ok=True)

    full_text_path = output_dir / "full_jd_text.txt"
    technical_path = output_dir / "technical_block.txt"
    cultural_path = output_dir / "cultural_block.txt"
    report_path = output_dir / "jd_report.docx"

    with open(full_text_path, "w", encoding="utf-8") as f:
        f.write(jd_data["full_text"])

    with open(technical_path, "w", encoding="utf-8") as f:
        f.write(jd_data["technical_text"])

    with open(cultural_path, "w", encoding="utf-8") as f:
        f.write(jd_data["cultural_text"])

    exp_min, exp_max = jd_data["experience_bounds"]

    report = Document()
    report.add_heading("JD Parsing Report", level=1)

    report.add_heading("Experience Bounds", level=2)
    report.add_paragraph(f"Minimum Experience: {exp_min}")
    report.add_paragraph(f"Maximum Experience: {exp_max}")

    report.add_heading("Shipper Density", level=2)
    report.add_paragraph(f"Shipper Score on JD text: {shipper_score}")

    report.add_heading("Full JD Text", level=2)
    report.add_paragraph(jd_data["full_text"] if jd_data["full_text"] else "No text found.")

    report.add_heading("Technical Block", level=2)
    report.add_paragraph(jd_data["technical_text"] if jd_data["technical_text"] else "No technical block found.")

    report.add_heading("Cultural Block", level=2)
    report.add_paragraph(jd_data["cultural_text"] if jd_data["cultural_text"] else "No cultural block found.")

    report.save(report_path)

    return {
        "full_text_path": full_text_path,
        "technical_path": technical_path,
        "cultural_path": cultural_path,
        "report_path": report_path,
    }


if __name__ == "__main__":
    jd_path = "data/raw/job_description.docx"

    try:
        print(f"\n--- READING FILE: {jd_path} ---")
        jd_data = parse_jd_intents(jd_path)
        exp_min, exp_max = jd_data["experience_bounds"]

        print("\n--- LOADING SPACY NLP PIPELINE ---")
        nlp_engine, shipper_matcher = build_archetype_matcher()

        # Use the actual JD text itself for scoring
        shipper_score = calculate_shipper_density(
            jd_data["full_text"],
            nlp_engine,
            shipper_matcher,
        )

        output_dir = Path("output")
        paths = save_outputs(output_dir, jd_data, shipper_score)

        print("\nEXTRACTED EXPERIENCE BOUNDS:")
        print(f"    Min: {exp_min} | Max: {exp_max}")

        print("\nFILES CREATED:")
        print(f"    {paths['full_text_path'].resolve()}")
        print(f"    {paths['technical_path'].resolve()}")
        print(f"    {paths['cultural_path'].resolve()}")
        print(f"    {paths['report_path'].resolve()}")

        print("\nSHIPPER SCORE ON ACTUAL JD:")
        print(f"    {shipper_score}")

    except FileNotFoundError:
        print(f"\nERROR: Could not find '{jd_path}'. Make sure the file exists.")
    except zipfile.BadZipFile:
        print(f"\nERROR: '{jd_path}' is not a valid .docx file or is corrupted.")
    except Exception as e:
        print(f"\nERROR: {e}")