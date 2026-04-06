# corrected_legal_rag_builder.py
import pdfplumber
import re
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import os
from typing import List, Dict

# --- Configuration ---
FAISS_INDEX_FILE = 'legal_rag.faiss'
TEXT_MAP_FILE = 'legal_rag_text_map.json'
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'  # Light, fast model
 
PDF_PARSER_MAP = {
    'the_constitution_of_india.pdf': { 'parser': 'universal_parser', 'act_name': 'The Constitution of India, 1949' }, 'a1955-57.pdf': { 'parser': 'universal_parser', 'act_name': 'The Citizenship Act, 1955' }, 'a2023-45.pdf': { 'parser': 'universal_parser', 'act_name': 'The Bharatiya Nyaya Sanhita, 2023' }, 'a2023-47.pdf': { 'parser': 'universal_parser', 'act_name': 'The Bharatiya Sakshya Adhiniyam, 2023' }, 'A187209.pdf': { 'parser': 'universal_parser', 'act_name': 'The Indian Contract Act, 1872' }, 'the_general_clauses_act,_1897.pdf': { 'parser': 'universal_parser', 'act_name': 'The General Clauses Act, 1897' }, 'central_university_act_2009.pdf': { 'parser': 'parse_central_university_act', 'act_name': 'The Central Universities Act, 2009' }, # --- PREVIOUS BATCH (10 FILES) --- 
    'eng.pdf': { 'parser': 'universal_parser', 'act_name': 'The Bharatiya Nagarik Suraksha Sanhita, 2023' }, 'A1963-36.pdf': { 'parser': 'universal_parser', 'act_name': 'The Limitation Act, 1963' }, 'A1963-47.pdf': { 'parser': 'universal_parser', 'act_name': 'The Specific Relief Act, 1963' }, 'A1882-04.pdf': { 'parser': 'universal_parser', 'act_name': 'The Transfer of Property Act, 1882' }, 'A1955-25.pdf': { 'parser': 'universal_parser', 'act_name': 'The Hindu Marriage Act, 1955' }, 'eng201935.pdf': { 'parser': 'universal_parser', 'act_name': 'The Consumer Protection Act, 2019' }, 'a1988-59.pdf': { 'parser': 'universal_parser', 'act_name': 'The Motor Vehicles Act, 1988' }, 'it_act_2000_updated.pdf': { 'parser': 'universal_parser', 'act_name': 'The Information Technology Act, 2000' }, 'aa2005.pdf': { 'parser': 'universal_parser', 'act_name': 'The Right to Information Act, 2005' }, 'negotiable_instruments_act,_1881.pdf': { 'parser': 'universal_parser', 'act_name': 'The Negotiable Instruments Act, 1881' }, 'special_marriage_act.pdf': { 'parser': 'universal_parser', 'act_name': 'The Special Marriage Act, 1954' }, 'the_arbitration_and_conciliation_act,_1996_act_no._26_of_1996.pdf': { 'parser': 'universal_parser', 'act_name': 'The Arbitration and Conciliation Act, 1996' }, 'the_code_of_civil_procedure,_1908.pdf': { 'parser': 'universal_parser', 'act_name': 'The Code of Civil Procedure, 1908' }, 'the_registration_act,1908.pdf': { 'parser': 'universal_parser', 'act_name': 'The Registration Act, 1908' }, 'TheHinduSuccessionAct1956.pdf': { 'parser': 'universal_parser', 'act_name': 'The Hindu Succession Act, 1956' }
}

# Normalize stop words to uppercase for case-insensitive matching
RAW_HEADINGS_STOP_WORDS = {
    "PRELIMINARY", "GENERAL DEFINITIONS", "GENERAL RULES OF CONSTRUCTION", "POWERS AND FUNCTIONARIES", "PROVISIONS AS TO ORDERS, RULES, ETC., MADE UNDER ENACTMENTS", "MISCELLANEOUS", "ACQUISITION OF CITIZENSHIP", "OVERSEAS CITIZENSHIP", "TERMINATION OF CITIZENSHIP", "SUPPLEMENTAL", "Of abetment", "Of criminal conspiracy", "Of attempt", "Of sexual offences", "Of criminal force and assault against woman", "Of offences relating to marriage", "Of causing miscarriage, etc.", "Of offences against child", "Of offences affecting life", "Of hurt", "Of wrongful restraint and wrongful confinement", "Of criminal force and assault", "Of kidnapping, abduction, slavery and forced labour", "Of theft", "Of extortion", "Of robbery and dacoity", "Of criminal misappropriation of property", "Of criminal breach of trust", "Of receiving stolen property", "Of cheating", "Of fraudulent deeds and dispositions of property", "Of mischief", "Of criminal trespass", "Of offences relating to documents and to property marks", "Of property marks", "Of defamation", "Of breach of contract to attend on and supply wants of helpless person", "REPEAL AND SAVINGS", "Void agreements", "Contracts which must be performed", "By whom contracts must be performed", "Time and place for performance", "Performance of reciprocal promises", "Appropriation of payments", "Contracts which need not be performed", "Bailments of pledges", "Suits by bailees or bailors against wrong-doers", "Appointment and authority of agents", "Sub-agents", "Ratification", "Revocation of authority", "Agent's duty to principal", "Principal's duty to agent", "Effect of agency on contracts with third persons", "Closely connected facts", "Admissions", "Statements by persons who cannot be called as witnesses", "Statements made under special circumstances", "How much of a statement is to be proved", "Judgments of Courts when relevant", "Opinions of third persons when relevant", "Character when relevant", "Public documents", "Presumptions as to documents", "HINDU MARRIAGES", "RESTITUTION OF CONJUGAL RIGHTS AND JUDICIAL SEPARATION", "NULLITY OF MARRIAGE AND DIVORCE", "JURISDICTION AND PROCEDURE", "LIMITATION OF SUITS, APPEALS AND APPLICATIONS", "COMPUTATION OF PERIOD OF LIMITATION", "ACQUISITION OF OWNERSHIP BY POSSESSION", "RECOVERING POSSESSION OF PROPERTY", "SPECIFIC PERFORMANCE OF CONTRACTS", "RECTIFICATION OF INSTRUMENTS", "RESCISSION OF CONTRACTS", "CANCELLATION OF INSTRUMENTS", "DECLARATORY DECREES", "TRANSFERS OF PROPERTY BY ACT OF PARTIES", "SALES OF IMMOVABLE PROPERTY", "MORTGAGES OF IMMOVABLE PROPERTY AND CHARGES", "LEASES OF IMMOVABLE PROPERTY", "EXCHANGES", "GIFTS", "TRANSFERS OF ACTIONABLE CLAIMS", "CONSUMER PROTECTION COUNCILS", "CENTRAL CONSUMER PROTECTION AUTHORITY", "CONSUMER DISPUTES REDRESSAL COMMISSION", "MEDIATION", "PRODUCT LIABILITY", "OFFENCES AND PENALTIES", "LICENSING OF DRIVERS OF MOTOR VEHICLES", "LICENSING OF CONDUCTORS OF STAGE CARRIAGES", "REGISTRATION OF MOTOR VEHICLES", "CONTROL OF TRANSPORT VEHICLES", "SPECIAL PROVISIONS RELATING TO STATE TRANSPORT UNDERTAKINGS", "CONSTRUCTION, EQUIPMENT AND MAINTENANCE OF MOTOR VEHICLES", "CONTROL OF TRAFFIC", "MOTOR VEHICLES ACCIDENTS", "LIABILITY WITHOUT FAULT IN CERTAIN CASES", "INSURANCE OF MOTOR VEHICLES AGAINST THIRD PARTY RISKS", "CLAIMS TRIBUNALS", "DIGITAL SIGNATURE AND ELECTRONIC SIGNATURE", "ELECTRONIC GOVERNANCE", "ATTRIBUTION, ACKNOWLEDGEMENT AND DESPATCH OF ELECTRONIC RECORDS", "SECURE ELECTRONIC RECORDS AND SECURE ELECTRONIC SIGNATURE", "REGULATION OF CERTIFYING AUTHORITIES", "ELECTRONIC SIGNATURE CERTIFICATES", "DUTIES OF SUBSCRIBERS", "PENALTIES, COMPENSATION AND ADJUDICATION", "THE CYBER APPELLATE TRIBUNAL", "OFFENCES", "RIGHT TO INFORMATION AND OBLIGATIONS OF PUBLIC AUTHORITIES", "THE CENTRAL INFORMATION COMMISSION", "THE STATE INFORMATION COMMISSION", "POWERS AND FUNCTIONS OF THE INFORMATION COMMISSIONS, APPEAL AND PENALTIES", "OF NOTES, BILLS AND CHEQUES", "PARTIES TO NOTES, BILLS AND CHEQUES", "OF NEGOTIATION", "OF PRESENTMENT", "OF PAYMENT AND INTEREST", "OF DISCHARGE FROM LIABILITY ON NOTES, BILLS AND CHEQUES", "OF NOTICE OF DISHONOUR", "OF NOTING AND PROTEST", "OF REASONABLE TIME", "OF ACCEPTANCE AND PAYMENT FOR HONOUR AND REFERENCE IN CASE OF NEED", "OF COMPENSATION", "SPECIAL RULES OF EVIDENCE", "OF CROSSED CHEQUES", "OF BILLS IN SETS", "OF INTERNATIONAL LAW", "OF PENALTIES IN CASE OF DISHONOUR OF CERTAIN CHEQUES FOR INSUFFICIENCY OF FUNDS IN THE ACCOUNTS", 
    # New stop words for new acts
    "SOLEMNIZATION OF SPECIAL MARRIAGES", "REGISTRATION OF MARRIAGES CELEBRATED IN OTHER FORMS", "CONSEQUENCES OF MARRIAGE UNDER THIS ACT", "RESTITUTION OF CONJUGAL RIGHTS AND JUDICIAL SEPARATION", "NULLITY OF MARRIAGE AND DIVORCE", "JURISDICTION AND PROCEDURE", "ARBITRATION", "General provisions", "Arbitration agreement", "Composition of arbitral tribunal", "Jurisdiction of arbitral tribunals", "Conduct of arbitral proceedings", "Making of arbitral award and termination of proceedings", "Recourse against arbitral award", "Finality and enforcement of arbitral awards", "Appeals", "Miscellaneous", "ENFORCEMENT OF CERTAIN FOREIGN AWARDS", "New York Convention Awards", "Geneva Convention Awards", "CONCILIATION", "SUITS IN GENERAL", "EXECUTION", "INCIDENTAL PROCEEDINGS", "SUITS IN PARTICULAR CASES", "SPECIAL PROCEEDINGS", "SUPPLEMENTAL PROCEEDINGS", "APPEALS", "REFERENCE, REVIEW AND REVISION", "SPECIAL PROVISIONS RELATING TO THE HIGH COURTS NOT BEING THE COURT OF A JUDICIAL COMMISSIONER", "RULES", "OF THE REGISTRATION-ESTABLISHMENT", "OF REGISTRABLE DOCUMENTS", "OF THE TIME OF PRESENTATION", "OF THE PLACE OF REGISTRATION", "OF PRESENTING DOCUMENTS FOR REGISTRATION", "OF ENFORCING THE APPEARANCE OF EXECUTANTS AND WITNESSES", "OF PRESENTING WILLS AND AUTHORITIES TO ADOPT", "OF THE DEPOSIT OF WILLS", "OF THE EFFECTS OF REGISTRATION AND NON-REGISTRATION", "OF THE DUTIES AND POWERS OF REGISTERING OFFICERS", "OF REFUSAL TO REGISTER", "OF THE FEES FOR REGISTRATION, SEARCHES AND COPIES", "OF PENALTIES", "INTESTATE SUCCESSION", "TESTAMENTARY SUCCESSION"
}
HEADINGS_STOP_WORDS = {w.strip().upper() for w in RAW_HEADINGS_STOP_WORDS}

def clean_text(text: str) -> str:
    """General text cleaning for a full PDF."""
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)  # remove isolated page numbers
    text = re.sub(r'.*THE GAZETTE OF INDIA.*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[PART II-', '', text)
    text = re.sub(r'SEC\. 1\]', '', text)
    text = re.sub(r'^SECTIONS\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'Cervicept papers', '', text)
    text = re.sub(r'रजिस्ट्री.*', '', text)
    text = re.sub(r'REGISTERED NO.*', '', text)
    return text

def find_next_heading(text_block: str, stop_words=HEADINGS_STOP_WORDS) -> int:
    """Finds the index of the first stop word or heading."""
    lowest_index = len(text_block)
    for word in stop_words:
        idx = text_block.upper().find(f"\n{word}\n")
        if idx != -1 and idx < lowest_index:
            lowest_index = idx

    part_match = re.search(r'\nPART\s+[IVXLCDM]+[A-B]*\n', text_block, flags=re.IGNORECASE)
    if part_match and part_match.start() < lowest_index:
        lowest_index = part_match.start()

    chapter_match = re.search(r'\nCHAPTER\s+[IVXLCDM]+[A-B]*\n', text_block, flags=re.IGNORECASE)
    if chapter_match and chapter_match.start() < lowest_index:
        lowest_index = chapter_match.start()

    return lowest_index

def universal_parser(text: str, act_name: str, section_prefix: str = "Section") -> List[Dict]:
    """
    Robust parser that splits text into sections/articles.
    More permissive title regex to handle numbers like '1.', '1A.', '[1].', etc.
    """
    print(f"Running robust parser for: {act_name}")
    documents = []

 
    split_regex = r'\n(?=\[?\d+[A-Za-z0-9\-]*\.\s)'
    sections_raw = re.split(split_regex, text)

    current_part_no = ""
    current_part_name = ""
    current_chapter_no = ""
    current_chapter_name = ""
    current_sub_heading = ""

    for i, block in enumerate(sections_raw):
        block = block.strip()
        if not block:
            continue

 
        temp_title_match = re.search(r'^\[?(\d+[A-Za-z0-9\-]*)\.\s', block)
        if not temp_title_match: 
            temp_title_match = re.search(r'\nSection\s+(\d+[A-Za-z0-9\-]*)', block, flags=re.IGNORECASE)
            if not temp_title_match:
                # If neither exists, skip this block (could be preamble)
                continue

        title_search_start = temp_title_match.start()

        # Update part/chapter if present earlier in block
        part_match = re.search(r'PART\s+([IVXLCDM]+[A-B]*)', block[:title_search_start], flags=re.IGNORECASE)
        if part_match:
            current_part_no = part_match.group(1).strip()
            pn = re.search(r'PART\s+[IVXLCDM]+[A-B]*\n(.+)', block, flags=re.IGNORECASE)
            current_part_name = pn.group(1).strip().split('\n')[0] if pn else ""
            current_chapter_no = current_chapter_name = current_sub_heading = ""

        chapter_match = re.search(r'CHAPTER\s+([IVXLCDM]+[A-B]*)', block[:title_search_start], flags=re.IGNORECASE)
        if chapter_match:
            current_chapter_no = chapter_match.group(1).strip()
            cn = re.search(r'CHAPTER\s+[IVXLCDM]+[A-B]*\n(.*?)\n', block, flags=re.IGNORECASE)
            current_chapter_name = cn.group(1).strip() if cn else ""
            current_sub_heading = ""

        # detect subheading from stop words (case-insensitive)
        for line in block.split('\n'):
            if line.strip() and line.strip().upper() in HEADINGS_STOP_WORDS:
                current_sub_heading = line.strip()
                break

        # Extract section number/title using a permissive regex
        title_match = re.match(r'^\[?(\d+[A-Za-z0-9\-]*)\.\s(.*?)(?:\n|$)', block, flags=re.DOTALL)
        if title_match:
            section_no = title_match.group(1).strip()
            title_line = title_match.group(2).split('\n')[0].strip()
            title = re.sub(r'\[.*?\]', '', title_line).strip()
            content = block  # keep full block as content

            if "Constitution" in act_name:
                section_prefix = "Article"

            documents.append({
                "act": act_name,
                "part_no": current_part_no,
                "part_name": current_part_name,
                "chapter_no": current_chapter_no,
                "chapter_name": current_chapter_name,
                "sub_heading": current_sub_heading,
                "section_no_prefix": section_prefix,
                "section_no": section_no,
                "section_title": title,
                "content": content
            })
        else:
            # fallback: if no match, add as 'preamble' or continuation if useful
            # optionally you can append this to previous document's content
            continue

    return documents

def parse_central_university_act(text: str, act_name: str) -> List[Dict]:
    """
    Custom parser for the Central Universities Act.
    Handles main Act and second schedule/statutes.
    """
    print(f"Running parser for: {act_name}")
    all_sections = []

    # Split from Second Schedule (case-insensitive)
    schedule_split = re.split(r'THE SECOND SCHEDULE', text, flags=re.IGNORECASE)
    main_act_text = schedule_split[0]

    sections_raw = re.split(r'\n(?=\d+\.)', main_act_text)
    for block in sections_raw:
        block = block.strip()
        if not block:
            continue
        match = re.match(r'(\d+)\.\s*(.*)', block, flags=re.DOTALL)
        if match:
            section_no = match.group(1)
            content = block
            title = f"Section {section_no}"
            all_sections.append({
                "act": act_name, "part_no": "Main Act", "part_name": "",
                "chapter_no": "", "chapter_name": "", "sub_heading": "",
                "section_no_prefix": "Section", "section_no": section_no,
                "section_title": title, "content": content
            })

    if len(schedule_split) > 1:
        schedule_text = schedule_split[1]
        statutes_raw = re.split(r'\n(?=\d+\.)', schedule_text)
        for block in statutes_raw:
            block = block.strip()
            if not block:
                continue
            match = re.match(r'(\d+)\.\s*(.*)', block, flags=re.DOTALL)
            if match:
                statute_no = match.group(1)
                content = block
                title = f"Statute {statute_no}"
                all_sections.append({
                    "act": act_name, "part_no": "Second Schedule", "part_name": "The Statutes of the University",
                    "chapter_no": "", "chapter_name": "", "sub_heading": "",
                    "section_no_prefix": "Statute", "section_no": statute_no,
                    "section_title": title, "content": content
                })

    return all_sections

def prepare_documents(all_sections_data: List[Dict]) -> List[Dict]:
    """
    Creates text documents for embedding and returns list of dicts:
    [{ "id": i, "heading": "...", "content": "..." }, ...]
    """
    print("Preparing documents for embedding...")
    documents = []
    for idx, section in enumerate(all_sections_data):
        act = section.get('act', 'Unknown Act')
        section_no_prefix = section.get('section_no_prefix', 'Section')
        section_no = section.get('section_no', '')
        section_title = section.get('section_title', '').strip()

        heading_parts = [f"{act}, {section_no_prefix} {section_no}"]
        if section_title and section_title.lower().find(section_no_prefix.lower()) == -1:
            heading_parts.append(f": {section_title.strip('. ')}")

        heading = "".join(heading_parts)
        content = section.get('content', '')

        final_document_string = f"Heading: {heading}\n\nContent:\n{content}"
        documents.append({
            "id": idx,
            "heading": heading,
            "content": content,
            "text": final_document_string
        })

    print(f"Prepared {len(documents)} text documents with 'Heading' format.")
    return documents

def create_and_save_index(documents: List[Dict]):
    """
    Generates embeddings and saves to FAISS.
    documents is list of dicts with 'text' field.
    """
    print(f"\nLoading sentence transformer model '{EMBEDDING_MODEL_NAME}'...")
    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        print(f"Error loading embedding model: {e}")
        raise

    texts = [d['text'] for d in documents]
    print("Generating embeddings...")
    try:
        embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    except Exception as e:
        print(f"Error during embedding generation: {e}")
        raise

    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    dimension = embeddings.shape[1]
    print(f"Embedding dimensionality: {dimension}")

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"Number of vectors added to index: {index.ntotal}")

    print(f"Writing FAISS index to {FAISS_INDEX_FILE}...")
    faiss.write_index(index, FAISS_INDEX_FILE)
    print("FAISS index created successfully.")

def save_text_map(documents: List[Dict]):
    """
    Saves the text lookup file mapping index id -> doc metadata.
    """
    print(f"Saving text map to {TEXT_MAP_FILE}...")
    try:
        with open(TEXT_MAP_FILE, 'w', encoding='utf-8') as f:
            json.dump(documents, f, indent=2, ensure_ascii=False)
        print("Text map saved successfully...")
    except Exception as e:
        print(f"Error saving text map: {e}")
        raise

def main():
    all_sections_data = []

    parser_functions = {
        'universal_parser': universal_parser,
        'parse_central_university_act': parse_central_university_act,
    }

    for pdf_file, info in PDF_PARSER_MAP.items():
        if not os.path.exists(pdf_file):
            print(f"--- WARNING: PDF file not found, skipping: {pdf_file} ---")
            continue

        print(f"\n--- Processing: {pdf_file} ---")
        try:
            with pdfplumber.open(pdf_file) as pdf:
                full_text = ""
                for page in pdf.pages:
                    # Removed unsupported layout kwarg; keep tolerances to try keep order
                    page_text = page.extract_text(x_tolerance=1, y_tolerance=3)
                    if page_text:
                        full_text += page_text + "\n"

            full_text = clean_text(full_text)
            print(f"Successfully extracted text from {pdf_file} (chars: {len(full_text)}).")

            parser_func_name = info['parser']
            parser_func = parser_functions.get(parser_func_name)

            if parser_func:
                prefix = "Article" if "Constitution" in info['act_name'] else "Section"
                if parser_func_name == 'parse_central_university_act':
                    new_sections = parser_func(full_text, info['act_name'])
                else:
                    new_sections = parser_func(full_text, info['act_name'], section_prefix=prefix)
                all_sections_data.extend(new_sections)
                print(f"Successfully parsed {len(new_sections)} sections from {pdf_file}.")
            else:
                print(f"--- ERROR: No parser defined for '{parser_func_name}' ---")

        except Exception as e:
            print(f"--- ERROR processing {pdf_file}: {repr(e)} ---")

    if not all_sections_data:
        print("\nNo sections were parsed. No PDFs found or parsing returned no sections? Exiting.")
        return

    print(f"\nTotal sections parsed from all files: {len(all_sections_data)}")

    documents_for_embedding = prepare_documents(all_sections_data)

    create_and_save_index(documents_for_embedding)

    save_text_map(documents_for_embedding)

    print(f"\n✨ Process complete!")
    print(f"1. {FAISS_INDEX_FILE} (vector index)")
    print(f"2. {TEXT_MAP_FILE} (text lookup)")

if __name__ == "__main__":
    main()
