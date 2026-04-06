import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import os

# --- Configuration ---
JSON_FILE = 'legal_rag_data.json'
FAISS_INDEX_FILE = 'legal_rag.faiss'
TEXT_MAP_FILE = 'legal_rag_text_map.json'
MODEL_NAME = 'mixedbread-ai/mxbai-embed-large-v1' # A good, fast model for embeddings

def load_data(filename=JSON_FILE):
    """Loads the parsed legal data from the JSON file."""
    print(f"Loading data from {filename}...")
    if not os.path.exists(filename):
        print(f"Error: The file '{filename}' was not found.")
        print("Please make sure the JSON file is in the same directory as this script.")
        return None
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Successfully loaded {len(data)} sections.")
        return data
    except Exception as e:
        print(f"Error loading JSON file: {e}")
        return None

# ==============================================================================
# --- THIS IS THE UPDATED FUNCTION FOR BETTER SEARCH ---
# ==============================================================================
def prepare_documents(sections_data):
    """
    Creates a list of formatted text documents from the structured JSON data.
    This new format is optimized for retrieval by putting a clear title first.
    """
    print("Preparing documents for embedding (new format)...")
    documents = []
    for section in sections_data:
        
        # --- Create a concise, searchable title ---
        title_parts = []
        act = section.get('act', 'Unknown Act')
        section_no = section.get('section_no', '')
        section_title = section.get('section_title', 'Untitled')

        # Handle different naming (Article, Section, Statute)
        if "Constitution" in act:
            title_parts.append(f"{act}, Article {section_no}")
        elif "Statute" in str(section_no):
            part_name = section.get('part_name', 'Statutes')
            title_parts.append(f"{act}, {part_name}, {section_no}")
        else:
            title_parts.append(f"{act}, Section {section_no}")
            
        # Add the title text if it's useful
        if section_title and "Repealed" not in section_title and "Omitted" not in section_title:
             title_parts.append(f": {section_title.strip('. ')}")
        
        # Join title parts into one line
        heading = "".join(title_parts)
        
        # --- Get the content ---
        content = section.get('content', '')
        
        # --- Combine them into the final document ---
        # This format is much better for RAG
        # The query "what is article 320" will strongly match the 'Heading'
        # The query "what are the duties of PSC" will strongly match the 'Content'
        
        final_document_string = f"Heading: {heading}\n\nContent:\n{content}"
        documents.append(final_document_string)
        
    print(f"Prepared {len(documents)} text documents with new 'Heading' format.")
    return documents
# ==============================================================================
# --- END OF UPDATED SECTION ---
# ==============================================================================

def create_and_save_index(documents):
    """
    Generates embeddings and saves them to a FAISS index file.
    """
    print(f"Loading sentence transformer model '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)
    
    print("Generating embeddings... This may take a few moments.")
    # Ensure embeddings are float32, as required by FAISS
    embeddings = model.encode(documents, show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    
    dimension = embeddings.shape[1]
    print(f"Embeddings generated with dimension: {dimension}")

    # Create a FAISS index. IndexFlatL2 is a simple, exact-search index.
    index = faiss.IndexFlatL2(dimension)
    
    # Add the embeddings to the index
    index.add(embeddings)
    
    print(f"Writing FAISS index to {FAISS_INDEX_FILE}...")
    faiss.write_index(index, FAISS_INDEX_FILE)
    print("FAISS index created successfully.")

def save_text_map(documents):
    """
    Saves the list of text documents to a JSON file. The index of each
    document in this list corresponds to its ID in the FAISS index.
    """
    print(f"Saving text map to {TEXT_MAP_FILE}...")
    try:
        with open(TEXT_MAP_FILE, 'w', encoding='utf-8') as f:
            json.dump(documents, f, indent=2, ensure_ascii=False)
        print("Text map saved successfully.")
    except Exception as e:
        print(f"Error saving text map: {e}")

def main():
    """Main function to run the complete indexing pipeline."""
    sections_data = load_data()
    if sections_data:
        documents = prepare_documents(sections_data)
        create_and_save_index(documents)
        save_text_map(documents)
        print(f"\n✨ Process complete! You now have:")
        print(f"1. {FAISS_INDEX_FILE} (Your new vector database)")
        print(f"2. {TEXT_MAP_FILE} (Your new text lookup file)")

if __name__ == "__main__":
    main()