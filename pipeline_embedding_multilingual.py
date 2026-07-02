import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
CHROMA_STORAGE_DIR = "./chroma_db_multilingual"
MODEL_NAME = "BAAI/bge-m3"

# Define our 3 files and their corresponding Chroma collection names
COLLECTIONS_CONFIG = [
    {
        "file_path": "collection_a_clean.jsonl",
        "collection_name": "collection_a_statutes"
    },
    {
        "file_path": "collection_B_final.jsonl",
        "collection_name": "collection_b_commentary"
    },
    {
        "file_path": "Collection_C_Structured_Chunks_Mistral.jsonl",
        "collection_name": "collection_c_judgments"
    }
]

BATCH_SIZE = 1000  # Chroma handles batches of ~5000 max, 1000 is very safe

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def clean_metadata(metadata: dict) -> dict:
    """
    ChromaDB only accepts strings, integers, floats, and booleans in metadata.
    It does NOT accept lists or dictionaries. We must convert them to strings.
    """
    cleaned = {}
    for key, value in metadata.items():
        if value is None:
            continue
        elif isinstance(value, list):
            # Convert list to a comma-separated string
            cleaned[key] = ", ".join(str(v) for v in value)
        elif isinstance(value, dict):
            # Convert dict to a JSON string
            cleaned[key] = json.dumps(value)
        elif isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned

def embed_and_ingest(client, collection_name, file_path, embedding_model):
    """
    Reads a jsonl file, generates embeddings using the provided model, 
    and ingests them into the specified ChromaDB collection in batches.
    """
    if not os.path.exists(file_path):
        print(f"Skipping {collection_name}: File {file_path} not found.")
        return

    print(f"\n--- Processing {file_path} into {collection_name} ---")
    
    # Create or get the collection
    collection = client.get_or_create_collection(name=collection_name)
    
    # Load all records into memory (or process streaming if huge, but we will read streaming)
    # We will just count lines first for the progress bar
    total_lines = sum(1 for _ in open(file_path, 'r', encoding='utf-8'))
    
    ids_batch = []
    documents_batch = []
    metadatas_batch = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, total=total_lines, desc=f"Ingesting {collection_name}"):
            if not line.strip():
                continue
                
            record = json.loads(line)
            
            # Extract core fields
            chunk_id = record.get("chunk_id")
            text = record.get("text")
            raw_metadata = record.get("metadata", {})
            
            # Clean metadata to fit Chroma requirements
            metadata = clean_metadata(raw_metadata)
            
            # Add chunk_type or standard type if not in metadata
            if "type" in record and "type" not in metadata:
                metadata["document_type"] = record["type"]
                
            ids_batch.append(chunk_id)
            documents_batch.append(text)
            metadatas_batch.append(metadata)
            
            # If batch is full, embed and push
            if len(documents_batch) >= BATCH_SIZE:
                # Generate embeddings
                embeddings_batch = embedding_model.encode(documents_batch).tolist()
                
                # Add to chroma
                collection.add(
                    ids=ids_batch,
                    embeddings=embeddings_batch,
                    documents=documents_batch,
                    metadatas=metadatas_batch
                )
                
                # Clear batches
                ids_batch = []
                documents_batch = []
                metadatas_batch = []
                
        # Push any remaining items in the final batch
        if documents_batch:
            embeddings_batch = embedding_model.encode(documents_batch).tolist()
            collection.add(
                ids=ids_batch,
                embeddings=embeddings_batch,
                documents=documents_batch,
                metadatas=metadatas_batch
            )
            
    print(f"Finished ingesting into {collection_name}. Total records in collection: {collection.count()}")

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
def main():
    print("Initializing ChromaDB Client (Multilingual)...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_STORAGE_DIR)
    
    print(f"Loading Multilingual Embedding Model: {MODEL_NAME}...")
    # This will download the model to the local cache if not present
    embedding_model = SentenceTransformer(MODEL_NAME)
    
    print("Model loaded successfully. Starting ingestion process...")
    for config in COLLECTIONS_CONFIG:
        embed_and_ingest(
            client=chroma_client,
            collection_name=config["collection_name"],
            file_path=config["file_path"],
            embedding_model=embedding_model
        )
        
    print("\n✅ ALL COLLECTIONS INGESTED SUCCESSFULLY into MULTILINGUAL DB!")

if __name__ == "__main__":
    main()
