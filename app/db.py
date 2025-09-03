# app/db.py
import os
import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter

class VectorDBManager:
    def __init__(self, embedding_model, data_folder, db_path="./chroma_db"):
        self.embedding_model = embedding_model
        self.data_folder = data_folder
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name="knowledge_base_prod_zunno")

    def sync(self):
        current_files = {f for f in os.listdir(self.data_folder) if f.endswith('.txt')}
        db_files = {meta['source'] for meta in self.collection.get(include=["metadatas"])['metadatas']}
        new_files, deleted_files = current_files - db_files, db_files - current_files
        
        if new_files:
            for filename in new_files:
                with open(os.path.join(self.data_folder, filename), 'r', encoding='utf-8') as f: text = f.read()
                chunks = self.text_splitter.split_text(text)
                if chunks:
                    # Use the LangChain standard method for embeddings
                    embeddings = self.embedding_model.embed_documents(chunks) 
                    ids = [f"{filename}_{i}" for i in range(len(chunks))]
                    self.collection.add(embeddings=embeddings, documents=chunks, metadatas=[{"source": filename}]*len(chunks), ids=ids)
        
        if deleted_files:
            for filename in deleted_files: self.collection.delete(where={"source": filename})
        
        return {"status": "Sync complete", "added": len(new_files), "removed": len(deleted_files)}

    def search(self, query: str, n_results: int = 3):
        # Use the LangChain standard method for a single query
        query_embedding = self.embedding_model.embed_query(query)
        return self.collection.query(query_embeddings=[query_embedding], n_results=n_results)