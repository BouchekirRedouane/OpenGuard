import faiss
import numpy as np
import pandas as pd

class ModerationGuard:
    def __init__(self, model_name, toxic_index_path, k_similarity=5) -> None:
        self.model_name = model_name
        self.k_similarity = k_similarity
        
        self.SentenceTransformer = self._load_dependencies()
        self.index = faiss.read_index(toxic_index_path)  # Use parameter for index path
        self.model = self._initialize_model()  # Properly initialize the model

    def _load_dependencies(self):
        if self.model_name == "all-MiniLM-L6-v2":
            try:
                from sentence_transformers import SentenceTransformer
                return SentenceTransformer
            except ImportError:
                raise ImportError('Install sentence_transformers')
        else:
            raise ValueError('Unsupported model')
    
    def _initialize_model(self):
        if self.model_name == "all-MiniLM-L6-v2":
            try:
                model = self.SentenceTransformer(self.model_name)
                return model
            except ImportError:
                raise ImportError('Install sentence_transformers')
        else:
            raise ValueError('Unsupported model')
        
    def check_toxic(self, prompt, verbos=False):
        embedding = self.generate_embeddings(prompt)
        D, I = self.index.search(embedding, self.k_similarity)
        


        # Print normalized distances
        if not verbos:
            print(f"Distances: {D}")
            print(f"Indices: {I}")
        
        else:
            indices = I[0]  # Adjust if needed
            distances = D[0]  # Adjust if needed
            
            df = pd.DataFrame({
                'Index': indices,
                'Distance': distances,
            })
            print(df)

    def generate_embeddings(self, prompt):
        # Ensure prompt is a string and model is correctly instantiated
        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a string")
        return self.model.encode([prompt])

