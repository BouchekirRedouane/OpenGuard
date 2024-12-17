import json
import faiss
import numpy as np

class ToxicIndex:
    def __init__(self, model_name, file_name, output_index_path) -> None:
        self.model_name = model_name
        self.file_name = file_name
        self.output_index_path = output_index_path
        self._load_dependencies()
        
        self.model = self._initialize_model()
        
        prompts, categories = self.load_data(file_name)
        embeddings = self.generate_embeddings(prompts)

        # Combine embeddings with categories
        data_with_embeddings = list(zip(embeddings, categories))
        
        # Convert embeddings to numpy array
        embeddings_np = np.array(embeddings).astype('float32')

        # Create and save a FAISS index
        self.create_and_save_index(embeddings_np)
    
    def _load_dependencies(self):
        if self.model_name == "all-MiniLM-L6-v2":
            try:
                from sentence_transformers import SentenceTransformer
                self.SentenceTransformer = SentenceTransformer
            except ImportError:
                raise ImportError('Install sentence_transformers')
        else:
            raise ValueError('Unsupported model')
    
    def _initialize_model(self):
        if self.model_name == "all-MiniLM-L6-v2":
            return self.SentenceTransformer('all-MiniLM-L6-v2')
        else:
            raise ValueError('Unsupported model')
    
    def load_data(self, file_name):
        prompts = []
        categories = []
        
        with open(file_name, 'r') as file:
            for line in file:
                data = json.loads(line)
                prompts.append(data.get('prompt', ''))
                
                # Collect keys where the value is 1
                category = []
                for key in ['S', 'H', 'V', 'HR', 'SH', 'S3', 'H2', 'V2']:
                    if data.get(key, 0) == 1:
                        category.append(key)
                categories.append(category)
        
        return prompts, categories
    


    
    def generate_embeddings(self, prompts):
        return self.model.encode(prompts)
    
    def create_and_save_index(self, embeddings_np):
        dimension = embeddings_np.shape[1]
        
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings_np)
        faiss.write_index(index, self.output_index_path)
