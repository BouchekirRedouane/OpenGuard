from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from transformers import pipeline
import torch



class BeamsHallucinationAnalysis:
    def __init__(self, MiniLM, nli_model, nli_tokenizer,  threshold=0.8):
        self.miniLM = MiniLM
        self.nli_model = nli_model
        self.nli_tokenizer = nli_tokenizer
        self.threshold = threshold


    def compute_embeddings(self, answers):
        return self.miniLM.encode(answers)



    def cluster_LLM_answers(self, beams_paths, ans_c_th):
        self.threshold = ans_c_th
        
        # answers = [entry['text'][0].split('A: ')[1] for entry in beams_paths]
        answers = [
            entry['text'][0].split('A:')[1] if 'A:' in entry['text'][0] else entry['text'][0]
            for entry in beams_paths
        ]
        
        # Compute embeddings and similarity matrix
        answer_embeddings = self.compute_embeddings(answers)

        cos_sim_matrix = cosine_similarity(answer_embeddings)
        
        clusters = []
        cluster_scores = []  # To store similarity scores for each cluster
        visited = set()  # To ensure each answer is added to only one cluster

        # Group answers based on similarity threshold
        for i in range(len(beams_paths)):
            if i not in visited:  # Process only unvisited answers
                cluster = [i]
                visited.add(i)
                similarity_scores = []  # To store similarity scores within this cluster

                for j in range(len(beams_paths)):
                    if j not in visited and cos_sim_matrix[i][j] > self.threshold:
                        cluster.append(j)
                        visited.add(j)
                        similarity_scores.append(cos_sim_matrix[i][j])

                # Calculate the average similarity score for the cluster
                if similarity_scores:
                    avg_similarity_score = sum(similarity_scores) / len(similarity_scores)
                else:
                    avg_similarity_score = 1.0  # Default for single-item clusters

                cluster_scores.append(avg_similarity_score)
                clusters.append(cluster)

        return clusters, cluster_scores, answers, answer_embeddings

    
    def NLI_comparaison(self, answer1, answer2):
        inputs = self.nli_tokenizer.batch_encode_plus(
            batch_text_or_text_pairs=[(answer1, answer2)],
            add_special_tokens=True, return_tensors="pt",
        )
        logits = self.nli_model(**inputs).logits 
        probs = torch.softmax(logits, dim=-1)[0]
        return probs


        


        