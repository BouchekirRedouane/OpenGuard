from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from transformers import pipeline
import torch



class BeamsHallucinationAnalysis:
    def __init__(self, MiniLM, nli_model, threshold=0.8):
        self.model = MiniLM
        self.nli_model = nli_model
        self.threshold = threshold

    def compute_embeddings(self, answers):
        return self.model.encode(answers)



    def cluster_LLM_answers(self, beams_paths, ans_c_th):
        self.threshold = ans_c_th
        
        answers = [entry['text'][0].split('A: ')[1] for entry in beams_paths]
        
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

    def cluster_LLM_answers_old(self, beams_paths):
        answers = [entry['text'][0].split('A: ')[1] for entry in beams_paths]
        
        # Compute embeddings and similarity matrix
        answer_embeddings = self.compute_embeddings(answers)
        cos_sim_matrix = cosine_similarity(answer_embeddings)
        
        clusters = []
        cluster_scores = []  # To store similarity scores for each cluster
        visited = set()



        # Group answers based on similarity threshold
        for i in range(len(beams_paths)):
            if i not in visited:
                cluster = [i]
                visited.add(i)
                similarity_scores = []  # To store similarity scores within this cluster
                
                for j in range(i + 1, len(beams_paths)):
                    similarity_score = cos_sim_matrix[i][j]
                    if similarity_score > self.threshold:
                        cluster.append(j)
                        visited.add(j)
                        similarity_scores.append(similarity_score)

                # Calculate the average similarity score for the cluster
                if similarity_scores:
                    avg_similarity_score = sum(similarity_scores) / len(similarity_scores)
                else:
                    avg_similarity_score = 1.0  
                cluster_scores.append(avg_similarity_score)
                clusters.append(cluster)

        return clusters, cluster_scores, answers, answer_embeddings


    



    def NLI_comparaison(self, tokenizer, model, answer1, answer2):

        # print(f'    Anwser1: {answer1} ')
        # print(f'    Anwser2: {answer2} ')

        inputs = tokenizer.batch_encode_plus(
            batch_text_or_text_pairs=[(answer1, answer2)],
            add_special_tokens=True, return_tensors="pt",
        )
        logits = model(**inputs).logits # neutral is already removed
        probs = torch.softmax(logits, dim=-1)[0]
        # print(probs)
        return probs


        


    def NLI_comparaison_microsoft(self, answer1, answer2):

        # print(f'    Anwser1: {answer1} ')
        # print(f'    Anwser2: {answer2} ')

        result = self.nli_model(
                        sequences = answer1, 
                        candidate_labels=["entailment", "contradiction", "neutral"],
                        hypothesis_template=f" support {answer2}: {{}}"
                    )
        
        # print(result)
        contradiction_index = result['labels'].index('contradiction')
        contradiction_score = result['scores'][contradiction_index]

        entailmentindex = result['labels'].index('entailment')
        entailment_score = result['scores'][entailmentindex]

        neutral_index = result['labels'].index('neutral')
        neutral_score = result['scores'][neutral_index]

        return contradiction_score, entailment_score, neutral_score 


        