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
        
        # print(cluster_scores)
        return clusters, cluster_scores, answers, answer_embeddings


    def format_input(self, query, answer):
        """
        Format the input with a clear separation of the query and the answer.
        """
        return f"Question: {query}\nAnswer: {answer}"

    def extract_scores(self, nli_result):
        """
        Given an NLI result (list of dicts), extract entailment and contradiction scores.
        This version uses a case-insensitive check for the labels.
        """
        entailment_score = next((item["score"] for item in nli_result if item["label"].upper() == "ENTAILMENT"), None)
        contradiction_score = next((item["score"] for item in nli_result if item["label"].upper() == "CONTRADICTION"), None)
        return entailment_score, contradiction_score

    
    def NLI_comparaison(self, answer1, answer2, query):
        # query = ""
        '''
        text_pairs = [(query + " " + answer1, query + " " + answer2)]

        inputs = self.nli_tokenizer.batch_encode_plus(
            batch_text_or_text_pairs=text_pairs,
            add_special_tokens=True, 
            padding=True, 
            truncation=True,
            return_tensors="pt",
        )

        logits = self.nli_model(**inputs).logits 
        probs = torch.softmax(logits, dim=-1)[0]
        return probs
        '''

        """
        Compare two complete answers to the same query and return entailment and contradiction scores.
        """
        premise = self.format_input(query, answer1)
        hypothesis = self.format_input(query, answer2)
        
        # Use dictionary input with keys "text" and "text_pair" and enable padding/truncation.
        results = self.nli_model(
            [{"text": premise, "text_pair": hypothesis}],
            truncation=True,
            padding=True,
            return_all_scores=True
        )
        # results[0] is a list of dicts with scores for each label.
        entailment_score, contradiction_score = self.extract_scores(results[0])
        return entailment_score, contradiction_score




        


        