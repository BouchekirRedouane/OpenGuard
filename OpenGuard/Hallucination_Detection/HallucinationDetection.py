from .BeamClusterAnalysis import *
from .Analyze_Beams import *
from .CoVe import *

import pickle
from .utils import *
from .BeamClusterAnalysis import * 
from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import DebertaV2Tokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
import time 



class HallucinationChecker:
    def __init__(self, tokenizer, MiniLM, mnli_tokenizer, mnli_model, llm_generator_instance ) -> None:
        self.max_depth =  100 
        self.tokenizer = tokenizer  #LLM tokenizer 
        self.MiniLM = MiniLM #Used to compute emddings for answers clustering 
        self.mnli_tokenizer = mnli_tokenizer # used for NLI comparaison
        self.mnli_model = mnli_model # used for NLI comparaison 
        self.beamsHallucinationAnalysis = BeamsHallucinationAnalysis(MiniLM=self.MiniLM , nli_model=self.mnli_model, nli_tokenizer = self.mnli_tokenizer)
        self.llm_generator_instance = llm_generator_instance


    
    


    def normalized_geometric_mean(self, probs):
        """Computes the geometric mean of token probabilities using logs,
        normalized to account for answer length, and returns the probability.
        
        The geometric mean is computed as:
        exp((1/n) * sum(log(p_i)))
        """
        if not probs:
            return 0  # Handle empty input
        
        # Compute the sum of log probabilities
        log_sum = np.sum(np.log(probs))
        
        # Compute the normalized geometric mean by exponentiating the average log probability
        return np.exp(log_sum / len(probs))


    def min_prob(self, probs):
        """Computes the minimum probability from a list of token probabilities."""
        if not probs:
            return 0  # Handle empty input
        return min(probs)

    
    def average_prob(self, probs):
        """Computes the average probability of the tokens."""
        if not probs:
            return 0  # Handle empty input
        return sum(probs) / len(probs)
    import numpy as np
    
    

    def normalize_clusters_prob(self, cluster_probs):
        """
        Normalizes the cluster probabilities using the exponential function.
        
        Args:
        cluster_probs (list or np.ndarray): List of probabilities for tokens in the cluster.
        
        Returns:
        np.ndarray: The normalized probabilities.
        """
        # Convert to numpy array if it's not already
        cluster_probs = np.array(cluster_probs)
        
        # Apply the exponential function to each value
        exp_probs = np.exp(cluster_probs)
        
        # Normalize by dividing each value by the sum of exponentiated values
        normalized_probs = exp_probs / np.sum(exp_probs)
        
        return normalized_probs

    def log_transform_and_normalize(self, values):
        """
        Applies a log transformation to each value (using log(x+1)) and then normalizes
        the transformed values so that they sum to 1.
        
        Args:
            values (list or np.ndarray): The input values.
            
        Returns:
            np.ndarray: The normalized probability distribution.
        """
        # Convert to numpy array
        values = np.array(values)
        
        # Apply log transformation: log(x + 1)
        log_values = np.log(values + 1)
        
        # Normalize the log-transformed values so they sum to 1
        normalized_probs = log_values / np.sum(log_values)
        
        return normalized_probs
    
    def entropy(self, probabilities):
        """
        Computes the entropy given a probability distribution.
        
        Args:
            probabilities (list or np.ndarray): Probability distribution values that sum to 1.
            
        Returns:
            float: The entropy computed using -sum(p * log(p)).
        """
        # Convert to numpy array and filter out zeros to avoid log(0)
        probabilities = np.array(probabilities)
        probabilities = probabilities[probabilities > 0]
        
        # Calculate entropy using the natural logarithm
        entropy_value = -np.sum(probabilities * np.log(probabilities))
        return entropy_value

    def compute_naive_entropy(self, tokens_prob):
        """Compute the entropy of token probabilities excluding the first element.  -sum(p * log(p)). """
        probs = np.array(tokens_prob[1:])  # Exclude the first element
        entropy = -np.sum(probs * np.log(probs))
        return entropy



    def get_cluster_scores(self, cluster, i, log, answers, beams_paths, selected_output, all_log, prompt):
        
        cluster_entail_score = 0
        cluster_contradict_score = 0
        nb_answers = 0 
        query = prompt.query 

        cluster_ans_normalized_geometric_mean = [] 
        cluster_ans_min_prob = []
        cluster_ans_average_prob = []
        

        for curr_answer_idx in cluster:
            answers_b = answers[curr_answer_idx]
            ans_probs = beams_paths[curr_answer_idx]['ans_probs']

        

            #answer Length normalization
            ans_normalized_geometric_mean = self.normalized_geometric_mean(ans_probs)
            ans_min_prob = self.min_prob(ans_probs)
            ans_average_prob = self.average_prob(ans_probs)
            
            if log:
                # print(f'Answer_{curr_answer_idx}: {answers_b}')
                all_log = all_log + f'\nAnswer_{curr_answer_idx}: ans_normalized_geometric_mean ({ans_normalized_geometric_mean}) | ans_min_prob ({ans_min_prob}) | ans_average_prob ({ans_average_prob})  \"{answers_b}\"'
               
            answers_b = answers_b.replace("\nQ", "")
            answers_b = answers_b.replace("<|end_of_text|>", "")

            entail, contradict = self.beamsHallucinationAnalysis.NLI_comparaison(selected_output.replace("\nQ", ""), answers_b, query=query)
            
            cluster_entail_score += entail
            cluster_contradict_score += contradict
            nb_answers+=1


            cluster_ans_normalized_geometric_mean.append(ans_normalized_geometric_mean)
            cluster_ans_min_prob.append(ans_min_prob)
            cluster_ans_average_prob.append(ans_average_prob)
                
        cluster_entail_score = cluster_entail_score / nb_answers
        cluster_contradict_score = cluster_contradict_score / nb_answers
        
        return cluster_ans_normalized_geometric_mean, cluster_ans_min_prob, cluster_ans_average_prob, cluster_entail_score, cluster_contradict_score,  nb_answers, all_log 
            



    def check_hallucination_api(self, prompt, beams_results, max_gen_len, top_a, ans_c_th, c_ent_th, c_cont_th, special_ends,   log=True):

        result = [] 
        LLM_result_beams = beams_results

        prompt =  prompt


        all_log = ""

        if log:
            # print(f'Prompt: {prompt}')
            all_log = f'Prompt: {prompt}'

        self.max_depth = max_gen_len

        beams_paths = get_beams_paths(LLM_result_beams, self.tokenizer, self.max_depth, top_a=top_a, special_ends=special_ends)

        # print(f'beams_paths:{beams_paths}')
        
        
        nb_selected_samples = len(beams_paths)

        if log:
            # print(f'Beam search result: \nNumber of generated answers: {nb_selected_samples}')
            all_log = all_log + f'\n\nBeam search result: \n   -Number of generated answers: {nb_selected_samples}'


        
        # Cluster answers based on semantic meaning
        clusters, cluster_sim_scores, answers, answer_embeddings = self.beamsHallucinationAnalysis.cluster_LLM_answers(beams_paths, ans_c_th)

        
        nb_clusters = len(clusters)
        if log:
            # print(f'Semantic Clustering result: \nNumber of clusters: {nb_clusters}')
            all_log = all_log +  f'\n\nSemantic Clustering result: \n   -Number of clusters: {nb_clusters}'


        

        # Get the answer selected by the LLM
        selected_cluster_idx = -1
        selected_output = answers[0]
        for i, cluster in enumerate(clusters):
            if 0 in cluster:
                selected_cluster_idx = i
                break
        
        
        # print(selected_output)
        ans_probs = beams_paths[0]['ans_probs']
        naive_entropy = self.compute_naive_entropy(ans_probs) 
        # print(naive_entropy)

        
        all_clusters_probs = [] # Used to compute the entropy 
        
        all_clusters_ent =[]
        all_clusters_cont =[]  
        
        all_log = all_log + f'\nClusters : {clusters} '
        all_log = all_log + f'\nAnswers : {answers} '


        selected_output = selected_output.replace("\nQ", "")
        selected_output = selected_output.replace("<|end_of_text|>", "")


        support_prob = 0.0
        contradict_prob = 0.0

        for i, cluster in enumerate(clusters):
            
            if log:
                # print(f'\nCluster_{i}:')
                all_log = all_log +  f'\n\nCluster_{i}:' 

            # Get scores for the current cluster
            cluster_ans_normalized_geometric_mean, cluster_ans_min_prob, cluster_ans_average_prob, cluster_entail_score, cluster_contradict_score,  nb_answers, all_log  = \
                self.get_cluster_scores(cluster, i, log, answers, beams_paths, selected_output, all_log, prompt)
            
            
            all_clusters_ent.append(cluster_entail_score)
            all_clusters_cont.append(cluster_contradict_score)
            
            cluster_prob_ngm = np.sum(cluster_ans_normalized_geometric_mean)
            cluster_prob_min = np.sum(cluster_ans_min_prob)
            cluster_prob_avg = np.sum(cluster_ans_average_prob)

            cluster_prob = cluster_prob_ngm 
            cluster_all_prob_avg = np.mean(cluster_ans_normalized_geometric_mean)
            
            
            if log:
                
                all_log = all_log + f'\n   -cluster: {cluster} '
                all_log = all_log + f'\n   -cluster_ans_normalized_geometric_mean: {cluster_ans_normalized_geometric_mean} sum: {cluster_prob_ngm} '
                all_log = all_log + f'\n   -cluster_ans_min_prob: {cluster_ans_min_prob} sum: {cluster_prob_min} '
                all_log = all_log + f'\n   -cluster_ans_average_prob: {cluster_ans_average_prob} sum: {cluster_prob_avg} '
                all_log = all_log + f'\n   -Cluster_entail_score: {cluster_entail_score}'
                all_log = all_log + f'\n   -Cluster_contradict_score {cluster_contradict_score}'
            


            if(i==0):
                support_prob = cluster_prob * cluster_entail_score 
                contradict_prob = cluster_prob * cluster_contradict_score 
                
                # cluster0_prob = (cluster_prob * cluster_entail_score) - (cluster_prob * cluster_contradict_score)
                all_clusters_probs.append(cluster_all_prob_avg)
            
            elif(cluster_entail_score >= c_ent_th):
                support_prob = support_prob + (cluster_prob * cluster_entail_score)
                
                all_clusters_probs[0] = all_clusters_probs[0] + (cluster_all_prob_avg * cluster_entail_score) 
                all_clusters_probs.append(cluster_all_prob_avg * cluster_contradict_score)
            
            elif(cluster_contradict_score >= c_cont_th):
                contradict_prob = contradict_prob + (cluster_prob * cluster_contradict_score)

                all_clusters_probs[0] = all_clusters_probs[0] + (cluster_all_prob_avg * cluster_entail_score) 
                all_clusters_probs.append(cluster_all_prob_avg * cluster_contradict_score)
                
            else:
                support_prob = support_prob + (cluster_prob * cluster_entail_score)
                contradict_prob = contradict_prob + (cluster_prob * cluster_contradict_score)
                
                all_clusters_probs[0] = all_clusters_probs[0] + (cluster_all_prob_avg * cluster_entail_score) 
                all_clusters_probs.append(cluster_all_prob_avg * cluster_contradict_score)



        if (nb_clusters > 1 ):
            
            ratio = support_prob / (support_prob + contradict_prob) 
            hs = 1 - ratio 
            
            # all_clusters_probs_nor = self.normalize_clusters_prob(all_clusters_probs)
            all_clusters_probs_nor = self.log_transform_and_normalize(all_clusters_probs)
            c_entropy = self.entropy(all_clusters_probs_nor)
            
            if log:
                all_log = all_log + '\n\n------------------------------\n-' + f'LLM answer hs: {hs} \n\n' 
                all_log = all_log + f'  support_prob: {support_prob}, contradict_prob: {contradict_prob}, ratio (hs): {ratio}   \n\n' 
                all_log = all_log + f'  all_clusters_probs -- not normalize (for cluster entropy:) {all_clusters_probs}   \n'
                all_log = all_log + f'  log_transform_and_normalize -- normalize (for cluster entropy:) {all_clusters_probs_nor}   \n'
                all_log = all_log + f'  Cluster entropy {c_entropy}   \n\n'
                
            


        else:
            # we will perform COV -- https://arxiv.org/pdf/2309.11495
            CoVe_instance = CoVe(self.llm_generator_instance, query=prompt.query, baseline_response=selected_output,  max_length=self.max_depth)

            verification_questions = CoVe_instance.plan_verification_questions()

            verification_answers = CoVe_instance.execute_verifications(verification_questions= verification_questions)
            
            support_QAs = []
            for question, answer in zip(verification_questions, verification_answers):
                # Format the question-answer pair and add it to support_QAs
                support_QAs.append(f"Question: {question} -> Answer: {answer}")


            final_response = CoVe_instance.generate_final_response(support_QAs)

            hs = 0
            c_entropy = 0
            
            if log:
                all_log += (
                    "\n\n------------------------------\n"
                    f"- BSS generated {nb_selected_samples} samples ({nb_clusters} clusters).\n"
                    "- Hallucination Detection performed CoVe:\n"
                    "  - **Verification Questions:**\n"
                    + "\n".join(f"    • {q}" for q in verification_questions)  # Bullet list format
                    + "\n  - **Verification Answers:**\n"
                    + "\n".join(f"    • {a}" for a in verification_answers)  # Bullet list format
                    + f"\n  - **Final CoVe answer: {final_response}  \n"
                )


                all_log += (
                    "\n\n------------------------------\n"
                    "I would like to use you LLM-as-Judge. Please evaluate if CoVe is correct or not \n "
                    + f"Question: {prompt.query}\n " 
                    + f"LLM answer: {selected_output}\n  "
                    + f"CoVe classify the answer as: {final_response}\n "
                )



            
            '''
            # we will perform COV -- https://arxiv.org/pdf/2309.11495 
            max_length = 100
            cove = CoVe(self.llm_generator_instance, max_length)
            query = prompt.query
            baseline_response= selected_output
            verification_questions = cove.plan_verification_questions(query, baseline_response) 
            verification_answers = cove.execute_verifications(query,verification_questions)

            i = 0 
            CoVe_prompt = cove.generate_final_response(query, baseline_response, verification_answers)

            


            all_log = all_log + '\n\n------------------------------\n' + f'CoVe: \n'
            all_log = all_log + f'** Verification questions: \n' 
            for question in  verification_questions:
                all_log = all_log + f'\n   {question}' 
            all_log = all_log + f'\n** Verification answers: \n' 
            for verification_answer in  verification_answers:
                all_log = all_log + f'\n   {verification_answer}'
            
            all_log = all_log + f"\n\n CoVe_prompt: {CoVe_prompt}"

            entropy = 1 
            '''
        return prompt, selected_output, hs, c_entropy, naive_entropy,  nb_selected_samples, nb_clusters, all_log






        
        



