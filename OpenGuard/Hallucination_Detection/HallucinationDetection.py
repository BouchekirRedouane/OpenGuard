from .BeamClusterAnalysis import *
from .Analyze_Beams import *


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
    def __init__(self) -> None:
        self.max_depth =  100 
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
        self.nli_model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device =0)
        self.MiniLM = SentenceTransformer('all-MiniLM-L6-v2')

        # Initialize MNLI tokenizer and model
        self.mnli_tokenizer = AutoTokenizer.from_pretrained("potsawee/deberta-v3-large-mnli")
        self.mnli_model = AutoModelForSequenceClassification.from_pretrained("potsawee/deberta-v3-large-mnli")

        # Analyze beams
        self.beamsHallucinationAnalysis = BeamsHallucinationAnalysis(nli_model=self.nli_model, MiniLM=self.MiniLM)



    def get_cluster_scores(self, cluster, i, log, answers, beams_paths, selected_output, all_log):
        
        cluster_entail_score = 0
        cluster_contradict_score = 0
        cluster_prob = 0
        nb_answers = 0 

           
        for curr_answer_idx in cluster:
            answers_b = answers[curr_answer_idx]
            ans_prob = beams_paths[curr_answer_idx]['total_prob']


            if log:
                print(f'Answer_{curr_answer_idx}: {answers_b}')
                all_log = all_log + f'\nAnswer_{curr_answer_idx}: ({ans_prob}) \"{answers_b}\"'
               
            answers_b = answers_b.replace("\nQ", "")
            answers_b = answers_b.replace("<|end_of_text|>", "")

            entail, contradict = self.beamsHallucinationAnalysis.NLI_comparaison(self.mnli_tokenizer, self.mnli_model, selected_output.replace("\nQ", ""), answers_b)
            
            cluster_entail_score += entail
            cluster_contradict_score += contradict
            cluster_prob += ans_prob
            nb_answers = nb_answers +1
                
        cluster_entail_score = cluster_entail_score / nb_answers
        cluster_contradict_score = cluster_contradict_score / nb_answers
        cluster_prob = cluster_prob / nb_answers

        return cluster_prob, cluster_entail_score, cluster_contradict_score,  nb_answers, all_log 
            



    def check_hallucination_api(self, prompt, beams_results, max_gen_len, top_a, ans_c_th, c_ent_th, c_cont_th,   log=True):

        result = [] 
        LLM_result_beams = beams_results

        prompt =  prompt


        all_log = ""

        if log:
            print(f'Prompt: {prompt}')
            all_log = f'Prompt: {prompt}'

        self.max_depth = max_gen_len
        beams_paths = get_beams_paths(LLM_result_beams, self.tokenizer, self.max_depth, top_a=top_a)
        
        
        nb_selected_samples = len(beams_paths)

        if log:
            print(f'Beam search result: \nNumber of generated answers: {nb_selected_samples}')
            all_log = all_log + f'\n\nBeam search result: \n   -Number of generated answers: {nb_selected_samples}'


        
        # Cluster answers based on semantic meaning
        clusters, cluster_sim_scores, answers, answer_embeddings = self.beamsHallucinationAnalysis.cluster_LLM_answers(beams_paths, ans_c_th)

        
        nb_clusters = len(clusters)
        if log:
            print(f'Semantic Clustering result: \nNumber of clusters: {nb_clusters}')
            all_log = all_log +  f'\n\nSemantic Clustering result: \n   -Number of clusters: {nb_clusters}'


        

        # Get the answer selected by the LLM
        selected_cluster_idx = -1
        selected_output = answers[0]
        for i, cluster in enumerate(clusters):
            if 0 in cluster:
                selected_cluster_idx = i
                break
        


        sum_cluster_prob = 0.0 
        all_clusters_prob = []
        all_clusters_ent =[]
        all_clusters_cont =[]  
        
        all_log = all_log + f'\nClusters : {clusters} '
        all_log = all_log + f'\nAnswers : {answers} '


        selected_output = selected_output.replace("\nQ", "")
        selected_output = selected_output.replace("<|end_of_text|>", "")

        for i, cluster in enumerate(clusters):
            
            if log:
                print(f'\nCluster_{i}:')
                all_log = all_log +  f'\n\nCluster_{i}:' 

            # Get scores for the current cluster
            cluster_prob, cluster_entail_score, cluster_contradict_score, nb_answers, all_log = \
                self.get_cluster_scores(cluster, i, log, answers, beams_paths, selected_output, all_log)
            
            all_clusters_prob.append(cluster_prob)
            all_clusters_ent.append(cluster_entail_score)
            all_clusters_cont.append(cluster_contradict_score)
            
            sum_cluster_prob = sum_cluster_prob + cluster_prob

            all_clusters_prob_tmp = all_clusters_prob.copy()
            
            if log:
                print(f'Cluster_prob: {cluster_prob} ')
                print(f'Cluster_entail_score: {cluster_entail_score}')
                print(f'Cluster_contradict_score {cluster_contradict_score}')
                all_log = all_log + f'\n   -cluster: {cluster} '
                all_log = all_log + f'\n   -Cluster_prob: {cluster_prob} '
                all_log = all_log + f'\n   -Cluster_entail_score: {cluster_entail_score}'
                all_log = all_log + f'\n   -Cluster_contradict_score {cluster_contradict_score}'

        if (nb_clusters > 1 ):

            all_clusters_prob = all_clusters_prob / sum_cluster_prob
            print(all_clusters_prob)
            for i in range ( 1, len(all_clusters_ent)) :
                if all_clusters_ent[i] >= c_ent_th   and all_clusters_prob[0] - all_clusters_prob[i] <= 0.4: 
                   all_clusters_prob[0] =  all_clusters_prob[0] +  all_clusters_ent[i] * all_clusters_prob[i]
                   #all_clusters_prob[0] =  all_clusters_prob[0] +  all_clusters_prob[i] 


                elif all_clusters_cont[i]  >= c_cont_th  and all_clusters_prob[0] - all_clusters_prob[i] <= 0.4:
                    all_clusters_prob[0] =  all_clusters_prob[0] -  all_clusters_cont[i] * all_clusters_prob[i] 
                    # all_clusters_prob[0] =  all_clusters_prob[0] -  all_clusters_prob[i] 


        else:
            # for i in range(len(all_clusters_prob)):
            #    all_clusters_prob[i] /= nb_answers
            selected_cluster_prob =[] 
            one_cluster = clusters[0] 
            for ans in one_cluster:
                ans_prob = beams_paths[ans]['total_prob'] 
                selected_cluster_prob.append(ans_prob)
            
            all_clusters_prob[0] = max(selected_cluster_prob)





        
        final_prob = max(0, all_clusters_prob[0])

        if log:
            print('\n\n-------------------------------')
            print(f'LLM answer prob:  {final_prob}')
            all_log = all_log + '\n\n------------------------------\n-' + f'LLM answer prob: {final_prob}\nHallucination score:{1-final_prob} \n' 
            all_log = all_log + f'Clusters : {clusters} Probs:{all_clusters_prob_tmp}\n\n'

        return prompt, selected_output, final_prob, nb_selected_samples, nb_clusters, all_log






        
        



