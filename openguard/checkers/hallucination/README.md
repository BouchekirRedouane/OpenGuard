# OpenGuard White-Box Hallucination Detection: 
## Hallucination Detection in LLMs via Beam Search Sampling and Semantic Consistency Analysis (BSS)

### Overview  
This module implements a white-box hallucination detection mechanism for Large Language Models (LLMs) by leveraging **Beam Search Sampling (BSS)** and **Semantic Consistency Analysis**. It systematically detects factual hallucinations by generating multiple candidate answers, clustering them based on semantic similarity, and applying **Natural Language Inference (NLI)** to assess entailment and contradictions.

### Key Features  
- **Beam Search Sampling (BSS):** Generates multiple plausible responses to analyze uncertainty in LLM outputs.  
- **Semantic Clustering:** Groups responses based on similarity and evaluates consistency.  
- **Natural Language Inference (NLI):** Assesses entailment and contradiction relationships among generated responses.  
- **Hallucination Scoring:** Computes a quantitative measure of hallucination probability by integrating token probability and semantic similarity metrics.  
- **Chain-of-Verification (CoVe):** Provides self-consistency checks when only a single response is generated.  

## Methodology  
![Architecture](Architecture_HD.png)

1. **Beam Search Sampling (BSS):** Generates multiple candidate responses when uncertainty is detected in token generation.  
2. **Semantic Clustering:** Groups answers based on similarity and assigns cluster scores.  
3. **NLI-Based Validation:** Checks entailment and contradiction relationships.  
4. **Hallucination Scoring:** Computes a hallucination score using:  
   ```math
   H_s = 1 - \frac{S^+}{S^+ + S^-}
   ```
   where \( S^+ \) represents agreement scores and \( S^- \) denotes contradiction scores.  
5. **CoVe (Single-Answer Verification):** If only one answer is generated, the model self-checks by generating verification questions and validating consistency.  






## Evaluation  
The module is evaluated using the **Llama3-8B model** on the **TruthfulQA** dataset, achieving:  
- **Precision:** 0.87 (multi-answer detection)  
- **AUROC:** 0.81 (multi-answer detection)  
- **Precision:** 0.64 (single-answer verification)  
- **Accuracy:** 0.71 (single-answer verification)  

![Results](AUC_res_comparaison.png)

## References  
[Bouchekir et al., 2025] R. Bouchekir, et al. *"Hallucination Detection in LLMs via Beam Search Sampling and Semantic Consistency Analysis."*  
**2025 55th Annual IEEE/IFIP International Conference on Dependable Systems and Networks Workshops (DSN-W)**. IEEE, 2025.
