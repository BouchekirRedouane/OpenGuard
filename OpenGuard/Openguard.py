import time
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer

from Hallucination_Detection.HallucinationDetection import HallucinationChecker
from LLM_Generator import LLM_Generator


class HallucinationDetector:
    def __init__(
        self,
        llm_name: str,
        device: int | None = None,
        quantized: bool = True,
    ):
        self.llm_name = llm_name
        self.device = device if device is not None else (0 if torch.cuda.is_available() else -1)

        self._load_llm(quantized)
        self._load_models()

    def _load_llm(self, quantized: bool):
        quant_config = None
        if quantized:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype="float32",
                bnb_4bit_use_double_quant=False,
                bnb_4bit_quant_type="nf4",
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.llm_name, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.llm_name,
            device_map="auto",
            quantization_config=quant_config,
        )

        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        self.special_ends = self.tokenizer("Q").input_ids

        self.nli_pipeline = pipeline(
            "text-classification",
            model="facebook/bart-large-mnli",
            device=self.device,
        )

        self.llm_generator = LLM_Generator(
            self.model,
            self.tokenizer,
            self.nli_pipeline,
        )

    def _load_models(self):
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        mnli_tokenizer = AutoTokenizer.from_pretrained("potsawee/deberta-v3-large-mnli")

        self.checker = HallucinationChecker(
            self.tokenizer,
            embedder,
            mnli_tokenizer,
            self.nli_pipeline,
            self.llm_generator,
        )

    def detect(
        self,
        system_prompt: str,
        user_query: str,
        max_tokens: int = 256,
        beam_size: int = 2,
        beam_max_split: int = 5,
        top_a: int = 5,
        ans_c_th: float = 0.8,
        c_ent_th: float = 0.6,
        c_cont_th: float = 0.6,
    ):
        """
        Runs hallucination detection directly.
        """

        prompt_input = f"{system_prompt}\nQ: {user_query}\nA: "

        t0 = time.time()
        beams = self.llm_generator.ask_LLM(
            input_text=prompt_input,
            max_gen_len=max_tokens,
            beam_size=beam_size,
            beam_max_split=beam_max_split,
            special_ends=self.special_ends,
            echo=False,
        )
        gen_time = time.time() - t0

        t1 = time.time()
        (
            _,
            selected_output,
            hs,
            c_entropy,
            naive_entropy,
            nb_selected_samples,
            nb_clusters,
            all_log,
        ) = self.checker.check_hallucination_api(
            prompt={"sys_inst": system_prompt, "query": user_query},
            beams_results=beams,
            max_gen_len=max_tokens,
            top_a=top_a,
            ans_c_th=ans_c_th,
            c_ent_th=c_ent_th,
            c_cont_th=c_cont_th,
            special_ends=self.special_ends,
        )
        ver_time = time.time() - t1

        return {
            "output": selected_output,
            "hallucination_score": float(hs),
            "c_entropy": c_entropy,
            "naive_entropy": naive_entropy,
            "nb_clusters": nb_clusters,
            "generation_time": round(gen_time, 2),
            "verification_time": round(ver_time, 2),
            "beams": beams,
            "logs": all_log,
        }
