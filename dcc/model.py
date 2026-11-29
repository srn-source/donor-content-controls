"""Thin wrapper around the three VLMs (Qwen3-VL, Gemma 3, InternVL3.5).

Inference is frozen, zero-shot, greedy, bfloat16.
"""
import torch

from .config import CONCISE_SUFFIX, CONTEXT_LABELS, MAX_NEW_TOKENS_BEHAVIOR, MODEL_ALIASES


def detect_family(model_name):
    n = model_name.lower()
    for fam in ("internvl", "qwen", "gemma"):
        if fam in n:
            return fam
    raise ValueError(f"Unsupported model {model_name!r}; expected Qwen3-VL, Gemma 3 or InternVL3.5")


class VLM:
    def __init__(self, model, device="cuda", dtype=torch.bfloat16):
        self.model_name = MODEL_ALIASES.get(model, model)
        self.family = detect_family(self.model_name)
        self.device = device
        from transformers import AutoProcessor
        if self.family == "qwen":
            from transformers import Qwen3VLForConditionalGeneration as cls
        else:
            from transformers import AutoModelForImageTextToText as cls
        print(f"[MODEL] loading {self.model_name} ({self.family})")
        self.model = cls.from_pretrained(self.model_name, dtype=dtype, device_map=device,
                                         attn_implementation="eager").eval()
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.tokenizer = self.processor.tokenizer
        cfg = self.model.config
        self.num_layers = (getattr(getattr(cfg, "text_config", None), "num_hidden_layers", None)
                           or cfg.num_hidden_layers)
        print(f"[MODEL] ready: {self.num_layers} LM blocks")

    # ------------------------------------------------------------------ inputs
    def build_inputs(self, image, question, lang):
        """Chat-formatted inputs for one image and one question. The
        language's concise-answer suffix is appended to the question."""
        text = question + CONCISE_SUFFIX[lang]
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": text}]}]
        if self.family == "qwen":
            from qwen_vl_utils import process_vision_info
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True,
                                                        tokenize=False)
            images, videos = process_vision_info(messages)
            inputs = self.processor(text=[prompt], images=images, videos=videos,
                                    padding=True, return_tensors="pt")
        else:
            inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True,
                                                        tokenize=True, return_dict=True,
                                                        return_tensors="pt")
        return inputs.to(self.device)

    @staticmethod
    def oracle_question(context, question, lang):
        ctx, q = CONTEXT_LABELS[lang]
        return f"{ctx}: {context}\n\n{q}: {question}"

    # -------------------------------------------------------------- generation
    @torch.no_grad()
    def generate_from_inputs(self, inputs, max_new_tokens):
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                  do_sample=False, temperature=0.0)
        new_ids = out[0][inputs["input_ids"].shape[1]:].tolist()
        return self.tokenizer.decode(new_ids, skip_special_tokens=True)

    def generate(self, image, question, lang, max_new_tokens=MAX_NEW_TOKENS_BEHAVIOR):
        return self.generate_from_inputs(self.build_inputs(image, question, lang), max_new_tokens)

    # --------------------------------------------------------------- internals
    def transformer_blocks(self):
        """The LM's list of decoder blocks (path differs across families and
        transformers versions)."""
        for path in (("model", "language_model", "layers"),
                     ("model", "language_model", "model", "layers"),
                     ("language_model", "model", "layers"),
                     ("model", "layers")):
            obj = self.model
            try:
                for p in path:
                    obj = getattr(obj, p)
            except AttributeError:
                continue
            if len(obj) > 0:
                return obj
        raise RuntimeError(f"cannot locate decoder blocks for {self.family}")

    def lm_head_and_norm(self):
        """Unembedding and final normalization, for LogitLens."""
        head = getattr(self.model, "lm_head", None)
        for path in (("model", "language_model", "norm"),
                     ("model", "language_model", "model", "norm"),
                     ("model", "norm")):
            obj = self.model
            try:
                for p in path:
                    obj = getattr(obj, p)
                return head, obj
            except AttributeError:
                continue
        raise RuntimeError(f"cannot locate the final norm for {self.family}")
