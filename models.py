import os
import gc
import numpy as np
import onnxruntime as ort
import onnxruntime_genai as og

class LocalEmbeddingModel:
    """
    Local Embedding Model wrapper for Qwen3 Embedding ONNX model.
    Runs inference using onnxruntime and tokenizes using onnxruntime-genai tokenizer.
    """
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.model_path = os.path.join(model_dir, "model.onnx")
        
        # Initialize ONNX Runtime session
        self.session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
        
        # Load generator model specifically for tokenizer usage
        self.genai_model = og.Model(model_dir)
        self.tokenizer = og.Tokenizer(self.genai_model)
        
        # Qwen3 embedding model config parameters
        self.pad_token_id = 151643
        self.num_layers = 28
        self.num_heads = 8
        self.head_dim = 128

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Generates normalized embeddings for a list of texts.
        """
        if not texts:
            return np.empty((0, 1024), dtype=np.float32)
            
        # Tokenize and create attention masks
        encoded_inputs = [list(self.tokenizer.encode(text)) for text in texts]
        batch_size = len(texts)
        max_len = max(len(ids) for ids in encoded_inputs)
        
        # Prepare inputs with padding
        padded_ids = []
        attention_mask = []
        for ids in encoded_inputs:
            padding_len = max_len - len(ids)
            padded_ids.append(ids + [self.pad_token_id] * padding_len)
            attention_mask.append([1] * len(ids) + [0] * padding_len)
            
        input_ids_np = np.array(padded_ids, dtype=np.int64)
        attention_mask_np = np.array(attention_mask, dtype=np.int64)
        
        # Prepare inputs feed (including required dummy past_key_values)
        input_feed = {
            "input_ids": input_ids_np,
            "attention_mask": attention_mask_np
        }
        
        # Create empty past_key_values tensors (shape: batch_size, num_heads, past_seq_len=0, head_dim)
        dummy_kv = np.zeros((batch_size, self.num_heads, 0, self.head_dim), dtype=np.float32)
        for i in range(self.num_layers):
            input_feed[f"past_key_values.{i}.key"] = dummy_kv
            input_feed[f"past_key_values.{i}.value"] = dummy_kv
            
        # Run ONNX session
        outputs = self.session.run(["hidden_states"], input_feed)
        hidden_states = outputs[0]  # shape: (batch_size, seq_len, 1024)
        
        # Mean Pooling: Sum embeddings divided by mask sum
        mask_expanded = np.expand_dims(attention_mask_np, axis=-1)  # shape: (batch_size, seq_len, 1)
        sum_embeddings = np.sum(hidden_states * mask_expanded, axis=1)  # shape: (batch_size, 1024)
        sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)  # shape: (batch_size, 1)
        
        embeddings = sum_embeddings / sum_mask
        
        # L2 Normalization
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.clip(norms, a_min=1e-9, a_max=None)
        
        return embeddings.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """
        Generates normalized embedding for a single text query.
        """
        embeddings = self.embed_batch([text])
        return embeddings[0]


class LocalChatModel:
    """
    Local LLM generation wrapper using onnxruntime-genai.
    """
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        
        # Auto-patch genai_config.json to disable past_present_share_buffer.
        # This prevents OrtValue shape mismatch Concat node errors on CPU.
        try:
            config_path = os.path.join(model_dir, "genai_config.json")
            if os.path.exists(config_path):
                import json
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                
                if cfg.get("search", {}).get("past_present_share_buffer", False) is not False:
                    cfg["search"]["past_present_share_buffer"] = False
                    with open(config_path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, indent=4)
        except Exception as e:
            print(f"Warning: Failed to patch genai_config.json: {e}")

        self.model = og.Model(model_dir)
        self.tokenizer = og.Tokenizer(self.model)

    def generate_stream(self, prompt, system_prompt: str = None, max_tokens: int = 1024, temperature: float = 0.6, top_k: int = 50, top_p: float = 0.9, repetition_penalty: float = 1.1):
        """
        Generates LLM response in a streaming format.
        Supports both string prompt and list of message dicts (system, user, assistant roles).
        """
        is_phi = "phi" in self.model_dir.lower()
        formatted_prompt = ""

        if isinstance(prompt, list):
            # Qwen / Phi message structure format
            for msg in prompt:
                role = msg["role"]
                content = msg["content"]
                if is_phi:
                    if role in ["system", "user", "assistant"]:
                        formatted_prompt += f"<|{role}|>\n{content}<|end|>\n"
                else:
                    # Qwen ChatML format
                    formatted_prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
            
            # Append final generation prompt
            if prompt and prompt[-1]["role"] == "user":
                if is_phi:
                    formatted_prompt += "<|assistant|>\n"
                else:
                    formatted_prompt += "<|im_start|>assistant\n"
        else:
            # Single prompt string format
            if is_phi:
                if system_prompt:
                    formatted_prompt += f"<|system|>\n{system_prompt}<|end|>\n"
                formatted_prompt += f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
            else:
                if system_prompt:
                    formatted_prompt += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                formatted_prompt += f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            
        # Encode inputs
        input_tokens = self.tokenizer.encode(formatted_prompt)
        
        # Setup generator parameters
        params = og.GeneratorParams(self.model)
        search_opts = {
            "do_sample": True if temperature > 0.0 else False,
            "max_length": len(input_tokens) + max_tokens,
            "repetition_penalty": repetition_penalty
        }
        if temperature > 0.0:
            search_opts["temperature"] = temperature
            search_opts["top_k"] = top_k
            search_opts["top_p"] = top_p
            
        params.set_search_options(**search_opts)
        
        # Generate stream
        generator = og.Generator(self.model, params)
        generator.append_tokens(np.array(input_tokens, dtype=np.int32))
        tokenizer_stream = self.tokenizer.create_stream()
        
        try:
            while not generator.is_done():
                generator.generate_next_token()
                
                # Get newly generated token
                new_token = generator.get_sequence(0)[-1]
                decoded_word = tokenizer_stream.decode(new_token)
                
                # Filter special tags from the stream output
                if decoded_word and not any(tag in decoded_word for tag in ["<|im_end|>", "<|end|>", "<|im_start|>", "<|assistant|>"]):
                    yield decoded_word
        finally:
            # Clean up generator
            del generator
            gc.collect()
