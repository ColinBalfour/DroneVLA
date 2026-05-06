import sys
# sys.path.insert(0, '/home/cbalfour/.conda/envs/hf/lib/python3.11/site-packages')

import cv2
import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, Qwen3VLModel, Qwen3VLForConditionalGeneration


class CosmosReason2Inference:
    def __init__(
        self,
        model_id: str = "embedl/Cosmos-Reason2-2B-W4A16-Edge2",
        torch_dtype=torch.bfloat16,
        device_map: str = "auto",
        layers_to_keep: list[int] | None = None,
    ):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        #if still struggling with memory, load model on cpu then move to gpu
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map='cpu',
        )
        self.model.lm_head = torch.nn.Identity()
        print('checking prune')
        print('why now this......')
        if layers_to_keep is not None:
            kept = sorted(set(layers_to_keep))
            # Qwen3VLForConditionalGeneration
            #   .model           → Qwen3VLModel
            #     .language_model → Qwen3VLTextModel
            #       .layers       → nn.ModuleList of decoder layers
            text_model = self.model.model.language_model
            all_layers = text_model.layers
            n_total = len(all_layers)
            invalid = [i for i in kept if i < 0 or i >= n_total]
            if invalid:
                raise ValueError(
                    f"layers_to_keep contains out-of-range indices {invalid}. "
                    f"Model has {n_total} decoder layers (0–{n_total - 1})."
                )
            text_model.layers = torch.nn.ModuleList([all_layers[i] for i in kept])
            print(
                f"[CosmosReason2Inference] Pruned decoder: "
                f"keeping {len(kept)}/{n_total} layers: {kept}"
            )
        print('switching to cuda')
        self.model.to('cuda')
        self.model.eval()

    def _build_text_from_prompt(self, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return text

    def _cv2_to_pil(self, image_bgr: np.ndarray) -> Image.Image:
        if not isinstance(image_bgr, np.ndarray):
            raise TypeError("image_bgr must be a numpy.ndarray")

        if image_bgr.ndim == 2:
            # grayscale
            return Image.fromarray(image_bgr).convert("RGB")

        if image_bgr.ndim != 3:
            raise ValueError(f"Expected image with 2 or 3 dims, got shape {image_bgr.shape}")

        if image_bgr.shape[2] == 3:
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            return Image.fromarray(image_rgb)

        if image_bgr.shape[2] == 4:
            image_rgba = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGBA)
            return Image.fromarray(image_rgba).convert("RGB")

        raise ValueError(f"Unsupported channel count: {image_bgr.shape[2]}")

    def preprocess(self, image_bgr: np.ndarray, prompt: str):
        image_pil = self._cv2_to_pil(image_bgr)
        text = self._build_text_from_prompt(prompt)

        inputs = self.processor(
            text=[text],
            images=[image_pil],
            return_tensors="pt",
        )

        device = self.model.device
        for k, v in inputs.items():
            if torch.is_tensor(v):
                inputs[k] = v.to(device)

        return inputs

    @torch.no_grad()
    def get_multimodal_embeddings(
        self,
        image_bgr: np.ndarray,
        prompt: str,
        layer_idx: int = None,
        return_all_hidden_states: bool = False,
        return_inputs: bool = False,
    ):
        """
        Returns fused multimodal embeddings.

        Args:
            image_bgr: cv2 image as numpy array in BGR format
            prompt: user text prompt
            layer_idx:
                None -> final fused embeddings (last_hidden_state)
                int  -> hidden_states[layer_idx]
            return_all_hidden_states:
                if True, also returns all hidden states
            return_inputs:
                if True, also returns processor inputs

        Returns:
            dict with:
                embeddings
                hidden_states (optional)
                inputs (optional)
        """
        inputs = self.preprocess(image_bgr=image_bgr, prompt=prompt)

        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        if layer_idx is None:
            # print("just doing last hidden state")
            embeddings = outputs.hidden_states[-1]
        else:
            embeddings = outputs.hidden_states[layer_idx]

        result = {"embeddings": embeddings}

        if return_all_hidden_states:
            result["hidden_states"] = outputs.hidden_states

        if return_inputs:
            result["inputs"] = inputs

        return result

    @torch.no_grad()
    def get_final_fused_embeddings(self, image_bgr: np.ndarray, prompt: str):
        return self.get_multimodal_embeddings(
            image_bgr=image_bgr,
            prompt=prompt,
            layer_idx=None,
            return_all_hidden_states=False,
            return_inputs=False,
        )["embeddings"]

    @torch.no_grad()
    def get_layer_fused_embeddings(self, image_bgr: np.ndarray, prompt: str, layer_idx: int):
        return self.get_multimodal_embeddings(
            image_bgr=image_bgr,
            prompt=prompt,
            layer_idx=layer_idx,
            return_all_hidden_states=False,
            return_inputs=False,
        )["embeddings"]

    @torch.no_grad()
    def get_inputs(self, image_bgr: np.ndarray, prompt: str):
        return self.preprocess(image_bgr=image_bgr, prompt=prompt)


if __name__ == "__main__":
    import time
    import statistics

    image_bgr = cv2.imread("gapflyt.png")
    if image_bgr is None:
        print("gapflyt.png not found, generating random 480x640 image")
        image_bgr = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    prompt = "Describe the scene."

    print("Loading model...")
    t0 = time.perf_counter()
    infer = CosmosReason2Inference()
    print(f"Model load time: {time.perf_counter() - t0:.2f}s\n")

    # Warm-up (first forward pass is slower due to CUDA JIT / cache cold start)
    print("Warming up...")
    _ = infer.get_final_fused_embeddings(image_bgr, prompt)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Profiling
    N_RUNS = 10
    print(f"Profiling {N_RUNS} inference calls...\n")
    times = []
    for i in range(N_RUNS):
        t0 = time.perf_counter()
        embeds = infer.get_final_fused_embeddings(image_bgr, prompt)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        print(f"  [{i+1:2d}/{N_RUNS}] {elapsed*1000:.1f} ms")

    print(f"\n--- Results (n={N_RUNS}) ---")
    print(f"  mean:   {statistics.mean(times)*1000:.1f} ms")
    print(f"  median: {statistics.median(times)*1000:.1f} ms")
    print(f"  min:    {min(times)*1000:.1f} ms")
    print(f"  max:    {max(times)*1000:.1f} ms")
    print(f"  stdev:  {statistics.stdev(times)*1000:.1f} ms")
    print(f"  → effective max step rate: {1/statistics.mean(times):.1f} steps/sec")
    print(f"\nEmbedding shape: {embeds.shape}")
