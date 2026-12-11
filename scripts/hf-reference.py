import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-0.6B"
OUTPUT = ROOT / "engine" / "src" / "test" / "resources" / "javatinylm" / "engine" / "qwen3-reference.json"
HIDDEN_STRIDE = 16
LOGIT_STRIDE = 593
TOP = 20
NEW_TOKENS = 24

TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "  leading spaces, trailing tabs\t\t\nand\r\nline breaks\n\n\n",
    "Numbers: 1234567890, 3.14159, -42, 1e-9",
    "def add(a, b):\n    return a + b\n",
    "中文分词测试：你好，世界！",
    "日本語とEnglishの混在 text, 한국어도.",
    "Emoji 👋🏽 and symbols ∑ ∫ √ → ≠",
    "Café naïve résumé façade",
    "Don't, won't, I'm, they're, we'll, it's",
    "<|im_start|>user\nHi<|im_end|>\n",
    "<think>\n\n</think>\n\n",
]

CHATS = [
    [{"role": "user", "content": "What is the capital of France?"}],
    [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Name three primary colors."},
    ],
    [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Tell me a joke about compilers."},
    ],
]

FORWARD_TEXT = "The capital of France is"
GENERATION_CHAT = [{"role": "user", "content": "Explain what a hash map is in one paragraph."}]


def short(value):
    return float(format(float(value), ".7g"))


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def ordinary(backend, text):
    normalized = backend.normalizer.normalize_str(text)
    pieces = backend.pre_tokenizer.pre_tokenize_str(normalized)
    return [token.id for piece, _ in pieces for token in backend.model.tokenize(piece)]


def stage(name, tensor, stride):
    rows = tensor.float()
    return {
        "name": name,
        "stride": stride,
        "values": [[short(x) for x in row[::stride].tolist()] for row in rows],
        "norms": [short(x) for x in rows.norm(dim=-1).tolist()],
    }


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    tokenizer_cases = []
    for text in TEXTS:
        ids = tokenizer.encode(text, add_special_tokens=False)
        tokenizer_cases.append(
            {
                "text": text,
                "ids": ids,
                "ordinary_ids": ordinary(tokenizer.backend_tokenizer, text),
                "decoded": tokenizer.decode(ids),
            }
        )

    chat_cases = []
    for messages in CHATS:
        text = render(tokenizer, messages)
        chat_cases.append(
            {"messages": messages, "text": text, "ids": tokenizer.encode(text, add_special_tokens=False)}
        )

    captured = {}

    def keep(name):
        def hook(module, inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            captured[name] = tensor[0].detach().clone()

        return hook

    model.model.embed_tokens.register_forward_hook(keep("embed"))
    for index, layer in enumerate(model.model.layers):
        layer.register_forward_hook(keep(f"layer_{index}"))
    model.model.norm.register_forward_hook(keep("final_norm"))

    forward_ids = tokenizer.encode(FORWARD_TEXT, add_special_tokens=False)
    with torch.no_grad():
        logits = model(torch.tensor([forward_ids])).logits[0]
    names = ["embed"] + [f"layer_{i}" for i in range(len(model.model.layers))] + ["final_norm"]
    stages = [stage(name, captured[name], HIDDEN_STRIDE) for name in names]
    stages.append(stage("logits", logits, LOGIT_STRIDE))
    top = logits[-1].topk(TOP)

    prompt_ids = tokenizer.encode(render(tokenizer, GENERATION_CHAT), add_special_tokens=False)
    prompt = torch.tensor([prompt_ids])
    with torch.no_grad():
        generated = model.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    new_ids = generated[0, len(prompt_ids):].tolist()

    reference = {
        "source": {
            "model": "Qwen/Qwen3-0.6B",
            "revision": (MODEL / "REVISION").read_text().strip(),
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
        "tokenizer": tokenizer_cases,
        "chat": chat_cases,
        "forward": {
            "text": FORWARD_TEXT,
            "ids": forward_ids,
            "stages": stages,
            "argmax": logits.argmax(dim=-1).tolist(),
            "top_ids": top.indices.tolist(),
            "top_values": [short(x) for x in top.values.tolist()],
        },
        "generation": {
            "messages": GENERATION_CHAT,
            "prompt_ids": prompt_ids,
            "ids": new_ids,
            "text": tokenizer.decode(new_ids),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(reference, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {OUTPUT.stat().st_size} bytes, {len(new_ids)} generated tokens")


main()
