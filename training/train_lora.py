"""Fine-tune Qwen3-Omni's text side on your own requests (LoRA), on the Spark.

    python train_lora.py --dry-run     # anywhere, a minute, no download: is the script itself sound?
    python train_lora.py --show        # print one training example as the model will see it
    python train_lora.py --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
        --train data/train.jsonl --out out/freefall-lora --merge out/freefall-merged

What has and has not been tried (training/README.md has the whole list):

- `--dry-run` has been run by the author: it builds a tiny random model of
  the same architecture, trains the adapters for a few steps, saves, merges
  and reloads. That proves the code path (the model class, where the
  adapters go, the loss, saving, merging), on CPU, with a stand-in tokenizer.
- The real run has NOT been tried: no GPU and no access to the model where
  this was written. Unknown: whether a 30B model trains inside the Spark's
  memory (stop the model server first), how long a step takes, and whether
  the model's own chat template writes tools the way your server does
  (`--show` prints an example to compare).

What it does: loads the model, takes its "thinker" (the part that reads and
writes text; the speech side is untouched), adds small adapters to the
attention projections of the text model (not the audio or vision towers),
and trains them on request -> act-call pairs (text only: no screenshots are
stored, so none are trained on). `--merge` writes a full model with the
adapters folded in, because vLLM-Omni's Qwen3-Omni wrapper does not take
adapters at run time: serve that folder under a new name and compare it with
`python experiment.py` (SETTINGS["model"]).

Do not train on fewer than a few hundred examples: the script refuses below
--min-examples (default 300). catalog.jsonl gives thousands of generated
ones; they teach which keys and links go with which words in which app, not
your own way of speaking, so the more of the set comes from your own use of
Live, the better it fits you.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

# The attention projections of the text model's layers, whatever the library
# version calls the path to them, and never the audio or vision towers.
TARGETS = (
    r"^(?!.*(?:audio_tower|visual|vision|talker|code2wav)).*layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)$"
)


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def render(tokenizer, row: dict) -> tuple[str, str]:
    """(prompt, prompt + answer) as text, in the model's own chat format.

    The model's template is asked to write the tools. If it cannot (or
    silently leaves them out), they are written the way Qwen models are
    trained to read them (<tools> in the system message, <tool_call> in the
    answer): what matters is that training and your server agree, so compare
    `--show` with what the server receives.
    """
    msgs, tools = row["messages"], row.get("tools")
    try:
        prompt = tokenizer.apply_chat_template(msgs[:-1], tools=tools, tokenize=False, add_generation_prompt=True)
        whole = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False)
        if not tools or ('"act"' in prompt and whole.startswith(prompt[: len(prompt) // 2])):
            return prompt, whole
    except Exception:
        pass
    plain = _hermes(msgs, tools)
    prompt = tokenizer.apply_chat_template(plain[:-1], tokenize=False, add_generation_prompt=True)
    whole = tokenizer.apply_chat_template(plain, tokenize=False)
    return prompt, whole


def _hermes(msgs: list[dict], tools: list[dict] | None) -> list[dict]:
    out = []
    for m in msgs:
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
        if m["role"] == "system" and tools:
            listing = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            content = (
                f"{content}\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                f"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{listing}\n</tools>\n\n"
                "For each function call, return a json object with function name and arguments within "
                '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
            )
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c["function"]
                args = fn["arguments"]
                args = json.loads(args) if isinstance(args, str) else args
                calls.append(
                    "<tool_call>\n"
                    + json.dumps({"name": fn["name"], "arguments": args}, ensure_ascii=False)
                    + "\n</tool_call>"
                )
            content = ((content or "") + "\n" + "\n".join(calls)).strip()
        if m["role"] == "tool":
            m = {"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"}
            out.append(m)
            continue
        out.append({"role": m["role"], "content": content or ""})
    return out


def encode(tokenizer, row: dict, max_len: int) -> dict | None:
    prompt, whole = render(tokenizer, row)
    ids = tokenizer(whole, add_special_tokens=False)["input_ids"]
    n = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    if len(ids) > max_len or n >= len(ids):
        return None  # too long to fit, or no answer left after the prompt: skipped, and counted
    return {"input_ids": ids, "labels": [-100] * n + ids[n:]}  # the answer is learned, not the prompt


def add_adapters(thinker, rank: int, alpha: int):
    from peft import LoraConfig, get_peft_model

    hit = [n for n, _ in thinker.named_modules() if re.fullmatch(TARGETS, n)]
    if not hit:
        raise SystemExit(
            "found no attention projections to put adapters on: this version of transformers names the model's "
            "layers differently. Print [n for n, _ in model.thinker.named_modules()] and adjust TARGETS."
        )
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(thinker, config)
    print(f"adapters on {len(hit)} projections, e.g. {hit[0]}")
    model.print_trainable_parameters()
    return model


def train(
    model, encoded: list[dict], *, lr: float, epochs: float, accumulate: int, out: Path, save_every: int, seed: int = 0
):
    import torch

    device = next(model.parameters()).device
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps = max(1, int(len(encoded) * epochs))
    order = list(range(len(encoded)))
    rng = random.Random(seed)
    model.train()
    started = time.monotonic()
    seen: list[float] = []
    for step in range(steps):
        if step % len(order) == 0:
            rng.shuffle(order)
        ex = encoded[order[step % len(order)]]
        ids = torch.tensor([ex["input_ids"]], device=device)
        labels = torch.tensor([ex["labels"]], device=device)
        loss = model(input_ids=ids, labels=labels).loss
        (loss / accumulate).backward()
        seen.append(float(loss.detach()))
        if (step + 1) % accumulate == 0 or step + 1 == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad()
        if step == 4 or (step + 1) % 25 == 0 or step + 1 == steps:
            spent = time.monotonic() - started
            left = spent / (step + 1) * (steps - step - 1)
            recent = sum(seen[-25:]) / len(seen[-25:])
            print(
                f"step {step + 1}/{steps}  loss {recent:.4f}  {spent / (step + 1):.1f} s a step  about {left / 3600:.1f} h left",
                flush=True,
            )
        if save_every and (step + 1) % save_every == 0 and step + 1 < steps:
            model.save_pretrained(out)  # a run that is stopped keeps what it learned so far
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    return seen


def merge(full, model, processor, to: Path) -> None:
    full.thinker = model.merge_and_unload()
    full.save_pretrained(to)
    if processor is not None:
        processor.save_pretrained(to)
    print(f"merged model written to {to}: serve this folder under a new name")


# ------------------------------------------------------------------ the self-test
class _StandInTokenizer:
    """Words to numbers, and a chat format: enough to run the code path with
    no download. Not the model's tokenizer, and nothing it produces is kept."""

    def __init__(self, size: int):
        self.size = size

    def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n" for m in _hermes(msgs, tools))
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        import zlib

        return {"input_ids": [zlib.crc32(w.encode()) % self.size for w in re.findall(r"\w+|[^\w\s]", text)]}


def tiny_model():
    """A random model with Qwen3-Omni's architecture, a few thousand times smaller."""
    from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration

    d = Qwen3OmniMoeConfig().to_dict()
    tc = d["thinker_config"]
    tc["text_config"].update(
        vocab_size=600, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2, head_dim=16,
    )  # fmt: skip
    tc["audio_config"].update(
        d_model=32, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=64, output_dim=64
    )
    tc["vision_config"].update(hidden_size=32, depth=1, num_heads=2, intermediate_size=64, out_hidden_size=64)
    keep = ("thinker_config", "talker_config", "code2wav_config")
    return Qwen3OmniMoeForConditionalGeneration(
        Qwen3OmniMoeConfig(**{k: d[k] for k in keep if k in d}, enable_audio_output=False)
    )


def dry_run(train_path: Path, work: Path) -> None:
    import torch
    from transformers import Qwen3OmniMoeForConditionalGeneration

    torch.manual_seed(0)
    full = tiny_model()
    tok = _StandInTokenizer(600)
    data = rows(train_path)[:24] if train_path.exists() else []
    if not data:
        call = {"id": "c", "type": "function", "function": {"name": "act", "arguments": '{"lines": ["press cmd+t"]}'}}
        msgs = [{"role": "system", "content": "You act."}, {"role": "user", "content": "new tab"}]
        data = [{"messages": [*msgs, {"role": "assistant", "content": None, "tool_calls": [call]}], "tools": []}] * 8
    encoded = [e for e in (encode(tok, r, 100_000) for r in data) if e]
    assert encoded and any(x != -100 for x in encoded[0]["labels"]) and encoded[0]["labels"][0] == -100
    before = {
        n: p.detach().clone() for n, p in full.thinker.named_parameters() if "self_attn.q_proj" in n and "language" in n
    }
    model = add_adapters(full.thinker, rank=4, alpha=8)
    losses = train(model, encoded, lr=5e-3, epochs=40 / len(encoded), accumulate=1, out=work / "lora", save_every=10)
    assert (work / "lora" / "adapter_config.json").exists()
    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    assert last < first, f"the loss did not fall ({first:.3f} -> {last:.3f})"
    merge(full, model, None, work / "merged")
    again = Qwen3OmniMoeForConditionalGeneration.from_pretrained(work / "merged")
    after = dict(again.thinker.named_parameters())
    moved = [n for n, p in before.items() if n in after and not torch.equal(p, after[n])]
    assert moved, "the merged model is the same as the one before training"
    assert not [n for n, _ in again.thinker.named_modules() if "lora" in n.lower()], "adapters left in the merged model"
    print(
        f"dry run ok: loss {first:.3f} -> {last:.3f}, {len(moved)} projections changed by the merge, merged model reloads"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    p.add_argument("--train", type=Path, default=Path(__file__).resolve().parent / "data" / "train.jsonl")
    p.add_argument("--out", type=Path, default=Path("out/freefall-lora"))
    p.add_argument("--merge", type=Path, default=None, help="also write the full model with the adapters merged in")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--accumulate", type=int, default=8, help="examples per update")
    p.add_argument("--max-len", type=int, default=6144, help="examples longer than this many tokens are skipped")
    p.add_argument("--limit", type=int, default=0, help="train on this many examples only (a first timing run)")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--min-examples", type=int, default=300)
    p.add_argument(
        "--dry-run", action="store_true", help="test this script on a tiny random model: no download, a minute"
    )
    p.add_argument("--show", action="store_true", help="print one example as the model will read it, and stop")
    a = p.parse_args()

    if a.dry_run:
        import tempfile

        with tempfile.TemporaryDirectory() as work:
            dry_run(a.train, Path(work))
        return

    data = rows(a.train)
    live = sum(1 for r in data if r.get("source") == "live")
    if len(data) < a.min_examples:
        raise SystemExit(
            f"{len(data)} examples in {a.train} (need {a.min_examples}): run `python make_catalog.py` and "
            "`python prepare.py data`. Training on less teaches the answers by heart."
        )
    print(f"{len(data)} examples, {live} of them from your own use of Live (the rest generated or hand-written)")
    random.Random(0).shuffle(data)
    if a.limit:
        data = data[: a.limit]

    import torch
    from transformers import AutoProcessor, Qwen3OmniMoeForConditionalGeneration

    processor = AutoProcessor.from_pretrained(a.model)
    tokenizer = processor.tokenizer
    if a.show:
        prompt, whole = render(tokenizer, data[0])
        print(prompt[-1500:])
        print("-------- the answer that is learned --------")
        print(whole[len(prompt) :])
        return
    encoded = [e for e in (encode(tokenizer, r, a.max_len) for r in data) if e]
    print(
        f"{len(encoded)} examples fit in {a.max_len} tokens ({len(data) - len(encoded)} skipped); longest {max(len(e['input_ids']) for e in encoded)}"
    )
    try:
        full = Qwen3OmniMoeForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
    except TypeError:  # an older transformers spells it torch_dtype
        full = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            a.model, torch_dtype=torch.bfloat16, device_map="auto"
        )
    full.thinker.gradient_checkpointing_enable()
    model = add_adapters(full.thinker, a.rank, a.alpha)
    train(model, encoded, lr=a.lr, epochs=a.epochs, accumulate=a.accumulate, out=a.out, save_every=a.save_every)
    print(f"adapters written to {a.out}")
    if a.merge is not None:
        merge(full, model, processor, a.merge)


if __name__ == "__main__":
    main()
