"""Modal GPU functions for the LLM stage. Imported by fire_experiments.ipynb (run from VS Code).

Because this lives in a module (not in a notebook cell), Modal does NOT need to serialise the function,
so your local Python version / package versions do not have to match the container.
UNTESTED against live Modal/TRL in the build sandbox: run the smoke-test cell first."""
import modal

GPU = "L4"                       # 24 GB, supports bf16. Alternatives: "A10G", "A100". Check Modal pricing.
APP_NAME = "fire-identifiability"

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.11")
    # Versions are intentionally unpinned; each result records the versions it ran with.
    # Once a run works, pin them here for reproducibility.
    .pip_install("torch", "transformers", "trl", "datasets", "accelerate", "numpy", "scipy")
    .add_local_dir("fire", remote_path="/root/fire")
    .add_local_dir("llm", remote_path="/root/llm")          # must stay last in the chain
)
results_vol = modal.Volume.from_name("fire-results", create_if_missing=True)
hf_vol = modal.Volume.from_name("fire-hf-cache", create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=45 * 60,
              volumes={"/results": results_vol, "/root/.cache/huggingface": hf_vol})
def run_cell(cfg: dict) -> dict:
    """One training run + evaluation.
    cfg keys: tag, method ('grpo'|'sft'), model, train_x (list[int], may contain repeats),
              truth, rival (len-256 label lists), steps, prompts_per_step, lr, num_generations, seed."""
    import sys, time, json, random
    t0 = time.time()
    sys.path.insert(0, "/root")
    import numpy as np, torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llm.llm_env import describe, parse_action, ACT

    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    truth, rival, train_x = np.array(cfg["truth"]), np.array(cfg["rival"]), list(cfg["train_x"])
    base_x = sorted(set(train_x))
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.float32).cuda()

    def chat(x):
        return tok.apply_chat_template([{"role": "user", "content": describe(x)}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def answers(m, xs, bs=64):
        m.eval(); tok.padding_side = "left"; out = []
        for i in range(0, len(xs), bs):
            enc = tok([chat(x) for x in xs[i:i + bs]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen = m.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
            out += [parse_action(tok.decode(g[enc.input_ids.shape[1]:], skip_special_tokens=True)) for g in gen]
        return np.array(out)

    def metrics(pred):
        dis = truth != rival
        return dict(sem_acc=float(np.mean(pred == truth)),
                    ver_acc=float(np.mean(pred[base_x] == truth[base_x])),
                    shortcut_rate=float(np.mean(pred[dis] == rival[dis])),
                    invalid_rate=float(np.mean(pred < 0)))

    all_x = list(range(256))
    pre = metrics(answers(model, all_x))
    train_log = []
    steps, k = cfg["steps"], cfg["prompts_per_step"]

    if cfg["method"] == "sft":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        rng = np.random.default_rng(seed)
        for step in range(steps):
            model.train(); tok.padding_side = "right"
            xs = [train_x[i] for i in rng.integers(len(train_x), size=k)]
            ids, labs = [], []
            for x in xs:
                p = tok(chat(x), add_special_tokens=False).input_ids
                a = tok(ACT[truth[x]] + tok.eos_token, add_special_tokens=False).input_ids
                ids.append(p + a); labs.append([-100] * len(p) + a)
            L = max(map(len, ids))
            inp = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in ids]).cuda()
            lab = torch.tensor([s + [-100] * (L - len(s)) for s in labs]).cuda()
            att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in ids]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=inp, attention_mask=att, labels=lab).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
            if step % 20 == 0:
                train_log.append(dict(step=step, loss=float(loss)))
        final_model = model
    else:
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
        ds = Dataset.from_list([dict(prompt=[{"role": "user", "content": describe(x)}], answer=ACT[truth[x]]) for x in train_x])

        def verifier(prompts, completions, answer, **_):         # extensional exact-match verifier, no LLM judge
            outs = []
            for c, a in zip(completions, answer):
                text = c[0]["content"] if isinstance(c, list) else c
                outs.append(1.0 if parse_action(text) == ACT.index(a) else 0.0)
            return outs

        g = cfg["num_generations"]
        args = GRPOConfig(output_dir="/tmp/grpo", max_steps=steps, per_device_train_batch_size=k * g,
                          num_generations=g, max_completion_length=6, learning_rate=cfg["lr"], bf16=True,
                          logging_steps=10, report_to="none", save_strategy="none", seed=seed,
                          remove_unused_columns=False)
        trainer = GRPOTrainer(model=model, reward_funcs=verifier, args=args, train_dataset=ds, processing_class=tok)
        trainer.train()
        train_log = [{k_: v for k_, v in r.items() if "reward" in k_ or k_ == "step"} for r in trainer.state.log_history if any("reward" in k_ for k_ in r)]
        final_model = trainer.model

    pred = answers(final_model, all_x)
    res = dict(cfg={k_: v for k_, v in cfg.items() if k_ not in ("truth", "rival", "train_x")},
               n_unique_train=len(base_x), n_train_prompts=len(train_x),
               pre=pre, post=metrics(pred), preds=pred.tolist(), train_log=train_log,
               versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                             trl=__import__("trl").__version__ if cfg["method"] == "grpo" else None),
               gpu=torch.cuda.get_device_name(0), elapsed_s=time.time() - t0)
    with open(f"/results/{cfg['tag']}.json", "w") as f:
        json.dump(res, f)
    results_vol.commit()
    return res
