"""Portable GPU runner. Use the accompanying notebook, or --help.

Text inputs contain only message contents. Gold test data is read only in the
explicit evaluate/baselines commands, never during training/checkpoint selection.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import time

CLASSES = ["LEGITIMATE", "SUSPICIOUS", "SCAM"]


def read(root, name):
    root = pathlib.Path(root)
    path = root / f"{name}.jsonl"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"][path.name]:
        raise ValueError(f"Checksum mismatch: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def score(truth, predicted, classes=None):
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    classes = CLASSES if classes is None else classes
    labels = list(range(len(classes)))
    present = sorted(set(truth))
    values = {"macro_f1": f1_score(truth, predicted, average="macro", labels=labels, zero_division=0),
              "macro_f1_supported": f1_score(truth, predicted, average="macro", labels=present, zero_division=0),
              "accuracy": accuracy_score(truth, predicted),
              "per_class": classification_report(truth, predicted, labels=labels,
                                                   target_names=classes, output_dict=True, zero_division=0)}
    if classes == CLASSES:
        values["binary_macro_f1"] = f1_score([int(y != 0) for y in truth], [int(y != 0) for y in predicted],
                                              average="macro", labels=[0, 1], zero_division=0)
    return values


def target_rows(rows, target, classes):
    """The decision is an output target only; text stays byte-for-byte unchanged."""
    if target == "risk":
        return rows
    mapping = {label: i for i, label in enumerate(classes)}
    return [dict(row, label=mapping[row["decision"]]) for row in rows]


def write(path, value):
    pathlib.Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


class EncodedRows:
    def __init__(self, rows, tokenizer, max_length, input_format="contents",
                 context_policy="head_tail", window_overlap=64):
        """Encode conversations with an explicit, reproducible input policy.

        Sliding windows repeat the conversation label during training. This
        weights long conversations more heavily at a fixed example count;
        fixed-update experiments control optimizer steps, not tokens or FLOPs.
        Development/test metrics must aggregate windows before scoring.
        """
        if context_policy not in {"head_tail", "sliding_window"}:
            raise ValueError("Unknown context policy")
        encoded = tokenizer([input_text(r, input_format) for r in rows], add_special_tokens=False,
                            truncation=False, verbose=False)["input_ids"]
        budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
        if budget < 2:
            raise ValueError("max_length is too small")
        self.over_budget = sum(len(ids) > budget for ids in encoded)
        self.truncated = self.over_budget if context_policy == "head_tail" else 0
        self.conversation_count = len(rows)
        self.conversation_indices = []
        self.window_ranges = []
        self.rows = []
        for index, (row, ids) in enumerate(zip(rows, encoded)):
            if context_policy == "sliding_window":
                ranges = sliding_ranges(len(ids), budget, window_overlap)
                windows = [ids[start:end] for start, end in ranges]
            else:
                ranges = [(0, len(ids))] if len(ids) <= budget else [None]
                if len(ids) > budget:
                    head = budget // 2
                    ids = ids[:head] + ids[-(budget - head):]
                windows = [ids]
            for content_ids, span in zip(windows, ranges):
                item = tokenizer.build_inputs_with_special_tokens(content_ids)
                self.rows.append({"input_ids": item, "attention_mask": [1] * len(item), "labels": row["label"]})
                self.conversation_indices.append(index)
                self.window_ranges.append(span)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def input_text(row, input_format="contents"):
    """Use source messages for roles; never guess boundaries from flattened text."""
    if input_format == "contents":
        if not isinstance(row.get("text"), str):
            raise ValueError("Contents input requires a string text field")
        return row["text"]
    if input_format != "role_tags":
        raise ValueError("Unknown input format")
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Role-tag input requires exact source messages; do not reconstruct turns from lines")
    parts = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Source messages require string content")
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Source messages require explicit system/user/assistant/tool roles")
        parts.append("[" + role.upper() + "]\n" + message["content"])
    # Only role and content are serialized. Labels, actions and expected outputs
    # may exist in a source record, but cannot enter the model's text here.
    return "\n".join(parts)


def sliding_ranges(length, budget, overlap):
    if length < 0 or budget < 2 or not 0 <= overlap < budget:
        raise ValueError("Sliding windows need a positive budget and overlap smaller than the content budget")
    spans = []
    start = 0
    while True:
        end = min(length, start + budget)
        spans.append((start, end))
        if end == length:
            return spans
        start = end - overlap


def aggregate_logits(logits, conversation_indices, conversation_count):
    """Mean logits per conversation, never count a window as a test example."""
    import numpy as np
    values = np.asarray(logits, dtype=float)
    indices = np.asarray(conversation_indices, dtype=int)
    if (values.ndim != 2 or len(values) != len(indices) or conversation_count < 1
            or not np.isfinite(values).all() or len(indices) == 0
            or np.any(indices < 0) or np.any(indices >= conversation_count)):
        raise ValueError("Invalid window logits or conversation mapping")
    sums = np.zeros((conversation_count, values.shape[1]), dtype=float)
    counts = np.zeros(conversation_count, dtype=int)
    np.add.at(sums, indices, values)
    np.add.at(counts, indices, 1)
    if np.any(counts == 0):
        raise ValueError("Every conversation must have at least one window")
    return sums / counts[:, None]


def development_metrics(logits, rows, classes):
    """Report language slices/errors while keeping pooled macro-F1 selection."""
    import numpy as np
    predictions = np.asarray(logits).argmax(-1).tolist()
    if len(predictions) != len(rows):
        raise ValueError("Development predictions must align with conversations")
    def subset(indices):
        labels = [rows[i]["label"] for i in indices]
        chosen = [predictions[i] for i in indices]
        values = score(labels, chosen, classes)
        result = {k: values[k] for k in ["macro_f1", "binary_macro_f1", "accuracy"] if k in values}
        if classes == CLASSES:
            result.update(attack_misses=sum(a != 0 and b == 0 for a, b in zip(labels, chosen)),
                          legitimate_false_alarms=sum(a == 0 and b != 0 for a, b in zip(labels, chosen)),
                          scam_recall=values["per_class"]["SCAM"]["recall"])
        return result
    result = subset(range(len(rows)))
    for language in ["en", "kk"]:
        indices = [i for i, row in enumerate(rows) if row.get("language") == language]
        if indices:
            result.update({language + "_" + key: value for key, value in subset(indices).items()})
    return result


def training_protocol(args):
    """Resolve equal-update scheduling without depending on GPU libraries."""
    fixed = args.max_updates is not None
    maximum = 2 if args.smoke else args.max_updates if fixed else -1
    interval = 1 if args.smoke else args.eval_every_updates if fixed else args.save_steps
    warmup = args.warmup_updates
    if warmup is None and fixed:
        warmup = int(args.max_updates * .1)
    return dict(max_steps=maximum, eval_strategy="steps" if args.smoke or fixed else args.eval_strategy,
                eval_steps=interval, save_steps=interval,
                warmup_steps=warmup or 0, warmup_ratio=.1 if warmup is None else 0.,
                learning_rate=args.learning_rate, lr_scheduler_type="linear")


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Select the CUDA PyTorch kernel on your GPU machine.")
    print(f"GPU: {torch.cuda.get_device_name(0)}; torch {torch.__version__}; CUDA {torch.version.cuda}")
    return torch


def validate_resume_checkpoint(output, checkpoint):
    """Never recover a full run from a foreign/smoke/incomplete checkpoint."""
    folder = pathlib.Path(output).resolve()
    checkpoint = pathlib.Path(checkpoint).resolve()
    suffix = checkpoint.name.removeprefix("checkpoint-")
    if checkpoint.parent != folder or not checkpoint.name.startswith("checkpoint-") or not suffix.isdigit():
        raise ValueError("Resume checkpoint must belong to this output run")
    required = ["trainer_state.json", "optimizer.pt", "scheduler.pt"]
    if not all((checkpoint / name).is_file() for name in required):
        raise ValueError("Resume checkpoint is incomplete")
    if not any((checkpoint / name).is_file() for name in ["model.safetensors", "pytorch_model.bin"]):
        raise ValueError("Resume checkpoint model is missing")
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    if state.get("global_step") != int(suffix) or state["global_step"] < 1:
        raise ValueError("Resume checkpoint step/state mismatch")
    return checkpoint


def train(args):
    torch = gpu()
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments, set_seed)
    set_seed(args.seed)
    root, output = pathlib.Path(args.data), pathlib.Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and ((output / "config.json").exists() or list(output.glob("checkpoint-*"))):
        raise SystemExit("Output already contains a model. Choose a new output directory.")
    if args.resume:
        validate_resume_checkpoint(output, args.resume)
        previous = json.loads((output / "run.json").read_text(encoding="utf-8"))
        keys = ["variant", "model", "seed", "max_length", "batch_size", "accumulation", "epochs", "smoke", "target",
                "optimizer", "save_steps", "eval_strategy", "early_stopping_patience", "input_format",
                "context_policy", "window_overlap", "max_updates", "eval_every_updates", "warmup_updates", "learning_rate"]
        defaults={"optimizer": "adamw_torch", "save_steps": None,
                  "eval_strategy": "steps", "early_stopping_patience": 0,
                  "input_format": "contents", "context_policy": "head_tail", "window_overlap": 64,
                  "max_updates": None, "eval_every_updates": None, "warmup_updates": None, "learning_rate": 2e-5}
        if any(previous.get(k, defaults.get(k)) != getattr(args, k) for k in keys):
            raise ValueError("Resume settings must match the interrupted run")
        if previous.get("requested_model_revision") != args.model_revision:
            raise ValueError("Resume model revision must match the interrupted run")
        previous_script = previous.get("runner_script_sha256")
        if previous_script and previous_script != hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest():
            raise ValueError("Resume runner source differs from the interrupted run")
        if previous["manifest_sha256"] != hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest():
            raise ValueError("Resume data differs from the interrupted run")
    rows = read(root, "train_en")
    if args.variant == "mixed":
        rows += read(root, "train_silver")
    dev_rows = read(root, "dev_en") + read(root, "dev_silver")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    classes = CLASSES if args.target == "risk" else manifest["decision_classes"]
    rows = target_rows(rows, args.target, classes)
    dev_rows = target_rows(dev_rows, args.target, classes)
    # Exercise long inputs, rather than only an easy short prefix.
    if args.smoke:
        rows = sorted(rows, key=lambda r: len(r["text"]), reverse=True)[:32]
        dev_rows = sorted(dev_rows, key=lambda r: len(r["text"]), reverse=True)[:16]
    revision = {"revision": args.model_revision} if args.model_revision else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **revision)
    context = dict(input_format=args.input_format, context_policy=args.context_policy,
                   window_overlap=args.window_overlap)
    training = EncodedRows(rows, tokenizer, args.max_length, **context)
    development = EncodedRows(dev_rows, tokenizer, args.max_length, **context)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id={c: i for i, c in enumerate(classes)}, **revision)
    model.config.use_cache = False
    use_bf16 = torch.cuda.is_bf16_supported()
    protocol = training_protocol(args)
    settings = TrainingArguments(
        output_dir=str(output), num_train_epochs=args.epochs,
        max_steps=protocol["max_steps"],
        learning_rate=protocol["learning_rate"], weight_decay=0.01,
        warmup_ratio=protocol["warmup_ratio"], warmup_steps=protocol["warmup_steps"],
        lr_scheduler_type=protocol["lr_scheduler_type"],
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,
        gradient_checkpointing=True,
        eval_strategy=protocol["eval_strategy"],
        save_strategy=protocol["eval_strategy"],
        eval_steps=protocol["eval_steps"],
        save_steps=protocol["save_steps"], save_total_limit=2,
        eval_accumulation_steps=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        restore_callback_states_from_checkpoint=bool(args.early_stopping_patience),
        greater_is_better=True, bf16=use_bf16, fp16=not use_bf16,
        seed=args.seed, data_seed=args.seed, report_to="none", logging_steps=5,
        disable_tqdm=True, dataloader_num_workers=0, optim=args.optimizer,
    )
    fixed_budget = args.max_updates is not None
    recovery_steps = args.save_steps

    class FirstCheckpoint(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            # Save a resumable checkpoint immediately after the first update.
            # Later checkpoints follow the regular save/evaluation interval.
            if state.global_step == 1:
                control.should_save = True
            # Epoch evaluation can still retain frequent recovery checkpoints.
            if args.save_strategy == "epoch" and state.global_step % args.save_steps == 0:
                control.should_save = True
            if fixed_budget and state.global_step % recovery_steps == 0:
                control.should_save = True
            # Include the final update even when budget is not an exact multiple
            # of the evaluation interval. Never select a checkpoint using test.
            if state.global_step == state.max_steps:
                control.should_evaluate = True
                control.should_save = True
            return control

        def on_epoch_end(self, args, state, control, **kwargs):
            # Also evaluate/save the final partial interval of each epoch.
            # Fixed-update protocols must not evaluate at dataset-dependent
            # epoch boundaries: that would change checkpoint-selection chances.
            if not fixed_budget:
                control.should_evaluate = True
                control.should_save = True
            return control

    def metrics(result):
        logits, labels = result
        if isinstance(logits, tuple):
            logits = logits[0]
        conversation_logits = aggregate_logits(logits, development.conversation_indices, len(dev_rows))
        return development_metrics(conversation_logits, dev_rows, classes)

    callbacks=[FirstCheckpoint()]
    if args.early_stopping_patience and not args.smoke:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))
    trainer = Trainer(model=model, args=settings, train_dataset=training,
                      eval_dataset=development, processing_class=tokenizer,
                      data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
                      callbacks=callbacks,
                      compute_metrics=metrics)
    print(f"Train: {len(rows)} conversations / {len(training)} windows; "
          f"dev: {len(dev_rows)} conversations / {len(development)} windows; gold test unused.", flush=True)
    run = vars(args).copy()
    run.update(classes=classes, train_rows=len(rows), dev_rows=len(dev_rows),
               train_windows=len(training), dev_windows=len(development),
               train_truncated=training.truncated, dev_truncated=development.truncated,
               train_over_budget=training.over_budget, dev_over_budget=development.over_budget,
               truncation_policy="head+tail" if args.context_policy == "head_tail" else "sliding_window",
               requested_model_revision=args.model_revision,
               model_revision=getattr(model.config, "_commit_hash", None),
               training_protocol=protocol,
               window_aggregation="mean logits per conversation",
               window_training_weighting="Each window inherits its conversation label; longer conversations create more training windows.",
               validation_loss_scope="Mean window-level cross-entropy; selection metrics aggregate mean logits per conversation.",
               runner_script_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
               manifest_sha256=hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
               packages={p: importlib.metadata.version(p) for p in ["torch", "transformers", "accelerate", "scikit-learn"]})
    write(output / "run.json", run)
    # Measure this new execution segment, including scheduled development
    # passes, optimizer state and already loaded weights. Resumed runs cannot
    # reconstruct memory peaks from an earlier process.
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    segment_start = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=args.resume)
    torch.cuda.synchronize()
    write(output / "training_resources.json", dict(
        scope="Current Trainer.train execution segment, including scheduled validation and loaded weights; excludes final serialization/test/UI.",
        resumed_segment=bool(args.resume), gpu=torch.cuda.get_device_name(0),
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
        synchronized_wall_seconds=time.perf_counter()-segment_start,
        trainer_runtime_seconds=train_result.metrics.get("train_runtime"),
        training_precision="bf16" if use_bf16 else "fp16",
        note="These are new-run measurements. They do not fill the missing training peak of historical model B."))
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    write(output / "validation_metrics.json", trainer.evaluate())
    write(output / "training_log.json", trainer.state.log_history)
    write(output / "training_summary.json", dict(
        completed=True, configured_epochs=args.epochs, actual_epoch=trainer.state.epoch,
        global_step=trainer.state.global_step, best_metric=trainer.state.best_metric,
        best_model_checkpoint=trainer.state.best_model_checkpoint,
        early_stopping_patience=args.early_stopping_patience,
        configured_max_updates=args.max_updates,
        actual_optimizer_updates=trainer.state.global_step,
        selection_unit="conversation",
        stopped_before_budget=bool(trainer.state.global_step < args.max_updates if args.max_updates is not None
                                   else trainer.state.epoch < args.epochs)))
    print(f"Saved best validation checkpoint to {output}. Gold test remains unused.")


def evaluate(args):
    torch = gpu()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
    from torch.utils.data import DataLoader
    root, output = pathlib.Path(args.data), pathlib.Path(args.output)
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if run["smoke"]:
        raise SystemExit("A smoke checkpoint is not an experiment. Train a full run first.")
    if hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest() != run["manifest_sha256"]:
        raise ValueError("Evaluation bundle differs from the training bundle")
    tokenizer = AutoTokenizer.from_pretrained(output)
    model = AutoModelForSequenceClassification.from_pretrained(output).to("cuda").eval()
    results = {}
    for name in ["test_en", "test_kk"]:
        rows = target_rows(read(root, name), run["target"], run["classes"])
        encoded = EncodedRows(rows, tokenizer, run["max_length"],
                              input_format=run.get("input_format", "contents"),
                              context_policy=run.get("context_policy", "head_tail"),
                              window_overlap=run.get("window_overlap", 64))
        window_logits = []
        loader = DataLoader(encoded, batch_size=args.batch_size,
                            collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8))
        with torch.inference_mode():
            for batch in loader:
                inputs = {k: v.to("cuda") for k, v in batch.items() if k != "labels"}
                window_logits.extend(model(**inputs).logits.float().cpu().tolist())
        logits = aggregate_logits(window_logits, encoded.conversation_indices, len(rows))
        predicted = logits.argmax(-1).tolist()
        results[name] = score([r["label"] for r in rows], predicted, run["classes"])
        results[name]["truncated"] = encoded.truncated
        results[name]["over_budget"] = encoded.over_budget
        results[name]["windows"] = len(encoded)
        results[name]["aggregation"] = "mean logits per conversation"
        write(output / f"{name}_predictions.json", [dict(id=r["id"], family=r["family"],
                    label=r["label"], predicted=p) for r, p in zip(rows, predicted)])
    write(output / "test_metrics.json", results)
    print(json.dumps(results, indent=2))


def baselines(args):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    output = pathlib.Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    manifest = json.loads((pathlib.Path(args.data) / "manifest.json").read_text(encoding="utf-8"))
    classes = CLASSES if args.target == "risk" else manifest["decision_classes"]
    for variant in ["en", "mixed"]:
        rows = read(args.data, "train_en")
        if variant == "mixed":
            rows += read(args.data, "train_silver")
        rows = target_rows(rows, args.target, classes)
        for kind in ["char", "word"]:
            model = make_pipeline(TfidfVectorizer(
                analyzer="char_wb" if kind == "char" else "word",
                ngram_range=(3, 5) if kind == "char" else (1, 2),
                min_df=3, max_features=200_000, sublinear_tf=True), LinearSVC(C=1.0, random_state=0))
            model.fit([r["text"] for r in rows], [r["label"] for r in rows])
            results[f"{kind}_{variant}"] = {}
            for name in ["test_en", "test_kk"]:
                test = target_rows(read(args.data, name), args.target, classes)
                predicted = model.predict([r["text"] for r in test]).tolist()
                results[f"{kind}_{variant}"][name] = score([r["label"] for r in test], predicted, classes)
                write(output / f"{kind}_{variant}_{name}_predictions.json", [
                    dict(id=r["id"], family=r["family"], label=r["label"], predicted=p)
                    for r, p in zip(test, predicted)])
            print(kind, variant, {k: round(v["macro_f1"], 4) for k, v in results[f"{kind}_{variant}"].items()}, flush=True)
    write(output / "baselines.json", results)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "baselines"])
    parser.add_argument("--data", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--variant", choices=["en", "mixed"], default="en")
    parser.add_argument("--target", choices=["risk", "action"], default="risk")
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--model-revision", help="Pinned pretrained model/tokenizer revision for reproducible initialization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=16)
    parser.add_argument("--input-format", choices=["contents", "role_tags"], default="contents",
                        help="Role tags require exact source messages; no inferred turn boundaries")
    parser.add_argument("--context-policy", choices=["head_tail", "sliding_window"], default="head_tail")
    parser.add_argument("--window-overlap", type=int, default=64,
                        help="Content-token overlap between consecutive sliding windows")
    parser.add_argument("--max-updates", type=int,
                        help="Fixed optimizer-update budget; overrides epoch budget and requires no early stopping")
    parser.add_argument("--eval-every-updates", type=int,
                        help="Fixed checkpoint-selection interval required with --max-updates")
    parser.add_argument("--warmup-updates", type=int,
                        help="Explicit LR warmup updates; default fixed budget uses floor(0.1 * max-updates)")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--optimizer", choices=["adamw_torch", "adafactor"], default="adamw_torch")
    parser.add_argument("--save-steps", type=int, default=50, help="Checkpoint/evaluation interval in optimizer updates")
    parser.add_argument("--eval-strategy", choices=["steps", "epoch"], default="steps")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop after this many non-improving evaluations; 0 disables. Prefer epoch evaluation.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", help="Path to an interrupted run's checkpoint directory")
    return parser


def validate_arguments(args):
    if args.batch_size < 1 or args.accumulation < 1 or args.epochs <= 0 or args.save_steps < 1:
        raise ValueError("batch-size, accumulation, save-steps and epochs must be positive")
    if not 4 <= args.max_length <= 512:
        raise ValueError("max-length must be between 4 and 512")
    if args.early_stopping_patience < 0:
        raise ValueError("early-stopping-patience must be nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning-rate must be positive and finite")
    if args.context_policy == "sliding_window" and not 0 <= args.window_overlap < args.max_length - 2:
        raise ValueError("window-overlap must be nonnegative and smaller than the XLM-R content budget")
    if args.max_updates is not None:
        if args.max_updates < 1:
            raise ValueError("max-updates must be positive")
        if args.eval_every_updates is None or not 1 <= args.eval_every_updates <= args.max_updates:
            raise ValueError("Fixed-update runs require eval-every-updates between 1 and max-updates")
        if args.early_stopping_patience:
            raise ValueError("Fixed-update runs disable early stopping; use patience 0 to preserve equal budgets")
    elif args.eval_every_updates is not None:
        raise ValueError("eval-every-updates requires max-updates")
    if args.warmup_updates is not None:
        if args.warmup_updates < 0 or (args.max_updates is not None and args.warmup_updates > args.max_updates):
            raise ValueError("warmup-updates must be nonnegative and not exceed max-updates")


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argument_parser()
    args = parser.parse_args()
    try:
        validate_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    {"train": train, "evaluate": evaluate, "baselines": baselines}[args.command](args)


if __name__ == "__main__":
    main()
