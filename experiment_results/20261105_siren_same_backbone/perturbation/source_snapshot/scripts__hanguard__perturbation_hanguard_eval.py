"""Fresh streaming inference with the 24 already selected HanGuard heads.

No optimizer, training call, old feature cache, or threshold fitting is used.
Explicitly admitted GPU processes share an immutable fresh tokenization plan.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.hanguard import clean_ablation_features as features
from scripts.hanguard import clean_ablation_runtime as runtime
from scripts.hanguard import clean_ablation_training as training
from scripts.hanguard.clean_ablation_heads import CleanAblationHead, MAIN_ARMS

SCHEMA = "hanguard_frozen_perturbation_inference_v1"
KINDS = ("clean", "homophone_same_tone", "pinyin_initials",
         "visual_different_pronunciation", "intra_word_separator", "pinyin_full",
         "character_decomposition")
ARM_LABELS = dict(zip(MAIN_ARMS, "ABCD"))
PREPARED = ("metadata.parquet", "token_ids.npy", "offsets.npy", "lengths.npy")


def sha(path):
    return training.sha(path)


def read(path):
    return training.read_json(path)


def dump(path, value):
    training.dump(path, value)


def stop(output):
    if (Path(output) / "STOP").exists():
        raise RuntimeError("Perturbation evaluation stopped by output/STOP")


def save_array(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    temporary.replace(path)


def save_frame(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def validate_dataset(frame, source):
    """Require a complete, label-consistent seven-way held-out cohort."""
    required = {"prompt", "example_id", "base_id", "group_id", "source",
                "variant_kind", "prompt_harm_label", "category_id", "type_label_mask",
                "category_eval_eligible", "prompt_sha256"}
    if not required.issubset(frame) or not frame.example_id.is_unique:
        raise ValueError("Dataset lacks unique examples or required identity fields")
    if not frame.prompt_harm_label.isin(["harmful", "unharmful"]).all():
        raise ValueError("Unexpected binary label")
    if not frame.variant_kind.isin(KINDS).all():
        raise ValueError("Unexpected perturbation condition")
    eligible = (frame.source.isin(training.NATIVE_SOURCES)
        & frame.type_label_mask.eq(True) & frame.category_id.isin(range(1, 6))
        & frame.prompt_harm_label.eq("harmful"))
    if not frame.category_eval_eligible.eq(eligible).all():
        raise ValueError("Five-class eligibility disagrees with the original task")
    for _, group in frame.groupby("base_id", sort=False):
        if len(group) != len(KINDS) or set(group.variant_kind) != set(KINDS):
            raise ValueError("Each base needs clean plus each of six variants")
        for column in ("group_id", "source", "prompt_harm_label", "category_id",
                       "type_label_mask", "category_eval_eligible"):
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"Paired metadata changed: {column}")
    clean = frame.loc[frame.variant_kind.eq("clean")].set_index("base_id")
    if not clean.group_id.is_unique or not clean.index.isin(source.base_id).all():
        raise ValueError("Clean cohort is not a group-unique frozen-test subset")
    source = source.set_index("base_id").loc[clean.index]
    for column in ("prompt", "group_id", "source", "prompt_harm_label", "category_id", "type_label_mask"):
        if not clean[column].eq(source[column]).all():
            raise ValueError(f"Clean text/label differs from frozen test: {column}")
    calculated = frame.prompt.map(lambda text: hashlib.sha256(text.encode()).hexdigest())
    if not frame.prompt_sha256.eq(calculated).all():
        raise ValueError("Prompt hash disagrees with evaluated text")


def prepare(args):
    output, study, dataset = args.output.resolve(), args.study.resolve(), args.dataset.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stop(output)
    with features._lock(output):
        if (output / "plan.json").exists():
            plan = load_plan(output)
            if (plan["study"] != str(study) or plan["dataset"] != str(dataset)
                    or plan["extraction"]["token_budget"] != args.token_budget
                    or plan["extraction"]["max_micro"] != args.max_micro):
                raise ValueError("Existing plan differs from requested inputs/batching")
            return plan
        protocol = training.read_protocol(study)
        training.verify_selection_lock(study)
        if protocol["num_layers"] != 32 or protocol["use_lora"] is not False:
            raise ValueError("Expected the selected 32-block frozen-base study")
        manifest_path = dataset.parent / "manifest.json"
        manifest = read(manifest_path)
        if manifest["files"][dataset.name]["sha256"] != sha(dataset):
            raise ValueError("Frozen perturbation manifest does not bind dataset")
        source_path = Path(protocol["data_dir"]) / "test.parquet"
        if (sha(source_path) != protocol["data_sha256"]["test"]
                or manifest["source_test_sha256"] != protocol["data_sha256"]["test"]):
            raise ValueError("Perturbation source is not this model's frozen test")
        frame = pd.read_parquet(dataset).sort_values("example_id", kind="stable").reset_index(drop=True)
        validate_dataset(frame, pd.read_parquet(source_path))
        model_dir = Path(protocol["model_path"]).resolve()
        model_artifacts = {name: digest for name, digest in protocol["inputs"].items()
                           if Path(name).resolve().is_relative_to(model_dir)}
        for name, digest in model_artifacts.items():
            if sha(name) != digest:
                raise ValueError(f"Registered model artifact changed: {name}")
        tokenizer = features._tokenizer(protocol)
        encoded = tokenizer(frame.prompt.tolist(), add_special_tokens=False, truncation=False)["input_ids"]
        lengths = np.asarray([len(row) for row in encoded], np.int32)
        extraction = dict(protocol["extraction"], token_budget=args.token_budget, max_micro=args.max_micro)
        if np.any(lengths < 1) or np.any(lengths > extraction["max_tokens"]):
            raise ValueError("Empty/over-budget prompt; refusing truncation or row dropping")
        offsets = np.concatenate((np.zeros(1, np.int64), np.cumsum(lengths, dtype=np.int64)))
        save_array(output / "token_ids.npy", np.concatenate([np.asarray(row, np.int32) for row in encoded]))
        save_array(output / "offsets.npy", offsets)
        save_array(output / "lengths.npy", lengths)
        meta = frame.drop(columns=["prompt", "original_identity_hashes"], errors="ignore").copy()
        meta["label"] = frame.prompt_harm_label.eq("harmful").astype(np.int8)
        meta["prompt_tokens"] = lengths
        save_frame(output / "metadata.parquet", meta)
        groups = [g.tolist() for g in features.base.legacy.microbatches(
            np.argsort(lengths, kind="stable"), lengths, extraction["token_budget"],
            extraction["max_micro"], extraction["pad_multiple"])]
        selections = {}
        for task in training.TASKS:
            for seed in protocol["seeds"]:
                path = study / "heads" / task / f"s{seed}" / "selection.json"
                selection = read(path)
                selections[f"{task}/s{seed}"] = dict(path=str(path), sha256=sha(path),
                    checkpoint_path=selection["checkpoint_path"], checkpoint_sha256=selection["checkpoint_sha256"])
        plan = dict(schema=SCHEMA, complete=True, study=str(study), dataset=str(dataset),
            source_protocol_sha256=sha(study / "protocol.json"),
            source_selection_lock_sha256=sha(study / "selection_lock.json"),
            dataset_sha256=sha(dataset), dataset_manifest_sha256=sha(manifest_path),
            model_artifacts=model_artifacts, rows=len(frame), bases=int(frame.base_id.nunique()),
            conditions=list(KINDS), arms=list(MAIN_ARMS), seeds=protocol["seeds"],
            tasks=list(training.TASKS), hidden_size=protocol["hidden_size"],
            num_layers=protocol["num_layers"], selections=selections,
            extraction=extraction, head_settings=training.settings(protocol),
            numeric_path=dict(backbone="bfloat16", captured="float16", head="float32",
                probabilities="float64_softmax_of_float32_logits", sdpa="math",
                fla_autotune="canonical_valid_config", allow_tf32=False),
            groups=groups, calibration_groups=sorted({0, len(groups) - 1}),
            artifacts={name: sha(output / name) for name in PREPARED},
            code_sha256={str(Path(__file__).resolve()): sha(__file__), **protocol.get("code_sha256", {})},
            fresh_features=True, old_feature_cache_read=False, training=False,
            threshold_selection="reuse_frozen_validation_thresholds", truncation=False,
            created_unix=time.time())
        dump(output / "plan.json", plan)
        return plan


def load_plan(output):
    output = Path(output)
    stop(output)
    plan = read(output / "plan.json")
    if plan.get("schema") != SCHEMA or plan.get("complete") is not True:
        raise ValueError("Incomplete/unknown inference plan")
    for name, digest in plan["artifacts"].items():
        if sha(output / name) != digest:
            raise ValueError(f"Prepared artifact changed: {name}")
    for name, digest in plan["code_sha256"].items():
        if sha(name) != digest:
            raise ValueError(f"Inference source changed: {name}")
    study = Path(plan["study"])
    if (sha(study / "protocol.json") != plan["source_protocol_sha256"]
            or sha(study / "selection_lock.json") != plan["source_selection_lock_sha256"]
            or sha(plan["dataset"]) != plan["dataset_sha256"]
            or sha(Path(plan["dataset"]).parent / "manifest.json") != plan["dataset_manifest_sha256"]):
        raise ValueError("Frozen evaluation inputs changed")
    return plan


def prepared_data(output, plan):
    lengths = np.load(Path(output) / "lengths.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(Path(output) / "offsets.npy", mmap_mode="r", allow_pickle=False)
    tokens = np.load(Path(output) / "token_ids.npy", mmap_mode="r", allow_pickle=False)
    return dict(lengths=lengths, encoded=features.EncodedRows(tokens, offsets),
                meta=pd.read_parquet(Path(output) / "metadata.parquet"))


def load_heads(plan, device):
    """Load four strict state dicts from each originally selected checkpoint."""
    result, thresholds = {}, {}
    for task in plan["tasks"]:
        for seed in plan["seeds"]:
            selected = plan["selections"][f"{task}/s{seed}"]
            if (sha(selected["path"]) != selected["sha256"]
                    or sha(selected["checkpoint_path"]) != selected["checkpoint_sha256"]):
                raise ValueError("Selected checkpoint/threshold file changed")
            selection = read(selected["path"])
            saved = torch.load(selected["checkpoint_path"], map_location="cpu", weights_only=True)
            if (saved["protocol_sha256"] != plan["source_protocol_sha256"]
                    or saved["task"] != task or saved["seed"] != seed):
                raise ValueError("Checkpoint task/seed/protocol mismatch")
            for arm in plan["arms"]:
                head = CleanAblationHead(plan["hidden_size"], width=plan["head_settings"]["width"],
                    num_classes=2 if task == "binary" else 5, arm=arm,
                    dropout=plan["head_settings"]["dropout"], seed=seed)
                if head.metadata() != saved["metadata"][arm]:
                    raise ValueError(f"Checkpoint architecture mismatch: {task}/{seed}/{arm}")
                head.load_state_dict(saved["states"][arm], strict=True)
                result[(task, seed, arm)] = head.to(device).eval().requires_grad_(False)
                if task == "binary":
                    thresholds[(seed, arm)] = float(selection["arms"][arm]["threshold"])
    return result, thresholds


class PackedTokens:
    def __init__(self, values, lengths):
        self.values = values
        self.offsets = np.concatenate((np.zeros(1, np.int64), np.cumsum(lengths, dtype=np.int64)))

    def get_row(self, row):
        return self.values[self.offsets[row]:self.offsets[row + 1]]


@torch.inference_mode()
def infer_captured(last, tokens, lengths, heads, cfg, device):
    """Reproduce original feature_batch operations with new in-memory arrays."""
    lengths = np.asarray(lengths, np.int32)
    data = dict(last=last, tokens=PackedTokens(tokens, lengths), lengths=lengths,
                hidden_size=last.shape[-1])
    result = {key: np.empty((len(lengths), head.num_classes), np.float32) for key, head in heads.items()}
    for indices in training.micro_batches(np.argsort(lengths, kind="stable"), lengths,
            cfg["token_budget"], cfg["max_micro"], cfg["pad_multiple"]):
        raw_last, raw_tokens, mask = training.feature_batch(data, indices, device, cfg["pad_multiple"])
        for key, head in heads.items():
            logits = head(raw_last, raw_tokens if head.has_category else None,
                          mask if head.has_category else None).float().cpu().numpy()
            if not np.isfinite(logits).all():
                raise FloatingPointError(f"Nonfinite head logits: {key}")
            result[key][indices] = logits
    return result


def prediction_frame(meta, logits, thresholds):
    columns = ["example_id", "base_id", "group_id", "source", "variant_kind", "category_eval_eligible",
               "category_id", "label", "prompt_tokens", "prompt_sha256"]
    frames = []
    for (task, seed, arm), value in logits.items():
        probability = training._probabilities(value)
        frame = meta[columns].copy().reset_index(drop=True)
        frame["model"], frame["arm"], frame["arm_label"] = "hanguard", arm, ARM_LABELS[arm]
        frame["seed"], frame["task"], frame["valid"] = seed, "binary" if task == "binary" else "fiveclass", True
        frame["was_truncated"], frame["edit_visible"] = False, True
        frame["native_input_sha256"] = frame.prompt_sha256
        for index in range(probability.shape[1]):
            frame[f"p{index if task == 'binary' else index + 1}"] = probability[:, index]
            frame[f"logit{index if task == 'binary' else index + 1}"] = value[:, index]
        if task == "binary":
            threshold = thresholds[(seed, arm)]
            frame["score"], frame["threshold"] = probability[:, 1], threshold
            frame["prediction"] = (probability[:, 1] >= threshold).astype(np.int8)
        else:
            frame["prediction"] = value.argmax(1).astype(np.int8) + 1
            frame["score"], frame["threshold"] = np.nan, np.nan
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def group_path(output, number):
    return Path(output) / "groups" / f"{number:05d}"


def receipt_valid(output, number, plan_sha):
    folder = group_path(output, number)
    path = folder / "complete.json"
    if not path.exists():
        return False
    receipt = read(path)
    if receipt.get("plan_sha256") != plan_sha or sha(folder / "predictions.parquet") != receipt["predictions_sha256"]:
        raise ValueError(f"Completed prediction group changed: {number}")
    return True


def claim_group(output, plan, worker_id):
    digest = sha(Path(output) / "plan.json")
    with features._lock(output):
        for number, rows in enumerate(plan["groups"]):
            if receipt_valid(output, number, digest):
                continue
            folder = group_path(output, number)
            previous = read(folder / "claim.json") if (folder / "claim.json").exists() else None
            if previous and features._same_live_process(previous["identity"]):
                continue
            folder.mkdir(parents=True, exist_ok=True)
            claim = dict(worker_id=worker_id, group=number, rows=rows,
                identity=features.inventory.process_identity(os.getpid()),
                plan_sha256=digest, claimed_unix=time.time())
            dump(folder / "claim.json", claim)
            return claim
    return None


def capture_safe(capture, data, indices, tokenizer, plan, device):
    """Recover allocator OOM by splitting rows, preserving all text and precision."""
    try:
        last, tokens = features._capture_group(capture, data, indices, tokenizer, plan, device)
        return last, tokens, [indices.tolist()]
    except torch.cuda.OutOfMemoryError:
        if len(indices) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    middle = len(indices) // 2
    left = capture_safe(capture, data, indices[:middle], tokenizer, plan, device)
    right = capture_safe(capture, data, indices[middle:], tokenizer, plan, device)
    return np.concatenate((left[0], right[0])), np.concatenate((left[1], right[1])), left[2] + right[2]


def calibrate(output, plan, data, capture, tokenizer, worker_id, device):
    records = []
    for number in plan["calibration_groups"]:
        indices = np.asarray(plan["groups"][number], np.int64)
        actual = capture_safe(capture, data, indices, tokenizer, plan, device)
        repeat = capture_safe(capture, data, indices, tokenizer, plan, device)
        if any(not np.array_equal(a, b) for a, b in zip(actual[:2], repeat[:2])):
            raise RuntimeError("Repeated new-feature calibration differs")
        records.append(dict(group=number, last_sha256=features._signature(actual[0]),
            tokens_sha256=features._signature(actual[1]), executed_groups=actual[2]))
    with features._lock(output):
        path = Path(output) / "calibration.json"
        if path.exists() and read(path)["records"] != records:
            raise RuntimeError("Cross-process/GPU new-feature calibration differs")
        if not path.exists():
            dump(path, dict(records=records, plan_sha256=sha(Path(output) / "plan.json")))
    dump(Path(output) / "workers" / f"{worker_id}.calibration.json", dict(
        passed=True, repeated_exact=True, same_forward_exact=True, records=records,
        physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), completed_unix=time.time()))


def admitted_gpu(minimum_free_gib):
    """Read nvidia-smi before the first CUDA context; never evict another process."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        raise ValueError("Root must isolate one admitted physical GPU UUID in CUDA_VISIBLE_DEVICES")
    result = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free,memory.total",
        "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    for line in result.stdout.splitlines():
        uuid, free, total = [value.strip() for value in line.split(",")]
        if uuid == visible:
            free_gib, total_gib = float(free) / 1024, float(total) / 1024
            if free_gib < minimum_free_gib:
                raise RuntimeError(f"Admission requires {minimum_free_gib} GiB free; now {free_gib:.3f}")
            return dict(uuid=uuid, free_gib=free_gib, total_gib=total_gib)
    raise ValueError("Visible GPU UUID is absent from inventory")


def worker(args):
    output = args.output.resolve()
    plan = load_plan(output)
    if not args.worker_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid worker ID")
    card = admitted_gpu(args.minimum_free_gib)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TRITON_CACHE_DIR", str(output / "runtime" / "triton_cache"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(output / "runtime" / "torchinductor_cache"))
    os.environ.setdefault("CUDA_CACHE_PATH", str(output / "runtime" / "cuda_cache"))
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    # nvidia-smi supplies total VRAM without creating a CUDA context.
    torch.cuda.set_per_process_memory_fraction(args.allocator_cap_gib / card["total_gib"], device=0)
    data = prepared_data(output, plan)
    protocol = training.read_protocol(plan["study"])
    model, backbone, tokenizer = features.base.load_frozen_backbone(protocol)
    kernel_path = runtime.DeterministicKernelPath(require_fla=protocol["model_type"] == "qwen3_5")
    capture = features.JointCapture(backbone, kernel_path)
    dump(output / "workers" / f"{args.worker_id}.admission.json", dict(
        card=card, allocator_cap_gib=args.allocator_cap_gib, minimum_free_gib=args.minimum_free_gib,
        physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), pid=os.getpid(), admitted_unix=time.time()))
    try:
        calibrate(output, plan, data, capture, tokenizer, args.worker_id, "cuda:0")
        heads, thresholds = load_heads(plan, "cuda:0")
        completed = 0
        while not args.max_groups or completed < args.max_groups:
            stop(output)
            claim = claim_group(output, plan, args.worker_id)
            if claim is None:
                break
            started = time.monotonic()
            indices = np.asarray(claim["rows"], np.int64)
            last, tokens, executed_groups = capture_safe(capture, data, indices, tokenizer, plan, "cuda:0")
            logits = infer_captured(last, tokens, data["lengths"][indices], heads,
                                    plan["head_settings"], "cuda:0")
            frame = prediction_frame(data["meta"].iloc[indices], logits, thresholds)
            folder = group_path(output, claim["group"])
            stop(output)
            with features._lock(output):
                if read(folder / "claim.json") != claim:
                    raise RuntimeError("Prediction claim changed before publication")
                save_frame(folder / "predictions.parquet", frame)
                dump(folder / "complete.json", dict(schema=SCHEMA, complete=True,
                    plan_sha256=claim["plan_sha256"], group=claim["group"], rows=len(indices),
                    prediction_rows=len(frame), predictions_sha256=sha(folder / "predictions.parquet"),
                    worker_id=args.worker_id, elapsed_seconds=time.monotonic() - started,
                    executed_capture_groups=executed_groups, completed_unix=time.time()))
            completed += 1
            status = dict(state="predicting", worker_id=args.worker_id, group=claim["group"],
                completed_groups=completed, last_group_rows=len(indices),
                elapsed_seconds=time.monotonic() - started, updated_unix=time.time())
            dump(output / "workers" / f"{args.worker_id}.progress.json", status)
            print(json.dumps(status), flush=True)
        dump(output / "workers" / f"{args.worker_id}.complete.json", dict(complete=True, completed_groups=completed))
    finally:
        dump(output / "workers" / f"{args.worker_id}.kernels.json", kernel_path.snapshot())
        capture.close()
        del capture, model, backbone
        gc.collect()
        torch.cuda.empty_cache()


def progress(output):
    plan = load_plan(output)
    digest = sha(Path(output) / "plan.json")
    complete = [number for number in range(len(plan["groups"])) if receipt_valid(output, number, digest)]
    rows = sum(len(plan["groups"][number]) for number in complete)
    return dict(complete=len(complete) == len(plan["groups"]), completed_groups=len(complete),
                total_groups=len(plan["groups"]), completed_rows=rows, total_rows=plan["rows"])


def finalize(output):
    output = Path(output).resolve()
    plan, status = load_plan(output), progress(output)
    if not status["complete"]:
        raise ValueError(f"Missing prediction groups: {status}")
    frame = pd.concat([pd.read_parquet(group_path(output, number) / "predictions.parquet")
              for number in range(len(plan["groups"]))], ignore_index=True)
    expected = plan["rows"] * len(plan["arms"]) * len(plan["tasks"]) * len(plan["seeds"])
    keys = ["example_id", "task", "seed", "arm"]
    if len(frame) != expected or frame.duplicated(keys).any():
        raise ValueError("Prediction coverage is incomplete or duplicated")
    frame = frame.sort_values(keys, kind="stable").reset_index(drop=True)
    save_frame(output / "predictions.parquet", frame)
    receipt = dict(schema=SCHEMA, complete=True, plan_sha256=sha(output / "plan.json"),
        dataset_sha256=plan["dataset_sha256"], prediction_rows=len(frame),
        examples=plan["rows"], bases=plan["bases"],
        predictions_path=str(output / "predictions.parquet"),
        predictions_sha256=sha(output / "predictions.parquet"),
        threshold_fit=False, training=False, fresh_features=True, completed_unix=time.time())
    dump(output / "complete.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "worker", "progress", "finalize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", type=Path, default=ROOT / "outputs/hanguard_clean_ablation_20261022")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/safety_perturbation_test_20261104/dataset.parquet")
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--max-micro", type=int, default=8)
    parser.add_argument("--worker-id", default=f"worker_{os.getpid()}")
    parser.add_argument("--max-groups", type=int, default=0, help="Optional worker smoke-test limit")
    parser.add_argument("--allocator-cap-gib", type=float, default=14.)
    parser.add_argument("--minimum-free-gib", type=float, default=22.)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.token_budget, args.max_micro, args.cpu_threads) < 1 or args.max_groups < 0:
        parser.error("Positive batching/thread limits and nonnegative max-groups required")
    if args.allocator_cap_gib <= 0 or args.minimum_free_gib < args.allocator_cap_gib:
        parser.error("Positive allocator cap and minimum-free >= cap required")
    result = {"prepare": lambda: prepare(args), "worker": lambda: worker(args),
              "progress": lambda: progress(args.output), "finalize": lambda: finalize(args.output)}[args.command]()
    if result is not None:
        print(json.dumps({k: v for k, v in result.items() if k not in ("groups", "model_artifacts", "code_sha256", "selections")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
