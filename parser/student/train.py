"""parser/student/train.py

Fine-tunes the student parser on (input, json_label) pairs.

LoRA training uses chunked selective vocabulary projection:
the transformer processes the complete sequence, while vocabulary
logits and cross-entropy are computed only at supervised positions.

Chunk gradients are accumulated at the hidden-state level, followed
by one backward pass through the transformer per training batch.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as functional
import yaml
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from parser.semantic.dataset import (
    StudentBatchCollator,
    StudentDataset,
    split_pairs,
    validate_student_pair,
    verify_split_overlap,
)
from parser.student import checkpoint, distributed
from parser.student.student_prompt import STUDENT_PROMPT

if TYPE_CHECKING:
    from parser.ontology.catalog import OntologyCatalog


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------


def load_config(
    config_path: str = "configs/parser_config/student_config.yaml",
) -> dict:
    with open(config_path, encoding="utf-8") as file:
        return yaml.safe_load(file)  # type: ignore[no-any-return]


# ── Load training data ────────────────────────────────────────────────────────


def load_pairs(
    train_file: str,
    *,
    catalog: OntologyCatalog | None = None,
) -> list[dict]:
    train_path = Path(train_file)

    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_file}")

    pairs = []

    with open(train_path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                pair = json.loads(line)
                validate_student_pair(pair, catalog=catalog)
            except ValueError as error:
                raise ValueError(
                    f"Invalid pair at {train_path}:{line_number}: {error}"
                ) from error

            pairs.append(pair)

    print(f"  Loaded {len(pairs)} pairs from {train_file}")
    return pairs


def _catalog_training_prompt_version(catalog):
    """Return the active combined student prompt version."""

    from parser.student.student_prompt import build_student_prompt_spec

    return build_student_prompt_spec(
        "Checkpoint compatibility.",
        catalog=catalog,
    ).version


# ── LoRA setup ────────────────────────────────────────────────────────────────


def apply_lora(model, lora_config: dict):
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as error:
        raise ImportError("Install peft: pip install peft") from error

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_config.get("r", 16),
        lora_alpha=lora_config.get("alpha", 32),
        lora_dropout=lora_config.get("dropout", 0.05),
        target_modules=lora_config.get(
            "target_modules",
            ["q_proj", "v_proj", "k_proj", "o_proj"],
        ),
        bias="none",
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    return model


# ---------------------------------------------------------------------
# Model components and devices
# ---------------------------------------------------------------------


def _get_causal_lm_components(model):
    """Get the causal LM, transformer backbone, LM head and embeddings."""

    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model

    backbone = getattr(causal_lm, "model", None)
    lm_head = causal_lm.get_output_embeddings()
    embeddings = causal_lm.get_input_embeddings()

    if backbone is None or lm_head is None or embeddings is None:
        raise NotImplementedError(
            "Chunked loss requires a causal LM exposing its transformer "
            "backbone, input embeddings and output embeddings. "
            f"Received: {type(causal_lm).__name__}"
        )

    return causal_lm, backbone, lm_head, embeddings


def _get_input_device(model) -> torch.device:
    """Return the device containing the input embedding layer."""

    _, _, _, embeddings = _get_causal_lm_components(model)
    return embeddings.weight.device


def _move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


# ---------------------------------------------------------------------
# Supervised hidden states
# ---------------------------------------------------------------------


def _get_supervised_hidden_states(
    backbone,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Process the complete sequence and select supervised causal positions."""

    backbone_kwargs = {
        "input_ids": batch["input_ids"],
        "use_cache": False,
        "return_dict": True,
    }

    if "attention_mask" in batch:
        backbone_kwargs["attention_mask"] = batch["attention_mask"]

    if "position_ids" in batch:
        backbone_kwargs["position_ids"] = batch["position_ids"]

    outputs = backbone(**backbone_kwargs)

    hidden_states = outputs.last_hidden_state

    # Hidden state at position t predicts the token at position t+1.
    shifted_hidden = hidden_states[:, :-1, :]
    shifted_labels = batch["labels"][:, 1:].to(hidden_states.device)

    target_mask = shifted_labels != -100

    selected_hidden = shifted_hidden[target_mask]
    selected_labels = shifted_labels[target_mask]

    if selected_labels.numel() == 0:
        raise ValueError("Batch contains no supervised target tokens.")

    return selected_hidden, selected_labels


# ---------------------------------------------------------------------
# Chunked selective vocabulary loss
# ---------------------------------------------------------------------


def chunked_causal_lm_loss(
    model,
    batch: dict[str, torch.Tensor],
    chunk_size: int = 128,
    *,
    backward: bool = False,
) -> tuple[torch.Tensor, int, int]:
    """Calculate loss using chunked supervised-token vocabulary projection.

    The transformer processes the complete input sequence once.

    Only hidden states corresponding to supervised target tokens are
    projected into vocabulary space.

    For LoRA training, the vocabulary head is frozen. We calculate
    each chunk's gradient with respect to its hidden states, accumulate
    those gradients, and backpropagate through the transformer once.

    Returns:
        Mean supervised-token loss.
        Number of supervised target tokens.
        Number of correct predictions.
    """

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size < 1
    ):
        raise ValueError("loss_chunk_size must be a positive integer.")

    if backward and not torch.is_grad_enabled():
        raise RuntimeError("Training backward requested while gradients are disabled.")

    _, backbone, lm_head, _ = _get_causal_lm_components(model)

    # Hidden-state accumulation assumes the vocabulary head is frozen.
    trainable_head_parameters = [
        parameter for parameter in lm_head.parameters() if parameter.requires_grad
    ]

    if backward and trainable_head_parameters:
        raise NotImplementedError(
            "Chunked hidden-state gradient accumulation requires a "
            "frozen vocabulary head. The current LoRA configuration "
            "must not train the output head."
        )

    # One complete transformer forward pass.
    selected_hidden, selected_labels = _get_supervised_hidden_states(
        backbone,
        batch,
    )

    token_count = selected_labels.numel()

    hidden_device = selected_hidden.device
    head_device = next(lm_head.parameters()).device

    total_loss = torch.zeros(
        (),
        dtype=torch.float32,
        device=head_device,
    )

    total_correct = 0

    hidden_gradient: torch.Tensor | None = None

    if backward:
        hidden_gradient = torch.zeros(
            selected_hidden.shape,
            dtype=torch.float32,
            device=hidden_device,
        )

    # Project only supervised positions, in chunks.
    for start in range(0, token_count, chunk_size):
        end = min(start + chunk_size, token_count)

        chunk_hidden = selected_hidden[start:end].to(head_device)
        chunk_labels = selected_labels[start:end].to(head_device)

        chunk_logits = lm_head(chunk_hidden)

        chunk_loss_sum = functional.cross_entropy(
            chunk_logits.float(),
            chunk_labels,
            reduction="sum",
        )

        total_loss = total_loss + chunk_loss_sum.detach().float()

        with torch.no_grad():
            predictions = chunk_logits.argmax(dim=-1)

            total_correct += (predictions == chunk_labels).sum().item()

        if backward:
            # Stop gradient calculation at this hidden-state chunk.
            chunk_gradient = torch.autograd.grad(
                outputs=chunk_loss_sum,
                inputs=chunk_hidden,
                retain_graph=False,
                create_graph=False,
            )[0]

            if hidden_gradient is None:
                raise RuntimeError("Hidden-state gradient buffer was not initialized.")

            hidden_gradient[start:end].add_(
                chunk_gradient.detach().to(
                    device=hidden_device,
                    dtype=torch.float32,
                )
            )

            del chunk_gradient

        del chunk_hidden
        del chunk_labels
        del chunk_logits
        del chunk_loss_sum

    # One backward pass through the transformer.
    if backward:
        if hidden_gradient is None:
            raise RuntimeError("Hidden-state gradient buffer was not initialized.")

        torch.autograd.backward(
            selected_hidden,
            grad_tensors=hidden_gradient.to(dtype=selected_hidden.dtype),
        )

        del hidden_gradient

    mean_loss = (total_loss / token_count).detach()

    return mean_loss, token_count, total_correct


# ---------------------------------------------------------------------
# Standard loss for full fine-tuning
# ---------------------------------------------------------------------


def standard_causal_lm_step(
    model,
    batch: dict[str, torch.Tensor],
    *,
    backward: bool = False,
) -> tuple[torch.Tensor, int, int]:
    """Standard full-logit loss for full fine-tuning."""

    outputs = model(**batch)

    loss = outputs.loss

    labels = batch["labels"]
    shifted_labels = labels[:, 1:]
    predictions = outputs.logits[:, :-1, :].argmax(dim=-1)

    # Drop the model's logits before backward; autograd keeps only the
    # float32 copy the loss needs.
    del outputs

    mask = shifted_labels != -100

    correct = (predictions == shifted_labels) & mask

    token_count = mask.sum().item()
    correct_count = correct.sum().item()

    if backward:
        (loss * token_count).backward()

    return loss.detach(), token_count, correct_count


# ---------------------------------------------------------------------
# Save model
# ---------------------------------------------------------------------


def save_model(
    model,
    tokenizer,
    output_dir: str,
    metadata: dict,
    *,
    state_dict: dict | None = None,
) -> None:
    """Save model, tokenizer and training metadata.

    ``state_dict`` replaces the model's own weights, e.g. the full weights
    gathered from fsdp shards.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_path, state_dict=state_dict)
    tokenizer.save_pretrained(output_path)

    with open(
        output_path / "training_metadata.json",
        "w",
        encoding="utf-8",
    ) as meta_file:
        json.dump(metadata, meta_file, indent=2)

    print(f"\n  Model saved to: {output_dir}")
    print("  Files saved:")

    # List files only; the checkpoint folder is deleted after saving.
    for file_path in sorted(path for path in output_path.iterdir() if path.is_file()):
        size = file_path.stat().st_size / 1024

        if size > 1024:
            print(f"    - {file_path.name} ({size / 1024:.1f} MB)")
        else:
            print(f"    - {file_path.name} ({size:.1f} KB)")


# ---------------------------------------------------------------------
# Generation evaluation
# ---------------------------------------------------------------------


def evaluate(
    model_dir: str,
    test_sentences: list[str] | None = None,
    max_tokens: int = 3072,
) -> None:
    """Generate and validate predictions for supplied sources."""

    from parser.semantic.semantic_parser import DistilledSemanticParser

    if not test_sentences:
        raise ValueError(
            "Supply explicit evaluation sources; no synthetic default benchmark"
        )

    parser = DistilledSemanticParser.from_pretrained(
        model_dir,
        max_new_tokens=max_tokens,
    )

    valid = 0

    for sentence in test_sentences:
        try:
            result = parser.parse(sentence)
            print(result.model_dump_json())
            valid += 1

        except (ValueError, RuntimeError) as error:
            print(f"Rejected prediction: {error}")

    print(f"Validated documents: {valid}/{len(test_sentences)}")
    print("No expected labels supplied; semantic accuracy was not measured.")


# ---------------------------------------------------------------------
# Main training
# ---------------------------------------------------------------------


def _positive_int(settings: dict, key: str, default: int) -> int:
    value = settings.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return int(value)


def _non_negative_number(settings: dict, key: str, default: float) -> float:
    value = settings.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{key} must be a non-negative number (0 disables it)")
    return float(value)


def _shard_with_fsdp(model, context: distributed.ParallelContext):
    """Shard each transformer block, then the rest, across the GPUs (FSDP2)."""
    from torch.distributed.fsdp import fully_shard

    block_names = set(getattr(model, "_no_split_modules", None) or [])
    blocks = [
        module for module in model.modules() if type(module).__name__ in block_names
    ]
    if not blocks:
        raise NotImplementedError(
            f"fsdp needs the transformer block class of {type(model).__name__}; "
            "the model does not declare _no_split_modules"
        )
    for block in blocks:
        fully_shard(block)
    fully_shard(model)
    return model


def _training_device(model, method: str) -> torch.device:
    """Return where single-process batches go (layers may span GPUs)."""
    if method == "lora":
        return _get_input_device(model)

    model_device = getattr(model, "device", None)

    if model_device is None:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")

    return torch.device(model_device)


def train(
    train_file: str = "data/student_train.jsonl",
    config_path: str = "configs/parser_config/student_config.yaml",
    output_dir: str | None = None,
    method: str = "full",
    val_file: str | None = None,
    *,
    parallel: str | None = None,
    resume: bool = True,
) -> str:
    """Train the student on the available hardware.

    With two or more GPUs this starts one process per GPU (see
    ``parser.student.distributed``) and returns once they finish. A training
    checkpoint is written regularly; rerunning the same command after a crash
    resumes from it unless ``resume`` is False.
    """
    context = distributed.initialize()
    try:
        with contextlib.ExitStack() as stack:
            if not context.is_main:
                # One progress log is enough; other ranks still report errors.
                devnull = stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
                stack.enter_context(contextlib.redirect_stdout(devnull))
            output = _train(
                context,
                train_file=train_file,
                config_path=config_path,
                output_dir=output_dir,
                method=method,
                val_file=val_file,
                parallel=parallel,
                resume=resume,
            )
    finally:
        distributed.shutdown(context)
    return output


def _train(
    context: distributed.ParallelContext,
    *,
    train_file: str,
    config_path: str,
    output_dir: str | None,
    method: str,
    val_file: str | None,
    parallel: str | None,
    resume: bool,
) -> str:
    config = load_config(config_path)

    from parser.ontology.catalog import load_manifest_catalog
    from parser.semantic.schema import SEMANTIC_CONTRACT_VERSION

    # Configuration validation.
    contract_version = config["data"].get("contract_version")

    if contract_version != SEMANTIC_CONTRACT_VERSION:
        raise ValueError(
            f"Student training requires contract version "
            f"{SEMANTIC_CONTRACT_VERSION}"
        )

    manifest = config["data"].get("ontology_bundle_manifest")

    if not isinstance(manifest, str) or not manifest.strip():
        raise ValueError("Document training requires ontology_bundle_manifest")

    base_model = config["student"]["base_model"]
    val_split = config["data"]["val_split"]

    max_length = config["data"]["max_length"]

    if max_length == "auto":
        max_length = None

    train_cfg = config["training"]
    lora_cfg = config.get("lora", {})

    accumulation_steps = _positive_int(train_cfg, "gradient_accumulation_steps", 1)
    chunk_size = _positive_int(train_cfg, "loss_chunk_size", 128)
    checkpoint_every_updates = train_cfg.get("checkpoint_every_updates", 50)

    if (
        isinstance(checkpoint_every_updates, bool)
        or not isinstance(checkpoint_every_updates, int)
        or checkpoint_every_updates < 0
    ):
        raise ValueError(
            "checkpoint_every_updates must be a non-negative integer (0 disables it)"
        )

    checkpoint_every_minutes = _non_negative_number(
        train_cfg, "checkpoint_every_minutes", 30
    )
    requested = distributed.validate_strategy(
        parallel if parallel is not None else train_cfg.get("parallel", "auto")
    )

    bf16 = train_cfg.get("bf16", False)

    if not isinstance(bf16, bool):
        raise ValueError("bf16 must be a boolean")

    if output_dir is None:
        output_dir = config["student"]["output_dir"]

    # Two or more GPUs: hand the run to one process per GPU.
    if not context.distributed:
        processes = distributed.processes_to_launch(requested)
        if processes > 1:
            arguments = [
                "--train-file",
                str(train_file),
                "--config",
                str(config_path),
                "--output-dir",
                str(output_dir),
                "--method",
                method,
                "--parallel",
                requested,
            ]
            if val_file is not None:
                arguments += ["--val-file", str(val_file)]
            if not resume:
                arguments.append("--no-resume")
            distributed.launch(processes, arguments)
            return output_dir

    catalog, _ = load_manifest_catalog(Path(manifest))

    training_prompt_version = _catalog_training_prompt_version(catalog)

    use_bf16 = bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # One precision for all ranks: it sets the model dtype and the memory
    # estimate, so BF16 only if every GPU supports it.
    use_bf16 = bool(distributed.smallest_across_ranks(context, int(use_bf16)))

    if bf16 and not use_bf16:
        print("  BF16 is unavailable on at least one device; using float32")

    seed = train_cfg.get("seed", 42)
    torch.manual_seed(seed)

    # Split accumulation across GPUs; rounded up when it does not divide evenly.
    local_accumulation = max(1, math.ceil(accumulation_steps / context.world_size))

    # Training header.
    print("\n" + "=" * 70)
    print("STUDENT PARSER TRAINING")
    print("=" * 70)

    print(f"  Method:          {method}")
    print(f"  Base model:      {base_model}")
    print(f"  Training data:   {train_file}")
    print(f"  Output dir:      {output_dir}")
    print(f"  Processes:       {context.world_size} ({context.device.type})")

    if accumulation_steps % context.world_size:
        print(
            f"  Note: {accumulation_steps} accumulation steps do not split evenly "
            f"over {context.world_size} GPUs; each GPU uses {local_accumulation}"
        )

    if method == "lora":
        print("  Loss computation: " "Chunked selective supervised-token projection")
        print(f"  Loss chunk size:  {chunk_size}")

    # STEP 1: Load training data.
    print("\nSTEP 1: Loading training data")

    all_pairs = load_pairs(train_file, catalog=catalog)

    if not all_pairs:
        raise ValueError(f"No valid pairs found in {train_file}")

    if val_file is not None:
        train_pairs = all_pairs
        val_pairs = load_pairs(val_file, catalog=catalog)

    else:
        train_pairs, val_pairs, _ = split_pairs(
            all_pairs,
            train_ratio=1 - val_split,
            val_ratio=val_split,
            test_ratio=0,
            seed=seed,
        )

    verify_split_overlap(train_pairs, val_pairs, [])

    print(f"  Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    # STEP 2: Load tokenizer.
    print("\nSTEP 2: Loading tokenizer")

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # STEP 3: Build datasets.
    print("\nSTEP 3: Building datasets")

    train_dataset = StudentDataset(
        train_pairs,
        tokenizer,
        max_length,
        catalog=catalog,
    )

    val_dataset = StudentDataset(
        val_pairs,
        tokenizer,
        max_length,
        catalog=catalog,
    )

    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    required_length = max(
        getattr(dataset, "required_max_length", 0)
        for dataset in (train_dataset, val_dataset)
    )

    context_limit = getattr(tokenizer, "model_max_length", None)

    if isinstance(context_limit, int) and required_length > context_limit:
        raise ValueError(
            f"Document pairs need {required_length} tokens; "
            f"tokenizer context limit is {context_limit}"
        )

    print(f"  Longest complete prompt and label: {required_length} tokens")

    if not train_dataset:
        raise ValueError(
            "No training examples fit max_length; increase it or check the data"
        )

    if val_pairs and not val_dataset:
        raise ValueError(
            "No validation examples fit max_length; increase it or check the data"
        )

    collator = StudentBatchCollator(tokenizer.pad_token_id)

    # Dataloaders. Sample order depends only on seed and epoch, so a resumed run
    # sees the same order.
    effective_batch = train_cfg["batch_size"] * local_accumulation * context.world_size
    print(f"  Examples per optimizer update: {effective_batch}")

    shuffle_generator = torch.Generator()
    loader_options = {
        "batch_size": train_cfg["batch_size"],
        "collate_fn": collator,
        "pin_memory": context.device.type == "cuda",
    }

    if context.distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=context.world_size,
            rank=context.rank,
            shuffle=True,
            seed=seed,
        )
        # Own generator, so starting an epoch does not draw from the global
        # random state that dropout uses (needed for an exact resume).
        train_loader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            generator=shuffle_generator,
            **loader_options,
        )
        # Like the training sampler, this repeats up to (GPUs - 1) examples so
        # every GPU runs the same number of batches.
        val_loader = DataLoader(
            val_dataset,
            sampler=DistributedSampler(
                val_dataset,
                num_replicas=context.world_size,
                rank=context.rank,
                shuffle=False,
            ),
            **loader_options,
        )
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            generator=shuffle_generator,
            **loader_options,
        )
        val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    def start_epoch(epoch: int) -> None:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        else:
            shuffle_generator.manual_seed(seed + epoch)

    # STEP 4: Choose the parallel strategy and load the model.
    estimate = None

    if (
        context.distributed
        and context.device.type == "cuda"
        and method == "full"
        and requested == "auto"
    ):
        estimate = distributed.estimate_full_finetune(
            base_model,
            bytes_per_value=2 if use_bf16 else 4,
            sequence_length=required_length,
            batch_size=train_cfg["batch_size"],
            world_size=context.world_size,
            # The smallest GPU decides, so all ranks pick the same strategy.
            gpu_memory_bytes=distributed.smallest_across_ranks(
                context, torch.cuda.get_device_properties(context.device).total_memory
            ),
        )

    strategy = distributed.choose_strategy(
        requested,
        method=method,
        context=context,
        estimate=estimate,
    )

    print(f"\n  Parallel strategy: {strategy}")

    if estimate is not None:
        print(
            f"  Full fine-tuning memory per GPU: about {estimate.replica_gib:.1f} GiB "
            f"as a replica, {estimate.sharded_gib:.1f} GiB sharded "
            f"(GPU has {estimate.gpu_gib:.1f} GiB)"
        )
        if not estimate.sharded_fits():
            fixes = (
                "use LoRA, a shorter max_length or batch_size 1"
                if train_cfg["batch_size"] > 1
                else "use LoRA or a shorter max_length"
            )
            print(
                "  Warning: this may run out of GPU memory even when sharded. "
                "Most of it is the loss over the vocabulary logits of one batch: "
                f"{fixes}."
            )

    print("\nSTEP 4: Loading base model")

    load_options: dict = {
        "torch_dtype": torch.bfloat16 if use_bf16 else torch.float32,
    }

    if strategy == "single":
        load_options["device_map"] = "auto"
    elif strategy == "ddp":
        load_options["device_map"] = {"": str(context.device)}
    # fsdp: load on the CPU; sharding moves each shard to its GPU.

    model = AutoModelForCausalLM.from_pretrained(base_model, **load_options)

    print(f"  Parameters: {model.num_parameters() / 1e9:.2f}B")

    model.config.use_cache = False

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    # STEP 5: Apply training method.
    if method == "lora":
        print("\nSTEP 5: Applying LoRA adapters")

        model = apply_lora(model, lora_cfg)

        _, _, lm_head, _ = _get_causal_lm_components(model)

        if any(parameter.requires_grad for parameter in lm_head.parameters()):
            raise RuntimeError(
                "The vocabulary head must remain frozen for "
                "chunked hidden-state gradient accumulation."
            )

    else:
        print("\nSTEP 5: Full fine-tuning")

        trainable = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        print(
            f"  Trainable: {trainable / 1e9:.2f}B "
            f"({100 * trainable / model.num_parameters():.1f}%)"
        )

    if strategy == "fsdp":
        model = _shard_with_fsdp(model, context)

    if strategy == "single":
        input_device = _training_device(model, method)
        print("  Device map:", getattr(model, "hf_device_map", None))
    else:
        input_device = context.device

    print(f"  Input device: {input_device}")

    # Optimizer and scheduler.
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("No trainable model parameters were found.")

    if strategy == "ddp":
        distributed.broadcast_parameters(context, trainable_parameters)

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=train_cfg["learning_rate"],
    )

    updates_per_epoch = math.ceil(len(train_loader) / local_accumulation)

    scheduler = get_scheduler(
        train_cfg.get("lr_scheduler", "constant"),
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=updates_per_epoch * train_cfg["epochs"],
    )

    # Resume from the last training checkpoint of this exact run.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = checkpoint.checkpoint_directory(output_path)
    # Checkpoint frequency may change between runs without blocking resume.
    run_settings = {
        **config,
        "training": {
            key: value
            for key, value in train_cfg.items()
            if not key.startswith("checkpoint_every_")
        },
    }
    fingerprint = checkpoint.run_fingerprint(
        train_file=train_file,
        val_file=val_file,
        config=run_settings,
        # Hub revision the model name resolved to; None for a local folder.
        model_revision=getattr(model.config, "_commit_hash", None),
        method=method,
        world_size=context.world_size,
        strategy=strategy,
    )
    checkpointing = bool(checkpoint_every_updates or checkpoint_every_minutes)
    progress = {"epoch": 0, "micro_batches_done": 0, "updates_done": 0}

    if not resume:
        checkpoint.clear(checkpoint_dir, context)
    else:
        restored = checkpoint.load(
            checkpoint_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            fingerprint=fingerprint,
            context=context,
        )
        if restored is not None:
            progress = restored
            print(
                f"  Resuming at epoch {progress['epoch'] + 1}, "
                f"batch {progress['micro_batches_done']} "
                f"({progress['updates_done']} updates done)"
            )

    def save_checkpoint() -> None:
        checkpoint.save(
            checkpoint_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            progress=progress,
            fingerprint=fingerprint,
            context=context,
            rng_state=rng_at_progress,
        )

    def out_of_memory(epoch: int, batch_index: int) -> RuntimeError:
        """Stop cleanly and explain the fix.

        Outside fsdp, with checkpointing on, the last update is saved first.
        """
        optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # The state is still that of the last update. fsdp skips this save:
        # the other ranks may be blocked in a collective.
        saved = ""
        if checkpointing and strategy != "fsdp":
            save_checkpoint()
            saved = (
                " Training state saved; rerunning the same command resumes from "
                "it (changed settings start a new run)."
            )
        fixes = []
        if train_cfg["batch_size"] > 1:
            fixes.append(
                "lower batch_size (raise gradient_accumulation_steps to keep the "
                "same examples per update)"
            )
        fixes.append("set max_length")
        if method == "full":
            fixes.append("use LoRA")
            if strategy == "ddp":
                fixes.append("use parallel=fsdp to split the model across the GPUs")
        choices = (
            f"{', '.join(fixes[:-1])} or {fixes[-1]}" if len(fixes) > 1 else fixes[0]
        )
        return RuntimeError(
            f"GPU out of memory at epoch {epoch + 1}, batch {batch_index + 1}."
            f"{saved} To fit: {choices}."
        )

    optimizer.zero_grad()
    model.train()

    # STEP 6: Training loop.
    # Report every 50 batches across epochs; a resumed run continues the count.
    global_step = progress["epoch"] * len(train_loader) + progress["micro_batches_done"]
    reported_batches = 0
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    last_checkpoint_time = time.monotonic()
    # Random state at the moment `progress` describes. An out-of-memory save
    # comes after the failed batches drew dropout masks, so it must not use
    # the current state.
    rng_at_progress = checkpoint.current_rng_state()

    for epoch in range(progress["epoch"], train_cfg["epochs"]):
        print(
            f"Epoch {epoch + 1}/{train_cfg['epochs']}",
            flush=True,
        )

        start_epoch(epoch)
        skip = progress["micro_batches_done"] if epoch == progress["epoch"] else 0
        progress.update(epoch=epoch, micro_batches_done=skip)
        accumulated_tokens = 0

        for batch_index, batch in enumerate(train_loader):
            if batch_index < skip:
                continue

            succeeded = True
            loss = None

            try:
                batch = _move_batch_to_device(batch, input_device)

                if method == "lora":
                    loss, batch_tokens, batch_correct = chunked_causal_lm_loss(
                        model,
                        batch,
                        chunk_size=chunk_size,
                        backward=True,
                    )

                else:
                    loss, batch_tokens, batch_correct = standard_causal_lm_step(
                        model,
                        batch,
                        backward=True,
                    )
            except torch.cuda.OutOfMemoryError as error:
                if strategy == "fsdp":
                    # fsdp exchanges weights inside forward and backward, so the
                    # other ranks may be waiting on this one: stop now and let
                    # torchrun end them.
                    raise out_of_memory(epoch, batch_index) from error
                succeeded = False
                batch = loss = None

            # ddp and single exchange nothing inside a step, so all ranks can
            # agree here and stop together.
            if strategy != "fsdp" and not distributed.all_ranks_succeeded(
                context, succeeded
            ):
                raise out_of_memory(epoch, batch_index)

            accumulated_tokens += batch_tokens

            # Token-weighted gradient accumulation over every GPU's tokens.
            if (batch_index + 1) % local_accumulation == 0 or batch_index + 1 == len(
                train_loader
            ):
                (update_tokens,) = distributed.sum_across_ranks(
                    context, accumulated_tokens
                )

                if strategy == "ddp":
                    distributed.sum_gradients(context, trainable_parameters)

                # fsdp has already averaged gradients over the GPUs.
                divisor = (
                    update_tokens / context.world_size
                    if strategy == "fsdp"
                    else update_tokens
                )

                for parameter in trainable_parameters:
                    if parameter.grad is not None:
                        parameter.grad.div_(divisor)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                accumulated_tokens = 0
                progress.update(
                    micro_batches_done=batch_index + 1,
                    updates_done=progress["updates_done"] + 1,
                )
                rng_at_progress = checkpoint.current_rng_state()

                due = bool(
                    checkpoint_every_updates
                    and progress["updates_done"] % checkpoint_every_updates == 0
                ) or bool(
                    checkpoint_every_minutes
                    and time.monotonic() - last_checkpoint_time
                    >= checkpoint_every_minutes * 60
                )

                if distributed.main_rank_decides(context, due):
                    save_checkpoint()
                    last_checkpoint_time = time.monotonic()

            # Training metrics (this process's share of the data).
            assert loss is not None
            total_loss += loss.item()

            if batch_tokens > 0:
                total_correct += batch_correct
                total_tokens += batch_tokens

            global_step += 1
            reported_batches += 1

            if global_step % 50 == 0:
                avg_loss = total_loss / reported_batches

                accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0

                print(
                    f"  Batch {global_step}: "
                    f"loss = {avg_loss:.4f}, "
                    f"acc = {accuracy:.4f}",
                    flush=True,
                )

                total_loss = 0.0
                total_correct = 0
                total_tokens = 0
                reported_batches = 0

            del loss
            del batch

        # -------------------------------------------------------------
        # Validation
        # -------------------------------------------------------------

        model.eval()

        val_loss = 0.0
        val_batches = 0
        val_correct = 0
        val_tokens = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = _move_batch_to_device(batch, input_device)

                if method == "lora":
                    loss, batch_tokens, batch_correct = chunked_causal_lm_loss(
                        model,
                        batch,
                        chunk_size=chunk_size,
                        backward=False,
                    )

                else:
                    loss, batch_tokens, batch_correct = standard_causal_lm_step(
                        model,
                        batch,
                        backward=False,
                    )

                val_loss += loss.item()
                val_batches += 1

                val_correct += batch_correct
                val_tokens += batch_tokens

                del loss
                del batch

        totals = distributed.sum_across_ranks(
            context, val_loss, val_batches, val_correct, val_tokens
        )
        val_loss, val_batches, val_correct, val_tokens = (
            totals[0],
            int(totals[1]),
            int(totals[2]),
            int(totals[3]),
        )

        avg_val_loss = val_loss / val_batches if val_batches > 0 else 0.0

        val_acc = val_correct / val_tokens if val_tokens > 0 else 0.0

        print(
            f"  Epoch {epoch + 1} complete: "
            f"val_loss = {avg_val_loss:.4f}, "
            f"val_acc = {val_acc:.4f}",
            flush=True,
        )

        model.train()

        if checkpointing and epoch + 1 < train_cfg["epochs"]:
            progress.update(epoch=epoch + 1, micro_batches_done=0)
            rng_at_progress = checkpoint.current_rng_state()
            save_checkpoint()
            last_checkpoint_time = time.monotonic()

    # STEP 7: Save model.
    print("\nSTEP 7: Saving model")

    metadata = {
        "base_model": base_model,
        "method": method,
        "train_file": train_file,
        "n_train": len(train_dataset),
        "n_val": len(val_dataset),
        "config": config,
        "prompt_format": STUDENT_PROMPT,
        "target_contract_version": contract_version,
        "ontology_versions": list(catalog.versions),
        "prompt_version": training_prompt_version,
        "epochs": train_cfg["epochs"],
        "batch_size": train_cfg["batch_size"],
        "gradient_accumulation_steps": accumulation_steps,
        "learning_rate": train_cfg["learning_rate"],
        "loss_computation": (
            "chunked_selective_supervised_hidden_gradient"
            if method == "lora"
            else "standard_causal_lm"
        ),
        "loss_chunk_size": chunk_size if method == "lora" else None,
        "parallel": {
            "strategy": strategy,
            "processes": context.world_size,
            "examples_per_update": effective_batch,
        },
    }

    if strategy == "fsdp":
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
        )

        # Gather the shards into one full state dict on rank 0's CPU.
        full_state = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if context.is_main:
            # Re-tie shared weights so they are stored once.
            tied: dict[int, str] = {}
            for name, parameter in model.named_parameters(remove_duplicate=False):
                first = tied.setdefault(id(parameter), name)
                if first != name and first in full_state and name in full_state:
                    full_state[name] = full_state[first]

            save_model(model, tokenizer, output_dir, metadata, state_dict=full_state)

    elif context.is_main:
        if method == "lora":
            print("  Merging LoRA adapters...")
            model = model.merge_and_unload()

        save_model(
            model,
            tokenizer,
            output_dir,
            metadata,
        )

    checkpoint.clear(checkpoint_dir, context)

    return output_dir


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-file",
        default="data/student_train.jsonl",
    )

    parser.add_argument(
        "--val-file",
        help="Separate validation pairs JSONL file",
    )

    parser.add_argument(
        "--config",
        default="configs/parser_config/student_config.yaml",
    )

    parser.add_argument("--output-dir")

    parser.add_argument(
        "--method",
        choices=["lora", "full"],
        default="full",
    )

    parser.add_argument(
        "--parallel",
        choices=distributed.STRATEGIES,
        help="auto (default, or the config's training.parallel), single, ddp or fsdp",
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="discard any training checkpoint and start from the beginning",
    )

    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--test-sentence", action="append")

    parser.add_argument(
        "--model-dir",
        default="models/semantic_document_parser",
    )

    args = parser.parse_args()

    if args.eval_only:
        evaluate(args.model_dir, args.test_sentence)

    else:
        train(
            train_file=args.train_file,
            val_file=args.val_file,
            config_path=args.config,
            output_dir=args.output_dir,
            method=args.method,
            parallel=args.parallel,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
