"""Typed Hydra config schema for the SFT workflow (features 08_hydra_redo, 09_hydra_detailed_reorg).

Registered with Hydra's ConfigStore as ``base_config``; ``conf/config.yaml`` lists it first in
its defaults, so every composed config is validated against these dataclasses: unknown keys
and wrong types fail at compose time.

**Types only, no default values** (feature 09). Value fields are ``MISSING``; optional blocks and
keys are ``Optional[...] = None`` (absent). Defaults live in yaml only:
``conf/config.yaml`` (project-wide: env, slurm, wandb, inf_name), ``conf/<group>/<option>.yaml``
(train, peft, decode), or the experiment folder (experiment yaml, ``dataset.yaml``). A key that no
yaml sets fails ``grid.py``'s missing-values check.

Every field is read by code (``sft_translation.py``/``inf_translation.py``, or ``grid.py`` for
``env``, ``slurm``, ``output_root``, ``inf_name``; ``egs/job.sh`` reads ``env`` too), except the optional ``data.data_root/src/trg``, which a
``dataset.yaml`` may use to build file paths. Don't add fields nothing reads. ``cpt`` and
``data.monotext`` are read by ``cpt_monotext_bitext.py`` (feature 16_cpt); SFT ignores ``data.monotext``,
and CPT ignores ``data.test``. ``seq2seq`` is read by ``train_seq2seq.py`` and ``seq2seq_model.py`` (feature 20_seq2seq).

Three kinds of config (``config_kind``): SFT (neither block), CPT (a ``cpt`` block) and seq2seq (a ``seq2seq``
block, for encoder-decoder checkpoints such as Marian, M2M100 and NLLB).

Imports nothing heavy, so ``grid.py`` and ``--cfg job`` stay fast on a login node.
Config carries data *paths*, never data content (CLAUDE.md).
"""

from dataclasses import dataclass, field
from typing import List, Optional

from omegaconf import MISSING


@dataclass
class LoraConfig:
    """LoRA adapter; required when ``peft.mode`` is ``lora`` or ``qlora``."""

    r: int = MISSING                  # rank (PEFT: r)
    alpha: float = MISSING            # scaling (PEFT: lora_alpha)
    dropout: float = MISSING          # (PEFT: lora_dropout)
    # Exact module names to wrap, each matched against the end of a module's full name (q_proj ->
    # every layer's ...self_attn.q_proj). Find a model's names with tools/inspect_model.py.
    target_modules: List[str] = MISSING


@dataclass
class QuantConfig:
    """4-bit (bitsandbytes) loading of the base model; required when ``peft.mode`` is ``qlora``."""

    load_in_4bit: bool = MISSING
    bnb_4bit_use_double_quant: bool = MISSING
    bnb_4bit_quant_type: str = MISSING


@dataclass
class PeftConfig:
    """Fine-tuning method: the ``peft`` group (``conf/peft/``)."""

    mode: str = MISSING  # full | lora | qlora
    lora: Optional[LoraConfig] = None
    quant: Optional[QuantConfig] = None


@dataclass
class Bitext:
    """Parallel file lists for one split; ``src[i]`` and ``trg[i]`` are line-aligned files."""

    src: List[str] = MISSING
    trg: List[str] = MISSING


@dataclass
class TestSet:
    """Test files, each decoded and scored on its own (``test<i>.pred.trg``, i from 1). ``trg``
    omitted: nothing is scored; otherwise one entry per ``src`` file, ``null`` = no reference."""

    src: List[str] = MISSING
    trg: Optional[List[Optional[str]]] = None


@dataclass
class DataConfig:
    """Parallel text, from the experiment folder's ``dataset.yaml``. ``data_root``/``src``/``trg`` are
    optional helpers for building the file paths (``data_root`` usually from ``$HFMT_DATA_ROOT``, set
    in the untracked ``local_setting.sh``); a dataset yaml may instead list absolute paths and omit
    them. No ``test`` -> no test decoding."""

    data_root: Optional[str] = None
    src: Optional[str] = None
    trg: Optional[str] = None
    train: Bitext = MISSING
    dev: Bitext = MISSING
    test: Optional[TestSet] = None
    # Monolingual text files for CPT (cpt.use_monotext), one example per non-empty line; SFT ignores them.
    monotext: Optional[List[str]] = None


@dataclass
class TrainConfig:
    """Trainer settings (mapped onto ``trl.SFTConfig`` and the MT early-stopping callback)."""

    max_steps: int = MISSING
    learning_rate: float = MISSING
    train_batch_size: int = MISSING
    eval_batch_size: int = MISSING
    gradient_accumulation_steps: int = MISSING
    weight_decay: float = MISSING
    logging_steps: int = MISSING
    eval_steps: int = MISSING
    save_steps: int = MISSING
    save_total_limit: int = MISSING
    lr_scheduler_type: str = MISSING
    warmup_steps: int = MISSING
    label_smoothing_factor: float = MISSING
    seed: int = MISSING
    optim: str = MISSING
    completion_only_loss: bool = MISSING
    packing: bool = MISSING
    gradient_checkpointing: bool = MISSING
    load_best_model_at_end: bool = MISSING
    metric_for_best_model: str = MISSING
    greater_is_better: bool = MISSING
    early_stopping_patience: int = MISSING
    early_stopping_threshold: float = MISSING
    # Dev decoding + BLEU in the MT callback: every N evaluations and at the last step; 0 = never.
    inference_callback_interval: int = MISSING


@dataclass
class DecodeConfig:
    """Generation settings for dev decoding (during training), test decoding and inference."""

    max_length: int = MISSING  # prompt truncation
    max_new_tokens: int = MISSING
    num_beams: int = MISSING
    do_sample: bool = MISSING
    batch_size: int = MISSING


@dataclass
class CPTConfig:
    """Continued pre-training data and packing (``hfmt/cpt_monotext_bitext.py``, feature 16_cpt): the
    ``cpt`` group (``conf/cpt/``), added only by CPT experiments, so its presence makes a run a CPT run.
    CPT's schedule is the top-level ``train``, with ``CPT_FORCED_TRAIN`` applied."""

    use_monotext: bool = MISSING  # train on data.monotext
    use_bitext: bool = MISSING  # train on data.train (src and trg)
    bitext_format: str = MISSING  # separate (each side its own example) | concat (src + " " + trg)
    monotext_ratio: float = MISSING  # with both sources: fraction of training examples drawn from monotext
    max_length: int = MISSING  # packed sequence length in tokens (SFTConfig.max_length)
    packing_strategy: str = MISSING  # bfd | wrapped (SFTConfig.packing_strategy)


@dataclass
class Seq2SeqConfig:
    """Encoder-decoder training (``hfmt/train_seq2seq.py``, feature 20_seq2seq): the ``seq2seq`` group
    (``conf/seq2seq/``), added only by seq2seq experiments, so its presence makes a run a seq2seq run. The model
    family (Marian, M2M100/NLLB) comes from the checkpoint's ``model_type``; ``seq2seq_model.FAMILIES`` holds its rules.
    Tokenizer and architecture are always the checkpoint's."""

    init: str = MISSING  # pretrained (the checkpoint's weights) | scratch (random weights, the checkpoint's config)
    max_length: int = MISSING  # training truncation of source and target, in tokens; at most the model's positions
    # Language codes in the family's own format: NLLB deu_Latn/eng_Latn, M2M100 de/en. Marian: no src_lang;
    # tgt_lang only for multilingual OpusMT checkpoints, which take a >>eng<< tag before the source.
    src_lang: Optional[str] = None
    tgt_lang: Optional[str] = None


@dataclass
class WandbConfig:
    """W&B logging: config and aggregate metrics only, never data (CLAUDE.md).
    Run name and group are derived from the run folder and ``run_name``."""

    enabled: bool = MISSING
    project: str = MISSING
    entity: Optional[str] = None  # unset: W&B's default entity for the account
    tags: List[str] = MISSING


@dataclass
class SlurmConfig:
    """sbatch resources, read by ``grid.py``/``egs/launch.sh`` (not by training code)."""

    partition: str = MISSING
    gres: str = MISSING
    time: str = MISSING
    mem_gb: int = MISSING
    cpus: int = MISSING
    array_parallelism: int = MISSING
    constraint: Optional[str] = None  # e.g. "--constraint=80gb"
    exclude: Optional[str] = None  # e.g. "--exclude=node[01-05]"


@dataclass
class Config:
    """Top-level config. ``run_name`` names the run folder(s) and the W&B group."""

    run_name: str = MISSING
    env: str = MISSING  # conda environment of the job: env/<env>/, activated by egs/job.sh
    checkpoint: str = MISSING  # pretrained model id or path
    # Prepended to the source in the chat prompt. Required for SFT and CPT, refused for seq2seq (check_config);
    # unset by default, so a yaml that forgets it fails before launch.
    instruction: Optional[str] = None
    # Folder holding run folders; unset -> grid.py uses <experiment folder>/outputs.
    output_root: Optional[str] = None
    inf_name: str = MISSING  # inference output subfolder: <run folder>/inf/<inf_name>/
    model_dir: Optional[str] = None  # trained model to decode; set by grid.py --inf
    peft: PeftConfig = field(default_factory=PeftConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    slurm: SlurmConfig = field(default_factory=SlurmConfig)
    cpt: Optional[CPTConfig] = None  # set by CPT experiments only (- cpt: <option>)
    seq2seq: Optional[Seq2SeqConfig] = None  # set by seq2seq experiments only (- seq2seq: <option>)


# The train keys that only make sense for SFT, and CPT's value for each (feature 16_cpt). With `cpt` set,
# apply_forced_train puts these in place of whatever the train option says, so any conf/train/ schedule
# works for CPT and conf/train/ needs no knowledge of CPT.
CPT_FORCED_TRAIN = {
    "packing": (True, "CPT packs examples into max_length rows"),
    "completion_only_loss": (False, "a CPT example has no prompt/completion split"),
    "inference_callback_interval": (0, "CPT never decodes"),
    "metric_for_best_model": ("eval_loss", "the only dev metric without decoding"),
    "greater_is_better": (False, "goes with eval_loss"),
}

# The same for seq2seq (feature 20_seq2seq): these two keys belong to TRL's SFTConfig, which a seq2seq run doesn't use.
SEQ2SEQ_FORCED_TRAIN = {
    "packing": (False, "seq2seq batches source/target pairs, it doesn't pack"),
    "completion_only_loss": (False, "a seq2seq model's loss is on the target only anyway"),
}
FORCED_TRAIN = {"sft": {}, "cpt": CPT_FORCED_TRAIN, "train_seq2seq": SEQ2SEQ_FORCED_TRAIN}


def config_kind(cfg) -> str:
    """``sft``, ``cpt`` or ``train_seq2seq`` (also the ``egs/launch.sh`` kind that trains it)."""
    if cfg.cpt is not None:
        return "cpt"
    return "train_seq2seq" if cfg.seq2seq is not None else "sft"


def check_config(cfg) -> None:
    """Fail if ``peft.mode`` disagrees with which ``peft`` blocks are present, on an empty
    ``peft.lora.target_modules``, on a negative ``train.inference_callback_interval``, if
    ``data.test.trg`` doesn't match ``data.test.src``, if ``instruction`` is unset for SFT/CPT or set for
    seq2seq, if both ``cpt`` and ``seq2seq`` are set, or on a ``cpt`` or ``seq2seq`` rule. The seq2seq rules
    that need the checkpoint's config (languages, positions) are ``seq2seq_model.check``, run by ``grid.py``."""
    if cfg.cpt is not None and cfg.seq2seq is not None:
        raise ValueError("both cpt and seq2seq are set: a run is one kind (CPT or seq2seq)")
    if cfg.seq2seq is None and cfg.instruction is None:
        raise ValueError("instruction is unset: SFT and CPT need one (the text before the source in the prompt)")
    if cfg.seq2seq is not None and cfg.instruction is not None:
        raise ValueError(f"instruction={cfg.instruction!r}: a seq2seq run has no prompt; remove it "
                         "(languages go in seq2seq.src_lang/tgt_lang)")
    if cfg.train.inference_callback_interval < 0:
        raise ValueError(f"train.inference_callback_interval={cfg.train.inference_callback_interval}: "
                         "must be >= 0 (0 = no dev decoding)")
    test = cfg.data.test
    if test is not None and test.trg is not None and len(test.trg) != len(test.src):
        raise ValueError(f"data.test.trg has {len(test.trg)} entries for {len(test.src)} data.test.src files: "
                         "give one per src file (null = no reference), or omit trg")
    mode, has_lora, has_quant = cfg.peft.mode, cfg.peft.lora is not None, cfg.peft.quant is not None
    need = {"full": (False, False), "lora": (True, False), "qlora": (True, True)}
    if mode not in need:
        raise ValueError(f"peft.mode={mode}: must be one of {' | '.join(need)}")
    if (has_lora, has_quant) != need[mode]:
        state = lambda lora, quant: f"peft.lora {'set' if lora else 'unset'}, peft.quant {'set' if quant else 'unset'}"
        raise ValueError(f"peft.mode={mode} needs {state(*need[mode])}; got {state(has_lora, has_quant)}")
    if has_lora and not cfg.peft.lora.target_modules:
        raise ValueError("peft.lora.target_modules is empty: list the module names to wrap, e.g. [q_proj,v_proj]")
    if cfg.cpt is not None:
        _check_cpt(cfg)
    if cfg.seq2seq is not None:
        if cfg.seq2seq.init not in ("pretrained", "scratch"):
            raise ValueError(f"seq2seq.init={cfg.seq2seq.init}: must be pretrained | scratch")
        if cfg.seq2seq.max_length <= 0:
            raise ValueError(f"seq2seq.max_length={cfg.seq2seq.max_length}: must be > 0")


def _check_cpt(cfg) -> None:
    """The ``cpt`` rules: known ``bitext_format``/``packing_strategy``, at least one data source, monotext
    files when monotext is used, and a ``monotext_ratio`` strictly between 0 and 1 when both sources mix.
    The SFT-only train keys aren't checked: ``apply_forced_train`` sets them."""
    cpt = cfg.cpt
    if cpt.bitext_format not in ("separate", "concat"):
        raise ValueError(f"cpt.bitext_format={cpt.bitext_format}: must be separate | concat")
    if cpt.packing_strategy not in ("bfd", "wrapped"):
        raise ValueError(f"cpt.packing_strategy={cpt.packing_strategy}: must be bfd | wrapped")
    if not (cpt.use_monotext or cpt.use_bitext):
        raise ValueError("cpt.use_monotext and cpt.use_bitext are both false: CPT has no training data")
    if cpt.use_monotext and not cfg.data.monotext:
        raise ValueError("cpt.use_monotext=true but data.monotext is unset or empty: list the monotext files")
    if cpt.use_monotext and cpt.use_bitext and not 0 < cpt.monotext_ratio < 1:
        raise ValueError(f"cpt.monotext_ratio={cpt.monotext_ratio}: must be between 0 and 1 (exclusive) "
                         "when both monotext and bitext are used")


def apply_forced_train(cfg) -> list:
    """Put the values the config's kind forces (``FORCED_TRAIN``: CPT's or seq2seq's) into ``cfg.train`` in place.
    Returns ``[(key, old, new, reason)]`` for the keys that changed: empty for an SFT config and for a
    config this already ran on (a saved CPT or seq2seq ``run_config.yaml``)."""
    changed = []
    for key, (value, reason) in FORCED_TRAIN[config_kind(cfg)].items():
        old = cfg.train[key]
        if old != value:
            cfg.train[key] = value
            changed.append((key, old, value, reason))
    return changed


def register_configs() -> None:
    """Register the schema as ``base_config`` (idempotent)."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(name="base_config", node=Config)
