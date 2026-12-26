import os
import os.path as osp

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.multiprocessing as mp
import torch.distributed as dist
import torch.cuda.amp as amp
import torch.optim as optim
import numpy as np
import logging
import tempfile
import copy
import torch.nn as nn
from torch.utils.data import BatchSampler, Dataset, DataLoader, DistributedSampler
import math
from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder
from einops import rearrange
from diffusers.models import AutoencoderKL
import colorlog
import glob
import yaml
import argparse
import json
import random
import re
import operator
import hashlib
import numbers
import platform
import stat as stat_mod
import subprocess
import sys
import uuid
import socket
import time
import threading
import weakref
from functools import partial
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.writer import FileWriter
from tensorboard.compat.proto import event_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter, _AsyncWriter, _global_uid
from tensorboard.summary.writer.record_writer import RecordWriter
from concurrent.futures import ThreadPoolExecutor, as_completed
from torch.nn.parallel import DistributedDataParallel
from utils import deep_update, load_vae, training_ddp_kwargs, register_ddp_comm_hook_if_requested
from distributed_runtime import (
    collective_guard, init_distributed_process_group, prepare_vae_cache, require_agreement,
    resolve_distributed_launch, wait_readable, worker_runtime,
)
from utils import configure_training_threads, init_training_loader_worker, sample_preencoded_latents, training_loss_scalars
from torch.nn.utils import clip_grad_norm_
from research_on_expert_learning_signal_balance.git_provenance import (
    repository_state,
    verify_worktree_source_manifest,
)

from config import cfg
from hw_monitor import (
    StepForwardTimer,
    TrainingHardwareMonitor,
    calibrate_step_flops_per_gpu,
    detect_gpu_peak_tflops,
    detect_teacher_kind,
    format_hw_metrics,
    format_step_timing_log,
    infer_model_input_spec,
    is_hw_monitor_enabled,
    write_hw_metrics_to_tensorboard,
    write_step_timing_to_tensorboard,
)
from latent_ram_cache import SharedLatentRamCache, resolve_latent_ram_cache_settings
from models.auxiliary_loss import backward_with_auxiliary_loss
from models.moe_grouped_gemm import (
    probe_grouped_mm_support,
    resolve_moe_grouped_gemm_enabled,
    set_moe_grouped_gemm_enabled,
)
from models.models_DiT import DiT as DiT
from models.models_TCDiT import DiT as TCDiT
from models.models_ECDiT import DiT as ECDiT
from models.models_DiffMoE import DiT as DiffMoE
from models.models_ProMoE_TC import DiT as ProMoE_TC
from models.models_ProMoE_TC_image_shared import DiT as ProMoE_TC_image_shared
from models.models_ProMoE_TC_shared_plus_cond_image import DiT as ProMoE_TC_shared_plus_cond_image
from models.models_ProMoE_TC_symmetric import DiT as ProMoE_TC_symmetric
from models.models_ProMoE_TC_sigmoid import DiT as ProMoE_TC_sigmoid
from models.models_ProMoE_TC_hierar import DiT as ProMoE_TC_hierar
from models.models_ProMoE_TC_hetero_expert import DiT as ProMoE_TC_hetero_expert
from models.models_ProMoE_EC import DiT as ProMoE_EC
from models.models_ProMoE_EC_batch_choice import DiT as ProMoE_EC_BC
from models.models_ProMoE_TC_proto_t import DiT as ProMoE_TC_proto_t
from models.models_ProMoE_EC_batch_choice_proto_t import DiT as ProMoE_EC_BC_proto_t
from models.models_ProMoE_EC_batch_choice_hetero import DiT as ProMoE_EC_BC_hetero
from models.models_ProMoE_TC_anchor import DiT as ProMoE_TC_anchor
from models.models_ProMoE_TC_proto_choice import DiT as ProMoE_TC_proto_choice
from models.models_ProMoE_TC_noise_expert import DiT as ProMoE_TC_noise_expert
from models.models_ProMoE_TC_noise_expert_proj import DiT as ProMoE_TC_noise_expert_proj
from models.models_ProMoE_TC_noise_expert_ema import DiT as ProMoE_TC_noise_expert_ema
from models.models_ProMoE_TC_expert_contra import DiT as ProMoE_TC_expert_contra
from models.models_ProMoE_TC_capacity_combo import DiT as ProMoE_TC_capacity_combo
from models.models_ProMoE_TC_dagfuse import DiT as ProMoE_TC_dagfuse
from models.models_ProMoE_TC_lbcontra import DiT as ProMoE_TC_lbcontra
from models.models_ProMoE_TC_adepth import DiT as ProMoE_TC_adepth
from models.models_ProMoE_TC_lossfree import DiT as ProMoE_TC_lossfree
from models.models_ProMoE_TC_lsreg import DiT as ProMoE_TC_lsreg
from models.models_ProMoE_TC_dagfuse_dense import DiT as ProMoE_TC_dagfuse_dense
from models.models_ProMoE_TC_dagfuse_densenet import DiT as ProMoE_TC_dagfuse_densenet
from models.models_ProMoE_TC_dagfuse_sharedroute import DiT as ProMoE_TC_dagfuse_sharedroute
from models.models_ProMoE_TC_dagfuse_region import DiT as ProMoE_TC_dagfuse_region
from models.models_ProMoE_TC_denoising_regret import DiT as ProMoE_TC_denoising_regret
from models.models_ProMoE_TC_dino_route import DiT as ProMoE_TC_dino_route
from models.models_ProMoE_TC_ecmix import DiT as ProMoE_TC_ecmix
from models.models_ProMoE_TC_global_center import DiT as ProMoE_TC_global_center
from models.models_ProMoE_TC_expert_cos import DiT as ProMoE_TC_expert_cos
from models.models_ProMoE_TC_dualreg import DiT as ProMoE_TC_dualreg
from models.models_ProMoE_TC_regcombo import DiT as ProMoE_TC_regcombo
from models.models_ProMoE_TC_clean_route import DiT as ProMoE_TC_clean_route
from models.models_ProMoE_TC_clean_route import NUM_SIGMA_BINS as CLEAN_ROUTE_NUM_SIGMA_BINS
from models.models_ProMoE_TC_corr_router import DiT as ProMoE_TC_corr_router
from models.models_ProMoE_TC_corr_router import CORR_BIN_ROWS
from models.models_ProMoE_TC_corr_router import NUM_SIGMA_BINS as CORR_ROUTER_NUM_SIGMA_BINS
from models.models_ProMoE_TC_clean_route_corr_router import DiT as ProMoE_TC_clean_route_corr_router
from models.models_ProMoE_TC_clean_route_dual_teacher import DiT as ProMoE_TC_clean_route_dual_teacher
from models.models_ProMoE_TC_clean_route_projector import DiT as ProMoE_TC_clean_route_projector
from models.models_ProMoE_TC_clean_route_token_corrector import DiT as ProMoE_TC_clean_route_token_corrector

model_dict = {
    "DiT_B": (DiT, "DiT_B_config"),
    "DiT_L": (DiT, "DiT_L_config"),
    "DiT_XL": (DiT, "DiT_XL_config"),
    "TCDiT_L_E8": (TCDiT, "TCDiT_L_E8_config"),
    "ECDiT_L_E8": (ECDiT, "ECDiT_L_E8_config"),
    "DiffMoE_B_E8": (DiffMoE, "DiffMoE_DiT_B_E8_config"),
    "DiffMoE_L_E8": (DiffMoE, "DiffMoE_DiT_L_E8_config"),
    "DiffMoE_XL_E8": (DiffMoE, "DiffMoE_DiT_XL_E8_config"),
    "ProMoE_TC_S": (ProMoE_TC, "DiT_S_config"),
    "ProMoE_TC_S_symmetric": (ProMoE_TC_symmetric, "DiT_S_config"),
    "ProMoE_TC_S_sigmoid": (ProMoE_TC_sigmoid, "DiT_S_config"),
    "ProMoE_TC_S_hierar": (ProMoE_TC_hierar, "DiT_S_config"),
    "ProMoE_TC_S_hetero_expert": (ProMoE_TC_hetero_expert, "DiT_S_config"),
    "ProMoE_TC_B": (ProMoE_TC, "DiT_B_config"),
    "ProMoE_TC_B_image_shared": (ProMoE_TC_image_shared, "DiT_B_config"),
    "ProMoE_TC_B_shared_plus_cond_image": (ProMoE_TC_shared_plus_cond_image, "DiT_B_config"),
    "ProMoE_TC_B_hierar": (ProMoE_TC_hierar, "DiT_B_config"),
    "ProMoE_TC_B_hetero_expert": (ProMoE_TC_hetero_expert, "DiT_B_config"),
    "ProMoE_TC_L": (ProMoE_TC, "DiT_L_config"),
    "ProMoE_TC_XL": (ProMoE_TC, "DiT_XL_config"),
    "ProMoE_EC_L": (ProMoE_EC, "DiT_L_config"),
    "ProMoE_EC_BC_B": (ProMoE_EC_BC, "DiT_B_config"),
    "ProMoE_TC_B_proto_t": (ProMoE_TC_proto_t, "DiT_B_config"),
    "ProMoE_EC_BC_B_proto_t": (ProMoE_EC_BC_proto_t, "DiT_B_config"),
    "ProMoE_EC_BC_hetero_B": (ProMoE_EC_BC_hetero, "DiT_B_config"),
    "ProMoE_TC_B_anchor": (ProMoE_TC_anchor, "DiT_B_config"),
    "ProMoE_TC_B_proto_choice": (ProMoE_TC_proto_choice, "DiT_B_config"),
    "ProMoE_TC_B_noise_expert": (ProMoE_TC_noise_expert, "DiT_B_config"),
    "ProMoE_TC_L_noise_expert": (ProMoE_TC_noise_expert, "DiT_L_config"),
    "ProMoE_TC_B_noise_expert_proj": (ProMoE_TC_noise_expert_proj, "DiT_B_config"),
    "ProMoE_TC_L_noise_expert_proj": (ProMoE_TC_noise_expert_proj, "DiT_L_config"),
    "ProMoE_TC_B_noise_expert_ema": (ProMoE_TC_noise_expert_ema, "DiT_B_config"),
    "ProMoE_TC_L_noise_expert_ema": (ProMoE_TC_noise_expert_ema, "DiT_L_config"),
    "ProMoE_TC_B_expert_contra": (ProMoE_TC_expert_contra, "DiT_B_config"),
    "ProMoE_TC_L_expert_contra": (ProMoE_TC_expert_contra, "DiT_L_config"),
    "ProMoE_TC_B_capacity_combo": (ProMoE_TC_capacity_combo, "DiT_B_config"),
    "ProMoE_TC_B_dagfuse": (ProMoE_TC_dagfuse, "DiT_B_config"),
    "ProMoE_TC_B_lbcontra": (ProMoE_TC_lbcontra, "DiT_B_config"),
    "ProMoE_TC_B_adepth": (ProMoE_TC_adepth, "DiT_B_config"),
    "ProMoE_TC_B_lossfree": (ProMoE_TC_lossfree, "DiT_B_config"),
    "ProMoE_TC_B_lsreg": (ProMoE_TC_lsreg, "DiT_B_config"),
    "ProMoE_TC_B_dagfuse_dense": (ProMoE_TC_dagfuse_dense, "DiT_B_config"),
    "ProMoE_TC_B_dagfuse_densenet": (ProMoE_TC_dagfuse_densenet, "DiT_B_config"),
    "ProMoE_TC_B_dagfuse_sharedroute": (ProMoE_TC_dagfuse_sharedroute, "DiT_B_config"),
    "ProMoE_TC_B_dagfuse_region": (ProMoE_TC_dagfuse_region, "DiT_B_config"),
    "ProMoE_TC_B_FDRR": (ProMoE_TC_denoising_regret, "DiT_B_config"),
    "ProMoE_TC_B_dino_route": (ProMoE_TC_dino_route, "DiT_B_config"),
    "ProMoE_TC_B_ecmix": (ProMoE_TC_ecmix, "DiT_B_config"),
    "ProMoE_TC_B_global_center": (ProMoE_TC_global_center, "DiT_B_config"),
    "ProMoE_TC_B_expert_cos": (ProMoE_TC_expert_cos, "DiT_B_config"),
    "ProMoE_TC_B_dualreg": (ProMoE_TC_dualreg, "DiT_B_config"),
    "ProMoE_TC_B_regcombo": (ProMoE_TC_regcombo, "DiT_B_config"),
    "ProMoE_TC_B_clean_route": (ProMoE_TC_clean_route, "DiT_B_config"),
    "ProMoE_TC_B_clean_route_dual_teacher": (ProMoE_TC_clean_route_dual_teacher, "DiT_B_config"),
    "ProMoE_TC_B_clean_route_projector": (ProMoE_TC_clean_route_projector, "DiT_B_config"),
    "ProMoE_TC_B_clean_route_token_corrector": (ProMoE_TC_clean_route_token_corrector, "DiT_B_config"),
    "ProMoE_TC_B_corr_router": (ProMoE_TC_corr_router, "DiT_B_config"),
    "ProMoE_TC_B_clean_route_corr_router": (ProMoE_TC_clean_route_corr_router, "DiT_B_config"),
    "ProMoE_TC_L_clean_route_corr_router": (ProMoE_TC_clean_route_corr_router, "DiT_L_config"),
    "ProMoE_TC_XL_clean_route_corr_router": (ProMoE_TC_clean_route_corr_router, "DiT_XL_config"),
}

DENOISING_REGRET_MODELS = {"ProMoE_TC_B_FDRR"}
CAPACITY_COMBO_MODELS = {"ProMoE_TC_B_capacity_combo"}
CAPACITY_COMBO_STAT_NAMES = (
    "moe_route_token_load_cv",
    "moe_route_active_experts",
    "moe_route_mean_diag_offset",
    "moe_expert_output_contrastive",
    "moe_expert_param_contrastive",
)
ECMIX_MODELS = {"ProMoE_TC_B_ecmix"}
ECMIX_STAT_NAMES = (
    "ecmix_ratio",
    "ecmix_ec_step",
    "ecmix_tc_load_cv",
    "ecmix_tc_max_share",
    "ecmix_tc_active_experts",
    "ecmix_tc_contrastive",
    "ecmix_ec_contrastive",
)
EXPERT_COS_MODELS = {"ProMoE_TC_B_expert_cos"}
EXPERT_COS_NUM_LOGGED_BLOCKS = 6
EXPERT_COS_STAT_NAMES = (
    "expert_cos_lam",
    "expert_cos_loss",
    "expert_cos_raw_mean",
    "expert_cos_centered_mean",
    "expert_cos_max",
    "expert_cos_active_experts",
) + tuple(
    f"expert_cos_{field}_b{index}"
    for index in range(EXPERT_COS_NUM_LOGGED_BLOCKS)
    for field in ("loss", "raw")
)
DUALREG_MODELS = {"ProMoE_TC_B_dualreg"}
DUALREG_NUM_LOGGED_BLOCKS = 6
DUALREG_STAT_NAMES = (
    "dualreg_lam",
    "dualreg_expert_loss",
    "dualreg_raw_cos",
    "dualreg_centered_cos",
    "dualreg_max_cos",
    "dualreg_min_dist",
    "dualreg_active_experts",
    "dualreg_ls_mean_offset",
) + tuple(
    f"dualreg_{field}_b{index}"
    for index in range(DUALREG_NUM_LOGGED_BLOCKS)
    for field in ("loss", "raw", "dist")
)
REGCOMBO_MODELS = {"ProMoE_TC_B_regcombo"}
REGCOMBO_NUM_LOGGED_BLOCKS = 6
REGCOMBO_STAT_NAMES = (
    "regcombo_ls_offset",
    "regcombo_expert_loss",
    "regcombo_expert_loss_log10",
    "regcombo_expert_dist_min",
    "regcombo_expert_dist_mean",
    "regcombo_expert_norm",
    "regcombo_expert_active",
) + tuple(
    f"regcombo_{field}_b{index}"
    for index in range(REGCOMBO_NUM_LOGGED_BLOCKS)
    for field in ("loss_log10", "dist_min")
)
CLEAN_ROUTE_MODELS = {
    "ProMoE_TC_B_clean_route_dual_teacher", "ProMoE_TC_B_clean_route_projector",
    "ProMoE_TC_B_clean_route_token_corrector",
    "ProMoE_TC_B_clean_route", "ProMoE_TC_B_clean_route_corr_router",
    "ProMoE_TC_L_clean_route_corr_router", "ProMoE_TC_XL_clean_route_corr_router",
}
# Interleaved B / L / XL have 6 / 12 / 14 MoE blocks. Keep a fixed DDP schema.
CLEAN_ROUTE_NUM_LOGGED_BLOCKS = 14
CLEAN_ROUTE_STAT_NAMES = (
    "clean_route_align_loss",
    "clean_route_align_weight",
    "clean_route_contrastive_loss",
    "clean_route_kl",
    "clean_route_real_kl",
    "clean_route_estimated_kl",
    "clean_route_agreement",
    "clean_route_student_entropy",
    "clean_route_teacher_entropy",
    "clean_route_gate_mean",
    "clean_route_student_max_share",
    "clean_route_teacher_max_share",
    "clean_route_student_image_dominance",
    "clean_route_teacher_image_dominance",
    "clean_route_student_active_experts",
    "clean_route_student_min_active_experts",
) + tuple(
    f"clean_route_{field}_s{index}"
    for index in range(CLEAN_ROUTE_NUM_SIGMA_BINS)
    for field in ("kl", "agree")
) + tuple(
    f"clean_route_kl_b{index}" for index in range(CLEAN_ROUTE_NUM_LOGGED_BLOCKS)
) + tuple(
    f"clean_route_student_max_share_b{index}" for index in range(CLEAN_ROUTE_NUM_LOGGED_BLOCKS)
)
CORR_ROUTER_MODELS = {
    "ProMoE_TC_B_corr_router", "ProMoE_TC_B_clean_route_corr_router",
    "ProMoE_TC_L_clean_route_corr_router", "ProMoE_TC_XL_clean_route_corr_router",
}
# Dual-teacher distillation estimates clean latents during training only;
# it has no sampling corrector and must not enter CORR_ROUTER_MODELS.
CORR_REFERENCE_MODELS = CORR_ROUTER_MODELS | {"ProMoE_TC_B_clean_route_dual_teacher"}
CORR_ROUTER_NUM_LOGGED_BLOCKS = 14
CORR_ROUTER_STAT_NAMES = (
    "corr_router_delta_abs",
    "corr_router_delta_mean",
    "corr_router_delta_abs_max",
    "corr_router_switch_ref",
    "corr_router_switch_noref",
    "corr_router_switch_cond_ref",
    "corr_router_switch_null_ref",
    "corr_router_gate_mean",
    "corr_router_gate_min",
    "corr_router_gate_max",
    "corr_router_gate_neg_frac",
    "corr_router_ref_frac",
    "corr_router_ref_gap",
    "corr_router_null_ref_frac",
) + tuple(
    f"corr_router_{field}_s{index}"
    for index in range(CORR_ROUTER_NUM_SIGMA_BINS)
    for field in ("delta_abs", "switch_ref", "gate_neg_frac")
) + tuple(
    f"corr_router_delta_abs_b{index}" for index in range(CORR_ROUTER_NUM_LOGGED_BLOCKS)
) + tuple(
    f"corr_router_gate_neg_frac_b{index}" for index in range(CORR_ROUTER_NUM_LOGGED_BLOCKS)
)
TRAINER_STATE_VERSION = 2
LEGACY_TRAINER_STATE_VERSION = 1
AUGMENTATION_SEED_VERSION = 1
SAMPLER_CONTRACT_VERSION = 1
DATASET_IDENTITY_VERSION = 1
IMAGENET_NUM_CLASSES = 1000
_UINT64_MASK = (1 << 64) - 1
RUN_ID_ENV = "PROMOE_RUN_ID"
STRICT_PROVENANCE_ENV = "PROMOE_STRICT_PROVENANCE"
TRAINING_PROVENANCE_VERSION = 1
SIGNAL_BALANCE_PROVENANCE_PATH = (
    "research_on_expert_learning_signal_balance/git_provenance.py"
)
STRICT_PROVENANCE_SOURCE_PATHS = {
    "ProMoE_TC_B": (
        "requirements.txt",
        "config.py",
        "utils.py",
        "train.py",
        "models/models_ProMoE_TC.py",
        "models/modules.py",
        "models/phase_metric.py",
        SIGNAL_BALANCE_PROVENANCE_PATH,
    ),
    "ProMoE_TC_B_expert_contra": (
        "requirements.txt",
        "config.py",
        "utils.py",
        "train.py",
        "models/models_ProMoE_TC.py",
        "models/models_ProMoE_TC_expert_contra.py",
        "models/modules.py",
        SIGNAL_BALANCE_PROVENANCE_PATH,
    ),
    "ProMoE_TC_B_capacity_combo": (
        "requirements.txt",
        "config.py",
        "utils.py",
        "train.py",
        "models/models_ProMoE_TC.py",
        "models/models_ProMoE_TC_capacity_combo.py",
        "models/models_ProMoE_TC_expert_contra.py",
        "models/modules.py",
        SIGNAL_BALANCE_PROVENANCE_PATH,
    ),
}
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _synchronize_sealed_error(local_error, phase, world_size):
    errors = [None] * int(world_size)
    if dist.is_initialized():
        dist.all_gather_object(errors, local_error)
    else:
        errors[0] = local_error
    failures = [
        f"rank {rank}: {error}"
        for rank, error in enumerate(errors)
        if error is not None
    ]
    if failures:
        raise RuntimeError(f"{phase} failed; " + "; ".join(failures))


def _build_latent_class_to_idx(observed_class_names, root_class_names):
    observed = sorted(set(observed_class_names))
    if not observed:
        raise ValueError("No latent class directories contain latent files")

    if all(name.isdigit() for name in observed):
        labels = [int(name) for name in observed]
        if len(labels) != len(set(labels)) or any(
            not 0 <= label < IMAGENET_NUM_CLASSES for label in labels
        ):
            raise ValueError(
                "Numeric latent class directories must map uniquely into [0, 999]"
            )
        return dict(zip(observed, labels))

    is_synset_layout = all(
        len(name) == 9 and name.startswith('n') and name[1:].isdigit()
        for name in observed
    )
    if not is_synset_layout:
        raise ValueError(
            "Latent class directories must be numeric labels or ImageNet "
            f"synsets, got examples: {observed[:3]}"
        )

    root_classes = sorted(set(root_class_names))
    if (
        len(root_classes) != IMAGENET_NUM_CLASSES
        or not all(
            len(name) == 9 and name.startswith('n') and name[1:].isdigit()
            for name in root_classes
        )
    ):
        raise ValueError(
            "Synset latent layout must expose exactly 1000 ImageNet class "
            f"directories, found {len(root_classes)}"
        )
    unknown = sorted(set(observed) - set(root_classes))
    if unknown:
        raise ValueError(f"Latent files reference unknown synsets: {unknown[:3]}")
    return {name: index for index, name in enumerate(root_classes)}


def _require_nonnegative_index(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a non-negative integer") from error
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _mix_uint64(value):
    value = (value + 0x9E3779B97F4A7C15) & _UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return value ^ (value >> 31)


def _augmentation_seed(
    base_seed,
    rank,
    epoch,
    batch_index,
    sample_position,
    sample_index,
):
    """Derive augmentation randomness from the sampler position, not a worker."""

    components = (
        base_seed,
        rank,
        epoch,
        batch_index,
        sample_position,
        sample_index,
        AUGMENTATION_SEED_VERSION,
    )
    mixed = 0
    for name, component in zip(
        (
            'base_seed',
            'rank',
            'epoch',
            'batch_index',
            'sample_position',
            'sample_index',
            'augmentation_seed_version',
        ),
        components,
    ):
        component = _require_nonnegative_index(component, name)
        mixed = _mix_uint64(mixed ^ _mix_uint64(component))
    return mixed & ((1 << 63) - 1)


def _split_dataset_index(index):
    if not isinstance(index, tuple):
        return _require_nonnegative_index(index, 'sample_index'), None
    if len(index) != 2:
        raise ValueError("Seeded dataset index must be (sample_index, augmentation_seed)")
    sample_index, augmentation_seed = index
    return (
        _require_nonnegative_index(sample_index, 'sample_index'),
        _require_nonnegative_index(augmentation_seed, 'augmentation_seed'),
    )


def _hash_dataset_record(digest, *values):
    for value in values:
        encoded = str(value).encode('utf-8', errors='surrogateescape')
        digest.update(len(encoded).to_bytes(8, byteorder='little'))
        digest.update(encoded)


def _builtin_dataset(dataset):
    return type(dataset) in (LatentFolder, CustomImageFolder, SeededImageFolder)


def _dataset_sampler_identity(dataset, *, dataset_type_override=None, resolve_paths=False):
    """Fingerprint the ordered samples and labels that drive sampler indices."""

    if hasattr(dataset, 'latent_paths') and hasattr(dataset, 'class_to_idx'):
        root = getattr(dataset, 'latent_dir', None)
        samples = (
            (
                path,
                dataset.class_to_idx[os.path.basename(os.path.dirname(path))],
            )
            for path in dataset.latent_paths
        )
    elif hasattr(dataset, 'image_paths') and hasattr(dataset, 'class_to_idx'):
        root = getattr(dataset, 'root_dir', None)
        samples = (
            (
                path,
                dataset.class_to_idx[os.path.basename(os.path.dirname(path))],
            )
            for path in dataset.image_paths
        )
    elif hasattr(dataset, 'samples'):
        root = getattr(dataset, 'root', None)
        samples = iter(dataset.samples)
    else:
        raise TypeError(
            "Dataset must expose ordered paths and labels for resumable training"
        )

    normalized_root = os.path.normpath(root) if root is not None else None
    digest = hashlib.sha256()
    # Keep the historical multiprocess checkpoint format for both launchers.
    module = "__mp_main__" if _builtin_dataset(dataset) else type(dataset).__module__
    dataset_type = dataset_type_override or f"{module}.{type(dataset).__qualname__}"
    _hash_dataset_record(
        digest,
        DATASET_IDENTITY_VERSION,
        dataset_type,
        len(dataset),
    )
    sample_count = 0
    for path, label in samples:
        if resolve_paths:
            # Historical v2 cache hits resolved the samples but kept the configured root.
            path = str(Path(path).resolve())
        normalized_path = os.path.normpath(path)
        if normalized_root is not None:
            normalized_path = os.path.relpath(normalized_path, normalized_root)
        _hash_dataset_record(digest, normalized_path, operator.index(label))
        sample_count += 1
    if sample_count != len(dataset):
        raise ValueError(
            "Dataset sample metadata length differs from the dataset length"
        )
    return {
        'version': DATASET_IDENTITY_VERSION,
        'type': dataset_type,
        'num_samples': sample_count,
        'ordered_samples_sha256': digest.hexdigest(),
    }


def _build_sampler_contract(
    dataset,
    sampler_type,
    global_seed,
    per_rank_batch_size,
    case1_prob=None,
):
    if sampler_type not in {'distributed', 'structured_distributed'}:
        raise ValueError(f"Unsupported sampler type: {sampler_type!r}")
    global_seed = _require_nonnegative_index(global_seed, 'global_seed')
    per_rank_batch_size = _require_nonnegative_index(
        per_rank_batch_size,
        'per_rank_batch_size',
    )
    if per_rank_batch_size < 1:
        raise ValueError("per_rank_batch_size must be positive")
    if sampler_type == 'structured_distributed':
        case1_prob = float(case1_prob)
        if not math.isfinite(case1_prob) or not 0.0 <= case1_prob <= 1.0:
            raise ValueError("structured_batch_case1_prob must be in [0, 1]")
    elif case1_prob is not None:
        raise ValueError("case1_prob only applies to structured sampling")
    return {
        'version': SAMPLER_CONTRACT_VERSION,
        'type': sampler_type,
        'global_seed': global_seed,
        'per_rank_batch_size': per_rank_batch_size,
        'drop_last': False,
        'case1_prob': case1_prob,
        'dataset': _dataset_sampler_identity(dataset),
    }


def _validate_sampler_contract(saved_contract, current_contract, *, dataset=None):
    if not isinstance(saved_contract, dict):
        raise ValueError("Checkpoint sampler contract is missing or invalid")
    if not isinstance(current_contract, dict):
        raise ValueError("Current sampler contract is missing or invalid")
    if saved_contract.get('version') != SAMPLER_CONTRACT_VERSION:
        raise ValueError("Checkpoint sampler contract version is incompatible")
    if current_contract.get('version') != SAMPLER_CONTRACT_VERSION:
        raise ValueError("Current sampler contract version is incompatible")
    if saved_contract != current_contract:
        saved_dataset = saved_contract.get('dataset')
        if (_builtin_dataset(dataset) and isinstance(saved_dataset, dict)
                and {**saved_contract, "dataset": current_contract.get("dataset")} == current_contract):
            aliases = {f"{module}.{type(dataset).__qualname__}"
                       for module in ("__mp_main__", "__main__", "train")}
            saved_type = saved_dataset.get("type")
            if isinstance(saved_type, str) and saved_type in aliases:
                if (saved_type != current_contract["dataset"]["type"]
                        and saved_dataset == _dataset_sampler_identity(dataset, dataset_type_override=saved_type)):
                    return
                if (isinstance(dataset, LatentFolder)
                        and Path(dataset.latent_dir).resolve() != Path(os.path.normpath(dataset.latent_dir))
                        and saved_dataset == _dataset_sampler_identity(
                            dataset, dataset_type_override=saved_type, resolve_paths=True)):
                    return
        changed_fields = sorted(
            key
            for key in set(saved_contract) | set(current_contract)
            if saved_contract.get(key) != current_contract.get(key)
        )
        raise ValueError(
            "Checkpoint sampler contract differs from the current data pipeline: "
            f"{changed_fields}"
        )


class ResumableBatchSampler:
    """Skip consumed batches and attach restart-stable augmentation seeds."""

    def __init__(self, batch_sampler, seed=0, rank=0):
        self.batch_sampler = batch_sampler
        self.seed = _require_nonnegative_index(seed, 'seed')
        self.rank = _require_nonnegative_index(rank, 'rank')
        self.epoch = 0
        self.start_batch = 0

    @property
    def full_length(self):
        return len(self.batch_sampler)

    def set_epoch(self, epoch):
        epoch = _require_nonnegative_index(epoch, 'epoch')
        self.epoch = epoch
        target = self.batch_sampler
        if hasattr(target, 'set_epoch'):
            target.set_epoch(epoch)
            return
        sampler = getattr(target, 'sampler', None)
        if sampler is None or not hasattr(sampler, 'set_epoch'):
            raise TypeError("Wrapped batch sampler does not support set_epoch")
        sampler.set_epoch(epoch)

    def set_start_batch(self, start_batch):
        if (
            isinstance(start_batch, bool)
            or not isinstance(start_batch, int)
            or not 0 <= start_batch <= self.full_length
        ):
            raise ValueError(
                f"start_batch must be in [0, {self.full_length}], "
                f"got {start_batch!r}"
            )
        self.start_batch = start_batch

    def __iter__(self):
        for batch_index, batch in enumerate(self.batch_sampler):
            if batch_index >= self.start_batch:
                yield [
                    (
                        _require_nonnegative_index(index, 'sample_index'),
                        _augmentation_seed(
                            self.seed,
                            self.rank,
                            self.epoch,
                            batch_index,
                            sample_position,
                            index,
                        ),
                    )
                    for sample_position, index in enumerate(batch)
                ]

    def __len__(self):
        return self.full_length - self.start_batch


def _publish_paths(cache_file, paths):
    directory = osp.dirname(cache_file) or "."
    os.makedirs(directory, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=directory, prefix=osp.basename(cache_file) + ".",
                                      suffix=".part", mode="w", delete=False)
    try:
        with tmp:
            tmp.write('\n'.join(paths))
        os.replace(tmp.name, cache_file)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class CustomImageFolder(Dataset):
    def __init__(self, root_dir, cfg=None):
        self.root_dir = root_dir
        self.CACHE_FILE = 'preprocess/image_paths_cache.txt'
        self.image_paths = self._load_or_generate_image_paths()
        self.class_to_idx = self._get_class_to_idx()
        self.latent_dir_name = 'sd-vae-ft-mse_Latents_256img_npz'
        self.latent_shape = (4, 1, cfg.image_size // 8, cfg.image_size // 8)

    def _load_or_generate_image_paths(self):
        if os.path.exists(self.CACHE_FILE) and os.path.getsize(self.CACHE_FILE) > 0:
            with open(self.CACHE_FILE, 'r') as f:
                image_paths = f.read().splitlines()
            logging.info(f"****************Loaded image paths from cache: {self.CACHE_FILE}")
            return image_paths

        image_paths = sorted(self._get_image_paths(self.root_dir))
        _publish_paths(self.CACHE_FILE, image_paths)
        
        logging.info(f"****************Generated cache for image paths: {self.CACHE_FILE}")
        return image_paths

    def _get_class_to_idx(self):
        # Deduce classes from directory names in the root directory
        classes = sorted({os.path.basename(os.path.dirname(path)) for path in self.image_paths})
        return {cls_name: idx for idx, cls_name in enumerate(classes)}

    def _get_image_paths(self, root_dir):
        image_paths = []
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            futures = []
            for entry in os.scandir(root_dir):
                if entry.is_dir(follow_symlinks=False):
                    futures.append(executor.submit(self._get_image_paths_from_dir, entry.path))
                elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    image_paths.append(entry.path)

            for future in as_completed(futures):
                image_paths.extend(future.result())

        return image_paths

    def _get_image_paths_from_dir(self, dir_path):
        image_paths = []
        with os.scandir(dir_path) as entries:
            for entry in entries:
                if entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    image_paths.append(entry.path)
                elif entry.is_dir(follow_symlinks=False):
                    image_paths.extend(self._get_image_paths_from_dir(entry.path))
        return image_paths

    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        idx, augmentation_seed = _split_dataset_index(idx)
        img_path = self.image_paths[idx]

        # Deduce class label from parent directory name
        class_name = os.path.basename(os.path.dirname(img_path))
        label = self.class_to_idx[class_name]

        latent_path = img_path.replace('train', self.latent_dir_name)
        latent_path = os.path.splitext(latent_path)[0] + '.latent.npz'

        if osp.exists(latent_path):
            use_flip = (
                bool(augmentation_seed & 1)
                if augmentation_seed is not None
                else bool(torch.rand(1) >= 0.5)
            )
            latent_key = 'latent_flip' if use_flip else 'latent'
            with np.load(latent_path) as npz_data:
                latent_z_data = np.array(npz_data[latent_key], copy=True)
            latent_z = torch.from_numpy(latent_z_data)
        else:
            latent_z = torch.zeros(self.latent_shape)
            logging.info(f"{latent_path} is not exists!!!!")

        return img_path, label, latent_z


class LatentFolder(Dataset):
    """Pre-encoded-latents dataset that does not require the image folder.

    Parquet-direct preprocessing uses zero-padded numeric class directories. The
    original ImageNet preprocessing path uses synset directories such as
    ``n01440764``; sorting those names matches ImageFolder's class-index rule.
    Both layouts contain the same 8-channel VAE distribution parameters.
    """

    ram_cache = None

    def __init__(self, latent_dir, cfg=None):
        self.latent_dir = latent_dir
        self.CACHE_FILE = 'preprocess/latent_paths_cache.txt'
        self._latent_file_stats = None
        self.latent_paths = self._load_or_generate_latent_paths()
        file_stats = self._latent_file_stats
        self._latent_file_stats = None
        self.class_to_idx = self._get_class_to_idx()
        self.ram_cache = None
        ram_cache_enabled, ram_cache_root = resolve_latent_ram_cache_settings(cfg)
        if ram_cache_enabled and self.latent_paths:
            self.ram_cache = SharedLatentRamCache.open_or_create(
                self.latent_dir,
                self.latent_paths,
                ram_cache_root,
                file_stats=file_stats,
            )
            if self.ram_cache is not None:
                total_gib = (
                    self.ram_cache.total_data_nbytes + self.ram_cache.total_state_nbytes
                ) / (1024 ** 3)
                logging.info(
                    "Latent RAM cache ENABLED: dir=%s samples=%d shape=%s dtype=%s "
                    "max_size=%.2fGiB prewarmed=%d/%d (reused=%s)",
                    self.ram_cache.cache_dir,
                    self.ram_cache.num_samples,
                    self.ram_cache.sample_shape,
                    self.ram_cache.dtype_str,
                    total_gib,
                    self.ram_cache.initial_cached,
                    self.ram_cache.num_samples,
                    self.ram_cache.reused_existing,
                )
        elif not ram_cache_enabled:
            logging.info("Latent RAM cache DISABLED (reading .latent.npz directly).")

    def _get_class_to_idx(self):
        observed_class_names = {
            os.path.basename(os.path.dirname(path))
            for path in self.latent_paths
        }
        root_class_names = [
            entry.name
            for entry in os.scandir(self.latent_dir)
            if entry.is_dir(follow_symlinks=False)
        ]
        return _build_latent_class_to_idx(
            observed_class_names,
            root_class_names,
        )

    def _load_or_generate_latent_paths(self):
        if os.path.exists(self.CACHE_FILE) and os.path.getsize(self.CACHE_FILE) > 0:
            with open(self.CACHE_FILE, 'r') as f:
                latent_paths = f.read().splitlines()
            # Guard every entry against a stale or mixed-root cache.  Checking
            # only the first line can silently route later samples to another
            # dataset (or to a missing file).
            root = Path(self.latent_dir).resolve()
            cache_valid = bool(latent_paths)
            canonical_paths = []
            resolved_stats = []
            seen_paths = set()
            for cached_path in latent_paths:
                try:
                    resolved = Path(cached_path).resolve()
                    rel = resolved.relative_to(root)
                    st = resolved.stat()
                except (OSError, ValueError):
                    cache_valid = False
                    break
                if (
                    resolved in seen_paths
                    or resolved.suffixes[-2:] != ['.latent', '.npz']
                    or not stat_mod.S_ISREG(st.st_mode)
                ):
                    cache_valid = False
                    break
                seen_paths.add(resolved)
                # Preserve the root spelling used by scandir and the sampler digest.
                canonical_paths.append(os.path.join(self.latent_dir, str(rel)))
                resolved_stats.append((int(st.st_size), int(st.st_mtime_ns), int(st.st_ino)))
            if cache_valid and canonical_paths == sorted(canonical_paths):
                self._latent_file_stats = resolved_stats
                logging.info(f"****************Loaded latent paths from cache: {self.CACHE_FILE}")
                return canonical_paths
            logging.info(
                f"****************Stale or invalid latent cache for {self.latent_dir}; regenerating"
            )

        latent_paths = self._get_latent_paths(self.latent_dir)
        _publish_paths(self.CACHE_FILE, latent_paths)
        logging.info(f"****************Generated cache for latent paths: {self.CACHE_FILE}")
        return latent_paths

    def _get_latent_paths(self, root_dir):
        entries = []
        for entry in os.scandir(root_dir):
            if entry.is_dir(follow_symlinks=False):
                with os.scandir(entry.path) as sub:
                    for e in sub:
                        if e.is_file(follow_symlinks=False) and e.name.endswith('.latent.npz'):
                            st = e.stat(follow_symlinks=False)
                            entries.append(
                                (e.path, (int(st.st_size), int(st.st_mtime_ns), int(st.st_ino)))
                            )
        entries.sort(key=lambda item: item[0])
        self._latent_file_stats = [item[1] for item in entries]
        return [item[0] for item in entries]  # deterministic across DDP ranks

    def __len__(self):
        return len(self.latent_paths)

    def __getitem__(self, idx):
        idx, augmentation_seed = _split_dataset_index(idx)
        latent_path = self.latent_paths[idx]
        class_name = os.path.basename(os.path.dirname(latent_path))
        label = self.class_to_idx[class_name]
        use_flip = (
            bool(augmentation_seed & 1)
            if augmentation_seed is not None
            else bool(torch.rand(1) >= 0.5)
        )
        ram_cache = getattr(self, "ram_cache", None)
        if ram_cache is not None:
            latent_z_data = ram_cache.get(idx, latent_path, use_flip)
        else:
            latent_key = 'latent_flip' if use_flip else 'latent'
            # Missing/corrupt latents fail loudly; no silent zero-fill by design.
            with np.load(latent_path) as npz_data:
                latent_z_data = np.array(npz_data[latent_key], copy=True)
        latent_z = torch.from_numpy(latent_z_data)
        return latent_path, label, latent_z


class SeededImageFolder(ImageFolder):
    """Make the existing stochastic image transform stable across restarts."""

    def __getitem__(self, index):
        sample_index, augmentation_seed = _split_dataset_index(index)
        if augmentation_seed is None:
            return super().__getitem__(sample_index)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(augmentation_seed)
            return super().__getitem__(sample_index)


_EMA_GROUPS = weakref.WeakKeyDictionary()
_EMA_GROUPS_LOCK = threading.Lock()


def _ema_layout(model):
    """Capture registered slots once, including aliases and empty slots."""
    return tuple(
        (
            weakref.ref(module),
            tuple((name, weakref.ref(child) if child is not None else None)
                  for name, child in module._modules.items()),
            tuple(
                tuple((name, tensor, tensor.device, tensor.dtype, tensor.layout)
                      if tensor is not None else (name, None, None, None, None)
                      for name, tensor in registry.items())
                for registry in (module._parameters, module._buffers)
            ),
        )
        for module in model.modules()
    )


def _ema_layout_matches(layout):
    for module_ref, children, slots in layout:
        module = module_ref()
        if module is None or len(module._modules) != len(children):
            return False
        for (name, child), (expected_name, child_ref) in zip(module._modules.items(), children):
            if name != expected_name or child is not (child_ref() if child_ref is not None else None):
                return False
        for registry, expected_slots in zip((module._parameters, module._buffers), slots):
            if len(registry) != len(expected_slots):
                return False
            for (name, tensor), (key, original, device, dtype, layout_kind) in zip(
                registry.items(), expected_slots
            ):
                if name != key or tensor is not original:
                    return False
                if tensor is not None and (
                    tensor.device != device or tensor.dtype != dtype or tensor.layout != layout_kind
                ):
                    return False
    return True


def _build_ema_groups(ema_model, model):
    ema_params = dict(ema_model.named_parameters())
    grouped = {}
    fallback = []
    for name, param in model.named_parameters():
        ema_param = ema_params[name]
        if (
            ema_param.device == param.device
            and ema_param.dtype == param.dtype
            and ema_param.layout == torch.strided
            and param.layout == torch.strided
            and ema_param.is_floating_point()
        ):
            key = (ema_param.device, ema_param.dtype)
            ema_list, model_list = grouped.setdefault(key, ([], []))
            ema_list.append(ema_param)
            model_list.append(param)
        else:
            fallback.append((ema_param, param))

    ema_buffers = dict(ema_model.named_buffers())
    # Preserve copy order and the original cross-device/dtype behavior.
    buffers = tuple((ema_buffers[name], buffer) for name, buffer in model.named_buffers())
    groups = tuple((tuple(ema_list), tuple(model_list)) for ema_list, model_list in grouped.values())
    return _ema_layout(ema_model), _ema_layout(model), groups, tuple(fallback), buffers


@torch.no_grad()
def _update_ema_groups(groups, decay=0.9999):
    grouped, fallback, buffers = groups
    alpha = 1.0 - decay
    for ema_list, model_list in grouped:
        torch._foreach_lerp_(ema_list, model_list, alpha)
    for ema_param, param in fallback:
        ema_param.mul_(decay).add_(param, alpha=alpha)
    for ema_buffer, buffer in buffers:
        ema_buffer.copy_(buffer)


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    with _EMA_GROUPS_LOCK:
        pair_cache = _EMA_GROUPS.get(ema_model)
        if pair_cache is None:
            pair_cache = _EMA_GROUPS[ema_model] = weakref.WeakKeyDictionary()
        entry = pair_cache.get(model)
        if entry is None or not (_ema_layout_matches(entry[0]) and _ema_layout_matches(entry[1])):
            entry = pair_cache[model] = _build_ema_groups(ema_model, model)
        _update_ema_groups(entry[2:], decay)


def _step_with_clipped_grad(optimizer, scaler, parameters, max_norm, *, fused):
    scaler.unscale_(optimizer)
    if fused:
        grads = [p.grad for p in parameters if p.grad is not None]
        total_norm = torch.nn.utils.clip_grad._get_total_norm(grads, 2.0)
        if grads:
            optimizer.grad_scale = ((total_norm + 1e-6) / max_norm).clamp_min(1.0).float().reshape(1)
            try:
                optimizer.step()
            finally:
                del optimizer.grad_scale
        else:
            optimizer.step()
    else:
        total_norm = clip_grad_norm_(parameters, max_norm)
        scaler.step(optimizer)
    scaler.update()
    return total_norm


def _compute_flow_mse_loss(model_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Vectorized Rectified Flow MSE loss equivalent to the mean of per-sample MSEs."""
    return ((model_pred - target) ** 2).mean()


class Tee:
    def __init__(self, original_stream, file_stream):
        self.original_stream = original_stream
        self.file_stream = file_stream

    def write(self, message):
        self.original_stream.write(message)
        self.file_stream.write(message)
        self.flush()

    def flush(self):
        self.original_stream.flush()
        self.file_stream.flush()

    def fileno(self):
        return self.original_stream.fileno()

def setup_logging(output_dir, rank):
    os.makedirs(output_dir, exist_ok=True)
    color_formatter = colorlog.ColoredFormatter(
        '%(log_color)s[%(asctime)s-%(levelname)s]: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        log_colors={
            'DEBUG': 'cyan',
            'INFO': 'blue',
            'WARNING': 'yellow',
            'ERROR': 'red',
            'CRITICAL': 'bold_red',
        }
    )
    plain_formatter = logging.Formatter(
        '[%(asctime)s-%(levelname)s]: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    stream_handler = logging.StreamHandler()
    stream_is_tty = getattr(stream_handler.stream, "isatty", lambda: False)()
    stream_handler.setFormatter(
        color_formatter if stream_is_tty else plain_formatter
    )
    logger.addHandler(stream_handler)

    if rank == 0:
        file_handler = logging.FileHandler(os.path.join(output_dir, "training.log"), mode='a')
        file_handler.setFormatter(plain_formatter)
        logger.addHandler(file_handler)


def format_loss_log(epoch, step, loss_dict, hw_metrics=None):
    values = training_loss_scalars(loss_dict)
    parts = [f"epoch {epoch}-step {step}"]
    parts.extend(f"{name}: {value:.4f}" for name, value in values.items() if name not in {"loss", "total_loss"})
    if "total_loss" in values:
        parts.append(f"total_loss: {values['total_loss']:.4f}")
    if hw_metrics:
        hw_str = format_hw_metrics(hw_metrics)
        if hw_str:
            parts.append(f"| {hw_str}")
    return " ".join(parts)


def _make_flops_calibration_forward(cfg, global_seed, calibration_step):
    def _forward(raw_model, bs, device):
        in_ch, height, width, num_cls = infer_model_input_spec(raw_model)
        z = torch.randn(bs, in_ch, 1, height, width, device=device)
        noise = torch.randn_like(z)
        target = noise - z
        sigmas = torch.linspace(0.1, 0.9, bs, device=device).view(bs, 1, 1, 1)
        t = sigmas.reshape(-1) * float(getattr(cfg, "num_train_timesteps", 1000))
        y = torch.arange(bs, device=device, dtype=torch.long) % max(1, num_cls)
        sigma_5d = sigmas.view(bs, 1, 1, 1, 1)
        noised_z_in = (1.0 - sigma_5d) * z + sigma_5d * noise
        arg_c = {'context': y, 'use_gradient_checkpointing': False}
        if cfg.model_name in DENOISING_REGRET_MODELS:
            arg_c['denoising_target'] = target
            arg_c['training_step'] = calibration_step
        if cfg.model_name in ECMIX_MODELS:
            arg_c['training_step'] = calibration_step
        if cfg.model_name in EXPERT_COS_MODELS:
            arg_c['training_step'] = calibration_step
        if cfg.model_name in DUALREG_MODELS:
            arg_c['training_step'] = calibration_step
        if cfg.model_name in CLEAN_ROUTE_MODELS:
            arg_c['clean_route_z'] = z
            arg_c['clean_route_noise'] = noise
            arg_c['clean_route_sigma'] = sigmas
            arg_c['training_step'] = calibration_step
        if cfg.model_name in CORR_REFERENCE_MODELS:
            if cfg.model_name not in CLEAN_ROUTE_MODELS:
                arg_c['corr_router_z'] = z
                arg_c['corr_router_noise'] = noise
            arg_c['corr_router_sigma'] = sigmas
            arg_c['corr_router_generator'] = _corr_router_generator(
                global_seed, calibration_step, 0, 0, device
            )
        out = raw_model(noised_z_in, t, **arg_c)
        if cfg.model_name in DENOISING_REGRET_MODELS and isinstance(out, tuple):
            pred, regret_loss = out
            if pred.shape[1] != in_ch:
                pred, _ = pred.chunk(2, dim=1)
            if pred.ndim == 4:
                pred = pred.unsqueeze(2)
            return (pred - target).square().mean() + regret_loss
        extra_loss = 0
        if isinstance(out, tuple) and len(out) >= 6 and out[1] == "Capacity_Pred":
            pred = out[0]
            _layer_idx_list, ones_list, pred_c_list, cp_weight = out[2:6]
            bce = nn.BCEWithLogitsLoss()
            for ones, pred_c in zip(ones_list, pred_c_list):
                extra_loss = extra_loss + bce(pred_c, ones) * cp_weight
        else:
            pred = out[0] if isinstance(out, tuple) else out
        if pred.shape[1] != in_ch:
            pred, _ = pred.chunk(2, dim=1)
        if pred.ndim == 4:
            pred = pred.unsqueeze(2)
        return (pred - target).square().mean() + extra_loss
    return _forward


class _KeepOpenEventFileWriter(EventFileWriter):
    """TensorBoard event file written through one open, buffered handle.

    The stock writer opens its file through tf.io.gfile.  Without TensorFlow installed that
    is TensorBoard's fallback, which opens, appends to and closes the file for every record.
    On the CubeFS mount each of those round trips takes about 60 ms and the training loop
    logs about ten scalars per step, so the writer thread fell behind, its queue filled and
    rank 0 trained at 0.86 s/step instead of 0.25 (measured 2026-10-14).  Here records go
    into a 1 MiB buffer that reaches the file when it fills and on every flush, which the
    base class's background thread still issues at least every `flush_secs`.  Only opening
    the file differs from the base class.
    """

    def __init__(self, logdir, max_queue_size=10, flush_secs=120, filename_suffix=""):
        self._logdir = logdir
        os.makedirs(logdir, exist_ok=True)
        self._file_name = osp.join(
            logdir,
            "events.out.tfevents.%010d.%s.%s.%s"
            % (time.time(), socket.gethostname(), os.getpid(), _global_uid.get()),
        ) + filename_suffix
        self._general_file_writer = open(self._file_name, "wb", buffering=1 << 20)
        self._async_writer = _AsyncWriter(
            RecordWriter(self._general_file_writer), max_queue_size, flush_secs
        )
        self.add_event(event_pb2.Event(
            wall_time=time.time(),
            file_version="brain.Event:2",
            source_metadata=event_pb2.SourceMetadata(
                writer="tensorboard.summary.writer.event_file_writer"
            ),
        ))
        self.flush()


class _KeepOpenFileWriter(FileWriter):
    def __init__(self, log_dir, max_queue=10, flush_secs=120, filename_suffix=""):
        self.event_writer = _KeepOpenEventFileWriter(
            str(log_dir), max_queue, flush_secs, filename_suffix
        )


class KeepOpenSummaryWriter(SummaryWriter):
    """SummaryWriter whose event file stays open; see _KeepOpenEventFileWriter."""

    def _get_file_writer(self):
        if self.all_writers is None or self.file_writer is None:
            if self.purge_step is not None:
                raise ValueError("KeepOpenSummaryWriter does not support purge_step")
            self.file_writer = _KeepOpenFileWriter(
                self.log_dir, self.max_queue, self.flush_secs, self.filename_suffix
            )
            self.all_writers = {self.file_writer.get_logdir(): self.file_writer}
        return self.file_writer


def write_loss_dict_to_tensorboard(writer, loss_dict, step):
    values = training_loss_scalars(loss_dict)
    if "total_loss" in values:
        writer.add_scalar('Loss/train', values["total_loss"], step)
    for name, value in values.items():
        if name != "loss":
            writer.add_scalar(f'Loss/{name}', value, step)


def accumulate_loss_dict(running_loss_dict, loss_dict):
    if running_loss_dict is None:
        running_loss_dict = {}
    for name, value in loss_dict.items():
        detached_value = value.detach() if torch.is_tensor(value) else value
        if name in running_loss_dict:
            running_loss_dict[name] = running_loss_dict[name] + detached_value
        else:
            running_loss_dict[name] = detached_value
    return running_loss_dict


def average_loss_dict(loss_dict, divisor):
    averaged = {}
    for name, value in loss_dict.items():
        averaged[name] = value / divisor
    return averaged


def _collect_dino_route_stats(model):
    """Average scalar DINO route diagnostics over the model's MoE blocks."""
    module = model.module if hasattr(model, "module") else model
    sums = {}
    counts = {}
    for submodule in module.modules():
        stats = getattr(submodule, "last_dino_route_stats", None)
        if not isinstance(stats, dict):
            continue
        for name, value in stats.items():
            if not torch.is_tensor(value) or value.numel() != 1:
                continue
            value = value.detach().float().reshape(())
            sums[name] = sums.get(name, torch.zeros_like(value)) + value
            counts[name] = counts.get(name, 0) + 1
    return {
        f"dino_route_{name}": value / counts[name]
        for name, value in sums.items()
    }


def _reduce_dino_route_stats(loss_dict):
    """Reduce DINO route diagnostics across ranks at logging boundaries."""
    names = sorted(
        name for name in loss_dict
        if name.startswith("dino_route_")
        and torch.is_tensor(loss_dict[name])
        and loss_dict[name].numel() == 1
    )
    if not names or not dist.is_available() or not dist.is_initialized():
        return
    values = torch.stack([loss_dict[name].detach().float() for name in names])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values.div_(dist.get_world_size())
    for name, value in zip(names, values):
        loss_dict[name] = value


def _collect_capacity_combo_stats(model):
    """Collect fixed-shape diagnostics for the capacity-combo model only.

    Hard routing can leave a rank with an empty expert or too few output
    pools.  Returning a fixed set of scalar keys keeps the later DDP reduction
    identical on every rank.
    """
    module = model.module if hasattr(model, "module") else model
    if not getattr(module, "is_capacity_combo_model", False):
        return {}

    parameter = next(module.parameters(), None)
    if parameter is None:
        return {}
    zero = parameter.detach().float().new_zeros(())
    values = {name: [] for name in CAPACITY_COMBO_STAT_NAMES}

    for submodule in module.modules():
        if not getattr(submodule, "is_capacity_combo_block", False):
            continue
        token_load = getattr(submodule, "last_load_hist", None)
        if torch.is_tensor(token_load) and token_load.numel() > 1:
            token_load = token_load.detach().float().reshape(-1)
            # ``last_load_hist`` is collected from each rank's local batch.
            # Aggregate the vector before computing CV/active-expert counts;
            # averaging per-rank CVs can hide a globally overloaded expert.
            if dist.is_available() and dist.is_initialized():
                token_load = token_load.clone()
                dist.all_reduce(token_load, op=dist.ReduceOp.SUM)
                token_load.div_(dist.get_world_size())
            token_mean = token_load.mean()
            values["moe_route_token_load_cv"].append(
                token_load.std(unbiased=False) / token_mean.clamp_min(1e-6)
            )
            values["moe_route_active_experts"].append(
                (token_load > 0).float().sum()
            )

        for name, attribute in (
            ("moe_route_mean_diag_offset", "last_mean_eps"),
            ("moe_expert_output_contrastive", "last_expert_output_loss"),
            ("moe_expert_param_contrastive", "last_expert_param_loss"),
        ):
            value = getattr(submodule, attribute, None)
            if torch.is_tensor(value) and value.numel() == 1:
                values[name].append(value.detach().float().reshape(()))

    return {
        name: torch.stack(entries).mean() if entries else zero.clone()
        for name, entries in values.items()
    }


def _reduce_capacity_combo_stats(loss_dict):
    """Average the fixed capacity-combo diagnostics over DDP ranks."""
    if not dist.is_available() or not dist.is_initialized():
        return
    if not all(
        name in loss_dict
        and torch.is_tensor(loss_dict[name])
        and loss_dict[name].numel() == 1
        for name in CAPACITY_COMBO_STAT_NAMES
    ):
        return
    names = CAPACITY_COMBO_STAT_NAMES
    values = torch.stack([loss_dict[name].detach().float() for name in names])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values.div_(dist.get_world_size())
    for name, value in zip(names, values):
        loss_dict[name] = value


def _collect_ecmix_stats(model):
    """Collect fixed-shape diagnostics for the EC-mixing model only.

    The TC load is what token choice assigns in this step, also on a complete
    EC step, so the curves show whether TC routing itself becomes balanced.
    Histograms are summed over ranks before the per-block CV and max share.
    """
    module = model.module if hasattr(model, "module") else model
    if not getattr(module, "is_ecmix_model", False):
        return {}

    blocks = [block.mlp for block in module.blocks if block.use_moe]
    num_experts = blocks[0].num_routed_experts
    load = blocks[0].cluster_centers.detach().new_zeros(
        len(blocks), num_experts, dtype=torch.float32
    )
    tc_losses = []
    ec_losses = []
    for index, block in enumerate(blocks):
        if torch.is_tensor(block.last_tc_load_hist):
            load[index] = block.last_tc_load_hist.detach().float().reshape(-1)[:num_experts]
        if torch.is_tensor(block.last_tc_contrastive_loss):
            tc_losses.append(block.last_tc_contrastive_loss.detach().float().reshape(()))
        if torch.is_tensor(block.last_ec_contrastive_loss):
            ec_losses.append(block.last_ec_contrastive_loss.detach().float().reshape(()))
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(load, op=dist.ReduceOp.SUM)

    zero = load.new_zeros(())
    counted = load[load.sum(dim=1) > 0]
    if counted.numel() > 0:
        mean = counted.mean(dim=1)
        std = (counted - mean.unsqueeze(1)).square().mean(dim=1).sqrt()
        load_cv = (std / mean.clamp_min(1e-6)).mean()
        max_share = (counted.max(dim=1).values / counted.sum(dim=1)).mean()
        active_experts = (counted > 0).float().sum(dim=1).mean()
    else:
        load_cv = max_share = active_experts = zero
    state = module.ecmix_last_state
    return {
        "ecmix_ratio": zero + float(state["ratio"]),
        "ecmix_ec_step": zero + float(state["ec_step"]),
        "ecmix_tc_load_cv": load_cv,
        "ecmix_tc_max_share": max_share,
        "ecmix_tc_active_experts": active_experts,
        "ecmix_tc_contrastive": torch.stack(tc_losses).mean() if tc_losses else zero.clone(),
        "ecmix_ec_contrastive": torch.stack(ec_losses).mean() if ec_losses else zero.clone(),
    }


def _reduce_ecmix_stats(loss_dict):
    """Average the fixed EC-mixing diagnostics over DDP ranks."""
    if not dist.is_available() or not dist.is_initialized():
        return
    if not all(
        name in loss_dict
        and torch.is_tensor(loss_dict[name])
        and loss_dict[name].numel() == 1
        for name in ECMIX_STAT_NAMES
    ):
        return
    values = torch.stack([loss_dict[name].detach().float() for name in ECMIX_STAT_NAMES])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values.div_(dist.get_world_size())
    for name, value in zip(ECMIX_STAT_NAMES, values):
        loss_dict[name] = value


def _collect_expert_cos_stats(model):
    """Per-block diagnostics for the pooled-expert cosine regularizer.

    Both the loss and the *raw* (uncentered) cosine are logged per block.  The
    raw cosine is the tell-tale: the loss only constrains the centered
    directions, and an expert can move its pooled mean with its output bias
    alone, so a run where the loss falls while the raw cosine sits still is
    satisfying the term without changing what the experts compute.  Blocks are
    logged separately because a sum over six blocks can be dominated by one.
    """
    module = model.module if hasattr(model, "module") else model
    if not getattr(module, "is_expert_cos_model", False):
        return {}

    blocks = module.moe_blocks()
    device = blocks[0].cluster_centers.device if blocks else None
    zero = torch.zeros((), device=device, dtype=torch.float32)
    state = module.expert_cos_last_state
    stats = {"expert_cos_lam": zero + float(state["lam"])}

    collected = {"loss": [], "raw_mean": [], "centered_mean": [], "max": [], "active": []}
    for index, block in enumerate(blocks):
        values = {
            "loss": block.last_expert_cos_loss,
            "raw_mean": block.last_expert_cos_raw_mean,
            "centered_mean": block.last_expert_cos_centered_mean,
            "max": block.last_expert_cos_max,
        }
        for name, value in values.items():
            if torch.is_tensor(value):
                collected[name].append(value.detach().float().reshape(()))
        active = block.last_expert_cos_active
        if active is not None:
            collected["active"].append(zero + float(active))
        if index < EXPERT_COS_NUM_LOGGED_BLOCKS:
            stats[f"expert_cos_loss_b{index}"] = (
                values["loss"].detach().float().reshape(())
                if torch.is_tensor(values["loss"]) else zero.clone()
            )
            stats[f"expert_cos_raw_b{index}"] = (
                values["raw_mean"].detach().float().reshape(())
                if torch.is_tensor(values["raw_mean"]) else zero.clone()
            )
    for index in range(len(blocks), EXPERT_COS_NUM_LOGGED_BLOCKS):
        stats[f"expert_cos_loss_b{index}"] = zero.clone()
        stats[f"expert_cos_raw_b{index}"] = zero.clone()

    def _mean(values):
        return torch.stack(values).mean() if values else zero.clone()

    stats["expert_cos_loss"] = _mean(collected["loss"])
    stats["expert_cos_raw_mean"] = _mean(collected["raw_mean"])
    stats["expert_cos_centered_mean"] = _mean(collected["centered_mean"])
    stats["expert_cos_max"] = _mean(collected["max"])
    stats["expert_cos_active_experts"] = _mean(collected["active"])
    return stats


def _reduce_expert_cos_stats(loss_dict):
    """Average the pooled-expert cosine diagnostics over DDP ranks."""
    if not dist.is_available() or not dist.is_initialized():
        return
    if not all(
        name in loss_dict
        and torch.is_tensor(loss_dict[name])
        and loss_dict[name].numel() == 1
        for name in EXPERT_COS_STAT_NAMES
    ):
        return
    values = torch.stack([loss_dict[name].detach().float() for name in EXPERT_COS_STAT_NAMES])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values.div_(dist.get_world_size())
    for name, value in zip(EXPERT_COS_STAT_NAMES, values):
        loss_dict[name] = value


def _collect_dualreg_stats(model):
    """Per-block diagnostics for the combined LS-Reg + expert regularizer model.

    Three quantities decide whether the expert term is doing real work, and all
    three are logged per block because a six-block sum can be dominated by one:

    * ``loss`` -- a term that is identically zero is the failure this project
      already paid for twice (expert_contra's exp(-L2/tau) at tau=0.5).
    * ``raw`` -- the *uncentered* cosine.  The loss only constrains the centered
      directions, and an expert can move its pooled mean with its output bias
      alone, so a falling loss with a motionless raw cosine means the term is
      being satisfied without changing what the experts compute.
    * ``dist`` -- the smallest pooled pair distance.  It is what grew ~20 -> ~92
      during training and killed the l2 form; the cosine form should be
      indifferent to it.
    """
    module = model.module if hasattr(model, "module") else model
    if not getattr(module, "is_dualreg_model", False):
        return {}

    blocks = module.moe_blocks()
    device = blocks[0].cluster_centers.device if blocks else None
    zero = torch.zeros((), device=device, dtype=torch.float32)
    stats = {"dualreg_lam": zero + float(module.dualreg_last_state["lam"])}

    collected = {"loss": [], "raw": [], "centered": [], "max": [], "dist": [], "eps": []}
    for index, block in enumerate(blocks):
        per_block = {
            "loss": block.last_expert_reg_loss,
            "raw": block.last_expert_reg_raw_mean,
            "centered": block.last_expert_reg_centered_mean,
            "max": block.last_expert_reg_max,
            "dist": block.last_expert_reg_dist_min,
            "eps": block.last_mean_eps,
        }
        for name, value in per_block.items():
            if torch.is_tensor(value):
                collected[name].append(value.detach().float().reshape(()))
        if block.last_expert_reg_active is not None:
            collected.setdefault("active", []).append(zero + float(block.last_expert_reg_active))
        if index < DUALREG_NUM_LOGGED_BLOCKS:
            for field in ("loss", "raw", "dist"):
                value = per_block[field]
                stats[f"dualreg_{field}_b{index}"] = (
                    value.detach().float().reshape(()) if torch.is_tensor(value) else zero.clone()
                )
    for index in range(len(blocks), DUALREG_NUM_LOGGED_BLOCKS):
        for field in ("loss", "raw", "dist"):
            stats[f"dualreg_{field}_b{index}"] = zero.clone()

    def _mean(values):
        return torch.stack(values).mean() if values else zero.clone()

    stats["dualreg_expert_loss"] = _mean(collected["loss"])
    stats["dualreg_raw_cos"] = _mean(collected["raw"])
    stats["dualreg_centered_cos"] = _mean(collected["centered"])
    stats["dualreg_max_cos"] = _mean(collected["max"])
    stats["dualreg_min_dist"] = _mean(collected["dist"])
    stats["dualreg_active_experts"] = _mean(collected.get("active", []))
    stats["dualreg_ls_mean_offset"] = _mean(collected["eps"])
    return stats


def _reduce_dualreg_stats(loss_dict):
    """Average the combined-regularizer diagnostics over DDP ranks."""
    if not dist.is_available() or not dist.is_initialized():
        return
    if not all(
        name in loss_dict
        and torch.is_tensor(loss_dict[name])
        and loss_dict[name].numel() == 1
        for name in DUALREG_STAT_NAMES
    ):
        return
    values = torch.stack([loss_dict[name].detach().float() for name in DUALREG_STAT_NAMES])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values.div_(dist.get_world_size())
    for name, value in zip(DUALREG_STAT_NAMES, values):
        loss_dict[name] = value


def _collect_regcombo_stats(model):
    """Per-block diagnostics for the regularizer-combination model.

    The expert repulsion is exp(-L2/tau), whose value can sit anywhere from
    ~1e-90 to ~1 depending on tau, so the loss is also logged as log10: the
    text log keeps four decimals, which would print every small value as 0.
    ``dist`` is the pair distance the exponent acts on and ``norm`` the mean
    vector norm, which shows the term being met by inflating weights or
    outputs.  Blocks without the term report zeros (log10 of 1e-30 for the
    loss), so a fixed set of names reaches the cross-rank reduction.
    """
    module = model.module if hasattr(model, "module") else model
    if not getattr(module, "is_regcombo_model", False):
        return {}

    blocks = module.moe_blocks()
    device = blocks[0].cluster_centers.device if blocks else None
    zero = torch.zeros((), device=device, dtype=torch.float32)
    floor = 1e-30

    def _scalar(value):
        return value.detach().float().reshape(()) if torch.is_tensor(value) else None

    collected = {"eps": [], "loss": [], "dist_min": [], "dist_mean": [], "norm": [], "active": []}
    stats = {}
    for index, block in enumerate(blocks):
        per_block = {
            "eps": _scalar(block.last_mean_eps),
            "loss": _scalar(block.last_expert_loss),
            "dist_min": _scalar(block.last_expert_dist_min),
            "dist_mean": _scalar(block.last_expert_dist_mean),
            "norm": _scalar(block.last_expert_norm_mean),
        }
        for name, value in per_block.items():
            if value is not None:
                collected[name].append(value)
        if block.compute_expert_contrastive and block.last_expert_active is not None:
            collected["active"].append(zero + float(block.last_expert_active))
        if index < REGCOMBO_NUM_LOGGED_BLOCKS:
            loss = per_block["loss"]
            stats[f"regcombo_loss_log10_b{index}"] = (
                torch.log10(loss.clamp_min(floor)) if loss is not None else zero + math.log10(floor)
            )
            dist_min = per_block["dist_min"]
            stats[f"regcombo_dist_min_b{index}"] = dist_min if dist_min is not None else zero.clone()
    for index in range(len(blocks), REGCOMBO_NUM_LOGGED_BLOCKS):
        stats[f"regcombo_loss_log10_b{index}"] = zero + math.log10(floor)
        stats[f"regcombo_dist_min_b{index}"] = zero.clone()

    def _mean(values):
        return torch.stack(values).mean() if values else zero.clone()

    stats["regcombo_ls_offset"] = _mean(collected["eps"])
    stats["regcombo_expert_loss"] = _mean(collected["loss"])
    stats["regcombo_expert_loss_log10"] = torch.log10(stats["regcombo_expert_loss"].clamp_min(floor))
    stats["regcombo_expert_dist_min"] = _mean(collected["dist_min"])
    stats["regcombo_expert_dist_mean"] = _mean(collected["dist_mean"])
    stats["regcombo_expert_norm"] = _mean(collected["norm"])
    stats["regcombo_expert_active"] = _mean(collected["active"])
    return stats


def _route_stat_sum(tensors):
    if not (dist.is_available() and dist.is_initialized()):
        return tensors
    packed = torch.cat([tensor.flatten() for tensor in tensors])
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    return tuple(part.view_as(tensor)
                 for part, tensor in zip(packed.split([t.numel() for t in tensors]), tensors))


def _clean_route_stat_inputs(module):
    blocks = module.moe_blocks()
    zero = torch.zeros((), device=blocks[0].cluster_centers.device, dtype=torch.float32)

    def _per_block(name):
        values = [getattr(block, name) for block in blocks]
        if any(value is None for value in values):
            raise RuntimeError(f"clean_route block has no {name}: the student pass did not run")
        return torch.stack([value.detach().float() for value in values])

    kl = _per_block("last_kl")
    stats = {
        "clean_route_align_loss": _per_block("last_align_loss").sum(),
        "clean_route_align_weight": _per_block("last_align_weight").mean(),
        "clean_route_contrastive_loss": _per_block("last_contrastive_loss").sum(),
        "clean_route_kl": kl.mean(),
        "clean_route_real_kl": _per_block("last_real_kl").mean() if getattr(module, "is_dual_route_model", False) else zero,
        "clean_route_estimated_kl": _per_block("last_estimated_kl").mean() if getattr(module, "is_dual_route_model", False) else zero,
        "clean_route_agreement": _per_block("last_agreement").mean(),
        "clean_route_student_entropy": _per_block("last_student_entropy").mean(),
        "clean_route_teacher_entropy": _per_block("last_teacher_entropy").mean(),
        "clean_route_student_image_dominance": _per_block("last_student_image_dominance").mean(),
        "clean_route_teacher_image_dominance": _per_block("last_teacher_image_dominance").mean(),
    }
    for index in range(CLEAN_ROUTE_NUM_LOGGED_BLOCKS):
        stats[f"clean_route_kl_b{index}"] = kl[index] if index < len(blocks) else zero
    return stats, (
        _per_block("last_student_load"), _per_block("last_teacher_load"),
        _per_block("last_sigma_bins").sum(dim=0), _per_block("last_gate_sum"), _per_block("last_gate_count"),
    )


def _clean_route_global_stats(values):
    student_load, teacher_load, sigma_bins, gate_sum, gate_count = values
    zero = student_load.new_zeros(())

    def _max_share(load):
        totals = load.sum(dim=1)
        counted = totals > 0
        shares = load.max(dim=1).values / totals.clamp_min(1.0)
        return torch.where(counted, shares, zero).sum() / counted.sum().clamp_min(1)

    student_totals = student_load.sum(dim=1)
    student_active = (student_load > 0).sum(dim=1).float()
    has_student_tokens = student_totals > 0
    active_experts = torch.where(has_student_tokens, student_active, zero).sum() / has_student_tokens.sum().clamp_min(1)
    min_active = torch.where(has_student_tokens, student_active, float("inf")).min()
    min_active_experts = torch.where(torch.isinf(min_active), zero, min_active)
    student_max_shares = torch.where(
        has_student_tokens,
        student_load.max(dim=1).values / student_totals.clamp_min(1.0),
        zero,
    )
    total_gate_count = gate_count.sum()

    stats = {
        "clean_route_gate_mean": torch.where(
            total_gate_count > 0, gate_sum.sum() / total_gate_count.clamp_min(1.0), zero
        ),
        "clean_route_student_max_share": _max_share(student_load),
        "clean_route_teacher_max_share": _max_share(teacher_load),
        "clean_route_student_active_experts": active_experts,
        "clean_route_student_min_active_experts": min_active_experts,
    }
    counts = sigma_bins[2]
    for index in range(CLEAN_ROUTE_NUM_SIGMA_BINS):
        has_tokens = counts[index] > 0
        denominator = counts[index].clamp_min(1.0)
        stats[f"clean_route_kl_s{index}"] = torch.where(has_tokens, sigma_bins[0, index] / denominator, zero)
        stats[f"clean_route_agree_s{index}"] = torch.where(has_tokens, sigma_bins[1, index] / denominator, zero)
    for index in range(CLEAN_ROUTE_NUM_LOGGED_BLOCKS):
        stats[f"clean_route_student_max_share_b{index}"] = (
            student_max_shares[index] if index < student_load.shape[0] else zero
        )
    return stats


def _collect_clean_route_stats(model):
    """Report rank-local scalars and diagnostics derived from global token counts."""
    module = model.module if hasattr(model, "module") else model
    if not getattr(module, "is_clean_route_model", False):
        return {}
    local, counts = _clean_route_stat_inputs(module)
    return {**local, **_clean_route_global_stats(_route_stat_sum(counts))}


def _reduce_clean_route_stats(loss_dict):
    """Average the clean-route diagnostics over DDP ranks."""
    if not dist.is_available() or not dist.is_initialized():
        return
    if not all(
        name in loss_dict
        and torch.is_tensor(loss_dict[name])
        and loss_dict[name].numel() == 1
        for name in CLEAN_ROUTE_STAT_NAMES
    ):
        return
    values = torch.stack([loss_dict[name].detach().float() for name in CLEAN_ROUTE_STAT_NAMES])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values.div_(dist.get_world_size())
    for name, value in zip(CLEAN_ROUTE_STAT_NAMES, values):
        loss_dict[name] = value


def _corr_router_generator(global_seed, step, micro_step, rank, device):
    """The generator of a corr_router model's reference coin and gaps for one micro-batch.

    Its seed depends only on the run's seed and the micro-batch's position, so
    a resumed run draws what an uninterrupted one draws, and the global RNG
    stream (data, noise, sigma, label dropout) stays the base model's.
    """
    seed = ((int(global_seed) * 1_000_003 + int(step)) * 1_009 + int(micro_step)) * 4_099 + int(rank)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed % (1 << 63))
    return generator


def _corr_router_stat_inputs(module):
    blocks = module.moe_blocks()
    if (module.last_corr_reference is None or module.last_corr_null_ref_count is None
            or any(block.last_corr_bins is None or block.last_corr_extrema is None for block in blocks)):
        raise RuntimeError("corr_router diagnostics are missing: the training pass did not run")
    bins = torch.stack([block.last_corr_bins.detach().float() for block in blocks])
    extrema = torch.stack([block.last_corr_extrema.detach().float() for block in blocks])
    reference = torch.cat((module.last_corr_reference.detach().float(),
                           module.last_corr_null_ref_count.detach().float().reshape(1)))
    return bins, reference, extrema


def _corr_router_global_stats(bins, reference, extrema):
    if dist.is_available() and dist.is_initialized():
        extrema[:, 1].neg_()
        dist.all_reduce(extrema, op=dist.ReduceOp.MAX)
        extrema[:, 1].neg_()

    zero = torch.zeros((), device=bins.device, dtype=torch.float32)

    def _ratio(numerator, denominator):
        return torch.where(denominator > 0, numerator / denominator.clamp_min(1.0), zero)

    row = {name: index for index, name in enumerate(CORR_BIN_ROWS)}
    per_bin = bins.sum(dim=0)
    total = per_bin.sum(dim=1)
    has_tokens = total[row["tokens"]] > 0
    stats = {
        "corr_router_delta_abs": _ratio(total[row["delta_abs"]], total[row["tokens"]]),
        "corr_router_delta_mean": _ratio(total[row["delta_mean"]], total[row["tokens"]]),
        "corr_router_delta_abs_max": torch.where(has_tokens, extrema[:, 0].max(), zero),
        "corr_router_switch_ref": _ratio(total[row["switch_ref"]], total[row["ref_tokens"]]),
        "corr_router_switch_noref": _ratio(total[row["switch_noref"]], total[row["noref_tokens"]]),
        "corr_router_switch_cond_ref": _ratio(
            total[row["switch_cond_ref"]], total[row["cond_ref_tokens"]]
        ),
        "corr_router_switch_null_ref": _ratio(
            total[row["switch_null_ref"]], total[row["null_ref_tokens"]]
        ),
        "corr_router_gate_mean": _ratio(total[row["gate"]], total[row["tokens"]]),
        "corr_router_gate_min": torch.where(has_tokens, extrema[:, 1].min(), zero),
        "corr_router_gate_max": torch.where(has_tokens, extrema[:, 2].max(), zero),
        "corr_router_gate_neg_frac": _ratio(total[row["gate_negative"]], total[row["tokens"]]),
        "corr_router_ref_frac": _ratio(reference[0], reference[1]),
        "corr_router_ref_gap": _ratio(reference[2], reference[0]),
        "corr_router_null_ref_frac": _ratio(reference[3], reference[1]),
    }
    for index in range(CORR_ROUTER_NUM_SIGMA_BINS):
        stats[f"corr_router_delta_abs_s{index}"] = _ratio(
            per_bin[row["delta_abs"], index], per_bin[row["tokens"], index]
        )
        stats[f"corr_router_switch_ref_s{index}"] = _ratio(
            per_bin[row["switch_ref"], index], per_bin[row["ref_tokens"], index]
        )
        stats[f"corr_router_gate_neg_frac_s{index}"] = _ratio(
            per_bin[row["gate_negative"], index], per_bin[row["tokens"], index]
        )
    per_block = bins.sum(dim=2)
    for index in range(CORR_ROUTER_NUM_LOGGED_BLOCKS):
        stats[f"corr_router_delta_abs_b{index}"] = (
            _ratio(per_block[index, row["delta_abs"]], per_block[index, row["tokens"]])
            if index < bins.shape[0] else zero
        )
        stats[f"corr_router_gate_neg_frac_b{index}"] = (
            _ratio(per_block[index, row["gate_negative"]], per_block[index, row["tokens"]])
            if index < bins.shape[0] else zero
        )
    return stats


def _collect_corr_router_stats(model):
    """Report gate, correction, and reference diagnostics for the global batch."""
    module = model.module if hasattr(model, "module") else model
    if not getattr(module, "is_corr_router_model", False):
        return {}
    bins, reference, extrema = _corr_router_stat_inputs(module)
    return _corr_router_global_stats(*_route_stat_sum((bins, reference)), extrema)


def _collect_training_route_stats(model, *, clean_route, corr_router):
    """Pack rank-averaged scalars and both models' counters into one SUM."""
    module = model.module if hasattr(model, "module") else model
    clean = _clean_route_stat_inputs(module) if clean_route else None
    corr = _corr_router_stat_inputs(module) if corr_router else None
    fields = (torch.stack(tuple(clean[0].values())), *clean[1]) if clean else ()
    reduced = _route_stat_sum(fields + (corr[:2] if corr else ()))
    stats = {}
    if clean:
        values = reduced[0]
        if dist.is_available() and dist.is_initialized():
            values = values / dist.get_world_size()
        stats.update(zip(clean[0], values.unbind()))
        stats.update(_clean_route_global_stats(reduced[1:len(fields)]))
    if corr:
        stats.update(_corr_router_global_stats(*reduced[len(fields):], corr[2]))
    return stats


def _reduce_regcombo_stats(loss_dict):
    """Average the regularizer-combination diagnostics over DDP ranks."""
    if not dist.is_available() or not dist.is_initialized():
        return
    if not all(
        name in loss_dict
        and torch.is_tensor(loss_dict[name])
        and loss_dict[name].numel() == 1
        for name in REGCOMBO_STAT_NAMES
    ):
        return
    values = torch.stack([loss_dict[name].detach().float() for name in REGCOMBO_STAT_NAMES])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values.div_(dist.get_world_size())
    for name, value in zip(REGCOMBO_STAT_NAMES, values):
        loss_dict[name] = value


def _seed_training_rng(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def _new_run_id():
    """Return a process-independent identifier without touching training RNG."""

    configured = os.environ.get(RUN_ID_ENV)
    if configured is None or not configured.strip():
        return uuid.uuid4().hex
    configured = configured.strip()
    if not _valid_run_id(configured):
        raise ValueError(
            f"{RUN_ID_ENV} must contain 16-128 alphanumeric, '_' or '-' characters"
        )
    return configured


def _run_id_is_explicit():
    configured = os.environ.get(RUN_ID_ENV)
    return configured is not None and bool(configured.strip())


def _valid_run_id(value):
    return (
        isinstance(value, str)
        and 16 <= len(value) <= 128
        and (
            ("a" <= value[0] <= "z")
            or ("A" <= value[0] <= "Z")
            or ("0" <= value[0] <= "9")
        )
        and all(
            ("a" <= character <= "z")
            or ("A" <= character <= "Z")
            or ("0" <= character <= "9")
            or character in "_-"
            for character in value
        )
    )


def _broadcast_run_id():
    if not dist.is_initialized():
        return _new_run_id(), _run_id_is_explicit()

    local_run_id = None
    local_error = None
    local_explicit = False
    if dist.get_rank() == 0:
        try:
            local_explicit = _run_id_is_explicit()
            local_run_id = _new_run_id()
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
    values = [local_run_id, local_error, local_explicit]
    dist.broadcast_object_list(values, src=0)
    if values[1] is not None:
        raise ValueError(f"{RUN_ID_ENV} is invalid on rank 0: {values[1]}")
    run_id = values[0]
    if not _valid_run_id(run_id):
        raise ValueError("Broadcast run_id is malformed")
    return run_id, bool(values[2])


def _sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(payload):
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    ).encode('utf-8')
    return hashlib.sha256(serialized).hexdigest()


def _config_source_contract(config_path, payload):
    """Bind the loaded YAML while ignoring only the wrapper stop boundary."""

    if not isinstance(payload, dict):
        raise ValueError("Training config payload must be a mapping")
    normalized = copy.deepcopy(payload)
    num_steps = normalized.get('num_steps')
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
        raise ValueError("Training config num_steps must be a positive integer")
    normalized['num_steps'] = '<runtime-stop-boundary>'
    return {
        'version': TRAINING_PROVENANCE_VERSION,
        'basename': Path(config_path).name,
        'payload_sha256': _json_sha256(normalized),
    }


def _strict_provenance_enabled():
    value = os.environ.get(STRICT_PROVENANCE_ENV, '0').strip()
    if value not in {'0', '1'}:
        raise ValueError(f"{STRICT_PROVENANCE_ENV} must be exactly 0 or 1")
    return value == '1'


def _git_output(*args):
    return subprocess.run(
        ['git', *args],
        cwd=Path(__file__).resolve().parent,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _training_environment_contract():
    if not torch.cuda.is_available():
        raise RuntimeError("Strict training provenance requires CUDA")
    visible = [
        item.strip()
        for item in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
        if item.strip()
    ]
    devices = {}
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        device_uuid = getattr(properties, 'uuid', None)
        if device_uuid is None:
            raise RuntimeError(f"CUDA device UUID is unavailable for cuda:{index}")
        devices[f'cuda:{index}'] = {
            'name': properties.name,
            'compute_capability': [properties.major, properties.minor],
            'total_memory_bytes': properties.total_memory,
            'uuid': str(device_uuid),
        }
    return {
        'python': platform.python_version(),
        'python_executable': str(Path(sys.executable).resolve()),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'cuda_runtime': torch.version.cuda,
        'devices': list(devices),
        'cuda_visible_devices': visible,
        'cuda_devices': devices,
    }


def _collect_strict_training_provenance(cfg):
    source_paths = STRICT_PROVENANCE_SOURCE_PATHS.get(cfg.model_name)
    if source_paths is None:
        raise ValueError(
            f"Strict provenance source paths are not registered for {cfg.model_name}"
        )
    config_contract = getattr(cfg, '_config_source_contract', None)
    if not isinstance(config_contract, dict):
        raise ValueError(
            "Strict provenance requires the source YAML contract from the CLI"
        )
    if (
        config_contract.get('version') != TRAINING_PROVENANCE_VERSION
        or config_contract.get('basename') != f"{cfg.custom_cfg_name}.yaml"
        or not isinstance(config_contract.get('payload_sha256'), str)
        or not _SHA256_PATTERN.fullmatch(config_contract['payload_sha256'])
    ):
        raise ValueError("Training source YAML contract is malformed")

    project_root = Path(__file__).resolve().parent
    git_state = repository_state(project_root)
    commit = git_state['commit']
    origin_commit = git_state['origin_repa']
    status = git_state['status']
    divergence = _git_output(
        'rev-list', '--left-right', '--count', 'origin/repa...HEAD'
    )
    if status:
        raise RuntimeError("Strict provenance requires a clean working tree")
    if (
        divergence != '0\t0'
        or origin_commit != commit
        or git_state['authoritative_remote_tip'] != commit
    ):
        raise RuntimeError(
            "Strict provenance requires HEAD to be pushed to origin/repa"
        )

    source_sha256 = {}
    for relative in source_paths:
        path = project_root / relative
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Strict provenance source is missing: {path}")
        source_sha256[relative] = _sha256_file(path)
    verify_worktree_source_manifest(project_root, commit, source_sha256)
    contract = {
        'version': TRAINING_PROVENANCE_VERSION,
        'strict': True,
        'git': {
            'commit': commit,
            'origin_repa_commit': origin_commit,
            'status_clean': True,
            'origin_repa_divergence': divergence,
        },
        'config': copy.deepcopy(config_contract),
        'source_sha256': source_sha256,
        'environment': _training_environment_contract(),
    }
    _validate_training_provenance_contract(contract)
    return contract


def _validate_training_provenance_contract(contract):
    if not isinstance(contract, dict) or set(contract) != {
        'version',
        'strict',
        'git',
        'config',
        'source_sha256',
        'environment',
    }:
        raise ValueError("Strict training provenance fields are malformed")
    if (
        contract['version'] != TRAINING_PROVENANCE_VERSION
        or contract['strict'] is not True
    ):
        raise ValueError("Strict training provenance version is malformed")
    git_contract = contract['git']
    if not isinstance(git_contract, dict) or set(git_contract) != {
        'commit',
        'origin_repa_commit',
        'status_clean',
        'origin_repa_divergence',
    }:
        raise ValueError("Strict training Git provenance is malformed")
    commit = git_contract['commit']
    if (
        not isinstance(commit, str)
        or re.fullmatch(r'[0-9a-f]{40,64}', commit) is None
        or git_contract['origin_repa_commit'] != commit
        or git_contract['status_clean'] is not True
        or git_contract['origin_repa_divergence'] != '0\t0'
    ):
        raise ValueError("Strict training Git provenance is not clean and pushed")
    config_contract = contract['config']
    if not isinstance(config_contract, dict) or set(config_contract) != {
        'version',
        'basename',
        'payload_sha256',
    }:
        raise ValueError("Strict training config provenance is malformed")
    if (
        config_contract['version'] != TRAINING_PROVENANCE_VERSION
        or not isinstance(config_contract['basename'], str)
        or not isinstance(config_contract['payload_sha256'], str)
        or not _SHA256_PATTERN.fullmatch(config_contract['payload_sha256'])
    ):
        raise ValueError("Strict training config provenance is malformed")
    source_sha256 = contract['source_sha256']
    if not isinstance(source_sha256, dict) or not source_sha256:
        raise ValueError("Strict training source provenance is empty")
    for relative, digest in source_sha256.items():
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or '..' in Path(relative).parts
            or not isinstance(digest, str)
            or not _SHA256_PATTERN.fullmatch(digest)
        ):
            raise ValueError("Strict training source provenance is malformed")
    environment = contract['environment']
    if not isinstance(environment, dict) or not isinstance(
        environment.get('cuda_devices'), dict
    ):
        raise ValueError("Strict training environment provenance is malformed")
    return contract


def _training_provenance_matches(checkpoint, current):
    return checkpoint == current


def _broadcast_training_provenance(cfg):
    local_contract = None
    local_error = None
    local_enabled = False
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            local_enabled = _strict_provenance_enabled()
            if local_enabled:
                local_contract = _collect_strict_training_provenance(cfg)
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
    values = [local_contract, local_error, local_enabled]
    if dist.is_initialized():
        dist.broadcast_object_list(values, src=0)
    if values[1] is not None:
        raise RuntimeError("Training provenance failed on rank 0: " + values[1])
    if values[2]:
        if not isinstance(values[0], dict) or values[0].get('strict') is not True:
            raise RuntimeError("Broadcast strict training provenance is malformed")
        _validate_training_provenance_contract(values[0])
        _json_sha256(values[0])
    elif values[0] is not None:
        raise RuntimeError("Non-strict training unexpectedly received provenance")
    return values[0], bool(values[2])


def _persistent_checkpoint_entries(checkpoint_dir):
    """List completed checkpoint-directory entries for fresh-run detection."""

    checkpoint_dir = Path(checkpoint_dir)
    if not os.path.lexists(checkpoint_dir):
        return []
    if checkpoint_dir.is_symlink() or not checkpoint_dir.is_dir():
        raise ValueError(
            f"Checkpoint path must be a real directory: {checkpoint_dir}"
        )
    temporary_suffixes = ('.tmp', '.part')
    return sorted(
        entry.name
        for entry in checkpoint_dir.iterdir()
        if not entry.name.endswith(temporary_suffixes)
    )


def _validate_strict_output_bucket(output_dir, resume_checkpoint):
    """Reject stale artifacts before a strict run writes its first log."""

    output_dir = Path(output_dir)
    if not os.path.lexists(output_dir):
        return
    if not output_dir.is_dir():
        raise ValueError(
            f"Strict provenance output must be a directory: {output_dir}"
        )

    checkpoint_entries = _persistent_checkpoint_entries(
        output_dir / 'checkpoints'
    )
    checkpoint_names = [
        name
        for name in checkpoint_entries
        if re.fullmatch(r'ckpt_step_[0-9]+\.pth', name)
    ]
    if checkpoint_names:
        checkpoint_dir = output_dir / 'checkpoints'
        for checkpoint_name in checkpoint_names:
            checkpoint_path = checkpoint_dir / checkpoint_name
            if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
                raise ValueError(
                    "Strict provenance resume checkpoint must be a regular "
                    f"file: {checkpoint_path}"
                )
        if not resume_checkpoint:
            raise RuntimeError(
                "Strict provenance cannot start fresh in an output bucket "
                f"that contains checkpoints: {output_dir}"
            )
        return

    existing_entries = sorted(entry.name for entry in output_dir.iterdir())
    if existing_entries:
        raise RuntimeError(
            "Strict provenance requires an empty output bucket before step 0; "
            f"found: {existing_entries[:5]}"
        )


def _capture_rng_state():
    numpy_state = np.random.get_state()
    state = {
        'python': random.getstate(),
        'numpy': {
            'bit_generator': numpy_state[0],
            'state': torch.from_numpy(
                numpy_state[1].astype(np.int64, copy=True)
            ),
            'position': int(numpy_state[2]),
            'has_gauss': int(numpy_state[3]),
            'cached_gaussian': float(numpy_state[4]),
        },
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state()
    return state


def _numpy_rng_state_array(state):
    if not torch.is_tensor(state):
        raise TypeError("NumPy RNG state vector must be a tensor")
    if state.dtype not in {torch.int64, torch.uint32}:
        raise TypeError("NumPy RNG state vector must use int64 or uint32")
    if state.ndim != 1 or state.numel() == 0:
        raise TypeError("NumPy RNG state must be a nonempty vector")
    state = state.detach().cpu()
    if state.dtype == torch.int64:
        max_uint32 = np.iinfo(np.uint32).max
        if torch.any(state < 0) or torch.any(state > max_uint32):
            raise ValueError("NumPy RNG state vector is outside uint32 range")
    return state.numpy().astype(np.uint32, copy=True)


def _restore_rng_state(state):
    required = {'python', 'numpy', 'torch'}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Checkpoint RNG state is incomplete")
    random.setstate(state['python'])
    numpy_state = state['numpy']
    np.random.set_state((
        numpy_state['bit_generator'],
        _numpy_rng_state_array(numpy_state['state']),
        int(numpy_state['position']),
        int(numpy_state['has_gauss']),
        float(numpy_state['cached_gaussian']),
    ))
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state(state['cuda'].cpu())


def _validate_rng_state(state):
    required = {'python', 'numpy', 'torch'}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Checkpoint RNG state is incomplete")
    try:
        python_rng = random.Random()
        python_rng.setstate(state['python'])

        numpy_state = state['numpy']
        if not isinstance(numpy_state, dict):
            raise TypeError("NumPy RNG state must be a mapping")
        numpy_rng = np.random.RandomState()
        numpy_rng.set_state((
            numpy_state['bit_generator'],
            _numpy_rng_state_array(numpy_state['state']),
            int(numpy_state['position']),
            int(numpy_state['has_gauss']),
            float(numpy_state['cached_gaussian']),
        ))

        torch_state = state['torch']
        if (
            not torch.is_tensor(torch_state)
            or torch_state.dtype != torch.uint8
            or torch_state.ndim != 1
            or torch_state.numel() == 0
        ):
            raise TypeError("Torch RNG state must be a nonempty uint8 vector")
        torch.Generator(device='cpu').set_state(torch_state.cpu())

        if torch.cuda.is_available():
            cuda_state = state.get('cuda')
            if (
                not torch.is_tensor(cuda_state)
                or cuda_state.dtype != torch.uint8
                or cuda_state.ndim != 1
                or cuda_state.numel() == 0
            ):
                raise TypeError("CUDA RNG state must be a nonempty uint8 vector")
            cuda_generator = torch.Generator(
                device=f'cuda:{torch.cuda.current_device()}'
            )
            cuda_generator.set_state(cuda_state.cpu())
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError("Checkpoint RNG state is invalid") from error


def _sampler_position(data_batches_seen, batches_per_epoch):
    if (
        isinstance(data_batches_seen, bool)
        or not isinstance(data_batches_seen, int)
        or data_batches_seen < 0
    ):
        raise ValueError("data_batches_seen must be a non-negative integer")
    if (
        isinstance(batches_per_epoch, bool)
        or not isinstance(batches_per_epoch, int)
        or batches_per_epoch < 1
    ):
        raise ValueError("batches_per_epoch must be a positive integer")
    return divmod(data_batches_seen, batches_per_epoch)


def _legacy_resume_state(
    checkpoint_step,
    grad_mix,
    batches_per_epoch,
    fallback_seed,
):
    next_step = checkpoint_step + 1
    data_batches_seen = next_step * grad_mix
    sampler_epoch, sampler_batch_offset = _sampler_position(
        data_batches_seen,
        batches_per_epoch,
    )
    return {
        'next_step': next_step,
        'data_batches_seen': data_batches_seen,
        'sampler_epoch': sampler_epoch,
        'sampler_batch_offset': sampler_batch_offset,
        'rng_state': None,
        'fallback_seed': int(fallback_seed),
        'legacy_checkpoint': True,
        'legacy_augmentation_state': True,
        'legacy_sampler_seed_state': True,
        'trainer_state_version': None,
        'run_id_missing': True,
        'checkpoint_run_id': None,
        'training_provenance_missing': True,
        'checkpoint_training_provenance': None,
    }


def _resume_state_from_checkpoint(
    checkpoint,
    rank,
    world_size,
    grad_mix,
    batches_per_epoch,
    fallback_seed,
    global_seed=0,
    sampler_contract=None,
    run_id=None,
    training_provenance=None,
    *,
    dataset=None,
):
    checkpoint_step = checkpoint.get('step')
    if (
        isinstance(checkpoint_step, bool)
        or not isinstance(checkpoint_step, int)
        or checkpoint_step < 0
    ):
        raise ValueError("Checkpoint step must be a non-negative integer")

    trainer_state = checkpoint.get('trainer_state')
    if trainer_state is None:
        if run_id is not None or training_provenance is not None:
            raise ValueError(
                "Legacy checkpoint has no run_id or training provenance for a "
                "strict run"
            )
        return _legacy_resume_state(
            checkpoint_step,
            grad_mix,
            batches_per_epoch,
            fallback_seed,
        )
    trainer_state_version = trainer_state.get('version')
    if trainer_state_version not in {
        LEGACY_TRAINER_STATE_VERSION,
        TRAINER_STATE_VERSION,
    }:
        raise ValueError("Unsupported checkpoint trainer-state version")
    if (
        trainer_state_version == TRAINER_STATE_VERSION
        and trainer_state.get('augmentation_seed_version')
        != AUGMENTATION_SEED_VERSION
    ):
        raise ValueError("Checkpoint augmentation seed version is incompatible")
    global_seed = _require_nonnegative_index(global_seed, 'global_seed')
    if (
        trainer_state_version == TRAINER_STATE_VERSION
        and trainer_state.get('global_seed') != global_seed
    ):
        raise ValueError("Checkpoint global_seed differs from the current configuration")
    if trainer_state_version == TRAINER_STATE_VERSION:
        checkpoint_run_id = trainer_state.get('run_id')
        if checkpoint_run_id is None:
            if run_id is not None:
                raise ValueError(
                    "Checkpoint run_id is missing for an explicit training run"
                )
            run_id_missing = True
        else:
            if not _valid_run_id(checkpoint_run_id):
                raise ValueError("Checkpoint run_id is malformed")
            if run_id is not None and checkpoint_run_id != run_id:
                raise ValueError(
                    "Checkpoint run_id differs from the current training run"
                )
            run_id_missing = False
    else:
        if run_id is not None:
            raise ValueError(
                "Legacy checkpoint has no run_id for an explicit training run"
            )
        run_id_missing = True
    checkpoint_training_provenance = trainer_state.get('training_provenance')
    if checkpoint_training_provenance is not None:
        _validate_training_provenance_contract(checkpoint_training_provenance)
    if training_provenance is not None:
        _validate_training_provenance_contract(training_provenance)
        if checkpoint_training_provenance is None:
            raise ValueError(
                "Checkpoint training provenance is missing for a strict run"
            )
        if not _training_provenance_matches(
            checkpoint_training_provenance,
            training_provenance,
        ):
            raise ValueError(
                "Checkpoint training provenance differs from this invocation"
            )
    elif checkpoint_training_provenance is not None:
        raise ValueError(
            "A strict-provenance checkpoint requires strict provenance on resume"
        )
    if (
        (training_provenance is not None or checkpoint_training_provenance is not None)
        and run_id_missing
    ):
        raise ValueError("A strict-provenance checkpoint must contain a valid run_id")
    if trainer_state_version == TRAINER_STATE_VERSION:
        _validate_sampler_contract(
            trainer_state.get('sampler_contract'),
            sampler_contract,
            dataset=dataset,
        )
    if trainer_state.get('world_size') != world_size:
        raise ValueError(
            "Checkpoint world size differs from the current training world size"
        )
    if trainer_state.get('grad_mix') != grad_mix:
        raise ValueError("Checkpoint grad_mix differs from the current configuration")
    if trainer_state.get('batches_per_epoch') != batches_per_epoch:
        raise ValueError(
            "Checkpoint batches_per_epoch differs from the current dataset"
        )

    next_step = trainer_state.get('next_step')
    data_batches_seen = trainer_state.get('data_batches_seen')
    sampler_epoch = trainer_state.get('sampler_epoch')
    sampler_batch_offset = trainer_state.get('sampler_batch_offset')
    integer_fields = {
        'next_step': next_step,
        'data_batches_seen': data_batches_seen,
        'sampler_epoch': sampler_epoch,
        'sampler_batch_offset': sampler_batch_offset,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in integer_fields.values()
    ):
        raise ValueError("Checkpoint trainer progress must use non-negative integers")
    if next_step != checkpoint_step + 1:
        raise ValueError("Checkpoint next_step is inconsistent with its saved step")
    if data_batches_seen != next_step * grad_mix:
        raise ValueError(
            "Checkpoint data_batches_seen is inconsistent with next_step and grad_mix"
        )
    expected_epoch, expected_offset = _sampler_position(
        data_batches_seen,
        batches_per_epoch,
    )
    if (sampler_epoch, sampler_batch_offset) != (
        expected_epoch,
        expected_offset,
    ):
        raise ValueError("Checkpoint sampler position is internally inconsistent")

    rank_states = trainer_state.get('rank_states')
    if not isinstance(rank_states, list) or len(rank_states) != world_size:
        raise ValueError("Checkpoint rank RNG states are incomplete")
    states_by_rank = {
        state.get('rank'): state
        for state in rank_states
        if isinstance(state, dict)
    }
    if set(states_by_rank) != set(range(world_size)):
        raise ValueError("Checkpoint rank RNG state IDs are invalid")
    for state_rank in range(world_size):
        _validate_rng_state(states_by_rank[state_rank].get('rng_state'))
    return {
        'next_step': next_step,
        'data_batches_seen': data_batches_seen,
        'sampler_epoch': sampler_epoch,
        'sampler_batch_offset': sampler_batch_offset,
        'rng_state': states_by_rank[rank].get('rng_state'),
        'fallback_seed': None,
        'legacy_checkpoint': False,
        'legacy_augmentation_state': (
            trainer_state_version == LEGACY_TRAINER_STATE_VERSION
        ),
        'legacy_sampler_seed_state': (
            trainer_state_version == LEGACY_TRAINER_STATE_VERSION
        ),
        'trainer_state_version': trainer_state_version,
        'run_id_missing': run_id_missing,
        'checkpoint_run_id': (
            trainer_state.get('run_id')
            if trainer_state_version == TRAINER_STATE_VERSION
            else None
        ),
        'training_provenance_missing': checkpoint_training_provenance is None,
        'checkpoint_training_provenance': checkpoint_training_provenance,
    }


def _fresh_resume_state():
    return {
        'next_step': 0,
        'data_batches_seen': 0,
        'sampler_epoch': 0,
        'sampler_batch_offset': 0,
        'rng_state': None,
        'fallback_seed': None,
        'legacy_checkpoint': False,
        'legacy_augmentation_state': False,
        'legacy_sampler_seed_state': False,
        'trainer_state_version': None,
        'run_id_missing': False,
        'checkpoint_run_id': None,
        'training_provenance_missing': False,
        'checkpoint_training_provenance': None,
    }


def _validate_module_state_dict(module, state_dict, state_name):
    if not isinstance(state_dict, dict):
        raise TypeError(f"{state_name} must be a state-dict mapping")
    expected = module.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    type_mismatches = []
    shape_mismatches = []
    dtype_mismatches = []
    layout_mismatches = []
    device_mismatches = []
    for key in set(expected) & set(state_dict):
        expected_value = expected[key]
        saved_value = state_dict[key]
        if torch.is_tensor(expected_value):
            if not torch.is_tensor(saved_value):
                type_mismatches.append(
                    f"{key}: {type(saved_value).__name__} is not Tensor"
                )
                continue
            if tuple(expected_value.shape) != tuple(saved_value.shape):
                shape_mismatches.append(
                    f"{key}: {tuple(saved_value.shape)} != {tuple(expected_value.shape)}"
                )
            if expected_value.dtype != saved_value.dtype:
                dtype_mismatches.append(
                    f"{key}: {saved_value.dtype} != {expected_value.dtype}"
                )
            if expected_value.layout != saved_value.layout:
                layout_mismatches.append(
                    f"{key}: {saved_value.layout} != {expected_value.layout}"
                )
            if saved_value.device.type != 'cpu':
                device_mismatches.append(
                    f"{key}: {saved_value.device} is not a materialized CPU tensor"
                )
        elif type(expected_value) is not type(saved_value):
            type_mismatches.append(
                f"{key}: {type(saved_value).__name__} != "
                f"{type(expected_value).__name__}"
            )
    if (
        missing
        or type_mismatches
        or shape_mismatches
        or dtype_mismatches
        or layout_mismatches
        or device_mismatches
    ):
        raise ValueError(
            f"{state_name} is incompatible: missing={missing[:5]}, "
            f"type_mismatches={type_mismatches[:5]}, "
            f"shape_mismatches={shape_mismatches[:5]}, "
            f"dtype_mismatches={dtype_mismatches[:5]}, "
            f"layout_mismatches={layout_mismatches[:5]}, "
            f"device_mismatches={device_mismatches[:5]}"
        )

    return sorted(set(state_dict) - set(expected))


def _optimizer_group_value_matches(saved_value, current_value):
    if torch.is_tensor(saved_value) or torch.is_tensor(current_value):
        return (
            torch.is_tensor(saved_value)
            and torch.is_tensor(current_value)
            and saved_value.shape == current_value.shape
            and saved_value.dtype == current_value.dtype
            and torch.equal(saved_value.cpu(), current_value.cpu())
        )
    if type(saved_value) is not type(current_value):
        return False
    if isinstance(saved_value, dict):
        return (
            set(saved_value) == set(current_value)
            and all(
                _optimizer_group_value_matches(
                    saved_value[key],
                    current_value[key],
                )
                for key in saved_value
            )
        )
    if isinstance(saved_value, (list, tuple)):
        return (
            len(saved_value) == len(current_value)
            and all(
                _optimizer_group_value_matches(saved, current)
                for saved, current in zip(saved_value, current_value)
            )
        )
    return saved_value == current_value


def _normalize_optimizer_group_options(optimizer, options):
    """Normalize schema-only PyTorch cross-version Adam/AdamW group option defaults.

    PyTorch 2.7+ unified AdamW under Adam and added ``decoupled_weight_decay``
    (``True`` for AdamW, ``False`` for Adam) to every saved param group.
    Filling the implicit semantic default ONLY when the key is absent allows
    PyTorch <=2.6 checkpoints to resume cleanly on PyTorch >=2.7 (and vice
    versa) while strictly rejecting explicit mismatches (for example an Adam
    checkpoint with ``decoupled_weight_decay=False`` loaded into AdamW).
    """
    normalized = dict(options)
    if 'decoupled_weight_decay' not in normalized:
        if isinstance(optimizer, optim.AdamW):
            normalized['decoupled_weight_decay'] = True
        elif isinstance(optimizer, optim.Adam):
            normalized['decoupled_weight_decay'] = False
    return normalized


def _describe_optimizer_option_diff(saved_options, current_options):
    saved_keys = set(saved_options)
    current_keys = set(current_options)
    parts = []
    missing = sorted(current_keys - saved_keys)
    extra = sorted(saved_keys - current_keys)
    mismatched = sorted(
        key
        for key in (saved_keys & current_keys)
        if not _optimizer_group_value_matches(
            saved_options[key],
            current_options[key],
        )
    )
    if missing:
        parts.append(f"missing={missing}")
    if extra:
        parts.append(f"extra={extra}")
    if mismatched:
        details = ", ".join(
            f"{key}: saved={saved_options[key]!r} != current={current_options[key]!r}"
            for key in mismatched
        )
        parts.append(f"mismatched=[{details}]")
    return "; ".join(parts)


def _validate_optimizer_state_dict(optimizer, state_dict):
    if not isinstance(state_dict, dict):
        raise TypeError("optimizer_state_dict must be a mapping")
    saved_groups = state_dict.get('param_groups')
    if not isinstance(saved_groups, list):
        raise ValueError("optimizer_state_dict has no param_groups list")
    current_groups = optimizer.state_dict()['param_groups']
    if len(saved_groups) != len(current_groups):
        raise ValueError("Optimizer parameter-group count differs")
    adapted_groups = []
    for group_index, (saved_group, current_group) in enumerate(
        zip(saved_groups, current_groups)
    ):
        if not isinstance(saved_group, dict) or not isinstance(current_group, dict):
            raise ValueError("Optimizer parameter groups must be mappings")
        if len(saved_group.get('params', [])) != len(current_group.get('params', [])):
            raise ValueError("Optimizer parameter-group sizes differ")
        saved_options = {
            key: value for key, value in saved_group.items() if key != 'params'
        }
        current_options = {
            key: value for key, value in current_group.items() if key != 'params'
        }
        normalized_saved_options = _normalize_optimizer_group_options(
            optimizer,
            saved_options,
        )
        normalized_current_options = _normalize_optimizer_group_options(
            optimizer,
            current_options,
        )
        if not _optimizer_group_value_matches(
            normalized_saved_options,
            normalized_current_options,
        ):
            diff = _describe_optimizer_option_diff(
                normalized_saved_options,
                normalized_current_options,
            )
            raise ValueError(
                f"Optimizer parameter-group {group_index} options differ ({diff})"
            )
        adapted_group = dict(saved_group)
        if (
            'decoupled_weight_decay' in current_group
            and 'decoupled_weight_decay' not in adapted_group
        ):
            adapted_group['decoupled_weight_decay'] = current_group[
                'decoupled_weight_decay'
            ]
        elif (
            'decoupled_weight_decay' not in current_group
            and 'decoupled_weight_decay' in adapted_group
        ):
            adapted_group.pop('decoupled_weight_decay')
        adapted_groups.append(adapted_group)

    saved_state = state_dict.get('state')
    if not isinstance(saved_state, dict):
        raise ValueError("optimizer_state_dict has no state mapping")
    if not saved_state:
        raise ValueError("optimizer_state_dict state mapping is empty")
    parameter_by_saved_id = {}
    amsgrad_by_saved_id = {}
    for saved_group, live_group in zip(saved_groups, optimizer.param_groups):
        saved_ids = saved_group.get('params')
        live_parameters = live_group.get('params')
        if not isinstance(saved_ids, list) or not isinstance(live_parameters, list):
            raise ValueError("Optimizer parameter groups are malformed")
        for saved_id, parameter in zip(saved_ids, live_parameters):
            if isinstance(saved_id, bool) or not isinstance(saved_id, int):
                raise ValueError("Optimizer parameter IDs must be integers")
            if saved_id in parameter_by_saved_id:
                raise ValueError("Optimizer parameter IDs must be unique")
            parameter_by_saved_id[saved_id] = parameter
            amsgrad_by_saved_id[saved_id] = bool(saved_group['amsgrad'])

    invalid_state_ids = [
        state_id
        for state_id in saved_state
        if isinstance(state_id, bool) or not isinstance(state_id, int)
    ]
    if invalid_state_ids:
        raise ValueError("Optimizer state parameter IDs must be integers")
    missing_state_ids = sorted(set(parameter_by_saved_id) - set(saved_state))
    unknown_state_ids = sorted(set(saved_state) - set(parameter_by_saved_id))
    if missing_state_ids or unknown_state_ids:
        raise ValueError(
            "Optimizer state parameter coverage differs: "
            f"missing={missing_state_ids[:5]}, extra={unknown_state_ids[:5]}"
        )
    base_state_keys = {'step', 'exp_avg', 'exp_avg_sq'}
    for saved_id, parameter_state in saved_state.items():
        if not isinstance(parameter_state, dict):
            raise ValueError(
                f"Optimizer state for parameter {saved_id} must be a mapping"
            )
        expected_state_keys = set(base_state_keys)
        if amsgrad_by_saved_id[saved_id]:
            expected_state_keys.add('max_exp_avg_sq')
        if set(parameter_state) != expected_state_keys:
            raise ValueError(
                f"Optimizer state keys for parameter {saved_id} differ: "
                f"saved={sorted(parameter_state)}, "
                f"expected={sorted(expected_state_keys)}"
            )
        if not parameter_state:
            raise ValueError(
                f"Optimizer state for parameter {saved_id} is empty"
            )
        step_value = parameter_state['step']
        if torch.is_tensor(step_value):
            if (
                step_value.layout != torch.strided
                or step_value.numel() != 1
                or step_value.dtype == torch.bool
                or step_value.is_complex()
            ):
                raise ValueError(
                    f"Optimizer step for parameter {saved_id} must be a real scalar"
                )
            numeric_step = step_value.item()
        elif isinstance(step_value, numbers.Real) and not isinstance(step_value, bool):
            numeric_step = step_value
        else:
            raise ValueError(
                f"Optimizer step for parameter {saved_id} has invalid type"
            )
        if (
            not math.isfinite(float(numeric_step))
            or numeric_step < 0
            or int(numeric_step) != numeric_step
        ):
            raise ValueError(
                f"Optimizer step for parameter {saved_id} must be non-negative "
                "and integral"
            )

        parameter = parameter_by_saved_id[saved_id]
        for state_name in expected_state_keys - {'step'}:
            if state_name not in parameter_state:
                continue
            state_tensor = parameter_state[state_name]
            if not torch.is_tensor(state_tensor):
                raise ValueError(
                    f"Optimizer {state_name} for parameter {saved_id} is not Tensor"
                )
            if (
                state_tensor.layout != torch.strided
                or tuple(state_tensor.shape) != tuple(parameter.shape)
            ):
                raise ValueError(
                    f"Optimizer {state_name} shape for parameter {saved_id} "
                    f"is {tuple(state_tensor.shape)}, expected {tuple(parameter.shape)}"
                )
            if state_tensor.dtype != parameter.dtype:
                raise ValueError(
                    f"Optimizer {state_name} dtype for parameter {saved_id} "
                    f"is {state_tensor.dtype}, expected {parameter.dtype}"
                )
            if state_tensor.device.type not in {'cpu', parameter.device.type}:
                raise ValueError(
                    f"Optimizer {state_name} device for parameter {saved_id} "
                    f"is incompatible: {state_tensor.device}"
                )
    adapted_state_dict = dict(state_dict)
    adapted_state_dict['param_groups'] = adapted_groups
    return adapted_state_dict


def load_latest_checkpoint(
    model,
    ema_model,
    optimizer,
    checkpoint_dir='checkpoints',
    resume_checkpoint_step=None,
    *,
    rank=0,
    world_size=1,
    grad_mix=1,
    batches_per_epoch=1,
    fallback_seed=0,
    global_seed=0,
    sampler_contract=None,
    run_id=None,
    training_provenance=None,
    dataset=None,
):
    if resume_checkpoint_step is not None:
        checkpoint_path = os.path.join(checkpoint_dir, f'ckpt_step_{resume_checkpoint_step}.pth')
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Specified checkpoint not found: {checkpoint_path}"
            )
        checkpoints_to_try = [checkpoint_path]
    else:
        local_checkpoints = sorted(
            glob.glob(os.path.join(checkpoint_dir, 'ckpt_step_*.pth')), 
            key=os.path.getmtime, 
            reverse=True
        )
        if local_checkpoints:
            checkpoints_to_try = list(local_checkpoints)
        else:
            logging.error(f"No checkpoints found in directory: {checkpoint_dir}")
            return _fresh_resume_state()
    
    prepared = None
    for i, checkpoint_path in enumerate(checkpoints_to_try):
        try:
            logging.info(f"Loading checkpoint: {checkpoint_path}")
            checkpoint = torch.load(
                checkpoint_path,
                map_location='cpu',
                weights_only=False,
            )
            
            resume_state = _resume_state_from_checkpoint(
                checkpoint,
                rank,
                world_size,
                grad_mix,
                batches_per_epoch,
                fallback_seed,
                global_seed,
                sampler_contract,
                run_id,
                training_provenance,
                dataset=dataset,
            )
            if resume_checkpoint_step is not None and resume_state['next_step'] != int(resume_checkpoint_step) + 1:
                raise ValueError("Checkpoint contents disagree with requested resume_checkpoint_step")
            model_state = checkpoint.get('model_state_dict')
            ema_state = checkpoint.get('ema_model_state_dict')
            optimizer_state = checkpoint.get('optimizer_state_dict')
            missing_states = [
                name
                for name, state in (
                    ('model_state_dict', model_state),
                    ('ema_model_state_dict', ema_state),
                    ('optimizer_state_dict', optimizer_state),
                )
                if state is None
            ]
            if missing_states:
                raise ValueError(
                    f"Checkpoint is missing required training states: {missing_states}"
                )
            unexpected_keys = _validate_module_state_dict(
                model,
                model_state,
                'model_state_dict',
            )
            unexpected_ema = _validate_module_state_dict(
                ema_model,
                ema_state,
                'ema_model_state_dict',
            )
            validated_optimizer_state = _validate_optimizer_state_dict(
                optimizer,
                optimizer_state,
            )
            prepared = {
                'checkpoint': checkpoint,
                'resume_state': resume_state,
                'model_state': model_state,
                'ema_state': ema_state,
                'optimizer_state': validated_optimizer_state,
                'unexpected_keys': unexpected_keys,
                'unexpected_ema': unexpected_ema,
            }
            break
        
        except Exception as e:
            error_msg = f"Failed to load checkpoint {checkpoint_path}: {str(e)}"
            if len(checkpoints_to_try) > 1:
                error_msg += f" (attempt {i+1}/{len(checkpoints_to_try)})"
            logging.error(error_msg)
            
            import traceback
            logging.debug(traceback.format_exc())
            
            if resume_checkpoint_step is not None:
                raise RuntimeError(error_msg) from e

    if prepared is None:
        raise RuntimeError("Could not load any checkpoint without mutating training state")

    # All fallible candidate checks happened on copies. From here on, any
    # unexpected commit failure terminates instead of falling back with a
    # partially mutated model.
    missing_keys, committed_unexpected = model.load_state_dict(
        prepared['model_state'],
        strict=False,
    )
    missing_ema, committed_unexpected_ema = ema_model.load_state_dict(
        prepared['ema_state'],
        strict=False,
    )
    if missing_keys or missing_ema:
        raise RuntimeError("Validated checkpoint changed during state commit")
    if committed_unexpected != prepared['unexpected_keys']:
        raise RuntimeError("Model unexpected-key set changed during state commit")
    if committed_unexpected_ema != prepared['unexpected_ema']:
        raise RuntimeError("EMA unexpected-key set changed during state commit")
    if committed_unexpected:
        logging.warning(
            f"Ignoring unexpected model checkpoint keys: {committed_unexpected[:5]}"
        )
    if committed_unexpected_ema:
        logging.warning(
            "Ignoring unexpected EMA checkpoint keys: "
            f"{committed_unexpected_ema[:5]}"
        )
    optimizer.load_state_dict(prepared['optimizer_state'])
    logging.info("EMA model loaded")
    logging.info("Optimizer loaded")
    checkpoint = prepared['checkpoint']
    resume_state = prepared['resume_state']
    logging.info(
        f"✓ Successfully loaded checkpoint from step "
        f"{checkpoint['step']}; next step is {resume_state['next_step']}"
    )
    return resume_state


def save_checkpoint(
    model,
    ema_model,
    optimizer,
    step,
    trainer_progress,
    checkpoint_dir='checkpoints',
    *,
    global_seed=0,
    sampler_contract=None,
):
    global_seed = _require_nonnegative_index(global_seed, 'global_seed')
    if not isinstance(sampler_contract, dict):
        raise ValueError("sampler_contract must be provided when saving a checkpoint")
    if sampler_contract.get('global_seed') != global_seed:
        raise ValueError("sampler_contract global_seed is inconsistent")
    run_id = (
        trainer_progress.get('run_id')
        if isinstance(trainer_progress, dict)
        else None
    )
    run_id_error = None
    training_provenance = None
    if not isinstance(trainer_progress, dict):
        run_id_error = "trainer_progress must be a mapping"
    elif not _valid_run_id(run_id):
        run_id_error = "trainer_progress must contain a valid run_id"
    else:
        training_provenance = trainer_progress.get('training_provenance')
        if training_provenance is not None:
            try:
                _validate_training_provenance_contract(training_provenance)
            except Exception as error:
                run_id_error = (
                    "trainer_progress training_provenance is invalid: "
                    f"{type(error).__name__}: {error}"
                )
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    # Keep validation failures collective.  In particular, rank 0 must not
    # exit before the existing checkpoint-error broadcast can notify peers.
    _synchronize_sealed_error(
        run_id_error,
        "Checkpoint persistence",
        world_size,
    )
    local_state = {
        'rank': dist.get_rank() if dist.is_initialized() else 0,
        'rng_state': _capture_rng_state(),
    }
    rank_states = [None] * world_size
    if dist.is_initialized():
        dist.all_gather_object(rank_states, local_state)
    else:
        rank_states[0] = local_state

    save_error = None
    if local_state['rank'] == 0:
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f'ckpt_step_{step}.pth')
            temporary_path = checkpoint_path + '.tmp'
            trainer_state = {
                **trainer_progress,
                'version': TRAINER_STATE_VERSION,
                'augmentation_seed_version': AUGMENTATION_SEED_VERSION,
                'global_seed': global_seed,
                'sampler_contract': copy.deepcopy(sampler_contract),
                'world_size': world_size,
                'rank_states': sorted(rank_states, key=lambda state: state['rank']),
            }
            checkpoint_payload = {
                'step': step,
                'model_state_dict': model.module.state_dict(),
                'ema_model_state_dict': ema_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'trainer_state': trainer_state,
            }
            torch.save(checkpoint_payload, temporary_path)
            os.replace(temporary_path, checkpoint_path)
            checkpoint_size = os.path.getsize(checkpoint_path)
            checkpoint_sha256 = _sha256_file(checkpoint_path)
            provenance_suffix = ''
            if training_provenance is not None:
                provenance_suffix = (
                    f' launch_sha256={_json_sha256(training_provenance)}'
                )
            logging.info(
                f'********************* Checkpoint saved at {checkpoint_path} '
                f'run_id={run_id} step={step} size={checkpoint_size} '
                f'sha256={checkpoint_sha256}{provenance_suffix}'
            )
        except Exception as error:
            save_error = f"{type(error).__name__}: {error}"
    save_errors = [save_error]
    if dist.is_initialized():
        dist.broadcast_object_list(save_errors, src=0)
    if save_errors[0]:
        raise RuntimeError("Checkpoint persistence failed; " + save_errors[0])


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


def _training_image_transform(cfg):
    # Spawned loader workers import the default cfg, so bind the actual size here.
    return transforms.Compose([
        partial(center_crop_arr, image_size=cfg.image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
    ])


def get_sigmas_timesteps(u, shift, num_train_timesteps, n_dim=4, dtype=torch.float32):
    sigma = (shift * u / (1 + (shift - 1) * u)).to(dtype=dtype)
    # timesteps
    timesteps = (sigma * num_train_timesteps).to(dtype=dtype)
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    
    return timesteps, sigma

def compute_density_for_timestep_sampling(
    weighting_scheme: str, batch_size: int, logit_mean: float = 0.0, logit_std: float = 1.0, sigmoid_scale: float = 1.0, mode_scale: float = 1.29, generator=None, device='cpu'
):
    if weighting_scheme == "logit_normal":
        # See 3.1 in the SD3 paper ($rf/lognorm(0.00,1.00)$).
        u = torch.normal(mean=logit_mean, std=logit_std, size=(batch_size,), generator=generator, device=device)
        u = u * sigmoid_scale
        u = torch.nn.functional.sigmoid(u)
    elif weighting_scheme == "mode":
        u = torch.rand(size=(batch_size,), generator=generator, device=device)
        u = 1 - u - mode_scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)
    else:
        u = torch.rand(size=(batch_size,), generator=generator, device=device)
    return u


def main(**kwargs):
    if kwargs.get('archived_experiment', False):
        raise RuntimeError(
            "Archived experiment configs are disabled; formal experiments "
            "must start from step 0 in a clean output directory"
        )
    deep_update(cfg, kwargs)
    
    ids = kwargs.get('gpu_ids')
    runtime = resolve_distributed_launch(ids, expected_world_size=len(ids) if ids is not None else None)
    cfg.runtime = runtime
    cfg.world_size = runtime.world_size
    if runtime.is_worker or runtime.world_size == 1:
        worker(runtime.local_rank, cfg)
    else:
        mp.spawn(worker, nprocs=runtime.local_world_size, args=(cfg,))
    return cfg


def _training_dataloader_kwargs(cfg, runtime):
    options = dict(num_workers=cfg.img_num_workers, worker_init_fn=init_training_loader_worker,
                   pin_memory=True)
    try:
        timeout = float(os.environ.get("PROMOE_DATALOADER_TIMEOUT_SEC", "0"))
    except ValueError as exc:
        raise ValueError("PROMOE_DATALOADER_TIMEOUT_SEC must be finite and nonnegative") from exc
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("PROMOE_DATALOADER_TIMEOUT_SEC must be finite and nonnegative")
    if cfg.img_num_workers > 0:
        if timeout > 0:
            options["timeout"] = timeout
        options.update(persistent_workers=True, prefetch_factor=cfg.prefetch_factor)
        if runtime.launcher == "torchrun":
            options["multiprocessing_context"] = "spawn"
    return options


def _training_seed(global_seed, world_size, rank):
    return global_seed * world_size + rank


def _per_rank_batch_size(total, world_size):
    if total <= 0 or total % world_size:
        raise ValueError("total_train_batch_size must be positive and divisible by world_size")
    return total // world_size


def _verify_training_state(run_id, state, global_seed, world_size, contract):
    hook = os.getenv("PROMOE_DDP_COMM_HOOK", "").strip().lower() or "none"
    require_agreement("Training progress", (
        run_id, state['next_step'], state['sampler_epoch'], state['sampler_batch_offset'],
        global_seed, world_size, _json_sha256(contract), hook,
    ))


def worker(gpu, cfg):
    runtime = worker_runtime(cfg, gpu)
    configure_training_threads(runtime.local_world_size)
    cfg.total_train_batch_size = getattr(cfg, 'total_train_batch_size', 256)
    cfg.train_batch_size = _per_rank_batch_size(cfg.total_train_batch_size, cfg.world_size)
    print(f"Rank {cfg.rank} is working on GPU {gpu}")
    init_distributed_process_group(runtime)

    cfg.output_dir = osp.join(cfg.output_dir, cfg.model_name, cfg.custom_cfg_name)
    run_id, run_id_explicit = _broadcast_run_id()
    training_provenance, provenance_strict = _broadcast_training_provenance(cfg)
    training_provenance_sha256 = (
        _json_sha256(training_provenance)
        if training_provenance is not None
        else None
    )
    if provenance_strict:
        strict_output_error = None
        if cfg.rank == 0:
            try:
                _validate_strict_output_bucket(
                    cfg.output_dir,
                    cfg.resume_checkpoint,
                )
            except Exception as error:
                strict_output_error = f'{type(error).__name__}: {error}'
        _synchronize_sealed_error(
            strict_output_error,
            'Strict output preflight',
            cfg.world_size,
        )
    setup_logging(cfg.output_dir, cfg.rank)

    global_seed = int(getattr(cfg, 'global_seed', 0))
    if global_seed < 0:
        raise ValueError("global_seed must be non-negative")
    cfg.seed = _training_seed(global_seed, cfg.world_size, cfg.rank)
    _seed_training_rng(cfg.seed)
    logging.info(
        f"Training RNG seed: {cfg.seed} "
        f"(global_seed={global_seed}, rank={cfg.rank}, world_size={cfg.world_size})"
    )

    denoising_regret_coeff = float(
        getattr(cfg, 'denoising_regret_coeff', 0.0)
    )
    if denoising_regret_coeff < 0:
        raise ValueError("denoising_regret_coeff must be non-negative")
    if (
        denoising_regret_coeff > 0
        and cfg.model_name not in DENOISING_REGRET_MODELS
    ):
        raise ValueError(
            f"denoising_regret_coeff is not supported by {cfg.model_name}"
        )

    if cfg.param_dtype == torch.bfloat16:
        use_amp = True
        logging.info("Training with bfloat16 mixed precision.")
    else:
        use_amp = False

    grouped_gemm_error = None
    moe_grouped_gemm_enabled = False
    moe_grouped_gemm_cap = None
    try:
        moe_grouped_gemm_enabled = resolve_moe_grouped_gemm_enabled(cfg)
        set_moe_grouped_gemm_enabled(moe_grouped_gemm_enabled)
        if moe_grouped_gemm_enabled and use_amp and torch.cuda.is_available():
            moe_grouped_gemm_cap = probe_grouped_mm_support(torch.device("cuda", gpu))
    except Exception as exc:
        grouped_gemm_error = f"{type(exc).__name__}: {exc}"
    _synchronize_sealed_error(
        grouped_gemm_error,
        "MoE Grouped GEMM startup",
        cfg.world_size,
    )
    if cfg.world_size > 1 and dist.is_available() and dist.is_initialized():
        rank_states = [None] * cfg.world_size
        local_state = (
            bool(moe_grouped_gemm_enabled),
            None
            if moe_grouped_gemm_cap is None
            else (bool(moe_grouped_gemm_cap.supported), moe_grouped_gemm_cap.backend),
        )
        dist.all_gather_object(rank_states, local_state)
        if len(set(rank_states)) > 1:
            logging.warning(
                "MoE Grouped GEMM configuration/capability differed across DDP ranks (%s); "
                "disabling grouped GEMM uniformly across all ranks.",
                rank_states,
            )
            moe_grouped_gemm_enabled = False
            set_moe_grouped_gemm_enabled(False, override_env=True)
    if not moe_grouped_gemm_enabled:
        logging.info("MoE Grouped GEMM DISABLED (using legacy per-expert loop).")

    if cfg.rank == 0:
        # A deep queue absorbs the occasional slow buffer flush to network storage.
        writer = KeepOpenSummaryWriter(
            log_dir=osp.join(cfg.output_dir, "tensorboard"), max_queue=1000
        )
    
    cfg.train_img_num = getattr(cfg, 'train_img_num', None)
    cfg.grad_mix = max(int(getattr(cfg, 'grad_mix', 1)), 1)
    
    data_path = cfg.data_path
    if cfg.use_pre_latents:
        if getattr(cfg, 'use_encoded_latents', False):
            # read pre-encoded latents directly (encode_latents_from_parquet.py output);
            # no image folder, no str.replace('train', ...) derivation.
            img_dataset = LatentFolder(cfg.latent_data_path, cfg=cfg)
        else:
            img_dataset = CustomImageFolder(data_path, cfg=cfg)
    else:
        img_dataset = SeededImageFolder(data_path, transform=_training_image_transform(cfg))

    use_structured = bool(getattr(cfg, 'structured_batch_sampling', False))
    if use_structured:
        from utils import StructuredDistributedBatchSampler
        struct_batch_sampler = StructuredDistributedBatchSampler(
            dataset=img_dataset,
            batch_size=cfg.train_batch_size,
            num_replicas=cfg.world_size,
            rank=cfg.rank,
            case1_prob=float(getattr(cfg, 'structured_batch_case1_prob', 0.5)),
            seed=global_seed,
        )
        sampler_contract = _build_sampler_contract(
            img_dataset,
            sampler_type='structured_distributed',
            global_seed=global_seed,
            per_rank_batch_size=cfg.train_batch_size,
            case1_prob=struct_batch_sampler.case1_prob,
        )
        logging.info(
            f"Structured batch sampling ENABLED (case1_prob="
            f"{struct_batch_sampler.case1_prob}); per-rank batches per epoch="
            f"{len(struct_batch_sampler)}"
        )
        resumable_batch_sampler = ResumableBatchSampler(
            struct_batch_sampler,
            seed=global_seed,
            rank=cfg.rank,
        )
        loader_generator = torch.Generator()
        loader_generator.manual_seed(cfg.seed + 0x5EEDDA7A)
        image_dataloader = DataLoader(
            img_dataset,
            batch_sampler=resumable_batch_sampler,
            generator=loader_generator,
            **_training_dataloader_kwargs(cfg, runtime),
        )
    else:
        distributed_sampler = DistributedSampler(
            img_dataset,
            num_replicas=cfg.world_size,
            rank=cfg.rank,
            seed=global_seed
        )
        sampler_contract = _build_sampler_contract(
            img_dataset,
            sampler_type='distributed',
            global_seed=global_seed,
            per_rank_batch_size=cfg.train_batch_size,
        )
        standard_batch_sampler = BatchSampler(
            distributed_sampler,
            batch_size=cfg.train_batch_size,
            drop_last=False,
        )
        resumable_batch_sampler = ResumableBatchSampler(
            standard_batch_sampler,
            seed=global_seed,
            rank=cfg.rank,
        )
        loader_generator = torch.Generator()
        loader_generator.manual_seed(cfg.seed + 0x5EEDDA7A)
        image_dataloader = DataLoader(
            img_dataset,
            batch_sampler=resumable_batch_sampler,
            generator=loader_generator,
            **_training_dataloader_kwargs(cfg, runtime),
        )
    batches_per_epoch = resumable_batch_sampler.full_length

    total_images = len(img_dataset)
    batch_size = cfg.train_batch_size
    steps_per_epoch = total_images // batch_size
    if total_images % batch_size != 0:
        steps_per_epoch += 1
    logging.info(f"----------------------Image Num {total_images} , Total number of steps per epoch: {steps_per_epoch // cfg.world_size}")
    
    logging.info('Initializing VAE')
    vae_path = getattr(cfg, 'vae_path', None)
    if not cfg.use_pre_latents:
        vae = prepare_vae_cache(cfg.sd_vae_ft_mse_vae_path, vae_path, runtime, load_vae)
        vae = vae.eval().to(gpu)

        for param in vae.parameters():
            param.requires_grad = False

    logging.info('Initializing transformer models (non-ema and ema)')
    model_class, config_name = model_dict[cfg.model_name]
    model_cfg = getattr(cfg, config_name)
    logging.info(f'model_cfg: {model_cfg}')
    model = model_class(**model_cfg)
    model = model.to(gpu)
    model_ema = copy.deepcopy(model).eval().requires_grad_(False)

    # [model] mark model size
    model_size = sum([p.numel() for p in model.parameters()]) / (1024 ** 2)
    logging.info(f'Created models with {model_size:.3f} M parameters')

    # [optim] optimizer (only include parameters that require gradients;
    # e.g. noise_expert_ema model freezes noise_expert params)
    train_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        params=train_params,
        lr=cfg.lr,
        betas=cfg.betas,
        weight_decay=cfg.weight_decay,
        fused=True
    )
    scaler = amp.GradScaler(enabled=False)

    for para_id, (name, param) in enumerate(model.named_parameters()):
        logging.info(f"Train parameter {para_id}: {name} (requires_grad={param.requires_grad})")

    cfg.checkpoint_dir = osp.join(cfg.output_dir, 'checkpoints')
    persistent_checkpoint_entries = _persistent_checkpoint_entries(cfg.checkpoint_dir)
    fresh_invocation = not persistent_checkpoint_entries
    def log_invocation_marker(is_fresh):
        if cfg.rank != 0:
            return
        provenance_suffix = ''
        if training_provenance is not None:
            logging.info(
                f"Training provenance: run_id={run_id} "
                f"launch_sha256={training_provenance_sha256} "
                f"git_commit={training_provenance['git']['commit']} "
                "config_sha256="
                f"{training_provenance['config']['payload_sha256']}"
            )
            provenance_suffix = (
                f" launch_sha256={training_provenance_sha256}"
            )
        logging.info(
            f"Fresh run marker: run_id={run_id} fresh={is_fresh} "
            f"config={cfg.custom_cfg_name} output_dir={cfg.output_dir} "
            f"global_seed={global_seed} world_size={cfg.world_size}"
            f"{provenance_suffix}"
        )
    if cfg.rank == 0 and fresh_invocation:
        log_invocation_marker(fresh_invocation)
    if cfg.resume_checkpoint:
        cfg.resume_checkpoint_step = getattr(cfg, 'resume_checkpoint_step', None)
        with collective_guard("Checkpoint resume"):
            if runtime.num_nodes > 1 and cfg.resume_checkpoint_step is not None:
                wait_readable(osp.join(cfg.checkpoint_dir, f"ckpt_step_{cfg.resume_checkpoint_step}.pth"))
            resume_state = load_latest_checkpoint(
                model,
                model_ema,
                optimizer,
                os.path.join(cfg.checkpoint_dir),
                cfg.resume_checkpoint_step,
                rank=cfg.rank,
                world_size=cfg.world_size,
                grad_mix=cfg.grad_mix,
                batches_per_epoch=batches_per_epoch,
                fallback_seed=(
                    cfg.seed + (int(cfg.resume_checkpoint_step or 0) + 1) * 1000003
                ),
                global_seed=global_seed,
                sampler_contract=sampler_contract,
                dataset=img_dataset,
                # An explicitly supplied ID is a hard identity boundary.  For
                # ordinary restarts, accept the checkpoint's ID and adopt it
                # below so train.py remains restartable without launcher state.
                run_id=run_id if run_id_explicit else None,
                training_provenance=(
                    training_provenance if provenance_strict else None
                ),
            )
        checkpoint_run_id = resume_state.get('checkpoint_run_id')
        if not run_id_explicit and checkpoint_run_id is not None:
            run_id = checkpoint_run_id
        checkpoint_training_provenance = resume_state.get(
            'checkpoint_training_provenance'
        )
        if checkpoint_training_provenance is not None:
            training_provenance = checkpoint_training_provenance
            training_provenance_sha256 = _json_sha256(training_provenance)
        if cfg.rank == 0 and not fresh_invocation:
            log_invocation_marker(fresh_invocation)
        if resume_state.get('run_id_missing'):
            logging.warning(
                "Resumed a legacy checkpoint without run_id; this trajectory "
                "is not eligible for fresh-run provenance claims"
            )
    else:
        resume_state = _fresh_resume_state()
        if cfg.rank == 0 and not fresh_invocation:
            log_invocation_marker(fresh_invocation)

    _verify_training_state(run_id, resume_state, global_seed, cfg.world_size, sampler_contract)
    step = resume_state['next_step']
    epoch = resume_state['sampler_epoch']
    data_batches_seen = resume_state['data_batches_seen']
    sampler_batch_offset = resume_state['sampler_batch_offset']
    resumable_batch_sampler.set_epoch(epoch)
    resumable_batch_sampler.set_start_batch(sampler_batch_offset)
    image_rank_iter = iter(image_dataloader)

    hw_monitor_payload = [None, None]
    if cfg.rank == 0:
        try:
            hw_monitor_payload = [is_hw_monitor_enabled(), None]
        except Exception as exc:
            hw_monitor_payload = [None, f"{type(exc).__name__}: {exc}"]
    if cfg.world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(hw_monitor_payload, src=0)
    if hw_monitor_payload[1] is not None:
        raise ValueError(
            f"Invalid hardware monitor configuration on rank 0: {hw_monitor_payload[1]}"
        )
    hw_monitor_enabled = bool(hw_monitor_payload[0])
    step_flops_per_gpu = None
    peak_tflops_per_gpu = None
    gpu_name = None
    if hw_monitor_enabled and cfg.rank == 0:
        peak_tflops_per_gpu, gpu_name = detect_gpu_peak_tflops(
            device=gpu,
            param_dtype=cfg.param_dtype,
            use_amp=use_amp,
        )
        step_flops_per_gpu = calibrate_step_flops_per_gpu(
            model,
            local_batch_size=cfg.train_batch_size,
            grad_mix=cfg.grad_mix,
            param_dtype=cfg.param_dtype,
            use_amp=use_amp,
            forward_fn=_make_flops_calibration_forward(cfg, global_seed, step),
        )
        logging.info(
            "Hardware monitor ENABLED: gpu=%s peak_tflops=%s step_tflops_per_gpu=%s "
            "world_size=%d local_batch=%d grad_mix=%d",
            gpu_name or "unknown",
            f"{peak_tflops_per_gpu:.1f}" if peak_tflops_per_gpu is not None else "unknown",
            f"{step_flops_per_gpu / 1e12:.3f}" if step_flops_per_gpu is not None else "unavailable",
            cfg.world_size,
            cfg.train_batch_size,
            cfg.grad_mix,
        )
    hw_monitor = TrainingHardwareMonitor(
        device=torch.device("cuda", gpu) if torch.cuda.is_available() else torch.device("cpu"),
        rank=cfg.rank,
        world_size=cfg.world_size,
        global_batch_size=cfg.train_batch_size * cfg.world_size * cfg.grad_mix,
        step_flops_per_gpu=step_flops_per_gpu,
        peak_tflops_per_gpu=peak_tflops_per_gpu,
        gpu_name=gpu_name,
        enabled=hw_monitor_enabled,
    )
    teacher_kind = detect_teacher_kind(model) if cfg.model_name in CLEAN_ROUTE_MODELS else None
    step_timer = StepForwardTimer(
        device=torch.device("cuda", gpu) if torch.cuda.is_available() else torch.device("cpu"),
        rank=cfg.rank,
        world_size=cfg.world_size,
        teacher_kind=teacher_kind,
        enabled=hw_monitor_enabled and teacher_kind is not None,
    )

    model = DistributedDataParallel(model, device_ids=[gpu], **training_ddp_kwargs())
    register_ddp_comm_hook_if_requested(model)

    # Restore only after every restart-only initialization. DataLoader has its
    # own generator, while sample augmentations derive from sampler positions.
    if resume_state['rng_state'] is not None:
        _restore_rng_state(resume_state['rng_state'])
        logging.info("Restored per-rank training RNG state from checkpoint")
    elif resume_state['legacy_checkpoint']:
        fallback_seed = (
            cfg.seed + resume_state['next_step'] * 1000003
        )
        _seed_training_rng(fallback_seed)
        logging.warning(
            "Legacy checkpoint has no trainer RNG state; using deterministic "
            f"non-replay fallback seed {fallback_seed}"
        )
    if resume_state['legacy_augmentation_state']:
        logging.warning(
            "Trainer-state v1 used worker-local augmentation RNG; resumed "
            "samples now use deterministic sampler-position seeds"
        )
    if resume_state['legacy_sampler_seed_state']:
        logging.warning(
            "Legacy checkpoint did not record the sampler seed/mode/data "
            "contract; exact sample-order replay cannot be guaranteed"
        )
    logging.info(
        f"Resume progress: next_step={step}, data_batches_seen="
        f"{data_batches_seen}, sampler_epoch={epoch}, "
        f"sampler_batch_offset={sampler_batch_offset}"
    )

    model.train()
    model_ema.eval()
    optimizer.zero_grad(set_to_none=True)
    optimization_parameters = tuple(model.parameters())
    ema_groups = _build_ema_groups(model_ema, model.module)[2:]
    fused_clip = (
        not scaler.is_enabled() and getattr(optimizer, "_step_supports_amp_scaling", False)
        and cfg.max_grad_norm > 0
        and all(p.is_cuda and p.dtype == torch.float32 for p in optimization_parameters)
        and hasattr(torch.nn.utils.clip_grad, "_get_total_norm")
    )
    
    logging.info('Start the training loop')

    accum_steps = 0
    accum_loss_dict = None
    log_interval = max(1, int(cfg.log_interval))
    log_step = False
    validated_timestep_sigma_once = False
    hw_monitor.reset_window()
    while step < cfg.num_steps:
        if accum_steps == 0:
            log_step = (step % log_interval == 0)
            step_timer.begin_step(active=log_step)
        # read batch
        t_data_start = time.perf_counter()
        try:
            img_batch = next(image_rank_iter)
        except StopIteration:
            epoch += 1
            logging.info("!!!!!!!!!!!!! reload image_dataloader")
            sampler_batch_offset = 0
            resumable_batch_sampler.set_epoch(epoch)
            resumable_batch_sampler.set_start_batch(0)
            image_rank_iter = iter(image_dataloader)
            img_batch = next(image_rank_iter)
        data_elapsed = time.perf_counter() - t_data_start
        hw_monitor.record_data_time(data_elapsed)
        step_timer.record_data_time(data_elapsed)
        sampler_batch_offset += 1
        data_batches_seen += 1
        step_timer.begin_microbatch_compute()

        if cfg.use_pre_latents:
            rank_img_paths, rank_img_y, rank_img_z = img_batch
            rank_img_z_is_all_zero = not bool(rank_img_z.any())
            assert not rank_img_z_is_all_zero, "error: rank_img_z is all zero"
            rank_img_y, rank_img_z = rank_img_y.to(gpu, non_blocking=True), rank_img_z.to(gpu, non_blocking=True)
        else:
            rank_images, rank_img_y = img_batch
            rank_images, rank_img_y = rank_images.to(gpu, non_blocking=True), rank_img_y.to(gpu, non_blocking=True)
            rank_images = rearrange(rank_images, "B C H W -> B C 1 H W")

        rank_img_u = compute_density_for_timestep_sampling(
            weighting_scheme=cfg.weighting_scheme,
            batch_size=len(rank_img_y),
            logit_mean=cfg.logit_mean,
            logit_std=cfg.logit_std,
            sigmoid_scale=cfg.sigmoid_scale,
            mode_scale=cfg.mode_scale,
            generator=None,
            device=gpu
        )

        rank_img_t, rank_img_sigma = get_sigmas_timesteps(rank_img_u, cfg.shift, cfg.num_train_timesteps, n_dim=4)

        # Structured batch sampling: in case 1 (random batch — labels differ),
        # broadcast a single timestep across the batch so it varies in class
        # but is fixed in t. Case 2 (all labels equal) keeps per-sample t.
        if use_structured and not torch.all(rank_img_y == rank_img_y[0]):
            rank_img_t = rank_img_t[:1].expand_as(rank_img_t).clone()
            rank_img_sigma = rank_img_sigma[:1].expand_as(rank_img_sigma).clone()

        ################################# VAE preprocess
        if cfg.use_pre_latents:
            rank_img_z = sample_preencoded_latents(rank_img_z).mul_(0.18215)
            rank_img_z = rearrange(rank_img_z, "B C H W -> B C 1 H W") # [B, 4, 1, 32, 32] img 256x256
        else:
            rank_images = rearrange(rank_images, "B C 1 H W -> B C H W")
            with torch.no_grad():
                rank_img_z = vae.encode(rank_images).latent_dist.sample().mul_(0.18215)
            rank_img_z = rearrange(rank_img_z, "B C H W -> B C 1 H W") # [B, 4, 1, 32, 32] img 256x256
        ################################# VAE preprocess
        context = rank_img_y
        t, sigmas, z = rank_img_t, rank_img_sigma, rank_img_z
        
        arg_c = {'context': context, 'use_gradient_checkpointing': cfg.use_gradient_checkpointing}

        noise = torch.randn_like(z)
        target = noise - z
        noised_z_in = (1.0 - sigmas.squeeze()).view(z.shape[0], 1, 1, 1, 1) * z + sigmas.squeeze().view(z.shape[0], 1, 1, 1, 1) * noise

        if cfg.model_name in DENOISING_REGRET_MODELS:
            arg_c['denoising_target'] = target
            arg_c['training_step'] = step
        if cfg.model_name in ECMIX_MODELS:
            arg_c['training_step'] = step
        if cfg.model_name in EXPERT_COS_MODELS:
            arg_c['training_step'] = step
        if cfg.model_name in DUALREG_MODELS:
            arg_c['training_step'] = step
        if cfg.model_name in CLEAN_ROUTE_MODELS:
            # The model builds its teacher input from the same latents and noise.
            arg_c['clean_route_z'] = z
            arg_c['clean_route_noise'] = noise
            arg_c['clean_route_sigma'] = sigmas
            # Absolute optimizer step: all micro-batches share it, and resume
            # restores it from trainer_state rather than restarting the schedule.
            arg_c['training_step'] = step
        if cfg.model_name in CORR_REFERENCE_MODELS:
            # Reuse the exact latent/noise pair if the reference is built by
            # same-noise interpolation. The combo already receives this pair
            # through clean_route_*; model_velocity ignores the pair.
            if cfg.model_name not in CLEAN_ROUTE_MODELS:
                arg_c['corr_router_z'] = z
                arg_c['corr_router_noise'] = noise
            # Reference draws remain independent of the global RNG stream.
            arg_c['corr_router_sigma'] = sigmas
            arg_c['corr_router_generator'] = _corr_router_generator(
                global_seed, step, accum_steps, cfg.rank, z.device
            )
            # Validate t == 1000 * sigma on the first step of each run (and whenever
            # num_train_timesteps != 1000); steady-state steps skip the redundant GPU sync.
            arg_c['validate_timestep_sigma'] = (
                (not validated_timestep_sigma_once)
                or (float(cfg.num_train_timesteps) != 1000.0)
            )

        if cfg.model_name in CLEAN_ROUTE_MODELS or cfg.model_name in CORR_ROUTER_MODELS:
            arg_c['record_diagnostics'] = log_step

        with step_timer.instrument_model(model.module):
            with amp.autocast(dtype=cfg.param_dtype, enabled=use_amp):
                model_output = model(noised_z_in, t, **arg_c)
        validated_timestep_sigma_once = True
        
        loss_dict = {}
        loss_dict["loss"] = 0
        if log_step:
            for stat_name, stat_value in _collect_dino_route_stats(model).items():
                loss_dict[stat_name] = stat_value
            if cfg.model_name in CAPACITY_COMBO_MODELS:
                for stat_name, stat_value in _collect_capacity_combo_stats(model).items():
                    loss_dict[stat_name] = stat_value
            if cfg.model_name in ECMIX_MODELS:
                for stat_name, stat_value in _collect_ecmix_stats(model).items():
                    loss_dict[stat_name] = stat_value
            if cfg.model_name in EXPERT_COS_MODELS:
                for stat_name, stat_value in _collect_expert_cos_stats(model).items():
                    loss_dict[stat_name] = stat_value
            if cfg.model_name in DUALREG_MODELS:
                for stat_name, stat_value in _collect_dualreg_stats(model).items():
                    loss_dict[stat_name] = stat_value
            if cfg.model_name in REGCOMBO_MODELS:
                for stat_name, stat_value in _collect_regcombo_stats(model).items():
                    loss_dict[stat_name] = stat_value
            if cfg.model_name in CLEAN_ROUTE_MODELS or cfg.model_name in CORR_ROUTER_MODELS:
                loss_dict.update(_collect_training_route_stats(
                    model, clean_route=cfg.model_name in CLEAN_ROUTE_MODELS,
                    corr_router=cfg.model_name in CORR_ROUTER_MODELS,
                ))
        if cfg.model_name in DENOISING_REGRET_MODELS:
            if not isinstance(model_output, tuple) or len(model_output) != 2:
                raise ValueError(
                    f"{cfg.model_name} must return (prediction, regret_loss) "
                    "during training"
                )
            model_pred, denoising_regret_loss = model_output
            if not torch.is_tensor(denoising_regret_loss):
                raise TypeError("denoising_regret_loss must be a tensor")

            if model_pred.shape[1] != noised_z_in.shape[1]:
                model_pred, _ = model_pred.chunk(2, dim=1)
            model_pred = model_pred.unsqueeze(2)

            loss_dict["denoising_regret_loss"] = denoising_regret_loss
            denoising_regret_loss_weighted = (
                denoising_regret_loss * denoising_regret_coeff
            )
            loss_dict["denoising_regret_loss_weighted"] = \
                denoising_regret_loss_weighted
            loss_dict["loss"] += denoising_regret_loss_weighted
            if log_step:
                for stat_name, stat_value in getattr(
                    model.module, 'denoising_regret_stats', {}
                ).items():
                    loss_dict[f"denoising_regret_{stat_name}"] = stat_value
        elif isinstance(model_output, tuple):
            loss_dict["cp_loss"] = 0
            ########## DiffMoE loss
            loss_stratgy_name = model_output[1]
            if loss_stratgy_name == "Capacity_Pred":
                layer_idx_list, ones_list, pred_c_list, CapacityPred_loss_weight = model_output[2:]
                for layer_idx, ones, pred_c in zip(layer_idx_list, ones_list, pred_c_list):
                    loss_dict[f"Capacity_Pred_loss_{layer_idx}"] = nn.BCEWithLogitsLoss()(pred_c, ones)
                    loss_dict["loss"] += loss_dict[f"Capacity_Pred_loss_{layer_idx}"]  * CapacityPred_loss_weight
                    loss_dict["cp_loss"] += loss_dict[f"Capacity_Pred_loss_{layer_idx}"]  * CapacityPred_loss_weight
            else:
                raise Exception("not defined training loss")

            model_pred = model_output[0]
            if model_pred.shape[1] != noised_z_in.shape[1]:
                model_pred, _ = model_pred.chunk(2, dim=1)

            model_pred = model_pred.unsqueeze(2)
        elif model_output.shape[1] != noised_z_in.shape[1]:
            ########## DiT loss
            model_pred, _ = model_output.chunk(2, dim=1)
            model_pred = model_pred.unsqueeze(2)
        else:
            model_pred = model_output

        mse_loss = _compute_flow_mse_loss(model_pred, target)

        loss_dict["mse_loss"] = mse_loss
        loss_dict["loss"] += mse_loss

        loss = loss_dict["loss"].mean()
        if log_step:
            loss_dict["total_loss"] = loss
            accum_loss_dict = accumulate_loss_dict(accum_loss_dict, loss_dict)
        accum_steps += 1

        with step_timer.measure_backward():
            backward_with_auxiliary_loss(loss, scaler, cfg.grad_mix)
        if accum_steps < cfg.grad_mix:
            step_timer.end_microbatch_compute()
            continue

        logged_loss_dict = None
        if log_step:
            logged_loss_dict = average_loss_dict(accum_loss_dict, accum_steps)
            _reduce_dino_route_stats(logged_loss_dict)
            if cfg.model_name in CAPACITY_COMBO_MODELS:
                _reduce_capacity_combo_stats(logged_loss_dict)
            if cfg.model_name in ECMIX_MODELS:
                _reduce_ecmix_stats(logged_loss_dict)
            if cfg.model_name in EXPERT_COS_MODELS:
                _reduce_expert_cos_stats(logged_loss_dict)
            if cfg.model_name in DUALREG_MODELS:
                _reduce_dualreg_stats(logged_loss_dict)
            if cfg.model_name in REGCOMBO_MODELS:
                _reduce_regcombo_stats(logged_loss_dict)
            if cfg.model_name in CLEAN_ROUTE_MODELS:
                # Auxiliary losses are attached to the autograd graph by
                # AddAuxiliaryLoss.  This detached display value makes their
                # contribution visible without changing the tensor passed below.
                logged_loss_dict["clean_route_total_loss"] = (
                    logged_loss_dict["mse_loss"]
                    + logged_loss_dict["clean_route_align_loss"]
                    + logged_loss_dict["clean_route_contrastive_loss"]
                ).detach()

        with step_timer.measure_optimizer():
            grad_norm = _step_with_clipped_grad(
                optimizer, scaler, optimization_parameters, cfg.max_grad_norm, fused=fused_clip
            )
            if log_step:
                logged_loss_dict["grad_norm_preclip"] = (
                    grad_norm.detach().float()
                    if torch.is_tensor(grad_norm)
                    else torch.tensor(float(grad_norm), dtype=torch.float32)
                )
            # Update noise expert as EMA of shared expert (if model supports it)
            if hasattr(model.module, 'update_noise_expert_ema'):
                model.module.update_noise_expert_ema()
            optimizer.zero_grad(set_to_none=True)
            _update_ema_groups(ema_groups)

        step_timing_metrics = step_timer.finish_step(grad_mix=accum_steps)
        # Record step completion and log AFTER optimizer step + EMA update so
        # step-0 AdamW state allocation and EMA warmup never leak into window 1 MFU.
        hw_monitor.record_step_complete(step, log_interval=log_interval)
        if log_step:
            hw_metrics = hw_monitor.collect_window_metrics(
                ram_cache=getattr(img_dataset, "ram_cache", None) if cfg.use_pre_latents else None
            )
            logged_loss_dict = training_loss_scalars(logged_loss_dict)
            logging.info(format_loss_log(epoch, step, logged_loss_dict, hw_metrics=hw_metrics))
            if cfg.rank == 0 and step_timing_metrics:
                logging.info(format_step_timing_log(step, step_timing_metrics))
            if cfg.rank == 0:
                if cfg.model_name in REGCOMBO_MODELS:
                    # The norm before clipping: an expert term that dominates the
                    # update shows here before it shows in the loss.
                    writer.add_scalar('regcombo/grad_norm_preclip', logged_loss_dict["grad_norm_preclip"], step)
                write_loss_dict_to_tensorboard(writer, logged_loss_dict, step)
                if hw_metrics:
                    write_hw_metrics_to_tensorboard(writer, hw_metrics, step)
                if step_timing_metrics:
                    write_step_timing_to_tensorboard(writer, step_timing_metrics, step)
                # lsreg: log realized mean label-smoothing epsilon (for fixed-vs-dynamic deconfounding);
                # no-op for models whose blocks don't expose last_mean_eps.
                _ls_eps = [m.last_mean_eps for m in model.module.modules()
                           if getattr(m, "last_mean_eps", None) is not None]
                if _ls_eps:
                    writer.add_scalar('lsreg/mean_eps', float(torch.stack(_ls_eps).mean()), step)

        if step != 0 and step % cfg.save_ckpt_interval == 0:
            t_ckpt_start = time.perf_counter()
            checkpoint_epoch, checkpoint_offset = _sampler_position(
                data_batches_seen,
                batches_per_epoch,
            )
            trainer_progress = {
                'next_step': step + 1,
                'data_batches_seen': data_batches_seen,
                'sampler_epoch': checkpoint_epoch,
                'sampler_batch_offset': checkpoint_offset,
                'grad_mix': cfg.grad_mix,
                'batches_per_epoch': batches_per_epoch,
                'run_id': run_id,
            }
            if training_provenance is not None:
                trainer_progress['training_provenance'] = training_provenance
            save_checkpoint(
                model,
                model_ema,
                optimizer,
                step,
                trainer_progress,
                cfg.checkpoint_dir,
                global_seed=global_seed,
                sampler_contract=sampler_contract,
            )
            hw_monitor.exclude_elapsed(time.perf_counter() - t_ckpt_start)

        accum_steps = 0
        accum_loss_dict = None
        step += 1

    hw_monitor.close()

    if cfg.rank == 0:
        logging.info('Congratulations! The training is completed!')
        writer.close()
    
    # barrier to ensure all ranks are completed
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MoE')
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML configuration file')
    parser.add_argument('--vae-path', type=str, default=None,
                        help='Local path to a pretrained VAE directory (skip auto-download)')
    args = parser.parse_args()

    with open(args.config, 'r') as file:
        custom_cfg = yaml.safe_load(file)

    config_source_contract = _config_source_contract(args.config, custom_cfg)
    custom_cfg['custom_cfg_name'] = osp.splitext(osp.basename(args.config))[0]
    custom_cfg['_config_source_contract'] = config_source_contract
    if args.vae_path is not None:
        custom_cfg['vae_path'] = args.vae_path
    main(**custom_cfg)
