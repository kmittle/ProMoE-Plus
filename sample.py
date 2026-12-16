import os
import os.path as osp
from contextlib import nullcontext
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
import torch.cuda.amp as amp
import numpy as np
import logging
import datetime
from PIL import Image
from config import cfg
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import argparse
import yaml
import colorlog
from train import CORR_ROUTER_MODELS, model_dict as _base_model_dict
from train_with_repa import model_dict as _repa_model_dict
from train_with_MoS_repa import model_dict as _mos_repa_model_dict
from train_with_mae import model_dict as _mae_model_dict
model_dict = {**_base_model_dict, **_repa_model_dict, **_mos_repa_model_dict, **_mae_model_dict}
from models.models_ProMoE_TC_corr_router import CURRENT_REFERENCE_MODES
from models.models_ProMoE_TC_corr_router import sampling_reference as corr_router_sampling_reference
from models.moe_grouped_gemm import grouped_moe_nograd_weight_cache
from sample_expert_load import SampleExpertLoad
import glob
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm
import math
import inspect
from concurrent.futures import ThreadPoolExecutor
from utils import (
    InceptionV3,
    deep_update,
    find_free_port,
    load_vae,
    str_to_float_list,
    str_to_int_list,
)


def _load_project_checkpoint(path_or_file, map_location='cpu'):
    """Load a project checkpoint across PyTorch checkpoint-loading APIs."""

    try:
        supports_weights_only = 'weights_only' in inspect.signature(
            torch.load
        ).parameters
    except (TypeError, ValueError):
        supports_weights_only = True
    load_kwargs = {'map_location': map_location}
    serialization = getattr(torch, 'serialization', None)
    safe_globals = getattr(serialization, 'safe_globals', None)
    restricted_load = supports_weights_only and safe_globals is not None
    is_file_like = hasattr(path_or_file, 'seek')
    try:
        if is_file_like:
            path_or_file.seek(0)
        if restricted_load:
            try:
                from easydict import EasyDict
                from torch.torch_version import TorchVersion
            except (ImportError, AttributeError):
                restricted_load = False
            else:
                load_kwargs['weights_only'] = True
                with safe_globals([EasyDict, TorchVersion]):
                    return torch.load(path_or_file, **load_kwargs)

        # Some older PyTorch releases expose weights_only but not safe_globals.
        # Their restricted unpickler cannot restore the metadata in our trusted
        # project checkpoints, so use the legacy loader explicitly.
        if is_file_like:
            path_or_file.seek(0)
        if supports_weights_only:
            load_kwargs['weights_only'] = False
        return torch.load(path_or_file, **load_kwargs)
    finally:
        if is_file_like:
            path_or_file.seek(0)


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
    if rank == 0:
        file_handler = logging.FileHandler(os.path.join(output_dir, "sample.log"))
        file_handler.setFormatter(plain_formatter)
        stream_handler = logging.StreamHandler()
        stream_is_tty = getattr(stream_handler.stream, "isatty", lambda: False)()
        stream_handler.setFormatter(
            color_formatter if stream_is_tty else plain_formatter
        )
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        if logger.hasHandlers():
            logger.handlers.clear()
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)


def load_specific_checkpoints(checkpoint_dir, specific_steps):
    # Ensure specific_steps is a set for faster lookups
    specific_steps = set(specific_steps)
    # Find all checkpoint files
    all_checkpoints = glob.glob(os.path.join(checkpoint_dir, 'ckpt_step_*.pth'))

    specific_checkpoints = []
    step_to_checkpoint = {}
    for checkpoint in all_checkpoints:
        step_str = os.path.basename(checkpoint).split('_')[-1].replace('.pth', '')
        try:
            step = int(step_str)
            if step in specific_steps:
                specific_checkpoints.append(checkpoint)
                step_to_checkpoint[checkpoint] = step
        except ValueError:
            continue

    if not specific_checkpoints:
        logging.info(f'No checkpoints found for specified steps: {specific_steps}')
        return [], []

    # Sort checkpoints and steps by step
    sorted_pairs = sorted(specific_checkpoints, key=lambda x: step_to_checkpoint[x])
    sorted_checkpoints = [checkpoint for checkpoint in sorted_pairs]
    sorted_steps = [step_to_checkpoint[checkpoint] for checkpoint in sorted_pairs]

    logging.info(f'Found {len(sorted_checkpoints)} checkpoints for specified steps: {specific_steps}')
    return sorted_checkpoints, sorted_steps

def load_checkpoints_every_val_step(checkpoint_dir, sample_every_step):
    # Find all checkpoint files
    all_checkpoints = glob.glob(os.path.join(checkpoint_dir, 'ckpt_step_*.pth'))

    specific_checkpoints = []
    step_to_checkpoint = {}
    for checkpoint in all_checkpoints:
        step_str = os.path.basename(checkpoint).split('_')[-1].replace('.pth', '')
        try:
            step = int(step_str)
            if step % sample_every_step == 0:
                specific_checkpoints.append(checkpoint)
                step_to_checkpoint[checkpoint] = step
        except ValueError:
            continue
    
    if not specific_checkpoints:
        logging.info(f'No checkpoints found for step multiples of {sample_every_step}')
        return [], []

    # Sort checkpoints and steps by step
    sorted_pairs = sorted(specific_checkpoints, key=lambda x: step_to_checkpoint[x])
    sorted_checkpoints = [checkpoint for checkpoint in sorted_pairs]
    sorted_steps = [step_to_checkpoint[checkpoint] for checkpoint in sorted_pairs]

    logging.info(f'Found {len(sorted_checkpoints)} checkpoints for step multiples of {sample_every_step}')
    return sorted_checkpoints, sorted_steps


def resolve_sampling_checkpoints(cfg):
    """Allow inference ablations to read old weights into a separate output bucket."""
    source = getattr(cfg, 'sample_checkpoint_dir', None)
    separate_output = getattr(cfg, 'corr_reference_separate_output', False)
    if not isinstance(separate_output, bool):
        raise ValueError('corr_reference_separate_output must be a boolean')
    if separate_output:
        if not source:
            raise ValueError('corr_reference_separate_output requires sample_checkpoint_dir')
        training_output = osp.dirname(osp.realpath(source))
        sampling_output = osp.realpath(cfg.output_dir)
        common = osp.commonpath([training_output, sampling_output])
        if common in (training_output, sampling_output):
            raise ValueError('corr_reference_separate_output requires a separate experiment output directory')
    checkpoint_dir = source or osp.join(cfg.output_dir, 'checkpoints')
    steps = getattr(cfg, 'step_list_for_sample', None)
    if source:
        if not steps:
            raise ValueError('sample_checkpoint_dir requires explicit step_list_for_sample')
        if any(type(step) is not int or step < 0 for step in steps):
            raise ValueError('sample_checkpoint_dir requires nonnegative integer checkpoint steps')
        # An explicit source selects the canonical EMA file for each step.
        # Backups and zero-padded aliases must not write into the same step bucket.
        found_steps = sorted(set(steps))
        paths = [osp.join(checkpoint_dir, f'ckpt_step_{step}.pth') for step in found_steps]
        missing = [step for step, path in zip(found_steps, paths) if not osp.exists(path)]
        if missing:
            raise FileNotFoundError(f'Missing requested checkpoint steps {missing} in {checkpoint_dir}')
        for path in paths:
            if not osp.isfile(path) or os.path.getsize(path) == 0:
                raise FileNotFoundError(f'Empty or invalid sampling checkpoint: {path}')
    elif steps:
        paths, found_steps = load_specific_checkpoints(checkpoint_dir, steps)
    else:
        paths, found_steps = load_checkpoints_every_val_step(checkpoint_dir, cfg.sample_every_step)
    return checkpoint_dir, paths, found_steps


def sampling_folder_name(cfg, guide_scale):
    name = (f"img{cfg.image_size}_cfg{guide_scale}_seed{cfg.global_seed}_"
            f"FID{int(cfg.num_fid_samples / 1000)}K_bs{cfg.sample_batch_size}_ema")
    if not getattr(cfg, 'corr_reference_separate_output', False):
        if getattr(cfg, 'corr_reference_velocity', 'conditional') == 'cfg':
            name += '_corr_ref_cfg'
        if getattr(cfg, 'corr_skip_first_step_corrector', False):
            name += '_skip_step0'
    return name


def get_sampling_sigmas(sampling_steps, shift):
    # extra step for zero
    # sigma = torch.linspace(1, 0, sampling_steps + 1)
    sigma = np.linspace(1, 0, sampling_steps+1)[:sampling_steps]
    sigma = (shift * sigma / (1 + (shift - 1) * sigma))

    return sigma


def retrieve_timesteps(
    scheduler,
    num_inference_steps= None,
    device= None,
    timesteps= None,
    sigmas = None,
    **kwargs,
):
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


def _make_sample_scheduler(cfg, device):
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=cfg.num_train_timesteps, shift=cfg.shift)
    sigmas = get_sampling_sigmas(cfg.sample_steps, cfg.sample_shift)
    retrieve_timesteps(scheduler, device=device, sigmas=sigmas)
    return scheduler


def denoise_latents(model_val, noise, y, y_null, cfg, current_guide_scale, gpu, uses_corr_reference=False,
                    *, expert_load=None):
    """Euler-sample one batch from ``noise``: per step the cond pass, the uncond pass when
    ``current_guide_scale > 1``, classifier-free guidance and the scheduler step.

    corr_router models (``uses_corr_reference``) route the cond pass of every step after the
    first with the previous step's clean-latent estimate. ``corr_reference_velocity``
    chooses the conditional velocity (default) or the CFG-fused sampling velocity.
    Previous-mode sampling can opt into base routing for the first conditional pass.
    A model configured with reference_mode=current instead makes a fresh
    preliminary prediction and CFG-fused reference at the current x,t. This
    takes two cond predictions per step; the uncond prediction is reused.
    current_history seeds that preliminary pass with the previous final
    estimate; current_refined starts empty and makes two preliminary passes.
    """
    reference_velocity = getattr(cfg, 'corr_reference_velocity', 'conditional')
    if reference_velocity not in ('conditional', 'cfg'):
        raise ValueError('corr_reference_velocity must be conditional or cfg')
    if reference_velocity == 'cfg' and not uses_corr_reference:
        raise ValueError('corr_reference_velocity=cfg requires a correction-router model')
    module = getattr(model_val, 'module', model_val)
    reference_mode = getattr(module, 'reference_mode', 'previous')
    skip_first_step = getattr(cfg, 'corr_skip_first_step_corrector', False)
    if not isinstance(skip_first_step, bool):
        raise ValueError('corr_skip_first_step_corrector must be a boolean')
    if skip_first_step and (not uses_corr_reference or reference_mode != 'previous'):
        raise ValueError(
            "corr_skip_first_step_corrector requires a correction-router model with reference_mode='previous'"
        )
    current_reference = uses_corr_reference and reference_mode in CURRENT_REFERENCE_MODES
    if current_reference and reference_velocity != 'cfg':
        raise ValueError('current reference sampling requires corr_reference_velocity=cfg')
    sample_scheduler = _make_sample_scheduler(cfg, gpu)

    latents = noise

    timesteps = sample_scheduler.timesteps
    arg_c = {'context': y, 'use_gradient_checkpointing': cfg.use_gradient_checkpointing}
    arg_null = {'context': y_null, 'use_gradient_checkpointing': cfg.use_gradient_checkpointing}
    corr_reference = {}  # none at the first step

    for i_t, t in enumerate(timesteps):
        latent_model_input = latents
        timestep = [t] * len(latents)
        timestep = torch.stack(timestep)

        noise_pred_uncond = None
        if current_reference:
            # Every preliminary pass uses the same current latent and timestep.
            # History seeds from the last formal CFG prediction; refinement
            # starts empty and feeds the first estimate into a second pass.
            seed_reference = corr_reference if reference_mode == 'current_history' else {}
            rounds = 2 if reference_mode == 'current_refined' else 1
            for _ in range(rounds):
                preliminary = model_val(latent_model_input, timestep, **arg_c, **seed_reference)
                if isinstance(preliminary, tuple):
                    preliminary = preliminary[0]
                if current_guide_scale > 1.0:
                    if noise_pred_uncond is None:
                        noise_pred_uncond = model_val(latent_model_input, timestep, **arg_null)
                        if isinstance(noise_pred_uncond, tuple):
                            noise_pred_uncond = noise_pred_uncond[0]
                    preliminary = noise_pred_uncond + current_guide_scale * (preliminary - noise_pred_uncond)
                seed_reference = corr_router_sampling_reference(latents, preliminary, sample_scheduler.sigmas[i_t])
            corr_reference = seed_reference

        corr_kwargs = (
            {"corr_skip_no_ref_corrector": True} if skip_first_step and not corr_reference else corr_reference
        )
        with expert_load.conditional_step(i_t) if expert_load is not None else nullcontext():
            noise_pred_cond = model_val(latent_model_input, timestep, **arg_c, **corr_kwargs)
        if isinstance(noise_pred_cond, tuple):
            noise_pred_cond = noise_pred_cond[0]
        if current_guide_scale > 1.0:
            if noise_pred_uncond is None:
                noise_pred_uncond = model_val(latent_model_input, timestep, **arg_null)
            if isinstance(noise_pred_uncond, tuple):
                noise_pred_uncond = noise_pred_uncond[0]
            noise_pred = noise_pred_uncond + current_guide_scale * (noise_pred_cond - noise_pred_uncond)
        else:
            noise_pred = noise_pred_cond

        if uses_corr_reference and (not current_reference or reference_mode == 'current_history'):
            # Use the pre-update x and sigma. This reference is consumed by the
            # NEXT conditional pass; the uncond pass receives no reference.
            reference_pred = noise_pred if reference_velocity == 'cfg' else noise_pred_cond
            corr_reference = corr_router_sampling_reference(
                latents, reference_pred, sample_scheduler.sigmas[i_t]
            )

        if noise_pred.shape[1] != latents.shape[1]:
            noise_pred, _ = noise_pred.chunk(2, dim=1)

        latents = sample_scheduler.step(noise_pred.unsqueeze(2), t, latents, return_dict=False)[0]
    return latents


def main(**kwargs):
    deep_update(cfg, kwargs)

    skip_first_step = getattr(cfg, 'corr_skip_first_step_corrector', False)
    if not isinstance(skip_first_step, bool):
        raise ValueError('corr_skip_first_step_corrector must be a boolean')
    if skip_first_step:
        if cfg.model_name not in CORR_ROUTER_MODELS:
            raise ValueError('corr_skip_first_step_corrector requires a correction-router model')
        _, config_name = model_dict[cfg.model_name]
        corr_config = getattr(cfg, config_name).get('corr_router_config') or {}
        if corr_config.get('reference_mode', 'previous') != 'previous':
            raise ValueError("corr_skip_first_step_corrector requires reference_mode='previous'")

    if 'sample_gpu_ids' in kwargs and kwargs['sample_gpu_ids'] is not None:
        sample_gpu_ids = ','.join(map(str, kwargs['sample_gpu_ids']))
        os.environ['CUDA_VISIBLE_DEVICES'] = sample_gpu_ids
        print(f"Set CUDA_VISIBLE_DEVICES to {sample_gpu_ids}")

    os.environ['MASTER_ADDR']='localhost'
    os.environ['MASTER_PORT']= find_free_port()

    cfg.output_dir = osp.join(cfg.output_dir, cfg.model_name, cfg.custom_cfg_name)

    reference_velocity = getattr(cfg, 'corr_reference_velocity', 'conditional')
    if reference_velocity not in ('conditional', 'cfg'):
        raise ValueError('corr_reference_velocity must be conditional or cfg')
    cfg.checkpoint_dir, cfg.val_loss_model, cfg.val_loss_model_steps = resolve_sampling_checkpoints(cfg)

    cfg.pmi_rank = int(os.getenv('RANK', 0))
    cfg.pmi_world_size = 1

    if 'sample_gpu_ids' in kwargs and kwargs['sample_gpu_ids'] is not None:
        cfg.gpus_per_machine = len(kwargs['sample_gpu_ids'])
    else:
        cfg.gpus_per_machine = torch.cuda.device_count()
    cfg.world_size = cfg.pmi_world_size * cfg.gpus_per_machine
    print(f'cfg.world_size: {cfg.world_size}')
    if cfg.world_size == 1:
        worker(0, cfg)
    else:
        mp.spawn(worker, nprocs=cfg.gpus_per_machine, args=(cfg, ))
    return cfg


def _sampling_input_batches(num_batches, batch_size, latent_shape, num_classes, device, *, prefix_batches=0):
    """Draw noise and labels in order, replaying omitted earlier CFG batches."""
    for index in range(prefix_batches + num_batches):
        noise = torch.randn(batch_size, *latent_shape, device=device)
        labels = torch.randint(0, num_classes, (batch_size,), device=device)
        if index >= prefix_batches:
            yield noise, labels


@torch.no_grad
def worker(gpu, cfg):
    cfg.gpu = gpu
    cfg.rank = cfg.pmi_rank * cfg.gpus_per_machine + gpu
    cfg.seed = cfg.global_seed * cfg.pmi_world_size + cfg.rank
    torch.manual_seed(cfg.seed)

    setup_logging(cfg.output_dir, cfg.rank)

    # init distributed processes
    torch.cuda.set_device(gpu)
    dist.init_process_group(
        backend='nccl',
        rank=cfg.rank,
        world_size=cfg.world_size,
        timeout=datetime.timedelta(hours=5)
    )

    logging.info('Initializing VAE, Inception')

    # [model] vae — rank 0 downloads first, others wait then load from cache
    vae_path = getattr(cfg, 'vae_path', None)
    if cfg.rank == 0:
        load_vae(cfg.sd_vae_ft_mse_vae_path, vae_path=vae_path)
    dist.barrier()
    vae = load_vae(cfg.sd_vae_ft_mse_vae_path, vae_path=vae_path)
    vae = vae.eval().to(gpu)
    latent_shape = (4, 1, cfg.image_size // 8, cfg.image_size // 8)

    cfg.save_inception_features = getattr(cfg, 'save_inception_features', False)
    if cfg.save_inception_features:
        inception = InceptionV3().to(gpu).eval()

    logging.info('Checkpoint directory: %s; corr_reference_velocity: %s',
                 cfg.checkpoint_dir, getattr(cfg, 'corr_reference_velocity', 'conditional'))
    
    if hasattr(cfg, 'guide_scale_list') and cfg.guide_scale_list:
        guide_scales = cfg.guide_scale_list
    else:
        guide_scales = [cfg.guide_scale]
    
    for ckpt_path, ckpt_step in zip(cfg.val_loss_model, cfg.val_loss_model_steps):
        for current_guide_scale in guide_scales:
            folder_name = sampling_folder_name(cfg, current_guide_scale)
            cfg.sample_folder_dir = osp.join(cfg.output_dir, 'sample', f'step{ckpt_step}', folder_name)
            os.makedirs(cfg.sample_folder_dir, exist_ok=True)
            logging.info(f"Saving .png samples at {cfg.sample_folder_dir} with guide_scale={current_guide_scale}")
            cfg.sample_images_folder_dir = osp.join(cfg.sample_folder_dir, 'images')
            os.makedirs(cfg.sample_images_folder_dir, exist_ok=True)
            if cfg.save_inception_features:
                cfg.sample_inception_features_folder_dir = osp.join(cfg.sample_folder_dir, 'inception_features')
                os.makedirs(cfg.sample_inception_features_folder_dir, exist_ok=True)
            
            n = cfg.sample_batch_size
            global_batch_size = n * cfg.world_size
            total_samples = int(math.ceil(cfg.num_fid_samples / global_batch_size) * global_batch_size)
            assert total_samples % cfg.world_size == 0, "total_samples must be divisible by world_size"
            ori_total_samples = total_samples

            samples_per_gpu = total_samples // cfg.world_size
            iterations = samples_per_gpu // n
            
            # [model] transformer
            logging.info('Initializing transformer models (non-ema and ema)')
            model_class, config_name = model_dict[cfg.model_name]
            model_cfg = getattr(cfg, config_name)
            logging.info(f'model_cfg: {model_cfg}')
            model = model_class(**model_cfg)
            if (getattr(cfg, 'corr_reference_velocity', 'conditional') == 'cfg'
                    and not getattr(model, 'is_corr_router_model', False)):
                raise ValueError('corr_reference_velocity=cfg requires a correction-router model')

            checkpoint = _load_project_checkpoint(ckpt_path, map_location='cpu')
            missing_key, unexpected_key = model.load_state_dict(
                checkpoint['ema_model_state_dict'], strict=bool(getattr(cfg, 'sample_checkpoint_dir', None))
            )
            logging.info(f"missing key: {missing_key}")
            logging.info(f"unexpected key: {unexpected_key}")

            model = model.to(gpu)
            # Every rank loads the same checkpoint and no model changes its
            # buffers in eval, so the buffers already agree; broadcast_buffers=False
            # makes DDP sync none (neither at construction nor per forward).  The
            # per-forward broadcast would otherwise hang: a rank whose images all
            # exist runs no forward and never joins that collective.
            model = DistributedDataParallel(model, device_ids=[gpu], broadcast_buffers=False)

            model_size = sum([p.numel() for p in model.parameters()]) / (1024 ** 2)
            logging.info(f'Created models with {model_size:.3f} M parameters')
            torch.cuda.empty_cache()
            
            logging.info('Start the sample loop')
            model_val = model.eval()
            expert_load = SampleExpertLoad.create(model.module, cfg, iterations * cfg.world_size)
            # corr_router models route with a reference: the previous step's
            # clean-latent estimate (conditional or CFG-fused) and its noise level.
            uses_corr_reference = getattr(model.module, 'is_corr_router_model', False)
            pbar = range(iterations)
            pbar = tqdm(pbar) if cfg.rank == 0 else pbar
            save_executor = ThreadPoolExecutor(max_workers=8)

            # Which images already exist, read with one directory listing.  A glob per batch
            # re-read the whole directory (up to 50K entries) while the GPU waited: about 5 s
            # per batch on CubeFS (2026-10-14).  No batch writes another batch's indices, so
            # this listing answers what the per-batch glob did.
            existing_image_indices = set()
            if not cfg.save_inception_features:
                for file_name in os.listdir(cfg.sample_images_folder_dir):
                    if file_name.startswith('img') and file_name.endswith('.png') and '_class' in file_name:
                        existing_image_indices.add(file_name[len('img'):file_name.index('_class')])

            # The 500K first-step reevaluation uses one process per CFG.
            # Replay its earlier CFGs' input draws to match the source run.
            prefix_guides = getattr(cfg, '_sample_rng_prefix_guide_count', 0)
            inputs = _sampling_input_batches(
                iterations, n, latent_shape, cfg.num_classes, gpu, prefix_batches=prefix_guides * iterations
            )
            for i, (noise, y) in zip(pbar, inputs):
                y_null = torch.tensor([cfg.num_classes] * n, device=gpu)

                global_index = i * cfg.world_size + cfg.rank
                
                if cfg.save_inception_features:
                    inception_file_path = os.path.join(cfg.sample_inception_features_folder_dir, f"{global_index:06d}.npy")
                    if os.path.exists(inception_file_path):
                        if cfg.rank == 0:
                            logging.info(f"Skipping batch with global_index {global_index} because inception feature file exists.")
                        continue
                else:
                    batch_complete = all(
                        f"{global_index * n + img_idx:06d}" in existing_image_indices
                        for img_idx in range(n)
                    )

                    if batch_complete:
                        if cfg.rank == 0:
                            logging.info(f"Skipping batch with global_index {global_index} because all image files exist.")
                        continue
                
                # Reuse packed weights across the denoising passes of this batch.
                with amp.autocast(dtype=cfg.val_param_dtype), grouped_moe_nograd_weight_cache():
                    x0 = denoise_latents(
                        model_val, noise, y, y_null, cfg, current_guide_scale, gpu, uses_corr_reference,
                        expert_load=expert_load,
                    )
                if expert_load is not None:
                    expert_load.mark_batch(global_index)
                
                samples = vae.decode(x0.squeeze(2) / 0.18215).sample
                samples = torch.clamp(127.5 * samples + 128.0, 0, 255)

                for img_idx in range(samples.size(0)):
                    sample = samples[img_idx]
                    class_label = y[img_idx].item()
                    sample = sample.cpu()
                    sample = sample.permute(1, 2, 0).numpy().astype(np.uint8)
                    image_filename = f"img{global_index * n + img_idx:06d}_class{class_label}.png"
                    image_path = os.path.join(cfg.sample_images_folder_dir, image_filename)
            
                    def save_image(img_array, path):
                        img = Image.fromarray(img_array)
                        img.save(path)
                    
                    save_executor.submit(save_image, sample, image_path)

                if cfg.save_inception_features:
                    inception_feature = inception(samples / 255.).cpu().numpy()
                    
                    def save_inception_feature(feature, path):
                        np.save(path, feature)
                    
                    save_executor.submit(save_inception_feature, inception_feature, inception_file_path)

            save_executor.shutdown(wait=True)
            dist.barrier()

            if expert_load is not None:
                # Rank zero may have skipped every batch. Rebuild the same schedule
                # on CPU independently of which ranks executed denoise_latents.
                expert_load.finish(cfg, ckpt_step, current_guide_scale, _make_sample_scheduler(cfg, "cpu"))
                del expert_load

            if cfg.rank == 0:
                if cfg.save_inception_features:
                    def get_all_filenames_in_folder(folder_path):
                        if not os.path.isdir(folder_path):
                            print(f"Error: {folder_path} is an illegal path. ")
                            return []
                        filenames = os.listdir(folder_path)
                        return filenames
                    sample_dir = cfg.sample_inception_features_folder_dir + '/'
                    filenames = get_all_filenames_in_folder(sample_dir)

                    def create_npz_from_sample_folder(sample_dir):
                        activations = []
                        cnt = 0
                        for name in tqdm(filenames):
                            feature = np.load(sample_dir+name)
                            activations.append(feature)
                            cnt += 1

                        activations = np.concatenate(activations)
                        print(activations.shape)
                        npz_path = f"{cfg.sample_folder_dir}/{folder_name}.npz"
                        mu = np.mean(activations, axis=0)
                        sigma = np.cov(activations, rowvar=False)
                        np.savez(npz_path, activations=activations, mu=mu, sigma=sigma)
                        print(f"Saved .npz file to {npz_path} [shape={activations.shape}].")
                        return npz_path
                    logging.info(filenames)
                    create_npz_from_sample_folder(sample_dir, num=ori_total_samples)
                    logging.info("Done.")
    
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sample for MoE')
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML configuration file')
    parser.add_argument('--step_list_for_sample', 
                        type=str_to_int_list, 
                        default=None, 
                        help='Comma-separated list of integers to override step_for_sample, e.g., "100,200,300"')
    parser.add_argument('--guide_scale_list', 
                        type=str_to_float_list, 
                        default=None, 
                        help='Comma-separated list of floats to override guide_scale, e.g., "1.0,1.5"')
    parser.add_argument('--num_fid_samples',
                        type=int,
                        default=None)
    parser.add_argument('--vae-path', type=str, default=None,
                        help='Local path to a pretrained VAE directory (skip auto-download)')
    parser.add_argument('--corr-reference-velocity', choices=('conditional', 'cfg'), default=None,
                        help='Velocity for the next-step routing reference: conditional (default) or CFG-fused')
    parser.add_argument('--record-sample-expert-load', action=argparse.BooleanOptionalAction, default=None,
                        help='Record per-step conditional routing counts beside the images folder')
    args = parser.parse_args()

    with open(args.config, 'r') as file:
        custom_cfg = yaml.safe_load(file)
    
    custom_cfg['custom_cfg_name'] = osp.splitext(osp.basename(args.config))[0]
    
    if args.step_list_for_sample is not None:
        print(f"Overriding 'step_list_for_sample' from config with command-line value: {args.step_list_for_sample}")
        custom_cfg['step_list_for_sample'] = args.step_list_for_sample

    if args.guide_scale_list is not None:
        print(f"Overriding 'guide_scale_list' from config with command-line value: {args.guide_scale_list}")
        custom_cfg['guide_scale_list'] = args.guide_scale_list
    
    if args.num_fid_samples is not None:
        print(f"Setting num_fid_samples from command-line: {args.num_fid_samples}")
        custom_cfg['num_fid_samples'] = args.num_fid_samples
        custom_cfg['save_img_num'] = args.num_fid_samples

    if args.vae_path is not None:
        custom_cfg['vae_path'] = args.vae_path

    if args.record_sample_expert_load is not None:
        custom_cfg['record_sample_expert_load'] = args.record_sample_expert_load

    if args.corr_reference_velocity is not None:
        # Separate-output folder names do not encode the mode, so a contradicting
        # CLI mode would mix both modes' images under one folder.
        if (custom_cfg.get('corr_reference_separate_output', False)
                and args.corr_reference_velocity
                != custom_cfg.get('corr_reference_velocity', 'conditional')):
            raise ValueError('--corr-reference-velocity must match the YAML corr_reference_velocity '
                             'when corr_reference_separate_output is True')
        custom_cfg['corr_reference_velocity'] = args.corr_reference_velocity

    main(**custom_cfg)
