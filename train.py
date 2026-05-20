import os
os.environ['TMPDIR'] = '/tmp'
import argparse
import json
import math
import random
import sys
import time
from datetime import datetime

from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torch import distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

from compressai.datasets import ImageFolder
from pytorch_msssim import ms_ssim

from models import DCAE
import wandb

torch.set_num_threads(8)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def test_compute_psnr(a, b):
    b = b.to(a.device)
    mse = torch.mean((a - b) ** 2).item()
    return -10 * math.log10(mse)


def test_compute_msssim(a, b):
    b = b.to(a.device)
    return -10 * math.log10(1 - ms_ssim(a, b, data_range=1.).item())


def test_compute_bpp(out_net):
    size = out_net['x_hat'].size()
    num_pixels = size[0] * size[2] * size[3]
    bpp_dict = {}
    ans = 0
    for likelihoods in out_net['likelihoods']:
        fsize = out_net['likelihoods'][likelihoods].size()
        num = 1
        for s in fsize:
            num = num * s

        print(fsize)
        bpp_dict[likelihoods] = torch.log(out_net['likelihoods'][likelihoods]).sum() / (-math.log(2) * num_pixels)
        print(f"{likelihoods}:{bpp_dict[likelihoods]}")
        ans = ans + bpp_dict[likelihoods]
    print(f"ans:{ans}")
    return sum(torch.log(likelihoods).sum() / (-math.log(2) * num_pixels)
               for likelihoods in out_net['likelihoods'].values()).item()


def compute_msssim(a, b):
    return ms_ssim(a, b, data_range=1.)


class RateDistortionLoss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""

    def __init__(self, lmbda=1e-2, type='mse'):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lmbda = lmbda
        self.type = type

    def forward(self, output, target):
        N, _, H, W = target.size()
        out = {}
        num_pixels = N * H * W

        out["bpp_loss"] = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        )
        if self.type == 'mse':
            out["mse_loss"] = self.mse(output["x_hat"], target)
            out["loss"] = self.lmbda * 255 ** 2 * out["mse_loss"] + out["bpp_loss"]
        else:
            out['ms_ssim_loss'] = compute_msssim(output["x_hat"], target)
            out["loss"] = self.lmbda * (1 - out['ms_ssim_loss']) + out["bpp_loss"]

        return out


class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        if isinstance(val, torch.Tensor):
            val = val.detach().item()
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)


def is_dist_available_and_initialized():
    return dist.is_available() and dist.is_initialized()


def get_global_rank():
    if is_dist_available_and_initialized():
        return dist.get_rank()
    return 0


def is_main_process():
    return get_global_rank() == 0


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def to_float(value, default=None):
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        return value.detach().item()
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_lmbda(value):
    return f"{value:g}".replace(".", "p")


def build_run_dir(args):
    run_name = args.run_name
    if run_name is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_name = f"{stamp}_lambda_{format_lmbda(args.lmbda)}_{args.type}"
    return os.path.join(
        args.save_path,
        "dcae",
        args.type,
        f"lambda_{format_lmbda(args.lmbda)}",
        run_name,
    )


def init_wandb(args, run_dir):
    if args.wandb_mode == "disabled" or not is_main_process():
        return None

    os.environ["WANDB_MODE"] = args.wandb_mode
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_name or os.path.basename(run_dir),
        tags=args.wandb_tags,
        config=vars(args),
        dir=run_dir,
    )
    wandb.define_metric("train/step")
    wandb.define_metric("train/*", step_metric="train/step")
    wandb.define_metric("epoch")
    wandb.define_metric("test/*", step_metric="epoch")
    return run


def log_wandb(metrics, step=None):
    if wandb.run is not None and is_main_process():
        wandb.log(metrics, step=step)


def configure_optimizers(net, args):
    """Separate parameters for the main optimizer and the auxiliary optimizer."""

    parameters = {
        n
        for n, p in net.named_parameters()
        if not n.endswith(".quantiles") and p.requires_grad
    }
    aux_parameters = {
        n
        for n, p in net.named_parameters()
        if n.endswith(".quantiles") and p.requires_grad
    }

    params_dict = dict(net.named_parameters())
    inter_params = parameters & aux_parameters
    union_params = parameters | aux_parameters

    assert len(inter_params) == 0
    assert len(union_params) - len(params_dict.keys()) == 0

    optimizer = optim.Adam(
        (params_dict[n] for n in sorted(parameters)),
        lr=args.learning_rate,
    )
    aux_optimizer = optim.Adam(
        (params_dict[n] for n in sorted(aux_parameters)),
        lr=args.aux_learning_rate,
    )
    return optimizer, aux_optimizer


def train_one_epoch(
    model,
    criterion,
    train_dataloader,
    optimizer,
    aux_optimizer,
    epoch,
    clip_max_norm,
    train_sampler,
    type='mse',
    args=None,
    lr_scheduler=None,
    global_step=0,
):
    model.train()
    device = next(model.parameters()).device

    if train_sampler is not None:
        train_sampler.set_epoch(epoch)

    pre_time = time.time()
    log_interval = args.log_interval if args is not None else 100
    for i, d in enumerate(train_dataloader):
        d = d.to(device)
        optimizer.zero_grad()
        aux_optimizer.zero_grad()

        out_net = model(d)
        out_criterion = criterion(out_net, d)
        out_criterion["loss"].backward()

        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()

        aux_loss = unwrap_model(model).aux_loss()
        aux_loss.backward()
        aux_optimizer.step()

        should_log = (i + 1) % log_interval == 0 or (i + 1) == len(train_dataloader)
        if should_log and is_main_process():
            now_time = time.time()
            elapsed = now_time - pre_time
            pre_time = now_time
            lr = lr_scheduler.get_last_lr()[0] if lr_scheduler is not None else optimizer.param_groups[0]["lr"]

            metrics = {
                "train/step": global_step,
                "train/loss": to_float(out_criterion["loss"]),
                "train/bpp_loss": to_float(out_criterion["bpp_loss"]),
                "train/aux_loss": to_float(aux_loss),
                "train/lr": lr,
                "train/seconds_per_log_interval": elapsed,
                "epoch": epoch,
            }

            if type == 'mse':
                metrics["train/mse_loss"] = to_float(out_criterion["mse_loss"])
                print(
                    f"Train epoch {epoch}: ["
                    f"{(i + 1) * len(d)}/{len(train_dataloader.dataset)}]"
                    f"\tLoss: {metrics['train/loss']:.3f} |"
                    f"\tMSE loss: {metrics['train/mse_loss']:.3f} |"
                    f"\tBpp loss: {metrics['train/bpp_loss']:.2f} |"
                    f"\tAux loss: {metrics['train/aux_loss']:.2f} |"
                    f"\tLR: {lr:.6g} |"
                    f"\tTime: {elapsed:.2f}s"
                )
            else:
                metrics["train/ms_ssim_loss"] = to_float(out_criterion["ms_ssim_loss"])
                print(
                    f"Train epoch {epoch}: ["
                    f"{(i + 1) * len(d)}/{len(train_dataloader.dataset)}]"
                    f"\tLoss: {metrics['train/loss']:.3f} |"
                    f"\tMS-SSIM loss: {metrics['train/ms_ssim_loss']:.3f} |"
                    f"\tBpp loss: {metrics['train/bpp_loss']:.2f} |"
                    f"\tAux loss: {metrics['train/aux_loss']:.2f} |"
                    f"\tLR: {lr:.6g} |"
                    f"\tTime: {elapsed:.2f}s"
                )

            log_wandb(metrics, step=global_step)

        global_step += 1

    return global_step


def test_epoch(epoch, test_dataloader, model, criterion, type='mse', args=None):
    model.eval()
    device = next(model.parameters()).device
    loss = AverageMeter()
    bpp_loss = AverageMeter()
    aux_loss = AverageMeter()

    if type == 'mse':
        mse_loss = AverageMeter()
        with torch.no_grad():
            for d in test_dataloader:
                d = d.to(device)
                out_net = model(d)
                out_criterion = criterion(out_net, d)
                batch_size = d.size(0)
                loss.update(out_criterion["loss"], batch_size)
                aux_loss.update(unwrap_model(model).aux_loss(), batch_size)
                mse_loss.update(out_criterion["mse_loss"], batch_size)
                bpp_loss.update(out_criterion["bpp_loss"], batch_size)

        metrics = {
            "test/loss": loss.avg,
            "test/mse_loss": mse_loss.avg,
            "test/bpp_loss": bpp_loss.avg,
            "test/aux_loss": aux_loss.avg,
            "epoch": epoch,
        }
        print(
            f"Test epoch {epoch}: Average losses:"
            f"\tLoss: {loss.avg:.3f} |"
            f"\tMSE loss: {mse_loss.avg:.3f} |"
            f"\tBpp loss: {bpp_loss.avg:.2f} |"
            f"\tAux loss: {aux_loss.avg:.2f}\n"
        )
    else:
        ms_ssim_loss = AverageMeter()
        with torch.no_grad():
            for d in test_dataloader:
                d = d.to(device)
                out_net = model(d)
                out_criterion = criterion(out_net, d)
                batch_size = d.size(0)
                aux_loss.update(unwrap_model(model).aux_loss(), batch_size)
                bpp_loss.update(out_criterion["bpp_loss"], batch_size)
                loss.update(out_criterion["loss"], batch_size)
                ms_ssim_loss.update(out_criterion["ms_ssim_loss"], batch_size)

        metrics = {
            "test/loss": loss.avg,
            "test/ms_ssim_loss": ms_ssim_loss.avg,
            "test/bpp_loss": bpp_loss.avg,
            "test/aux_loss": aux_loss.avg,
            "epoch": epoch,
        }
        print(
            f"Test epoch {epoch}: Average losses:"
            f"\tLoss: {loss.avg:.3f} |"
            f"\tMS-SSIM loss: {ms_ssim_loss.avg:.3f} |"
            f"\tBpp loss: {bpp_loss.avg:.2f} |"
            f"\tAux loss: {aux_loss.avg:.2f}\n"
        )

    return metrics


def pad(x, p):
    h, w = x.size(2), x.size(3)
    new_h = (h + p - 1) // p * p
    new_w = (w + p - 1) // p * p
    padding_left = (new_w - w) // 2
    padding_right = new_w - w - padding_left
    padding_top = (new_h - h) // 2
    padding_bottom = new_h - h - padding_top
    x_padded = F.pad(
        x,
        (padding_left, padding_right, padding_top, padding_bottom),
        mode="constant",
        value=0,
    )
    return x_padded, (padding_left, padding_right, padding_top, padding_bottom)


def crop(x, padding):
    return F.pad(
        x,
        (-padding[0], -padding[1], -padding[2], -padding[3]),
    )


def save_checkpoint(state, is_best, epoch, checkpoint_dir, save_every=5):
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(state, os.path.join(checkpoint_dir, "checkpoint_latest.pth.tar"))
    if epoch % save_every == 0:
        torch.save(state, os.path.join(checkpoint_dir, f"epoch_{epoch:04d}_checkpoint.pth.tar"))
    if is_best:
        torch.save(state, os.path.join(checkpoint_dir, "checkpoint_best.pth.tar"))


def normalize_state_dict_keys(state_dict, model):
    model_keys = unwrap_model(model).state_dict().keys()
    has_module = any(k.startswith("module.") for k in state_dict.keys())
    model_has_module = any(k.startswith("module.") for k in model_keys)
    if has_module and not model_has_module:
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def load_model_state(model, state_dict):
    normalized = normalize_state_dict_keys(state_dict, model)
    try:
        model.load_state_dict(normalized)
    except RuntimeError:
        unwrap_model(model).load_state_dict(normalized)


def parse_args(argv):
    parser = argparse.ArgumentParser(description="DCAE training script with wandb logging.")

    parser.add_argument("--local-rank", default=os.getenv('LOCAL_RANK', -1), type=int)
    parser.add_argument(
        "-d", "--dataset", type=str, required=True, help="Training dataset"
    )
    parser.add_argument(
        "-e",
        "--epochs",
        default=50,
        type=int,
        help="Number of epochs (default: %(default)s)",
    )
    parser.add_argument(
        "-lr",
        "--learning-rate",
        default=1e-4,
        type=float,
        help="Learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "-n",
        "--num-workers",
        type=int,
        default=20,
        help="Dataloaders threads (default: %(default)s)",
    )
    parser.add_argument(
        "--lambda",
        dest="lmbda",
        type=float,
        default=3,
        help="Bit-rate distortion parameter (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Batch size (default: %(default)s)"
    )
    parser.add_argument(
        "--test-batch-size",
        type=int,
        default=8,
        help="Test batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--aux-learning-rate",
        default=1e-3,
        type=float,
        help="Auxiliary loss learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=2,
        default=(256, 256),
        help="Size of the patches to be cropped (default: %(default)s)",
    )
    parser.add_argument("--cuda", action="store_true", help="Use cuda")
    parser.add_argument("--save", dest="save", action="store_true", default=True, help="Save model to disk")
    parser.add_argument("--no-save", dest="save", action="store_false", help="Disable checkpoint saving")
    parser.add_argument(
        "--drop", action="store_true", default=False,
    )
    parser.add_argument(
        "--seed", type=float, default=100, help="Set random seed for reproducibility"
    )
    parser.add_argument(
        "--clip_max_norm",
        default=1.0,
        type=float,
        help="gradient clipping max norm (default: %(default)s)",
    )
    parser.add_argument("--checkpoint", type=str, help="Path to a checkpoint")
    parser.add_argument("--type", type=str, default='mse', help="loss type", choices=['mse', "ms-ssim", "l1"])
    parser.add_argument("--save_path", type=str, default="outputs", help="Root path for run outputs")
    parser.add_argument(
        "--N", type=int, default=128,
    )
    parser.add_argument(
        "--M", type=int, default=320,
    )
    parser.add_argument(
        "--lr_epoch", nargs='+', type=int, default=[46]
    )
    parser.add_argument("--continue_train", dest="continue_train", action="store_true", default=True)
    parser.add_argument("--no-continue_train", dest="continue_train", action="store_false")
    parser.add_argument("--run-name", type=str, default=None, help="Run directory name under save_path")
    parser.add_argument("--log-interval", type=int, default=100, help="Training logging interval in iterations")
    parser.add_argument("--save-every", type=int, default=5, help="Save numbered checkpoint every N epochs")
    parser.add_argument("--wandb-project", type=str, default="DCAE-GRaDE")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default=os.getenv("WANDB_MODE", "offline"), choices=["online", "offline", "disabled"])
    parser.add_argument("--wandb-tags", nargs="*", default=[])
    args = parser.parse_args(argv)
    return args


def main(argv):
    args = parse_args(argv)
    for arg in vars(args):
        print(arg, ":", getattr(args, arg))

    type = args.type
    use_distributed = args.local_rank != -1
    if use_distributed:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method='env://')
    elif args.cuda and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    run_dir = build_run_dir(args)
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    if is_main_process():
        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2, sort_keys=True)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)

    train_transforms = transforms.Compose(
        [transforms.RandomCrop(args.patch_size), transforms.ToTensor()]
    )
    test_transforms = transforms.Compose(
        [transforms.CenterCrop(args.patch_size), transforms.ToTensor()]
    )

    train_dataset = ImageFolder(args.dataset, split="train", transform=train_transforms)
    test_dataset = ImageFolder(args.dataset, split="test", transform=test_transforms)

    train_sampler = DistributedSampler(train_dataset) if use_distributed else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False) if use_distributed else None

    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    test_dataloader = DataLoader(
        test_dataset,
        sampler=test_sampler,
        batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    net = DCAE()
    net = net.to(device)

    if use_distributed:
        net = nn.parallel.DistributedDataParallel(
            net,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
        )

    optimizer, aux_optimizer = configure_optimizers(net, args)
    milestones = args.lr_epoch
    print("milestones: ", milestones)

    lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1, last_epoch=-1)
    criterion = RateDistortionLoss(lmbda=args.lmbda, type=type).to(device)

    last_epoch = 0
    best_loss = float("inf")
    if args.checkpoint:
        print("Loading", args.checkpoint)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        load_model_state(net, checkpoint["state_dict"])

        if args.continue_train:
            last_epoch = checkpoint.get("epoch", -1) + 1
            best_loss = to_float(checkpoint.get("loss"), float("inf"))
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "aux_optimizer" in checkpoint:
                aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
            if "lr_scheduler" in checkpoint:
                lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

    global_step = last_epoch * len(train_dataloader)
    wandb_run = init_wandb(args, run_dir)

    try:
        for epoch in range(last_epoch, args.epochs):
            global_step = train_one_epoch(
                net,
                criterion,
                train_dataloader,
                optimizer,
                aux_optimizer,
                epoch,
                args.clip_max_norm,
                train_sampler,
                type,
                args,
                lr_scheduler,
                global_step,
            )

            test_metrics = test_epoch(epoch, test_dataloader, net, criterion, type, args)
            if is_main_process():
                log_wandb(test_metrics, step=global_step)

            lr_scheduler.step()

            loss = test_metrics["test/loss"]
            is_best = loss < best_loss
            best_loss = min(loss, best_loss)

            if args.save and is_main_process():
                save_checkpoint(
                    {
                        "epoch": epoch,
                        "state_dict": net.state_dict(),
                        "loss": loss,
                        "optimizer": optimizer.state_dict(),
                        "aux_optimizer": aux_optimizer.state_dict(),
                        "lr_scheduler": lr_scheduler.state_dict(),
                        "args": vars(args),
                    },
                    is_best,
                    epoch,
                    checkpoint_dir,
                    args.save_every,
                )
    finally:
        if wandb_run is not None:
            wandb.finish()
        if is_dist_available_and_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1:])
