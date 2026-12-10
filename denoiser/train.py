import logging
from datetime import datetime
from pathlib import Path

import hydra
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import dataset_loader
import unet
from trainer import Trainer

logger = logging.getLogger(__name__)


def _project_path(path):
    resolved = Path(str(path)).expanduser()
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parent / resolved
    return resolved


def _checkpoint_payload(model, optimizer, epoch, best_validation_loss):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_validation_loss": best_validation_loss,
    }


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        logger.info(
            "Training on %s (%s)", device, torch.cuda.get_device_name(device)
        )
    else:
        logger.info("Training on CPU (CUDA unavailable)")
    if int(args.steps_per_epoch) < 1:
        raise ValueError("steps_per_epoch must be a positive integer")
    experiment_dir = _project_path(args.path_experiment)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    train_dataset, validation_dataset = dataset_loader.load_data(
        args.buffer_size,
        [_project_path(path) for path in args.dset.path_music_train],
        [_project_path(path) for path in args.dset.path_music_validation],
        _project_path(args.dset.path_noise),
        fs=args.fs,
        seg_len_s=args.seg_len_s_train,
    )
    workers = int(args.num_workers)
    loader_options = {
        "batch_size": int(args.batch_size),
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(train_dataset, **loader_options)
    validation_loader = DataLoader(
        validation_dataset, shuffle=False, **loader_options
    )

    model = unet.build_model_denoise(args.unet).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(args.lr),
        betas=(float(args.beta1), float(args.beta2)),
    )
    trainer = Trainer(model, optimizer, device, args)
    checkpoint_path = experiment_dir / "checkpoint.pt"
    start_epoch = 0
    best_validation_loss = float("inf")

    resume_path = str(args.continue_from).strip()
    if resume_path:
        source = Path(resume_path).expanduser()
    elif bool(args.checkpoint):
        source = experiment_dir / (
            "best_checkpoint.pt" if bool(args.continue_best) else "checkpoint.pt"
        )
        if not source.is_file():
            if bool(args.continue_best):
                raise FileNotFoundError(f"Checkpoint not found: {source}")
            source = None
    else:
        source = None

    if source is not None:
        if not source.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {source}")
        state = torch.load(source, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", -1)) + 1
        best_validation_loss = float(
            state.get("best_validation_loss", float("inf"))
        )
        logger.info("Resumed training from %s at epoch %d", source, start_epoch)

    writer = None
    if bool(args.use_tensorboard):
        log_name = (
            experiment_dir.name
            + "_"
            + datetime.now().strftime("%Y%m%d-%H%M%S")
        )
        log_dir = _project_path(args.tensorboard_logs) / log_name
        writer = SummaryWriter(str(log_dir))

    try:
        for epoch in range(start_epoch, int(args.epochs)):
            losses = []
            iterator = iter(train_loader)
            for step in tqdm(
                range(int(args.steps_per_epoch)),
                desc=f"Training epoch {epoch + 1}",
            ):
                try:
                    noisy, clean = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    noisy, clean = next(iterator)
                loss = trainer.train_step(noisy, clean)
                losses.append(loss)
                if writer is not None:
                    writer.add_scalar(
                        "train/batch_loss",
                        loss,
                        epoch * int(args.steps_per_epoch) + step,
                    )

            train_loss = sum(losses) / len(losses)
            validation_losses = [
                trainer.validation_step(noisy, clean)
                for noisy, clean in tqdm(
                    validation_loader, desc=f"Validating epoch {epoch + 1}"
                )
            ]
            if not validation_losses:
                raise RuntimeError("The validation dataset is empty")
            validation_loss = sum(validation_losses) / len(validation_losses)
            logger.info(
                "Epoch %d/%d - train loss: %.6f - validation loss: %.6f",
                epoch + 1,
                int(args.epochs),
                train_loss,
                validation_loss,
            )
            if writer is not None:
                writer.add_scalar("train/epoch_loss", train_loss, epoch)
                writer.add_scalar("validation/epoch_loss", validation_loss, epoch)

            if bool(args.variable_lr) and (epoch + 1) % 50 == 0:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.1

            improved = validation_loss < best_validation_loss
            if improved:
                best_validation_loss = validation_loss
            payload = _checkpoint_payload(
                model, optimizer, epoch, best_validation_loss
            )
            torch.save(
                payload,
                checkpoint_path,
            )
            if improved:
                torch.save(payload, experiment_dir / "best_checkpoint.pt")
    finally:
        if writer is not None:
            writer.close()


@hydra.main(version_base=None, config_path="conf", config_name="conf")
def main(args):
    run(args)


if __name__ == "__main__":
    main()
