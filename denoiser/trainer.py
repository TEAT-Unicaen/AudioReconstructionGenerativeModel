import torch
import torch.nn.functional as F

from audio_transforms import stft_audio


class Trainer:
    def __init__(self, model, optimizer, device, args):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.args = args
        self.window_size = int(args.stft.win_size)
        self.hop_size = int(args.stft.hop_size)

    def _spectrograms(self, noisy, clean):
        noisy = noisy.to(self.device, non_blocking=True)
        clean = clean.to(self.device, non_blocking=True)
        return (
            stft_audio(noisy, self.window_size, self.hop_size),
            stft_audio(clean, self.window_size, self.hop_size),
        )

    @staticmethod
    def _loss(predictions, clean):
        if isinstance(predictions, tuple):
            final_prediction, first_prediction = predictions
            return F.l1_loss(final_prediction, clean) + F.l1_loss(
                first_prediction, clean
            )
        return F.l1_loss(predictions, clean)

    def train_step(self, noisy, clean):
        self.model.train()
        noisy, clean = self._spectrograms(noisy, clean)
        self.optimizer.zero_grad(set_to_none=True)
        loss = self._loss(self.model(noisy), clean)
        loss.backward()
        self.optimizer.step()
        return loss.detach().item()

    @torch.no_grad()
    def validation_step(self, noisy, clean):
        self.model.eval()
        noisy, clean = self._spectrograms(noisy, clean)
        return self._loss(self.model(noisy), clean).item()
