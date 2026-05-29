from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from quanxiguang import ModelConfig

logger = logging.getLogger(__name__)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 2) -> None:
        super().__init__()
        self.enc1 = self._block(in_channels, 64)
        self.enc2 = self._block(64, 128)
        self.enc3 = self._block(128, 256)
        self.enc4 = self._block(256, 512)
        self.bottleneck = self._block(512, 1024)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, 2)
        self.dec4 = self._block(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec3 = self._block(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec2 = self._block(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec1 = self._block(128, 64)
        self.head = nn.Conv2d(64, num_classes, 1)
        self.pool = nn.MaxPool2d(2)

    @staticmethod
    def _block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class SegmentationInference:
    def __init__(self, cfg: ModelConfig | None = None) -> None:
        self._cfg = cfg or ModelConfig()
        self._model: Optional[nn.Module] = None
        self._device = torch.device(self._cfg.device)
        self._transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        self._inference_time_ms = 0.0

    @property
    def config(self) -> ModelConfig:
        return self._cfg

    @property
    def inference_time_ms(self) -> float:
        return self._inference_time_ms

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self, model_path: str | None = None) -> None:
        path = model_path or self._cfg.model_path
        if not path:
            logger.warning("No model path specified, creating untrained UNet")
            self._model = UNet(num_classes=self._cfg.num_classes).to(self._device)
        else:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"Model file not found: {p}")
            state = torch.load(p, map_location=self._device, weights_only=True)
            self._model = UNet(num_classes=self._cfg.num_classes).to(self._device)
            self._model.load_state_dict(state)
            logger.info("Model loaded from %s on %s", p, self._device)

        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad_(False)

    def predict(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._model is None:
            raise RuntimeError("Model not loaded; call load_model() first")

        preprocessed = self._preprocess(frame)
        input_tensor = preprocessed.unsqueeze(0).to(self._device)

        start = torch.cuda.Event(enable_timing=True) if self._device.type == "cuda" else None
        end = torch.cuda.Event(enable_timing=True) if self._device.type == "cuda" else None

        import time as _time
        t0 = _time.perf_counter()

        with torch.inference_mode():
            if start is not None:
                start.record()
            logits = self._model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            mask = probs.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            confidence = probs.max(dim=1).values.squeeze(0).cpu().numpy().astype(np.float32)
            if end is not None:
                end.record()
                torch.cuda.synchronize()
                self._inference_time_ms = start.elapsed_time(end)
            else:
                self._inference_time_ms = (_time.perf_counter() - t0) * 1000

        del input_tensor, logits, probs, preprocessed
        if self._device.type == "cuda":
            torch.cuda.empty_cache()

        return mask, confidence

    def extract_targets(
        self, mask: np.ndarray, confidence: np.ndarray
    ) -> list[dict]:
        targets = []
        if self._cfg.num_classes < 2:
            return targets

        neuron_mask = (mask == 1).astype(np.uint8)
        if neuron_mask.sum() == 0:
            return targets

        from scipy import ndimage

        labeled, num_features = ndimage.label(neuron_mask)
        for idx in range(1, num_features + 1):
            component = labeled == idx
            pixel_count = component.sum()
            if pixel_count < 10:
                continue
            mean_conf = confidence[component].mean()
            if mean_conf < self._cfg.score_threshold:
                continue
            cy, cx = ndimage.center_of_mass(component)
            ys, xs = np.where(component)
            targets.append({
                "id": idx,
                "center_y": float(cy),
                "center_x": float(cx),
                "pixel_count": int(pixel_count),
                "confidence": float(mean_conf),
                "bbox_ymin": int(ys.min()),
                "bbox_ymax": int(ys.max()),
                "bbox_xmin": int(xs.min()),
                "bbox_xmax": int(xs.max()),
                "mask": component,
            })

        logger.debug("Extracted %d neuron targets", len(targets))
        return targets

    def _preprocess(self, frame: np.ndarray) -> torch.Tensor:
        import cv2

        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        resized = cv2.resize(gray, self._cfg.input_size)
        tensor = self._transform(resized)
        return tensor
