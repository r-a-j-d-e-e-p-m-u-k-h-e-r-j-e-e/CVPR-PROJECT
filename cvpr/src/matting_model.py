"""Matting model abstractions backed by ONNX Runtime."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort


Array = np.ndarray


@dataclass
class MattingModelConfig:
    """Configuration shared by all matting models."""

    model_path: Path
    input_size: Optional[Tuple[int, int]] = None  # (height, width)
    providers: Optional[Sequence[str]] = None
    provider_options: Optional[Sequence[dict]] = None
    session_options: Optional[ort.SessionOptions] = None
    downsample_ratio: float = 1.0


class MattingModel:
    """Base class for all ONNX-based matting models."""

    def __init__(self, config: MattingModelConfig) -> None:
        self.config = config
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Could not find model at {model_path!s}")

        providers = list(config.providers or ort.get_available_providers())
        if not providers:
            raise RuntimeError(
                "No ONNX Runtime execution providers are available. "
                "Install onnxruntime-gpu or onnxruntime to continue."
            )

        def _create_session(provider_list: Sequence[str]) -> ort.InferenceSession:
            return ort.InferenceSession(
                str(model_path),
                providers=list(provider_list),
                provider_options=config.provider_options,
                sess_options=config.session_options,
            )

        try:
            self.session = _create_session(providers)
        except Exception:
            cpu_only = ["CPUExecutionProvider"]
            if providers == cpu_only:
                raise
            self.session = _create_session(cpu_only)
        self.session_inputs = self.session.get_inputs()
        self.session_outputs = self.session.get_outputs()
        if not self.session_inputs:
            raise RuntimeError("Loaded ONNX model does not expose any inputs.")
        if not self.session_outputs:
            raise RuntimeError("Loaded ONNX model does not expose any outputs.")
        self.input_name = self.session_inputs[0].name if self.session_inputs else None
        self.output_name = self.session_outputs[0].name if self.session_outputs else None
        self.output_names = [output.name for output in self.session_outputs]
        self.input_shape = tuple(self.session_inputs[0].shape) if self.session_inputs else ()
        channels = self.input_shape[1] if len(self.input_shape) == 4 else 3
        if isinstance(channels, (int, np.integer)):
            self._expected_channels = int(channels)
        else:
            self._expected_channels = 3

    def preprocess(self, frame_bgr: Array) -> Array:
        """Default preprocessing: resize, convert to RGB, normalize to [0, 1]."""

        frame = frame_bgr.astype(np.float32)
        if self.config.input_size is not None:
            frame = cv2.resize(frame, self.config.input_size[::-1], interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame /= 255.0
        frame = frame.transpose(2, 0, 1)[None, ...]  # (1, C, H, W)
        return frame

    def postprocess(self, alpha: Array, reference_shape: Tuple[int, int]) -> Array:
        """Resize alpha matte back to the reference spatial resolution."""

        matte = alpha.squeeze()
        matte = np.clip(matte, 0.0, 1.0)
        matte = cv2.resize(matte, reference_shape[::-1], interpolation=cv2.INTER_LINEAR)
        return matte

    def __call__(self, frame_bgr: Array) -> Array:
        return self.predict(frame_bgr)

    def predict(self, frame_bgr: Array) -> Array:
        """Run a forward pass and return the alpha matte."""

        if self.input_name is None or self.output_name is None:
            raise RuntimeError("Base matting model cannot determine ONNX input/output names.")

        reference_shape = frame_bgr.shape[:2]
        blob = self.preprocess(frame_bgr)
        if blob.shape[1] != self._expected_channels:
            raise ValueError(
                f"Model expects {self._expected_channels} channels but received {blob.shape[1]}"
            )
        ort_inputs = {self.input_name: blob}
        alpha_pred = self.session.run([self.output_name], ort_inputs)[0]
        return self.postprocess(alpha_pred, reference_shape)


class MODNetMattingModel(MattingModel):
    """Implementation of the MODNet matting model."""

    def preprocess(self, frame_bgr: Array) -> Array:  # type: ignore[override]
        frame = frame_bgr.astype(np.float32)
        if self.config.input_size is not None:
            frame = cv2.resize(frame, self.config.input_size[::-1], interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame /= 255.0
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        frame = (frame - mean) / std
        frame = frame.transpose(2, 0, 1)[None, ...]
        return frame


class RVMMattingModel(MattingModel):
    """Implementation of the Robust Video Matting (RVM) model."""

    def __init__(self, config: MattingModelConfig) -> None:
        super().__init__(config)

        input_lookup = {inp.name: inp for inp in self.session_inputs}
        output_lookup = {out.name: out for out in self.session_outputs}

        # RVM exposes inputs named "src", "downsample_ratio", and r{1-4}i states.
        self.src_name = next((name for name in input_lookup if name.lower() in {"src", "source"}), None)
        if self.src_name is None:
            raise RuntimeError("Could not find 'src' input for RVM model.")

        self.downsample_name = next((name for name in input_lookup if name.lower() == "downsample_ratio"), None)
        self.state_input_names: List[str] = [
            name for name in input_lookup if name.lower().startswith("r") and name.lower().endswith("i")
        ]
        self.state_input_names.sort()

        self.state_output_names: List[str] = [
            name for name in output_lookup if name.lower().startswith("r") and name.lower().endswith("o")
        ]
        self.state_output_names.sort()

        self.alpha_output_name = next(
            (
                name
                for name in self.output_names
                if name.lower() in {"pha", "alpha", "alpha_matte", "matte"}
            ),
            self.output_names[0] if self.output_names else None,
        )
        if self.alpha_output_name is None:
            raise RuntimeError("Could not determine alpha output for RVM model.")

        self._state_shapes: Dict[str, Tuple[int, ...]] = {}
        for name in self.state_input_names:
            shape = input_lookup[name].shape
            dims: List[int] = []
            for dim in shape:
                if isinstance(dim, int):
                    dims.append(dim)
                else:
                    dims.append(1)
            self._state_shapes[name] = tuple(dims)

        # RVM keeps temporal states between calls. Initialize lazily.
        self._state: Optional[List[Array]] = None

    def reset(self) -> None:
        """Reset temporal memory."""

        self._state = None

    def preprocess(self, frame_bgr: Array) -> Array:  # type: ignore[override]
        frame = frame_bgr.astype(np.float32)
        if self.config.input_size is not None:
            frame = cv2.resize(frame, self.config.input_size[::-1], interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame /= 255.0
        frame = frame.transpose(2, 0, 1)[None, ...]
        return frame

    def _initial_state(self) -> List[Array]:
        states: List[Array] = []
        for name in self.state_input_names:
            shape = self._state_shapes[name]
            if not shape:
                states.append(np.zeros((1,), dtype=np.float32))
            else:
                states.append(np.zeros(shape, dtype=np.float32))
        return states

    def predict(self, frame_bgr: Array) -> Array:  # type: ignore[override]
        reference_shape = frame_bgr.shape[:2]
        blob = self.preprocess(frame_bgr)

        ort_inputs = {self.src_name: blob}
        if self.downsample_name is not None:
            ort_inputs[self.downsample_name] = np.array([self.config.downsample_ratio], dtype=np.float32)

        if self._state is None:
            self._state = self._initial_state()

        for name, state in zip(self.state_input_names, self._state):
            ort_inputs[name] = state

        outputs = self.session.run(None, ort_inputs)
        results = {name: value for name, value in zip(self.output_names, outputs)}

        self._state = [results[name] for name in self.state_output_names]
        alpha_pred = results[self.alpha_output_name]
        return self.postprocess(alpha_pred, reference_shape)


def create_matting_model(name: str, *args, **kwargs) -> MattingModel:
    """Factory helper for loading matting models by name."""

    name = name.lower()
    if name == "modnet":
        return MODNetMattingModel(*args, **kwargs)
    if name == "rvm":
        return RVMMattingModel(*args, **kwargs)
    raise ValueError(f"Unknown matting model '{name}'.")


__all__ = [
    "MattingModelConfig",
    "MattingModel",
    "MODNetMattingModel",
    "RVMMattingModel",
    "create_matting_model",
]
