import torch
import torch.nn as nn


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _default_final_classifier_layer(model):
    mod = _unwrap_model(model)
    if not hasattr(mod, "classifier"):
        raise ValueError("Model does not have a classifier attribute.")

    classifier = mod.classifier
    if len(classifier) > 6 and isinstance(classifier[6], nn.Linear):
        return classifier[6]

    for layer in reversed(classifier):
        if isinstance(layer, nn.Linear):
            return layer

    raise ValueError("No Linear layer found in model.classifier.")


class TimestepLogitTracker:
    """
    Forward-hook based tracker for timestep-wise final classifier logits.

    The tracker does not modify the model forward implementation. It records the
    output of the final classifier layer each time that layer is called during an
    SNN forward pass.
    """

    def __init__(self, model, final_classifier_layer=None, detach=True):
        self.model = model
        self.final_classifier_layer = (
            final_classifier_layer
            if final_classifier_layer is not None
            else _default_final_classifier_layer(model)
        )
        self.detach = bool(detach)
        self._handle = None
        self._logits = []

    def _hook(self, module, inputs, output):
        del module, inputs
        if self.detach:
            self._logits.append(output.detach().clone())
        else:
            self._logits.append(output)

    def start(self):
        if self._handle is None:
            self._handle = self.final_classifier_layer.register_forward_hook(self._hook)
        return self

    def clear(self):
        self._logits = []
        return self

    def stop(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return self

    @property
    def is_active(self):
        return self._handle is not None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    def get_per_timestep_logits(self):
        if not self._logits:
            raise RuntimeError("No logits recorded. Call clear(), start(), then run model(x).")
        return torch.stack(self._logits, dim=0)

    def get_cumulative_logits(self):
        return torch.cumsum(self.get_per_timestep_logits(), dim=0)
