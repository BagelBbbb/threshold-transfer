"""Replaceable NLI backends and a cached pairwise predictor.

Real runs use microsoft/deberta-large-mnli, loaded lazily at a pinned revision. Tests use StubNLI.
This module never touches the OpenAI API.
"""

import re
from datetime import datetime, timezone

from .hashing import stable_hash

ENTAILMENT, NEUTRAL, CONTRADICTION = "entailment", "neutral", "contradiction"


class NLIConfigError(RuntimeError):
    pass


class NLIBackend:
    backend_id: str
    revision: str

    def predict(self, pairs):
        """pairs: list of (premise, hypothesis) -> list of labels."""
        raise NotImplementedError


def _norm(text: str) -> str:
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(w for w in text.split() if w not in {"a", "an", "the"})


class StubNLI(NLIBackend):
    """Deterministic test backend: entailment iff the normalized texts match, unless overridden.

    ``overrides`` maps (premise, hypothesis) to a label to script directional/non-transitive cases.
    """

    backend_id = "stub-nli"
    revision = "stub-v1"

    def __init__(self, overrides=None):
        self.overrides = dict(overrides or {})
        self.calls = []

    def predict(self, pairs):
        self.calls.extend(pairs)
        return [self.overrides.get((p, h), ENTAILMENT if _norm(p) == _norm(h) else NEUTRAL) for p, h in pairs]


class DebertaNLI(NLIBackend):
    def __init__(self, model_name: str, revision, device: str = "cuda", batch_size: int = 64):
        if not revision or not isinstance(revision, str):
            raise NLIConfigError("real NLI requires a pinned checkpoint revision (config nli.revision or --nli-revision)")
        self.backend_id = model_name
        self.revision = revision
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        import torch  # lazy: heavy, only on the GPU node
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.backend_id, revision=self.revision)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.backend_id, revision=self.revision,
                                                                         use_kernels=False).to(self.device).eval()
        self._labels = {int(i): str(lab).lower() for i, lab in self._model.config.id2label.items()}
        if set(self._labels.values()) != {ENTAILMENT, NEUTRAL, CONTRADICTION}:
            raise NLIConfigError(f"unexpected label map {self._labels}")

    def predict(self, pairs):
        if self._model is None:
            self._load()
        out = []
        for start in range(0, len(pairs), self.batch_size):
            chunk = pairs[start:start + self.batch_size]
            enc = self._tok([p for p, _ in chunk], [h for _, h in chunk], return_tensors="pt", padding=True, truncation=True).to(self.device)
            with self._torch.no_grad():
                logits = self._model(**enc).logits
            out.extend(self._labels[int(i)] for i in logits.argmax(dim=-1).tolist())
        return out


class CachedNLI:
    """Pairwise predictions cached by (stage, qid, backend, revision, input template, premise, hypothesis).

    Clustering rules are not part of the key, so changing them reuses these predictions.
    """

    def __init__(self, backend: NLIBackend, store, template):
        self.backend = backend
        self.store = store
        self.template = template

    def key(self, qid, premise, hypothesis):
        return stable_hash({"stage": "nli_pair", "qid": qid, "backend": self.backend.backend_id,
                            "revision": self.backend.revision, "input_template_sha256": self.template.sha256,
                            "premise": premise, "hypothesis": hypothesis})

    def predict(self, qid, pairs) -> dict:
        keys = [self.key(qid, p, h) for p, h in pairs]
        missing = [(k, pair) for k, pair in zip(keys, pairs) if k not in self.store]
        if missing:
            labels = self.backend.predict([pair for _, pair in missing])
            now = datetime.now(timezone.utc).isoformat()
            for (k, (p, h)), lab in zip(missing, labels):
                self.store.append({"key": k, "stage": "nli_pair", "qid": qid, "backend": self.backend.backend_id,
                                   "revision": self.backend.revision, "input_template": self.template.name,
                                   "input_template_sha256": self.template.sha256, "premise": p, "hypothesis": h,
                                   "label": lab, "created_at": now})
        return {pair: self.store.get(k)["label"] for k, pair in zip(keys, pairs)}
