"""Loss functions for AMR training."""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def supervised_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    task: str = "classification",
    class_weights: Optional[torch.Tensor] = None,
    reduction: str = "none",
) -> torch.Tensor:
    """Compute the supervised loss.

    Classification: BCEWithLogitsLoss.
    Regression: HuberLoss (delta=1.0).
    """
    if task == "classification":
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        if class_weights is not None and class_weights.numel() >= 2:
            w = torch.where(labels >= 0.5, class_weights[1], class_weights[0])
            loss = loss * w
    else:
        loss = F.huber_loss(logits, labels, reduction="none", delta=1.0)

    if reduction == "mean":
        return loss.mean()
    return loss


def consistency_loss(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Prediction consistency loss for same-label edit pairs.

    MSE between sigmoid outputs.
    """
    return F.mse_loss(torch.sigmoid(logits_a), torch.sigmoid(logits_b))


def ranking_loss(
    logits_higher: torch.Tensor,
    logits_lower: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Margin ranking loss for different-label edit pairs.

    ``loss = max(0, margin - (logits_higher - logits_lower))``
    """
    return F.margin_ranking_loss(
        logits_higher, logits_lower,
        target=torch.ones_like(logits_higher),
        margin=margin,
    )


# ── Structure-aware losses ────────────────────────────────────────────


def graph_laplacian_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Weighted prediction smoothness on a drug similarity graph.

    For each same-isolate drug pair ``(a, b)`` with Tanimoto weight
    ``w``, penalise prediction differences proportional to similarity::

        L = mean( w * (σ(logit_a) − σ(logit_b))² )

    High w (similar drugs) → strong smoothness pressure.
    Low w (dissimilar drugs) → weak pressure.

    This generalises edit_aware consistency_loss from binary MMP pairs
    to ALL drug pairs with continuous structural similarity.
    """
    diff = torch.sigmoid(logits_a) - torch.sigmoid(logits_b)
    return (weights * diff.pow(2)).mean()


def lipschitz_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    structural_distances: torch.Tensor,
    lipschitz_constant: float = 5.0,
) -> torch.Tensor:
    """Penalise violations of Lipschitz constraint in drug structure space.

    For same-isolate MMP pair ``(a, b)``::

        violation = max(0,  |σ(logit_a) − σ(logit_b)| − L · d(a, b) )

    where ``d(a, b) = 1 − Tanimoto(a, b)`` and ``L`` is the Lipschitz
    constant.  Only prediction gaps that exceed ``L · d`` are penalised.

    Default ``L=5.0``: for d=0.1 (very similar), max prediction gap is
    0.5; for d=0.3, max gap is 1.0 (unconstrained for sigmoid outputs).
    """
    pred_diff = (torch.sigmoid(logits_a) - torch.sigmoid(logits_b)).abs()
    max_allowed = lipschitz_constant * structural_distances
    violation = F.relu(pred_diff - max_allowed)
    return violation.pow(2).mean()


def edit_effect_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    labels_a: torch.Tensor,
    labels_b: torch.Tensor,
) -> torch.Tensor:
    """Auxiliary task: predict whether a structural edit changes resistance.

    Instead of only classifying R/S, the model learns to predict the
    *effect* of structural modifications::

        pred_change  = σ( |logit_a − logit_b| )
        true_change  = |label_a − label_b|

    This forces the model to capture structure–activity *relationships*
    rather than memorising individual drug identities.
    """
    # reshape(-1) guards against 0-dim (scalar) tensors produced by
    # single-sample batches — e.g. a GNN forward squeezing a size-1 batch
    # makes ``pred_change`` 0-d while ``true_change`` stays [1], tripping a
    # BCE "target size [1] != input size []" error. Triggered by edit_effect
    # on sources with very few MMP pairs (observed on ncbi).
    pred_change = torch.sigmoid(torch.abs(logits_a - logits_b)).reshape(-1)
    true_change = torch.abs(labels_a - labels_b).reshape(-1).float()
    return F.binary_cross_entropy(pred_change, true_change)


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Compute inverse-frequency class weights for binary labels."""
    labels = np.asarray(labels).ravel()
    n = len(labels)
    n_pos = (labels >= 0.5).sum()
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return torch.ones(2)
    w_neg = n / (2.0 * n_neg)
    w_pos = n / (2.0 * n_pos)
    return torch.tensor([w_neg, w_pos], dtype=torch.float32)


# ── Domain-generalisation losses ──────────────────────────────────────


def irm_penalty(
    logits: torch.Tensor,
    labels: torch.Tensor,
    environment_ids: torch.Tensor,
    min_env_samples: int = 5,
) -> torch.Tensor:
    """IRMv1 gradient penalty (Arjovsky et al., 2019).

    For each environment, compute the gradient of the BCE loss w.r.t. a
    dummy scalar multiplier on the logits.  The penalty is the mean of
    squared gradient norms across environments.
    """
    device = logits.device
    dummy = torch.ones(1, device=device, requires_grad=True)
    scaled = logits * dummy

    penalty = torch.tensor(0.0, device=device)
    n_envs = 0
    for env in environment_ids.unique():
        mask = environment_ids == env
        if mask.sum() < min_env_samples:
            continue
        env_loss = F.binary_cross_entropy_with_logits(
            scaled[mask], labels[mask], reduction="mean",
        )
        grad = torch.autograd.grad(env_loss, dummy, create_graph=True)[0]
        penalty = penalty + grad.pow(2).sum()
        n_envs += 1

    return penalty / max(n_envs, 1)


def vrex_penalty(
    per_sample_loss: torch.Tensor,
    environment_ids: torch.Tensor,
    min_env_samples: int = 5,
) -> torch.Tensor:
    """Variance Risk Extrapolation penalty (Krueger et al., 2021).

    Returns the variance of per-environment mean losses.
    """
    env_losses = []
    for env in environment_ids.unique():
        mask = environment_ids == env
        if mask.sum() < min_env_samples:
            continue
        env_losses.append(per_sample_loss[mask].mean())

    if len(env_losses) < 2:
        return torch.tensor(0.0, device=per_sample_loss.device)
    return torch.stack(env_losses).var()


def coral_penalty(
    features: torch.Tensor,
    environment_ids: torch.Tensor,
    min_env_samples: int = 5,
) -> torch.Tensor:
    """CORAL: Correlation Alignment (Sun & Saenko, 2016).

    Aligns covariance matrices of the fused representation across
    scaffold environments.
    """
    device = features.device
    d = features.shape[1]

    covs = []
    for env in environment_ids.unique():
        mask = environment_ids == env
        if mask.sum() < min_env_samples:
            continue
        f_env = features[mask]
        f_env = f_env - f_env.mean(0, keepdim=True)
        cov = (f_env.T @ f_env) / max(f_env.shape[0] - 1, 1)
        covs.append(cov)

    if len(covs) < 2:
        return torch.tensor(0.0, device=device)

    penalty = torch.tensor(0.0, device=device)
    n_pairs = 0
    for i in range(len(covs)):
        for j in range(i + 1, len(covs)):
            diff = covs[i] - covs[j]
            penalty = penalty + (diff * diff).sum()
            n_pairs += 1

    return penalty / (4.0 * d * d * max(n_pairs, 1))


# ── Hard-example / regularisation losses ──────────────────────────────


def focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Focal loss (Lin et al., 2017), per-sample.

    Down-weights easy examples, focuses on hard ones.
    """
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    p_t = p * labels + (1 - p) * (1 - labels)
    alpha_t = alpha * labels + (1 - alpha) * (1 - labels)
    return alpha_t * ((1 - p_t) ** gamma) * ce


def spectral_decoupling_penalty(logits: torch.Tensor) -> torch.Tensor:
    """Spectral Decoupling: L2 penalty on logit magnitudes (Pezeshki et al., 2021)."""
    return logits.pow(2).mean()


# ── Embedding-level losses ────────────────────────────────────────────


def drug_mixup_loss(
    model,
    bact: torch.Tensor,
    drug_a,
    drug_b,
    labels_a: torch.Tensor,
    labels_b: torch.Tensor,
    alpha: float = 0.4,
) -> torch.Tensor:
    """Drug Mixup: interpolate drug embeddings and mixed labels.

    Samples lambda from Beta(alpha, alpha), mixes drug embeddings from
    two different drugs, and mixes their labels accordingly.
    """
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    enc_a = model.encode(bact, drug_a)
    enc_b = model.encode(bact, drug_b)

    drug_mixed = lam * enc_a["drug_enc"] + (1 - lam) * enc_b["drug_enc"]
    label_mixed = lam * labels_a + (1 - lam) * labels_b

    # Re-fuse with mixed drug embedding
    bact_enc = enc_a["bact_enc"]
    parts = []
    if model.method == "concat" or model.method == "concat_product":
        if bact_enc is not None:
            parts.append(bact_enc)
        parts.append(drug_mixed)
        if model.method == "concat_product" and bact_enc is not None:
            min_d = min(bact_enc.shape[1], drug_mixed.shape[1])
            parts.append(bact_enc[:, :min_d] * drug_mixed[:, :min_d])
    elif model.method == "product":
        parts.append(bact_enc * drug_mixed)

    fused = torch.cat(parts, dim=1)
    logit = model.prediction_head(fused).squeeze(-1)

    return F.binary_cross_entropy_with_logits(logit, label_mixed, reduction="mean")


def contrastive_drug_loss(
    drug_enc_a: torch.Tensor,
    drug_enc_b: torch.Tensor,
    same_label: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Contrastive loss on drug embeddings.

    Same-label pairs: minimise distance.
    Different-label pairs: push apart up to margin.
    """
    dist = F.pairwise_distance(drug_enc_a, drug_enc_b)
    same = same_label.float()
    loss = same * dist.pow(2) + (1 - same) * F.relu(margin - dist).pow(2)
    return loss.mean()
