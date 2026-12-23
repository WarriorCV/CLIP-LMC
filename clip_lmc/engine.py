"""Two stages of optimization and the common checkpoint readout."""

import json
import platform
from dataclasses import asdict

import numpy as np
import scipy
import sklearn
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .data import GUIDE, K, MAT, ROWS, anchors, read_view, sha256
from .model import PairModel, layers, standard


def batches(n, batch_size, device):
    order = torch.randperm(n, device=device)
    return order.split(batch_size)


def reconstruct(encoder, x, cfg):
    """Full-table reconstruction without early stopping or label access."""
    if not cfg.mse_steps:
        return []
    decoder = layers((cfg.dim, *reversed(cfg.widths[2]), x.size(1))).to(
        x.device
    )
    opt = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=cfg.lr)
    losses = []
    for _ in range(cfg.mse_steps):
        loss = F.mse_loss(decoder(encoder(x)), x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    history = torch.stack(losses)
    if not torch.isfinite(history).all():
        raise FloatingPointError("Non-finite reconstruction loss")
    return history.tolist()


def train_pair(model, views, ids, cfg, stage, out, initial_path):
    mse = reconstruct(model.encoders[1], views[1], cfg) if stage == 3 else []
    model.train()
    opt = torch.optim.Adam(
        (v for v in model.parameters() if v.requires_grad), lr=cfg.lr
    )
    trace = []
    norms = []
    # The first encoder and calibrated centers stay frozen on Oxford.
    initial = model.calibrate(views, ids)
    model.centers.requires_grad_(False)
    if stage == 2:
        if initial_path is not None:
            state = torch.load(initial_path, map_location=ids.device, weights_only=True)
            for key, value in model.state_dict().items():
                if not torch.equal(value, state[key]):
                    raise ValueError(f"Initial snapshot disagrees with this seed at {key}")
            model.load_state_dict(state, strict=True)
        torch.save(model.state_dict(), out / "initial.pt")

    for epoch in range(cfg.epochs):
        weight = cfg.weight(epoch)
        parts = batches(len(views[0]), cfg.batch_size, ids.device)
        sums = views[0].new_zeros(4)
        for rows in parts:
            sample, proto, compact, reg = model.ablation_losses(
                views, ids, rows, cfg, weight
            )
            loss = sample + weight * proto + cfg.beta * compact + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack((sample, proto, compact, reg)).detach() * len(rows)
        if not torch.isfinite(sums).all():
            raise FloatingPointError(
                f"Non-finite loss at stage {stage}, epoch {epoch + 1}"
            )
        avg = (sums / len(views[0])).tolist()
        norms.append(torch.stack([enc[-1].weight.detach().norm() for enc in model.encoders]))
        trace.append(
            dict(
                epoch=epoch + 1,
                lr=opt.param_groups[0]["lr"],
                updates=len(parts),
                weight=weight,
                train_centers=False,
                sample=avg[0],
                prototype=avg[1],
                compactness=avg[2],
                regularizer=avg[3],
            )
        )
    record = dict(
        view=f"X{stage}",
        inputs=["X1", "X2"] if stage == 2 else ["F12", "X3"],
        mse_steps=len(mse),
        mse=mse,
        calibrations=[0],
        first_R=[float(v) for v in model.first_regularizer],
        positive_proto_epochs=sum(r["weight"] > 0 for r in trace),
        updates=sum(r["updates"] for r in trace),
        trace=trace,
        w_last=torch.stack(norms).tolist(),
    )
    return initial.cpu().numpy(), record


def readout(model, views, seed):
    features, fused, protos = model.readout(views)
    if not all(torch.isfinite(v).all() for v in (features, fused, protos)):
        raise FloatingPointError("Non-finite model output")
    reduced = PCA(n_components=K, random_state=seed).fit_transform(features.cpu().numpy())
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(
            np.concatenate([reduced], axis=1)
        )
    return labels, fused, protos.cpu().numpy()


def run(cfg, out, device, *, weights=None, initial=None):
    """Write predictions and their digest before any scoring code sees them."""
    if weights is not None and initial is not None:
        raise ValueError("Choose either training or checkpoint evaluation")
    out.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    ids = torch.tensor(anchors(), device=device)
    torch.manual_seed(cfg.seed)

    def load(name):
        return standard(torch.as_tensor(read_view(name), device=device))

    previous, fused = None, None
    records, outputs = [], []
    for stage in (2, 3):
        views = (load("X1"), load("X2")) if stage == 2 else (fused, load("X3"))
        model = PairModel([x.size(1) for x in views], K, stage, cfg, previous).to(device)
        previous = None
        file = f"V{stage}.pt"
        if weights is None:
            centers, record = train_pair(model, views, ids, cfg, stage, out, initial)
        else:
            state = torch.load(weights / file, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=True)
            centers = model.centers.detach().cpu().numpy()
            record = dict(view=f"X{stage}", checkpoint_sha256=sha256(weights / file))
        labels, fused, prototypes = readout(model, views, cfg.seed)
        if weights is None:
            torch.save(model.state_dict(), out / file)
        outputs.append(dict(p=labels, initial=centers, calibrated=centers, prototypes=prototypes))
        records.append(record)
        previous = model
        del views
        print(f"V{stage} complete", flush=True)

    path = out / "predictions.npz"
    with path.open("xb") as f:
        arrays = {key: np.stack([a[key] for a in outputs]) for key in outputs[0]}
        np.savez_compressed(f, ids=ids.cpu().numpy(), **arrays)
    meta = dict(
        mode="evaluate" if weights else "train",
        order=["V2", "V3"],
        config=asdict(cfg),
        n=ROWS,
        k=K,
        mat=sha256(MAT),
        anchors=sha256(GUIDE),
        prediction_sha256=sha256(path),
        device=device,
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        stages=records,
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
