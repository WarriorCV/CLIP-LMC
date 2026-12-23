"""Encoders, two-sided prototype adaptation and paired losses for CLIP-LMC on Oxford."""

import torch
from torch import nn
from torch.nn import functional as F


def class_means(selected):
    """[K,M,d] -> [K,d]. Encode the selected rows first, average second."""
    return selected.mean(dim=1)


def eq12_compactness(selected):
    """Mean squared Euclidean distance over K*M selected representations."""
    return (selected - class_means(selected)[:, None, :]).square().sum(-1).mean()


def anchor_features(encoder, x, ids):
    """Use global indices even if the current training batch contains no anchor.

    No dropout or BatchNorm statistics update on this biased subset.
    The compactness loss still differentiates through the encoder.
    """
    training = encoder.training
    try:
        encoder.eval()
        return encoder(x[ids.flatten()]).view(*ids.shape, -1)
    finally:
        encoder.train(training)


def regularizer(a, gamma):
    def entropy_term(x):
        return (x * x.clamp_min(1e-12).log()).sum()

    return entropy_term(a.sum(0)) - gamma * entropy_term(a)


class TeLU(nn.Module):
    def forward(self, x):
        # tanh(exp(x)) already saturates above x=4.
        return x * x.clamp(max=4).exp().tanh()


def layers(sizes):
    modules = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        modules.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            modules.append(TeLU())
            if i < len(sizes) - 3:
                modules.append(nn.Dropout(0.2))
    return nn.Sequential(*modules)


def projector(dim, depth):
    blocks = []
    for _ in range(depth):
        blocks.extend([nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU()])
    return nn.Sequential(*blocks, nn.Linear(dim, dim))


def standard(x):
    return (x - x.mean(0)) / (x.std(0, unbiased=False) + 1e-6)


def augment(x):
    u = x * torch.bernoulli(torch.full_like(x, 0.95)) + torch.randn_like(x) * 0.003
    return (u - u.mean()) / (u.std() + 1e-6)


class Cross(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.samples, self.centers = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.vc, self.vz = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, z, c, *, attention=False):
        queries, keys = self.samples(z), self.centers(c)
        attn = (self.q(queries) @ self.k(keys).T / z.size(1) ** 0.5).softmax(1)
        h = F.normalize(z) + F.normalize(attn @ self.vc(keys))
        p = c + F.normalize(attn.T @ self.vz(queries))
        return (h, p, attn) if attention else (h, p)


def instance_loss(a, b):
    # The other representation of the same object is the positive. Exclude self.
    u = F.normalize(torch.cat((a, b)))
    logits = (u @ u.T) / 0.5
    logits.fill_diagonal_(-torch.inf)
    return F.cross_entropy(logits, torch.arange(len(u), device=u.device).roll(len(a)))


def prototype_loss(a, b):
    # Eqs. (9)-(11). Opposite branch, same class is the positive.
    # Columns contain all 2K prototypes including the anchor itself.
    a, b = F.normalize(a), F.normalize(b)
    left, right = torch.cat((a, b)), torch.cat((b, a))
    logits = (left @ right.T) / 0.5
    i = torch.arange(2 * len(a), device=a.device)
    return F.cross_entropy(logits, i)


class PairHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.rep = projector(dim, 1)
        self.cross = nn.ModuleList([Cross(dim), Cross(dim)])
        self.out = nn.Linear(dim, dim)
        self.sample_projector = projector(dim, 2)
        # Kept only for identical initialization and RNG consumption.
        self.proto_projector = projector(dim, 2)

    def transform(self, z, c, side):
        rep = self.rep(F.normalize(standard(z)))
        h, p = self.cross[side](rep, F.normalize(c))
        return rep, h, p


class PairModel(nn.Module):
    def __init__(self, inputs, k, stage, cfg, previous=None):
        super().__init__()
        self.encoders = nn.ModuleList(
            [
                layers((n, *cfg.widths[j], cfg.dim))
                for n, j in zip(inputs, (0, stage - 1))
            ]
        )
        self.centers = nn.Parameter(torch.zeros(2, k, cfg.dim))
        self.head = PairHead(cfg.dim)
        if previous is not None:
            self.head.load_state_dict(previous.head.state_dict())
            old = previous.encoders[0].state_dict()
            first = self.encoders[0]
            first.load_state_dict(
                {
                    key: old[key]
                    for key, v in first.state_dict().items()
                    if v.shape == old[key].shape
                },
                strict=False,
            )
        self.encoders[0].requires_grad_(False)

    def selected(self, views, ids):
        return torch.stack(
            [anchor_features(enc, x, ids) for enc, x in zip(self.encoders, views)]
        )

    @torch.no_grad()
    def calibrate(self, views, ids):
        selected = self.selected(views, ids)
        self.centers.copy_(torch.stack([class_means(x) for x in selected]))
        return self.centers.detach().clone()

    def compactness(self, views, ids):
        # Reproduction choice: unit-length selected features before taking class means.
        anchors = F.normalize(self.selected(views, ids), dim=-1)
        return torch.stack([eq12_compactness(a) for a in anchors]).mean()

    def ablation_losses(self, views, ids, rows, cfg, weight):
        """Normalize the original two-branch R by actual sample count. The P switch controls both prototype losses."""

        head = self.head
        z = [enc(augment(x[rows])) for x, enc in zip(views, self.encoders)]
        attention, samples, protos = [], [], []
        for j, raw in enumerate(z):
            rep = head.rep(F.normalize(standard(raw)))
            h, p, a = head.cross[j](rep, F.normalize(self.centers[j]), attention=True)
            attention.append(regularizer(a, 0.02))
            if "S" in cfg.ablation:
                samples.append(head.sample_projector(head.out(h)))
            protos.append(p)
        raw_reg = torch.stack(attention).mean()
        reg = raw_reg * (1.0 / len(rows))
        if not hasattr(self, "first_regularizer"):
            self.first_regularizer = (len(rows), raw_reg.detach(), reg.detach())
        zero = reg.new_zeros(())
        sample = instance_loss(*samples) if samples else zero
        proto = (
            prototype_loss(protos[0], protos[1])
            if weight
            else zero
        )
        compact = self.compactness(views, ids) if cfg.p2_enabled else zero
        return sample, proto, compact, reg

    @torch.no_grad()
    def readout(self, views):
        self.eval()
        latent, blocks, protos = [], [], []
        for j, (enc, x) in enumerate(zip(self.encoders, views)):
            z = enc(x)
            _, h, p = self.head.transform(z, self.centers[j], j)
            latent.append(standard(z))
            blocks.append(F.normalize(self.head.out(h)))
            protos.append(p)
        features = F.normalize(standard(torch.cat(blocks, dim=1)))
        # The next stage receives the mean of the two standardized latents.
        return features, standard((latent[0] + latent[1]) / 2), torch.stack(protos)
