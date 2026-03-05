from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def compute_hour_bin(t_index: torch.Tensor, period: int = 1440) -> torch.Tensor:
    """
    Approximate hour bucket from integer time index.

    hour = round((t_index % period) / (period/24)) mod 24

    t_index: (B,)
    returns: (B,) long in [0,23]
    """
    if period <= 0:
        return torch.zeros_like(t_index, dtype=torch.long)

    period_f = float(period)
    hour_f = torch.round((t_index.float() % period_f) / max(period_f / 24.0, 1.0))
    hour = hour_f.long() % 24
    return hour


@dataclass
class MemoryBank:
    """
    Frozen retrieval database built from source training data.

    keys:      (N, 128)
    values:    (N, 10, 250)
    time_bins: (N,) optional hour bins
    sample_ids:(N,) optional unique ids for self-exclusion
    """

    keys: torch.Tensor
    values: torch.Tensor
    time_bins: Optional[torch.Tensor] = None
    sample_ids: Optional[torch.Tensor] = None

    def __post_init__(self):
        self.keys = self.keys.float().contiguous()
        self.values = self.values.float().contiguous()
        self.norm_keys = F.normalize(self.keys, dim=-1)

        if self.time_bins is not None:
            self.time_bins = self.time_bins.long().contiguous()
        if self.sample_ids is not None:
            self.sample_ids = self.sample_ids.long().contiguous()

    def to(self, device: torch.device) -> "MemoryBank":
        self.keys = self.keys.to(device)
        self.values = self.values.to(device)
        self.norm_keys = self.norm_keys.to(device)
        if self.time_bins is not None:
            self.time_bins = self.time_bins.to(device)
        if self.sample_ids is not None:
            self.sample_ids = self.sample_ids.to(device)
        return self

    def save(self, path: str) -> None:
        payload = {
            "keys": self.keys.cpu(),
            "values": self.values.cpu(),
            "time_bins": None if self.time_bins is None else self.time_bins.cpu(),
            "sample_ids": None if self.sample_ids is None else self.sample_ids.cpu(),
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, map_location: Optional[torch.device] = None) -> "MemoryBank":
        obj = torch.load(path, map_location=map_location)
        return cls(
            keys=obj["keys"],
            values=obj["values"],
            time_bins=obj.get("time_bins", None),
            sample_ids=obj.get("sample_ids", None),
        )

    @torch.no_grad()
    def retrieve(
        self,
        query_keys: torch.Tensor,
        top_k: int = 5,
        alpha: float = 10.0,
        query_time_bins: Optional[torch.Tensor] = None,
        time_filter: bool = False,
        exclude_sample_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Cosine retrieval + top-K weighted aggregation.

        query_keys: (B, 128)
        Returns:
          prior: (B, 10, 250)
          topk_idx: (B, K)
          topk_sim: (B, K)
        """
        bsz = query_keys.size(0)
        n_mem = self.keys.size(0)
        k = min(top_k, n_mem)

        q = F.normalize(query_keys.float(), dim=-1)  # (B, 128)
        sims_raw = q @ self.norm_keys.t()            # (B, N)
        sims = sims_raw.clone()

        if time_filter:
            if self.time_bins is None or query_time_bins is None:
                raise ValueError("time_filter=True requires both memory and query time_bins")

            # Keep only entries with same hour bin.
            same_bin = query_time_bins.view(-1, 1) == self.time_bins.view(1, -1)  # (B, N)
            sims = sims.masked_fill(~same_bin, -1e9)

            # If a row is fully masked, fall back to raw similarity for that row.
            valid_any = same_bin.any(dim=1)
            if (~valid_any).any():
                sims[~valid_any] = sims_raw[~valid_any]

        if exclude_sample_ids is not None and self.sample_ids is not None:
            # Exclude same sample during source training retrieval.
            for i in range(bsz):
                mask_same = self.sample_ids == exclude_sample_ids[i]
                sims[i, mask_same] = -1e9

        topk_sim, topk_idx = torch.topk(sims, k=k, dim=1)  # (B,K), (B,K)

        # Weighted average prior: softmax(alpha * sim)
        w = torch.softmax(alpha * topk_sim, dim=1)  # (B, K)

        # Gather values -> (B, K, 10, 250)
        gathered = self.values[topk_idx]

        prior = (w.view(bsz, k, 1, 1) * gathered).sum(dim=1)  # (B, 10, 250)
        return prior, topk_idx, topk_sim


@torch.no_grad()
def build_memory_bank(
    align_encoder,
    source_loader: DataLoader,
    device: torch.device,
    period: int = 1440,
) -> MemoryBank:
    """
    Stage B: build frozen memory bank from source data only.
    Stores (z_k, y_fut_k, time_bin_k, sample_id_k).
    """
    align_encoder.eval()

    keys_all = []
    vals_all = []
    bins_all = []
    ids_all = []

    for batch in source_loader:
        x_his, y_fut, _loc_id, t_index, sample_id = batch
        x_his = x_his.to(device)  # (B, 50, 250)
        y_fut = y_fut.to(device)  # (B, 10, 250)

        out = align_encoder(x_his)
        z = out["z"]  # (B, 128)

        keys_all.append(z.detach().cpu())
        vals_all.append(y_fut.detach().cpu())
        bins_all.append(compute_hour_bin(t_index, period=period).cpu())
        ids_all.append(sample_id.cpu())

    keys = torch.cat(keys_all, dim=0)
    vals = torch.cat(vals_all, dim=0)
    bins = torch.cat(bins_all, dim=0)
    ids_ = torch.cat(ids_all, dim=0)

    return MemoryBank(keys=keys, values=vals, time_bins=bins, sample_ids=ids_)
