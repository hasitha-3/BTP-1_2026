"""
model.py
========
Quotient-Space Transformer (QST) for the Panda-only, 7-DOF, 8-class dataset.

What changed from the earlier 4-DOF/5-class version
-----------------------------------------------------
- DOF: 4 -> 7. State vector is now [start(7), goal(7)] = 14-D.
- No "DOF level" input dimension. In the earlier project, each dataset row
  was a single (sub-config, DOF-level) query and the model needed a DOF
  indicator to know which quotient level it was being asked about. In this
  dataset, each row is a COMPLETE (start, goal, obstacles) scenario already
  resolved across all 7 levels during generation, and the label IS the
  first failing level (or 0). So the model takes the FULL 7-DOF start/goal
  and predicts the whole outcome in one shot -- no DOF indicator needed.
- Classes: 5 -> 8 (label 0 = feasible through all 7 levels, k = first
  failure at DOF k, k in 1..7).
- Obstacle token: 4-D [x,y,z,radius] -> 3-D [x,y,z]. Radius and height are
  constant across the ENTIRE dataset here (0.10 m / 0.45 m, confirmed by
  metadata.obstacles.same_radius_for_all / same_height_for_all), so they
  carry zero discriminative signal -- including them would just add a
  constant input dimension with no gradient information. Max obstacles
  raised 10 -> 20 to match the new count_range [8, 20].
- Model capacity raised (d_model 64->128, layers 2->3, heads 4->8) because
  the task is harder (more DOF, more classes, more obstacles) while the
  dataset is much smaller (15,842 vs. 100,000 samples before) and far more
  imbalanced (rarest class has 227 samples vs. 582 before) -- see
  training.py for the regularization choices (dropout, weight decay, early
  stopping) made to offset the overfitting risk this capacity increase
  introduces on a smaller dataset.
"""

import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

DOF = 7
NUM_CLASSES = 8                 # labels 0-7
MAX_OBSTACLES = 20              # dataset count_range is [8, 20]
OBSTACLE_DIM = 3                # [x, y, z] -- radius/height are dataset-wide constants


class QuotientSpaceDataset(Dataset):
    """
    Loads dataset.json and returns model-ready tensors.

    State vector  : [start(7), goal(7)] = 14-D
    Obstacle token: [x, y, z]           = 3-D per obstacle, zero-padded
    Padding mask  : True = padded token (ignored by the Transformer)
    Target        : label in {0, ..., 7}

    Pass split="train" / "validation" / "test" to load only that split
    (these are the exact strings combine_checkpoints.py writes into each
    sample's "split" field -- note "validation", not "val").
    """

    def __init__(self, json_file, split=None, max_obstacles=MAX_OBSTACLES):
        with open(json_file) as f:
            payload = json.load(f)
        samples = payload["samples"]
        if split is not None:
            samples = [s for s in samples if s.get("split") == split]
        if not samples:
            raise ValueError(
                f"No samples found for split={split!r} in {json_file}. "
                f"Check the split field values actually present in the file."
            )
        self.data = samples
        self.max_obstacles = max_obstacles

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        start = np.asarray(item["start_config"], dtype=np.float32)
        goal = np.asarray(item["goal_config"], dtype=np.float32)
        state = np.concatenate([start, goal])  # 14-D

        obs_t = torch.zeros((self.max_obstacles, OBSTACLE_DIM), dtype=torch.float32)
        obs = item["obstacles"]
        n = min(len(obs), self.max_obstacles)
        for i in range(n):
            o = obs[i]
            obs_t[i] = torch.tensor([o["x"], o["y"], o["z"]], dtype=torch.float32)

        mask = torch.ones(self.max_obstacles, dtype=torch.bool)
        if n > 0:
            mask[:n] = False
        else:
            mask[0] = False  # guard against an all-padded, zero-length attention input

        target = torch.tensor(int(item["label"]), dtype=torch.long)

        return {
            "state": torch.tensor(state, dtype=torch.float32),
            "obstacles": obs_t,
            "padding_mask": mask,
            "target": target,
        }


class QuotientTransformer(nn.Module):
    """
    Quotient-Space Transformer for 7-DOF Panda feasibility prediction.

    Inputs:
      state        (B, 14)             : [start(7), goal(7)]
      obstacles    (B, max_obs, 3)     : [x, y, z] per obstacle
      padding_mask (B, max_obs)        : True = padded / ignore

    Output:
      logits (B, 8) : class scores for labels 0-7

    Architecture:
      A. Obstacle encoder : Linear(3->d) + TransformerEncoder + masked mean-pool
      B. State encoder    : MLP(14->64->d)
      C. Classifier       : MLP(2d->128->8)
    """

    def __init__(self, d_model=128, n_heads=8, num_layers=3, dropout=0.3):
        super().__init__()

        self.obs_embedding = nn.Linear(OBSTACLE_DIM, d_model)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                batch_first=True,
                dropout=dropout,
            ),
            num_layers=num_layers,
        )

        self.state_encoder = nn.Sequential(
            nn.Linear(2 * DOF, 64),
            nn.ReLU(),
            nn.Linear(64, d_model),
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, state, obstacles, padding_mask):
        obs_emb = self.obs_embedding(obstacles)
        tf_out = self.transformer(obs_emb, src_key_padding_mask=padding_mask)

        valid = (~padding_mask).unsqueeze(-1).float()
        env_context = (tf_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        state_feat = self.state_encoder(state)
        logits = self.classifier(torch.cat([env_context, state_feat], dim=1))
        return logits
