"""Official PE_PHN architecture extracted verbatim from Cell 3 of 02_pareto_frontier_plots.ipynb.

Architecture integrity:
  - 41,792 trainable parameters for (n_tasks=2, high_dim=64, rank=16)
  - Separate SVD buffers (user_lora_a/b, item_lora_a/b) with random_state=42
  - 3-layer MLP + 2 Zero-Initialized linear heads generating asymmetric (R_u, R_i)
  - Precomputed linear graph propagation (0 sparse.mm during train/inference)
"""

from pathlib import Path
from sklearn.decomposition import TruncatedSVD
import torch
import torch.nn as nn

PE_PHN_DIR = Path(__file__).resolve().parent


class PE_PHN(nn.Module):
    def __init__(
        self,
        n_tasks,
        high_dim,
        pretrained_weights,
        rank,
        dataset: str = "gowalla",
        alpha: float = 1.0,
        emb_path: str = None,
    ):
        super().__init__()
        self.n_tasks = n_tasks
        self.high_dim = high_dim
        self.register_buffer("pretrained_weights", pretrained_weights.detach().clone())
        self.rank = rank
        self.total_param = self.rank * self.rank  # Total parameters in R matrix
        self.scaling = alpha / self.rank
        self.dataset = dataset

        # Loading user and item embedding vectors based on the selected dataset
        if emb_path is not None:
            self.path = str(emb_path)
        elif self.dataset == "gowalla":
            emb_dir = PE_PHN_DIR / "saved_embeddings"
            converged_path = emb_dir / "converged_gcn_param.pt"
            fallback_path = emb_dir / "run_007_lgn-gowalla-3-64_best_20261228_160217.pt"
            self.path = str(converged_path if converged_path.exists() else fallback_path)
        else:
            raise ValueError(f"Unsupported dataset={self.dataset!r} without explicit emb_path.")

        gcn_embedding = torch.load(self.path, map_location="cpu", weights_only=True)
        user_embedding = gcn_embedding["embedding_user"]
        item_embedding = gcn_embedding["embedding_item"]
        self.n_users = user_embedding.shape[0]
        self.m_items = item_embedding.shape[0]

        # Creating A and B matrix in lora-xs using truncated SVD with rank = r
        # Note that users and items have their own A, B and R matrix.
        truncated = TruncatedSVD(n_components=self.rank, random_state=42)
        self.register_buffer(
            "user_lora_a",
            torch.tensor(truncated.fit_transform(user_embedding), dtype=self.pretrained_weights.dtype),
        )
        self.register_buffer(
            "user_lora_b",
            torch.tensor(truncated.components_, dtype=self.pretrained_weights.dtype),
        )
        self.register_buffer(
            "item_lora_a",
            torch.tensor(truncated.fit_transform(item_embedding), dtype=self.pretrained_weights.dtype),
        )
        self.register_buffer(
            "item_lora_b",
            torch.tensor(truncated.components_, dtype=self.pretrained_weights.dtype),
        )

        # Mapping to higher dimension
        self.MLP = nn.Sequential(
            nn.Linear(in_features=self.n_tasks, out_features=self.high_dim),
            nn.ReLU(),
            nn.Linear(in_features=self.high_dim, out_features=self.high_dim),
            nn.ReLU(),
            nn.Linear(in_features=self.high_dim, out_features=self.high_dim),
            nn.ReLU(),
        )

        # Create weight generator for R matrix using Hypernetwork idea, users and items have their own R matrix
        # These two layers and the MLP above are the only trainable parameters for this whole model
        self.weight_generator = nn.ModuleList()
        self.weight_generator.append(nn.Linear(self.high_dim, self.total_param))
        self.weight_generator.append(nn.Linear(self.high_dim, self.total_param))
        for layer in self.weight_generator:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, ray: torch.Tensor):
        if not isinstance(ray, torch.Tensor):
            raise ValueError("Datatype must be tensor")
        if len(ray) != self.n_tasks:
            raise ValueError("Number of tasks and length of preference vector must be the same")
        mapping = self.MLP(ray)
        weights = {}
        weights["w_u"] = self.weight_generator[0](mapping).view(self.rank, self.rank)
        weights["w_i"] = self.weight_generator[1](mapping).view(self.rank, self.rank)
        user = torch.matmul(self.user_lora_a, torch.matmul(weights["w_u"], self.user_lora_b))
        item = torch.matmul(self.item_lora_a, torch.matmul(weights["w_i"], self.item_lora_b))
        new_weights = torch.cat([user, item], dim=0)
        return self.pretrained_weights + (self.scaling * new_weights)

    @staticmethod
    def _propagate(graph: torch.Tensor, x: torch.Tensor, n_layers: int = 3) -> torch.Tensor:
        """Lan truyen tuyen tinh K tang LightGCN: trung binh cong tu tang 0 den tang K."""
        embs = [x]
        cur = x
        for _ in range(n_layers):
            cur = torch.sparse.mm(graph, cur)
            embs.append(cur)
        return torch.mean(torch.stack(embs, dim=1), dim=1)

    @torch.no_grad()
    def precompute_graph(self, graph: torch.Tensor, n_layers: int = 3):
        """Chay sparse.mm DUNG 1 LAN DUY NHAT de tinh truoc E_base, A_u_prop, A_i_prop."""
        device = self.pretrained_weights.device
        dtype = self.pretrained_weights.dtype
        g = graph.to(device)
        zeros_i = torch.zeros(self.m_items, self.rank, dtype=dtype, device=device)
        zeros_u = torch.zeros(self.n_users, self.rank, dtype=dtype, device=device)
        a_u_pad = torch.cat([self.user_lora_a, zeros_i], dim=0)
        a_i_pad = torch.cat([zeros_u, self.item_lora_a], dim=0)
        self.register_buffer("E_base", self._propagate(g, self.pretrained_weights, n_layers))
        self.register_buffer("A_u_prop", self._propagate(g, a_u_pad, n_layers))
        self.register_buffer("A_i_prop", self._propagate(g, a_i_pad, n_layers))

    def predict(self, ray: torch.Tensor, batch_users: torch.Tensor = None):
        """0 lan sparse.mm! Tra ve (users_final, items_final), hoac diem tho [B, M] (khong sigmoid)."""
        if not hasattr(self, "E_base"):
            raise RuntimeError("Hay goi model.precompute_graph(graph) truoc khi goi predict().")
        if not isinstance(ray, torch.Tensor):
            raise ValueError("Datatype must be tensor")
        if len(ray) != self.n_tasks:
            raise ValueError("Number of tasks and length of preference vector must be the same")
        mapping = self.MLP(ray)
        w_u = self.weight_generator[0](mapping).view(self.rank, self.rank)
        w_i = self.weight_generator[1](mapping).view(self.rank, self.rank)
        delta_u = torch.matmul(self.A_u_prop, torch.matmul(w_u, self.user_lora_b))
        delta_i = torch.matmul(self.A_i_prop, torch.matmul(w_i, self.item_lora_b))
        all_emb = self.E_base + self.scaling * (delta_u + delta_i)
        users_final, items_final = torch.split(all_emb, [self.n_users, self.m_items], dim=0)
        if batch_users is not None:
            return torch.matmul(users_final[batch_users], items_final.T)
        return users_final, items_final
