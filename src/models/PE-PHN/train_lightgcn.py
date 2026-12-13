"""Standalone, modular LightGCN data loader, model, and trainer for PE-PHN."""

import argparse
import ast
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn, optim


PE_PHN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(PE_PHN_DIR, "..", "..", ".."))
DEFAULT_DATA_ROOT = os.path.join(REPO_ROOT, "data", "raw", "LightGCN")
DEFAULT_SAVE_DIR = os.path.join(PE_PHN_DIR, "checkpoints")
DEFAULT_LOG_DIR = os.path.join(PE_PHN_DIR, "runs")
DEFAULT_PLOT_DIR = os.path.join(PE_PHN_DIR, "plots")
DEFAULT_EMBEDDING_DIR = os.path.join(PE_PHN_DIR, "saved_embeddings")


class LightGCNDataLoader:
    """Load implicit user-item graphs, sample BPR triples, and plot data/metric charts."""

    def __init__(self, data_path, dataset_name=None, device=None, a_split=False, a_n_fold=100):
        self.path = data_path
        self.dataset_name = dataset_name or os.path.basename(os.path.normpath(data_path))
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.split = bool(a_split)
        self.folds = a_n_fold
        self.Graph = None

        self.n_user = 0
        self.m_item = 0

        print(f"loading [{self.path}]")
        train_file = os.path.join(self.path, "train.txt")
        test_file = os.path.join(self.path, "test.txt")

        self.trainUniqueUsers, self.trainUser, self.trainItem, self.traindataSize = (
            self._read_interactions_file(train_file)
        )
        self.testUniqueUsers, self.testUser, self.testItem, self.testDataSize = (
            self._read_interactions_file(test_file)
        )

        self.n_user += 1
        self.m_item += 1

        print(f"{self.trainDataSize} interactions for training")
        print(f"{self.testDataSize} interactions for testing")
        sparsity = (self.trainDataSize + self.testDataSize) / self.n_users / self.m_items
        print(f"{self.dataset_name} Sparsity : {sparsity}")

        self.UserItemNet = sp.csr_matrix(
            (np.ones(len(self.trainUser)), (self.trainUser, self.trainItem)),
            shape=(self.n_user, self.m_item),
        )
        self.users_D = np.array(self.UserItemNet.sum(axis=1)).squeeze()
        self.users_D[self.users_D == 0.0] = 1.0
        self.items_D = np.array(self.UserItemNet.sum(axis=0)).squeeze()
        self.items_D[self.items_D == 0.0] = 1.0

        self._allPos = self.get_user_pos_items(list(range(self.n_user)))
        self.__testDict = self._build_test()
        print(f"{self.dataset_name} is ready to go")

    def _read_interactions_file(self, file_path):
        """Parse space-separated `user_id item_1 item_2 ...` lines safely."""
        unique_users, users, items_all = [], [], []
        data_size = 0
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                uid = int(parts[0])
                self.n_user = max(self.n_user, uid)
                if len(parts) > 1:
                    items = [int(i) for i in parts[1:]]
                    unique_users.append(uid)
                    users.extend([uid] * len(items))
                    items_all.extend(items)
                    self.m_item = max(self.m_item, max(items))
                    data_size += len(items)
        return np.array(unique_users), np.array(users), np.array(items_all), data_size

    @property
    def n_users(self):
        return self.n_user

    @property
    def m_items(self):
        return self.m_item

    @property
    def trainDataSize(self):
        return self.traindataSize

    @property
    def testDict(self):
        return self.__testDict

    @property
    def allPos(self):
        return self._allPos

    def _build_test(self):
        """Build `{user_id: [item_ids]}` dictionary for evaluation."""
        test_data = {}
        for user, item in zip(self.testUser, self.testItem):
            test_data.setdefault(int(user), []).append(int(item))
        return test_data

    def _convert_sp_mat_to_sp_tensor(self, mat):
        """Convert a SciPy sparse matrix into a PyTorch float32 COO sparse tensor."""
        coo = mat.tocoo().astype(np.float32)
        row = torch.from_numpy(coo.row.astype(np.int64))
        col = torch.from_numpy(coo.col.astype(np.int64))
        index = torch.stack([row, col])
        data = torch.from_numpy(coo.data)
        return torch.sparse_coo_tensor(index, data, torch.Size(coo.shape), dtype=torch.float32)

    def _split_a_hat(self, norm_adj):
        """Split a large normalized adjacency matrix into row folds on target device."""
        a_fold = []
        total_nodes = self.n_users + self.m_items
        fold_len = total_nodes // self.folds
        for i_fold in range(self.folds):
            start = i_fold * fold_len
            end = total_nodes if i_fold == self.folds - 1 else (i_fold + 1) * fold_len
            fold_tensor = self._convert_sp_mat_to_sp_tensor(norm_adj[start:end]).coalesce().to(self.device)
            a_fold.append(fold_tensor)
        return a_fold

    def get_sparse_graph(self):
        """Load cached normalized bipartite graph or construct D^{-1/2} A D^{-1/2} sparsely."""
        print("loading adjacency matrix")
        if self.Graph is None:
            cache_path = os.path.join(self.path, "s_pre_adj_mat.npz")
            try:
                norm_adj = sp.load_npz(cache_path)
                print("successfully loaded...")
            except FileNotFoundError:
                print("generating adjacency matrix")
                start_t = time.time()
                r_csr = self.UserItemNet.tocsr().astype(np.float32)
                zero_u = sp.csr_matrix((self.n_users, self.n_users), dtype=np.float32)
                zero_i = sp.csr_matrix((self.m_items, self.m_items), dtype=np.float32)
                adj_mat = sp.bmat([[zero_u, r_csr], [r_csr.T, zero_i]], format="csr", dtype=np.float32)

                rowsum = np.array(adj_mat.sum(axis=1)).flatten()
                d_inv = np.zeros_like(rowsum, dtype=np.float32)
                nonzero = rowsum > 0
                d_inv[nonzero] = np.power(rowsum[nonzero], -0.5)
                d_mat = sp.diags(d_inv)

                norm_adj = d_mat.dot(adj_mat).dot(d_mat).tocsr()
                print(f"costing {time.time() - start_t:.3f}s, saved norm_mat...")
                sp.save_npz(cache_path, norm_adj)

            if self.split:
                self.Graph = self._split_a_hat(norm_adj)
                print("done split matrix")
            else:
                self.Graph = self._convert_sp_mat_to_sp_tensor(norm_adj).coalesce().to(self.device)
                print("don't split the matrix")
        return self.Graph

    # Alias for compatibility with backbone LightGCN callers.
    getSparseGraph = get_sparse_graph

    def get_user_pos_items(self, users):
        """Return list of positive item ID arrays for each requested user."""
        return [self.UserItemNet[user].nonzero()[1] for user in users]

    def sample_bpr_triples(self):
        """Uniformly sample `[user, pos_item, neg_item]` triples using vectorized NumPy/CSR ops."""
        user_num = self.trainDataSize
        users = np.random.randint(0, self.n_users, size=user_num, dtype=np.int64)

        indptr = self.UserItemNet.indptr
        indices = self.UserItemNet.indices
        deg = indptr[users + 1] - indptr[users]

        valid = deg > 0
        if not np.all(valid):
            users = users[valid]
            deg = deg[valid]

        pos_offsets = np.minimum((np.random.random(len(users)) * deg).astype(np.int64), deg - 1)
        pos_items = indices[indptr[users] + pos_offsets]

        neg_items = np.random.randint(0, self.m_items, size=len(users), dtype=np.int64)
        collisions = np.asarray(self.UserItemNet[users, neg_items]).ravel() != 0
        while np.any(collisions):
            bad_idx = np.flatnonzero(collisions)
            new_neg = np.random.randint(0, self.m_items, size=len(bad_idx), dtype=np.int64)
            neg_items[bad_idx] = new_neg
            collisions[bad_idx] = np.asarray(self.UserItemNet[users[bad_idx], new_neg]).ravel() != 0

        return np.column_stack((users, pos_items, neg_items))

    @staticmethod
    def _import_pyplot(show=False):
        """Lazily import matplotlib.pyplot with Agg backend when non-interactive."""
        import matplotlib

        if not show and "matplotlib.pyplot" not in sys.modules:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt

    def plot_dataset_distribution(self, plot_dir=DEFAULT_PLOT_DIR, show=False):
        """Plot user and item interaction degree distributions and save to PNG."""
        plt = self._import_pyplot(show=show)
        os.makedirs(plot_dir, exist_ok=True)

        user_deg = np.asarray(self.UserItemNet.sum(axis=1)).ravel()
        item_deg = np.asarray(self.UserItemNet.sum(axis=0)).ravel()
        sparsity = (self.trainDataSize + self.testDataSize) / self.n_users / self.m_items

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
        for ax, deg, label, color in [
            (axes[0], user_deg, "User", "#1f77b4"),
            (axes[1], item_deg, "Item", "#ff7f0e"),
        ]:
            ax.hist(
                deg,
                bins=50,
                log=True,
                color=color,
                alpha=0.85,
                edgecolor="white",
                label=f"mean={deg.mean():.1f}, median={np.median(deg):.1f}",
            )
            ax.set_title(f"{label} Interaction Degree")
            ax.set_xlabel("# Interactions")
            ax.set_ylabel("Count (log scale)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        fig.suptitle(
            f"Dataset Distribution — {self.dataset_name} "
            f"(users={self.n_users:,}, items={self.m_items:,}, "
            f"train={self.trainDataSize:,}, sparsity={sparsity:.5f})",
            fontsize=11,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        out_path = os.path.join(plot_dir, f"lightgcn_data_{self.dataset_name}.png")
        fig.savefig(out_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig)
        print(f"[{self.dataset_name}] Saved dataset distribution plot -> {out_path}")
        return out_path

    @staticmethod
    def _lookup_series(metric_dict, k):
        """Retrieve a metric curve by int or str K key."""
        if not isinstance(metric_dict, dict):
            return []
        return metric_dict.get(k, metric_dict.get(str(k), []))

    @staticmethod
    def plot_training_metrics(histories, plot_dir=DEFAULT_PLOT_DIR, show=False):
        """Plot BPR training loss and Top-K ranking metrics across one or more datasets."""
        if not histories:
            print("No training histories provided; skipping metric visualization.")
            return []

        plt = LightGCNDataLoader._import_pyplot(show=show)
        os.makedirs(plot_dir, exist_ok=True)
        saved_paths = []

        for history in histories:
            dataset_name = history.get("dataset", "dataset")
            ds_topks = history.get("topks", [])
            n_users = history.get("n_users", 0)
            m_items = history.get("m_items", 0)

            train_epochs = history.get("train_epochs", [])
            bpr_loss = history.get("bpr_loss", [])
            eval_epochs = history.get("eval_epochs", [])
            recall_dict = history.get("recall", {})
            precision_dict = history.get("precision", {})
            ndcg_dict = history.get("ndcg", {})
            f1_dict = history.get("f1", {})

            fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)

            # Panel (0, 0): BPR Training Loss
            ax_loss = axes[0, 0]
            if train_epochs and bpr_loss and not np.all(np.isnan(np.asarray(bpr_loss, dtype=float))):
                loss_marker = "o" if len(train_epochs) <= 30 else None
                ax_loss.plot(
                    train_epochs,
                    bpr_loss,
                    marker=loss_marker,
                    markersize=4,
                    linewidth=1.8,
                    color="#1f77b4",
                    label=f"BPR Loss (min={np.nanmin(bpr_loss):.4f})",
                )
                ax_loss.legend(fontsize=8)
            else:
                ax_loss.text(
                    0.5,
                    0.5,
                    "No training loss data",
                    transform=ax_loss.transAxes,
                    ha="center",
                    va="center",
                    color="gray",
                )
            ax_loss.set_title("BPR Training Loss")
            ax_loss.set_xlabel("Epoch")
            ax_loss.set_ylabel("Loss")
            ax_loss.grid(True, alpha=0.3)

            # Panels (0, 1) and (1, 0): Recall@K and Precision@K
            eval_marker = "o" if len(eval_epochs) <= 30 else None
            for ax, metric_dict, metric_label, title, ylabel in [
                (axes[0, 1], recall_dict, "Recall", "Recall@K", "Recall"),
                (axes[1, 0], precision_dict, "Precision", "Precision@K", "Precision"),
            ]:
                plotted = False
                if eval_epochs:
                    for k in ds_topks:
                        vals = LightGCNDataLoader._lookup_series(metric_dict, k)
                        if vals:
                            ax.plot(
                                eval_epochs,
                                vals,
                                marker=eval_marker,
                                markersize=4,
                                linewidth=1.8,
                                label=f"{metric_label}@{k} (best={max(vals):.4f})",
                            )
                            plotted = True
                if plotted:
                    ax.legend(fontsize=8)
                else:
                    ax.text(
                        0.5,
                        0.5,
                        "No evaluation data",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        color="gray",
                    )
                ax.set_title(title)
                ax.set_xlabel("Epoch")
                ax.set_ylabel(ylabel)
                ax.grid(True, alpha=0.3)

            # Panel (1, 1): NDCG@K & F1@K
            ax_nf = axes[1, 1]
            plotted_nf = False
            if eval_epochs:
                for k in ds_topks:
                    ndcg_vals = LightGCNDataLoader._lookup_series(ndcg_dict, k)
                    f1_vals = LightGCNDataLoader._lookup_series(f1_dict, k)
                    color = None
                    if ndcg_vals:
                        line = ax_nf.plot(
                            eval_epochs,
                            ndcg_vals,
                            linestyle="-",
                            marker=eval_marker,
                            markersize=4,
                            linewidth=1.8,
                            label=f"NDCG@{k} (best={max(ndcg_vals):.4f})",
                        )
                        color = line[0].get_color()
                        plotted_nf = True
                    if f1_vals:
                        ax_nf.plot(
                            eval_epochs,
                            f1_vals,
                            linestyle="--",
                            marker=eval_marker,
                            markersize=4,
                            linewidth=1.6,
                            color=color,
                            label=f"F1@{k} (best={max(f1_vals):.4f})",
                        )
                        plotted_nf = True
            if plotted_nf:
                ax_nf.legend(fontsize=8)
            else:
                ax_nf.text(
                    0.5,
                    0.5,
                    "No evaluation data",
                    transform=ax_nf.transAxes,
                    ha="center",
                    va="center",
                    color="gray",
                )
            ax_nf.set_title("NDCG@K & F1@K")
            ax_nf.set_xlabel("Epoch")
            ax_nf.set_ylabel("Score")
            ax_nf.grid(True, alpha=0.3)

            if n_users > 0 and m_items > 0:
                fig.suptitle(
                    f"LightGCN Training Metrics — {dataset_name} (users={n_users:,}, items={m_items:,})",
                    fontsize=13,
                    fontweight="bold",
                )
            else:
                fig.suptitle(f"LightGCN Training Metrics — {dataset_name}", fontsize=13, fontweight="bold")

            fig.tight_layout(rect=[0, 0, 1, 0.95])
            out_path = os.path.join(plot_dir, f"lightgcn_metrics_{dataset_name}.png")
            fig.savefig(out_path, dpi=150)
            saved_paths.append(out_path)
            if not show:
                plt.close(fig)

        # Multi-dataset comparison bar chart at primary K
        primary_topks = histories[0].get("topks", [])
        if len(histories) > 1 and primary_topks:
            primary_k = primary_topks[0]
            metric_specs = [
                ("recall", "Recall"),
                ("precision", "Precision"),
                ("ndcg", "NDCG"),
                ("f1", "F1"),
            ]
            x = np.arange(len(metric_specs))
            n_ds = len(histories)
            width = min(0.35, 0.72 / n_ds)

            fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
            max_val = 0.0
            for ds_idx, history in enumerate(histories):
                dataset_name = history.get("dataset", f"dataset_{ds_idx}")
                scores = []
                for key, _ in metric_specs:
                    vals = LightGCNDataLoader._lookup_series(history.get(key, {}), primary_k)
                    scores.append(float(max(vals)) if vals else 0.0)

                max_val = max(max_val, max(scores, default=0.0))
                offset = (ds_idx - (n_ds - 1) / 2.0) * width
                bars = ax.bar(x + offset, scores, width=width, label=dataset_name)
                for bar, val in zip(bars, scores):
                    ax.annotate(
                        f"{val:.4f}",
                        xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )

            ax.set_xticks(x)
            ax.set_xticklabels([f"{label}@{primary_k}" for _, label in metric_specs])
            ax.set_ylabel("Best Score")
            ax.set_title(f"LightGCN Best Ranking Metrics Comparison (@{primary_k})")
            if max_val > 0:
                ax.set_ylim(0.0, max_val * 1.18)
            ax.grid(axis="y", alpha=0.3)
            ax.legend()
            fig.tight_layout()

            comp_path = os.path.join(plot_dir, "lightgcn_comparison.png")
            fig.savefig(comp_path, dpi=150)
            saved_paths.append(comp_path)
            if not show:
                plt.close(fig)

        print("Saved metric plots:")
        for path in saved_paths:
            print(f"  - {path}")

        if show and saved_paths:
            plt.show()
            plt.close("all")

        return saved_paths


class LightGCN(nn.Module):
    """LightGCN graph convolutional recommender (extracted from backbones/LightGCN/model.py)."""

    def __init__(
        self,
        dataset,
        latent_dim=64,
        n_layers=3,
        dropout=False,
        keep_prob=0.6,
        a_split=False,
        pretrain=False,
        user_emb=None,
        item_emb=None,
    ):
        super().__init__()
        self.dataset = dataset
        self.num_users = dataset.n_users
        self.num_items = dataset.m_items
        self.latent_dim = latent_dim
        self.n_layers = n_layers
        self.dropout = bool(dropout)
        self.keep_prob = keep_prob
        self.A_split = bool(a_split)

        self.embedding_user = nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.latent_dim)
        self.embedding_item = nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)

        if not pretrain:
            nn.init.normal_(self.embedding_user.weight, std=0.1)
            nn.init.normal_(self.embedding_item.weight, std=0.1)
            print("use NORMAL distribution initilizer")
        else:
            if user_emb is None or item_emb is None:
                raise ValueError("user_emb and item_emb must be provided when pretrain=True.")
            u_tensor = user_emb if isinstance(user_emb, torch.Tensor) else torch.from_numpy(user_emb)
            i_tensor = item_emb if isinstance(item_emb, torch.Tensor) else torch.from_numpy(item_emb)
            self.embedding_user.weight.data.copy_(u_tensor)
            self.embedding_item.weight.data.copy_(i_tensor)
            print("use pretrained data")

        self.f = nn.Sigmoid()
        self.Graph = self.dataset.get_sparse_graph()
        print(f"lgn is already to go(dropout:{int(self.dropout)})")

    def _dropout_x(self, x, keep_prob):
        """Apply random edge dropout on a coalesced sparse adjacency tensor."""
        size = x.size()
        index = x.indices().t()
        values = x.values()
        random_index = torch.rand(len(values), device=x.device) + keep_prob
        random_index = random_index.int().bool()
        index = index[random_index]
        values = values[random_index] / keep_prob
        return torch.sparse_coo_tensor(index.t(), values, size, dtype=values.dtype, device=x.device)

    def _dropout(self, keep_prob):
        """Drop edges from either split or unified normalized graph."""
        if self.A_split:
            return [self._dropout_x(g, keep_prob) for g in self.Graph]
        return self._dropout_x(self.Graph, keep_prob)

    def computer(self, delta_emb=None):
        """Propagate layer-0 embeddings (optionally shifted by delta_emb) across K graph layers."""
        users_emb = self.embedding_user.weight
        items_emb = self.embedding_item.weight
        all_emb = torch.cat([users_emb, items_emb])
        if delta_emb is not None:
            all_emb = all_emb + delta_emb

        embs = [all_emb]
        if self.dropout and self.training:
            g_droped = self._dropout(self.keep_prob)
        else:
            g_droped = self.Graph

        for _ in range(self.n_layers):
            if self.A_split:
                temp_emb = [torch.sparse.mm(g_fold, all_emb) for g_fold in g_droped]
                all_emb = torch.cat(temp_emb, dim=0)
            else:
                all_emb = torch.sparse.mm(g_droped, all_emb)
            embs.append(all_emb)

        embs = torch.stack(embs, dim=1)
        light_out = torch.mean(embs, dim=1)
        users, items = torch.split(light_out, [self.num_users, self.num_items])
        return users, items

    def getUsersRating(self, users):
        """Compute predicted interaction probabilities for target user indices across all items."""
        all_users, all_items = self.computer()
        users_emb = all_users[users.long()]
        return self.f(torch.matmul(users_emb, all_items.t()))

    def getEmbedding(self, users, pos_items, neg_items):
        """Return propagated and layer-0 ego embeddings for (user, pos_item, neg_item) triples."""
        all_users, all_items = self.computer()
        users_emb = all_users[users]
        pos_emb = all_items[pos_items]
        neg_emb = all_items[neg_items]
        users_emb_ego = self.embedding_user(users)
        pos_emb_ego = self.embedding_item(pos_items)
        neg_emb_ego = self.embedding_item(neg_items)
        return users_emb, pos_emb, neg_emb, users_emb_ego, pos_emb_ego, neg_emb_ego

    def bpr_loss(self, users, pos, neg):
        """Compute pairwise softplus BPR loss and layer-0 L2 regularization penalty."""
        (
            users_emb,
            pos_emb,
            neg_emb,
            user_emb0,
            pos_emb0,
            neg_emb0,
        ) = self.getEmbedding(users.long(), pos.long(), neg.long())
        reg_loss = (
            0.5
            * (user_emb0.norm(2).pow(2) + pos_emb0.norm(2).pow(2) + neg_emb0.norm(2).pow(2))
            / float(len(users))
        )
        pos_scores = torch.sum(torch.mul(users_emb, pos_emb), dim=1)
        neg_scores = torch.sum(torch.mul(users_emb, neg_emb), dim=1)
        loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))
        return loss, reg_loss

    def forward(self, users, items):
        """Compute raw inner-product scores between specified user and item IDs."""
        all_users, all_items = self.computer()
        users_emb = all_users[users]
        items_emb = all_items[items]
        return torch.sum(torch.mul(users_emb, items_emb), dim=1)


class EmbeddingWeightStore:
    """Archive and reload LightGCN layer-0 embedding weights across training runs."""

    def __init__(self, store_dir=DEFAULT_EMBEDDING_DIR):
        self.store_dir = store_dir
        self.index_path = os.path.join(store_dir, "index.json")

    @staticmethod
    def _to_builtin(value):
        """Recursively convert NumPy/Tensor values to native Python types for safe serialization."""
        if isinstance(value, dict):
            return {str(k): EmbeddingWeightStore._to_builtin(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [EmbeddingWeightStore._to_builtin(v) for v in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        return value

    def _load_index(self):
        """Load existing run index records from index.json."""
        if not os.path.exists(self.index_path):
            return []
        with open(self.index_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []

    def _save_index(self, records):
        """Persist updated run index records to index.json."""
        os.makedirs(self.store_dir, exist_ok=True)
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

    def next_run_id(self):
        """Return the next sequential run ID (e.g. run_001) without overwriting prior runs."""
        max_num = 0
        for rec in self._load_index():
            rid = str(rec.get("run_id", ""))
            if rid.startswith("run_"):
                suffix = rid[4:]
                if suffix.isdigit():
                    max_num = max(max_num, int(suffix))
        return f"run_{max_num + 1:03d}"

    def save(
        self,
        model,
        dataset_name,
        epoch,
        tag="final",
        metrics=None,
        hyperparams=None,
        run_id=None,
        user_weight=None,
        item_weight=None,
    ):
        """Save layer-0 user/item embedding weights and metadata for one training snapshot."""
        os.makedirs(self.store_dir, exist_ok=True)
        u_src = user_weight if user_weight is not None else model.embedding_user.weight
        i_src = item_weight if item_weight is not None else model.embedding_item.weight
        u_emb = u_src.detach().cpu().clone()
        i_emb = i_src.detach().cpu().clone()

        run_id = run_id or self.next_run_id()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        saved_at = time.strftime("%Y-%m-%d %H:%M:%S")
        filename = f"{run_id}_lgn-{dataset_name}-{model.n_layers}-{model.latent_dim}_{tag}_{timestamp}.pt"
        out_path = os.path.join(self.store_dir, filename)

        metadata = {
            "run_id": run_id,
            "tag": tag,
            "dataset": dataset_name,
            "n_users": int(u_emb.shape[0]),
            "m_items": int(i_emb.shape[0]),
            "latent_dim": int(u_emb.shape[1]),
            "n_layers": int(model.n_layers),
            "epoch": int(epoch),
            "metrics": self._to_builtin(metrics) if metrics is not None else None,
            "hyperparams": self._to_builtin(hyperparams) if hyperparams is not None else None,
            "saved_at": saved_at,
        }
        payload = {
            "embedding_user": u_emb,
            "embedding_item": i_emb,
            "metadata": metadata,
        }
        torch.save(payload, out_path)

        records = self._load_index()
        records.append({**metadata, "file": filename, "path": out_path})
        self._save_index(records)

        print(f"[{dataset_name}] Archived layer-0 embeddings ({tag}) -> {out_path}")
        return out_path

    def list_runs(self, dataset_name=None, tag=None, run_id=None):
        """Filter archived embedding runs by dataset, tag, and/or run_id."""
        records = self._load_index()
        filtered = []
        for rec in records:
            if dataset_name is not None and rec.get("dataset") != dataset_name:
                continue
            if tag is not None and rec.get("tag") != tag:
                continue
            if run_id is not None and rec.get("run_id") != run_id:
                continue
            filtered.append(rec)
        return filtered

    def load(self, path=None, run_id=None, dataset_name=None, tag=None, device="cpu", concat=False):
        """Load archived layer-0 embeddings safely with weights_only=True."""
        if path is not None:
            target_path = path
        else:
            matches = self.list_runs(dataset_name=dataset_name, tag=tag, run_id=run_id)
            if not matches:
                raise FileNotFoundError(
                    f"No archived embeddings found in '{self.store_dir}' "
                    f"for dataset={dataset_name!r}, tag={tag!r}, run_id={run_id!r}."
                )
            latest = matches[-1]
            target_path = latest.get("path") or os.path.join(self.store_dir, latest["file"])

        payload = torch.load(target_path, map_location=device, weights_only=True)
        u_emb = payload["embedding_user"]
        i_emb = payload["embedding_item"]
        metadata = payload.get("metadata", {})
        result = {
            "embedding_user": u_emb,
            "embedding_item": i_emb,
            "metadata": metadata,
        }
        if concat:
            result["E0"] = torch.cat([u_emb, i_emb], dim=0)
        return result

    def load_into_model(self, model, path=None, run_id=None, dataset_name=None, tag=None, freeze=False):
        """Load archived layer-0 embeddings into a LightGCN model and optionally freeze them."""
        target_device = model.embedding_user.weight.device
        loaded = self.load(
            path=path,
            run_id=run_id,
            dataset_name=dataset_name,
            tag=tag,
            device=target_device,
            concat=False,
        )
        u_emb = loaded["embedding_user"]
        i_emb = loaded["embedding_item"]

        if u_emb.shape != model.embedding_user.weight.shape:
            raise ValueError(
                f"User embedding shape mismatch: archived {tuple(u_emb.shape)} "
                f"vs model {tuple(model.embedding_user.weight.shape)}."
            )
        if i_emb.shape != model.embedding_item.weight.shape:
            raise ValueError(
                f"Item embedding shape mismatch: archived {tuple(i_emb.shape)} "
                f"vs model {tuple(model.embedding_item.weight.shape)}."
            )

        with torch.no_grad():
            model.embedding_user.weight.copy_(u_emb)
            model.embedding_item.weight.copy_(i_emb)

        if freeze:
            model.embedding_user.weight.requires_grad_(False)
            model.embedding_item.weight.requires_grad_(False)

        return loaded["metadata"]


class LightGCNTrainer:
    """Train, evaluate, checkpoint, and visualize a LightGCN recommender."""

    def __init__(
        self,
        dataset_name="gowalla",
        data_root=DEFAULT_DATA_ROOT,
        save_dir=DEFAULT_SAVE_DIR,
        plot_dir=DEFAULT_PLOT_DIR,
        log_dir=DEFAULT_LOG_DIR,
        embedding_dir=DEFAULT_EMBEDDING_DIR,
        latent_dim=64,
        n_layers=3,
        lr=1e-3,
        decay=1e-4,
        bpr_batch_size=2048,
        test_u_batch_size=100,
        dropout=False,
        keep_prob=0.6,
        a_split=False,
        a_n_fold=100,
        topks=None,
        seed=2020,
        device=None,
        use_tensorboard=False,
        comment="lgn",
    ):
        self.dataset_name = dataset_name
        self.data_path = os.path.join(data_root, dataset_name)
        self.save_dir = save_dir
        self.plot_dir = plot_dir
        self.log_dir = log_dir
        self.embedding_dir = embedding_dir
        self.latent_dim = latent_dim
        self.n_layers = n_layers
        self.lr = lr
        self.decay = decay
        self.bpr_batch_size = bpr_batch_size
        self.test_u_batch_size = test_u_batch_size
        self.topks = list(topks) if topks is not None else [20]
        self.seed = seed
        self.use_tensorboard = bool(use_tensorboard)
        self.comment = comment

        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Seed before initializing LightGCN so weight init and BPR sampling match backbone runs.
        self._set_seed(self.seed)

        print(f"\n========== Initializing LightGCN on '{self.dataset_name}' (device={self.device}) ==========")
        self.loader = LightGCNDataLoader(
            data_path=self.data_path,
            dataset_name=self.dataset_name,
            device=self.device,
            a_split=a_split,
            a_n_fold=a_n_fold,
        )
        self.model = LightGCN(
            dataset=self.loader,
            latent_dim=self.latent_dim,
            n_layers=self.n_layers,
            dropout=dropout,
            keep_prob=keep_prob,
            a_split=a_split,
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        os.makedirs(self.save_dir, exist_ok=True)
        self.embedding_store = EmbeddingWeightStore(store_dir=self.embedding_dir)
        base_name = f"lgn-{self.dataset_name}-{self.n_layers}-{self.latent_dim}"
        self.ckpt_path = os.path.join(self.save_dir, f"{base_name}.pth.tar")
        self.best_ckpt_path = os.path.join(self.save_dir, f"{base_name}-best.pth.tar")
        self.history_path = os.path.join(self.save_dir, f"{base_name}-history.json")

    @staticmethod
    def _set_seed(seed):
        """Set NumPy and PyTorch random seeds for reproducible runs."""
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.manual_seed(seed)

    @staticmethod
    def _compute_f1(precision, recall):
        """Compute F1 score from precision and recall, returning 0.0 if both are zero."""
        denom = precision + recall
        return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0

    @staticmethod
    def _compute_metrics_batch(ground_true, sorted_items, topks):
        """Compute Recall@K, Precision@K, and NDCG@K sums for one user evaluation batch."""
        # Binary hit matrix matching utils.getLabel
        hits = []
        for gt_items, pred_k in zip(ground_true, sorted_items):
            gt_set = set(gt_items)
            hits.append([1.0 if item in gt_set else 0.0 for item in pred_k])
        r = np.asarray(hits, dtype=np.float64)

        recall_n = np.array([len(items) for items in ground_true], dtype=np.float64)
        pre_sum, recall_sum, ndcg_sum = [], [], []
        for k in topks:
            right_pred = r[:, :k].sum(axis=1)
            recall_sum.append(float(np.sum(right_pred / recall_n)))
            pre_sum.append(float(np.sum(right_pred) / k))

            test_matrix = np.zeros((len(r), k), dtype=np.float64)
            for idx, items in enumerate(ground_true):
                length = min(k, len(items))
                test_matrix[idx, :length] = 1.0
            discounts = 1.0 / np.log2(np.arange(2, k + 2))
            idcg = np.sum(test_matrix * discounts, axis=1)
            dcg = np.sum(r[:, :k] * discounts, axis=1)
            idcg[idcg == 0.0] = 1.0
            ndcg = dcg / idcg
            ndcg[np.isnan(ndcg)] = 0.0
            ndcg_sum.append(float(np.sum(ndcg)))

        return {
            "precision": np.array(pre_sum, dtype=np.float64),
            "recall": np.array(recall_sum, dtype=np.float64),
            "ndcg": np.array(ndcg_sum, dtype=np.float64),
        }

    def load_checkpoint(self, path=None):
        """Load model weights from checkpoint path if available."""
        target_path = path or self.ckpt_path
        try:
            state_dict = torch.load(target_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print(f"[{self.dataset_name}] Loaded model weights from {target_path}")
            return True
        except FileNotFoundError:
            print(f"[{self.dataset_name}] {target_path} does not exist, starting from scratch.")
            return False

    def train_one_epoch(self, epoch, writer=None):
        """Sample BPR triples, shuffle, and optimize minibatches for one epoch."""
        self.model.train()
        sample_start = time.time()
        triples = self.loader.sample_bpr_triples()
        sample_time = time.time() - sample_start

        users = torch.tensor(triples[:, 0], dtype=torch.long, device=self.device)
        pos_items = torch.tensor(triples[:, 1], dtype=torch.long, device=self.device)
        neg_items = torch.tensor(triples[:, 2], dtype=torch.long, device=self.device)

        shuffle_indices = np.arange(len(users))
        np.random.shuffle(shuffle_indices)
        users = users[shuffle_indices]
        pos_items = pos_items[shuffle_indices]
        neg_items = neg_items[shuffle_indices]

        total_batch = len(users) // self.bpr_batch_size + 1
        aver_loss = 0.0
        for batch_i, start in enumerate(range(0, len(users), self.bpr_batch_size)):
            end = start + self.bpr_batch_size
            batch_users = users[start:end]
            batch_pos = pos_items[start:end]
            batch_neg = neg_items[start:end]

            loss, reg_loss = self.model.bpr_loss(batch_users, batch_pos, batch_neg)
            total_loss = loss + reg_loss * self.decay

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            step_loss = float(total_loss.detach().cpu().item())
            aver_loss += step_loss
            if writer is not None:
                global_step = epoch * int(len(users) / self.bpr_batch_size) + batch_i
                writer.add_scalar("BPRLoss/BPR", step_loss, global_step)

        aver_loss /= total_batch
        return aver_loss, sample_time

    def evaluate(self, epoch=0, writer=None):
        """Evaluate Top-K ranking metrics across all test users."""
        self.model.eval()
        test_dict = self.loader.testDict
        max_k = max(self.topks)
        users = list(test_dict.keys())
        n_users = len(users)

        sums = {
            "precision": np.zeros(len(self.topks), dtype=np.float64),
            "recall": np.zeros(len(self.topks), dtype=np.float64),
            "ndcg": np.zeros(len(self.topks), dtype=np.float64),
        }

        with torch.no_grad():
            for start in range(0, n_users, self.test_u_batch_size):
                batch_users = users[start : start + self.test_u_batch_size]
                all_pos = self.loader.get_user_pos_items(batch_users)
                ground_true = [test_dict[u] for u in batch_users]
                batch_users_gpu = torch.tensor(batch_users, dtype=torch.long, device=self.device)

                rating = self.model.getUsersRating(batch_users_gpu)
                exclude_index, exclude_items = [], []
                for row_i, items in enumerate(all_pos):
                    if len(items) > 0:
                        exclude_index.extend([row_i] * len(items))
                        exclude_items.extend(items)
                if exclude_index:
                    rating[exclude_index, exclude_items] = -(1 << 10)

                _, rating_k = torch.topk(rating, k=max_k)
                batch_metrics = self._compute_metrics_batch(
                    ground_true, rating_k.cpu().numpy(), self.topks
                )
                for key in sums:
                    sums[key] += batch_metrics[key]

        results = {
            "precision": sums["precision"] / float(n_users),
            "recall": sums["recall"] / float(n_users),
            "ndcg": sums["ndcg"] / float(n_users),
        }
        results["f1"] = np.array(
            [self._compute_f1(float(p), float(r)) for p, r in zip(results["precision"], results["recall"])],
            dtype=np.float64,
        )

        if writer is not None:
            for metric_name, label in [
                ("recall", "Recall"),
                ("precision", "Precision"),
                ("ndcg", "NDCG"),
            ]:
                writer.add_scalars(
                    f"Test/{label}@{self.topks}",
                    {str(self.topks[i]): float(results[metric_name][i]) for i in range(len(self.topks))},
                    epoch,
                )

        print(results)
        return results

    def fit(
        self,
        epochs=100,
        eval_every=10,
        resume=False,
        save_plots=True,
        show_plots=False,
        save_emb_every=None,
    ):
        """Run full BPR training, periodic evaluation, checkpointing, embedding archiving, and optional plotting."""
        if resume:
            self.load_checkpoint(self.ckpt_path)

        writer = None
        if self.use_tensorboard:
            from tensorboardX import SummaryWriter

            os.makedirs(self.log_dir, exist_ok=True)
            run_name = f"{self.dataset_name}-{time.strftime('%m-%d-%Hh%Mm%Ss')}-{self.comment}"
            writer = SummaryWriter(os.path.join(self.log_dir, run_name))

        run_id = self.embedding_store.next_run_id()
        hyperparams = {
            "lr": self.lr,
            "decay": self.decay,
            "bpr_batch_size": self.bpr_batch_size,
            "latent_dim": self.latent_dim,
            "n_layers": self.n_layers,
            "epochs": epochs,
            "seed": self.seed,
            "topks": list(self.topks),
        }

        history = {
            "run_id": run_id,
            "dataset": self.dataset_name,
            "n_users": self.loader.n_users,
            "m_items": self.loader.m_items,
            "topks": list(self.topks),
            "train_epochs": [],
            "bpr_loss": [],
            "eval_epochs": [],
            "recall": {k: [] for k in self.topks},
            "precision": {k: [] for k in self.topks},
            "ndcg": {k: [] for k in self.topks},
            "f1": {k: [] for k in self.topks},
        }
        best_recall = -1.0
        best_epoch = None
        best_eval_metrics = None
        best_e0_weights = None
        last_eval_metrics = None
        saved_embedding_files = {"snapshots": [], "best": None, "final": None}

        try:
            for epoch in range(1, epochs + 1):
                aver_loss, sample_time = self.train_one_epoch(epoch - 1, writer=writer)
                print(
                    f"[{self.dataset_name}] EPOCH[{epoch}/{epochs}] "
                    f"loss{aver_loss:.3f}-|Sample:{sample_time:.2f}|"
                )
                history["train_epochs"].append(epoch)
                history["bpr_loss"].append(aver_loss)
                torch.save(self.model.state_dict(), self.ckpt_path)

                did_eval = (epoch % eval_every == 0 or epoch == epochs)
                if did_eval:
                    print(f"[{self.dataset_name}] [TEST @ epoch {epoch}]")
                    results = self.evaluate(epoch=epoch, writer=writer)
                    history["eval_epochs"].append(epoch)
                    for idx, k in enumerate(self.topks):
                        history["recall"][k].append(float(results["recall"][idx]))
                        history["precision"][k].append(float(results["precision"][idx]))
                        history["ndcg"][k].append(float(results["ndcg"][idx]))
                        history["f1"][k].append(float(results["f1"][idx]))

                    last_eval_metrics = {k: [float(x) for x in v] for k, v in results.items()}
                    primary_recall = float(results["recall"][0])
                    if primary_recall > best_recall:
                        best_recall = primary_recall
                        best_epoch = epoch
                        best_eval_metrics = last_eval_metrics
                        best_e0_weights = (
                            self.model.embedding_user.weight.detach().cpu().clone(),
                            self.model.embedding_item.weight.detach().cpu().clone(),
                        )
                        torch.save(self.model.state_dict(), self.best_ckpt_path)
                        print(
                            f"[{self.dataset_name}] New best Recall@{self.topks[0]}={best_recall:.6f} "
                            f"-> saved {self.best_ckpt_path}"
                        )

                if save_emb_every is not None and epoch % save_emb_every == 0:
                    snap_path = self.embedding_store.save(
                        self.model,
                        self.dataset_name,
                        epoch=epoch,
                        tag=f"epoch_{epoch}",
                        metrics=last_eval_metrics if did_eval else None,
                        hyperparams=hyperparams,
                        run_id=run_id,
                    )
                    saved_embedding_files["snapshots"].append(snap_path)

            saved_embedding_files["final"] = self.embedding_store.save(
                self.model,
                self.dataset_name,
                epoch=epochs,
                tag="final",
                metrics=last_eval_metrics,
                hyperparams=hyperparams,
                run_id=run_id,
            )
            if best_e0_weights is not None:
                saved_embedding_files["best"] = self.embedding_store.save(
                    self.model,
                    self.dataset_name,
                    epoch=best_epoch,
                    tag="best",
                    metrics=best_eval_metrics,
                    hyperparams=hyperparams,
                    run_id=run_id,
                    user_weight=best_e0_weights[0],
                    item_weight=best_e0_weights[1],
                )
            history["embedding_files"] = saved_embedding_files

            with open(self.history_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
            print(f"[{self.dataset_name}] Saved metric history -> {self.history_path}")
        finally:
            if writer is not None:
                writer.close()

        if save_plots:
            self.loader.plot_dataset_distribution(plot_dir=self.plot_dir, show=False)
            self.loader.plot_training_metrics([history], plot_dir=self.plot_dir, show=show_plots)

        return history

    def cleanup(self):
        """Release model/data references and clear CUDA cache between sequential datasets."""
        self.model = None
        self.optimizer = None
        self.loader = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# Access to parameters from terminal commands
def parse_args():
    """Parse CLI arguments for standalone training on Gowalla and Amazon-Book."""
    parser = argparse.ArgumentParser(description="Modular LightGCN trainer for PE-PHN.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["gowalla", "amazon-book"],
        choices=["gowalla", "amazon-book", "yelp2018"],
        help="Datasets to train sequentially (default: gowalla amazon-book).",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs per dataset.")
    parser.add_argument("--eval_every", type=int, default=10, help="Evaluate every N epochs (>= 1).")
    parser.add_argument("--recdim", type=int, default=64, help="Embedding dimension of LightGCN.")
    parser.add_argument("--layer", type=int, default=3, help="Number of LightGCN propagation layers.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--decay", type=float, default=1e-4, help="L2 regularization weight decay.")
    parser.add_argument("--bpr_batch", type=int, default=2048, help="Batch size for BPR training.")
    parser.add_argument("--testbatch", type=int, default=100, help="User batch size during evaluation.")
    parser.add_argument("--dropout", type=int, default=0, help="Enable edge dropout (0 or 1).")
    parser.add_argument("--keepprob", type=float, default=0.6, help="Keep probability when dropout=1.")
    parser.add_argument("--a_split", type=int, default=0, help="Split adjacency matrix across folds (0 or 1).")
    parser.add_argument("--a_fold", type=int, default=100, help="Number of folds when a_split=1.")
    parser.add_argument("--topks", type=str, default="[20]", help="Top-K evaluation list, e.g. '[10, 20]'.")
    parser.add_argument("--seed", type=int, default=2020, help="Random seed.")
    parser.add_argument("--tensorboard", type=int, default=0, help="Enable TensorBoard logging (0 or 1).")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if it exists.")
    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR, help="Checkpoint output directory.")
    parser.add_argument("--plot_dir", type=str, default=DEFAULT_PLOT_DIR, help="Plot output directory.")
    parser.add_argument("--log_dir", type=str, default=DEFAULT_LOG_DIR, help="TensorBoard log directory.")
    parser.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT, help="Root directory of datasets.")
    parser.add_argument(
        "--emb_dir",
        type=str,
        default=DEFAULT_EMBEDDING_DIR,
        help="Directory to archive layer-0 embedding weights per training run.",
    )
    parser.add_argument(
        "--save_emb_every",
        type=int,
        default=None,
        help="Optional: also archive layer-0 embeddings every N epochs.",
    )
    parser.add_argument("--show_plots", action="store_true", help="Display plots interactively after saving.")
    parser.add_argument("--no_plot", action="store_true", help="Disable generating plots after training.")

    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be >= 1.")
    if args.eval_every < 1:
        parser.error("--eval_every must be >= 1.")
    if args.save_emb_every is not None and args.save_emb_every < 1:
        parser.error("--save_emb_every must be >= 1.")

    try:
        topks = ast.literal_eval(args.topks)
    except (ValueError, SyntaxError) as exc:
        parser.error(f"Invalid --topks value {args.topks!r}: expected a list of positive ints.")
        raise exc
    if not isinstance(topks, list) or len(topks) == 0 or not all(
        isinstance(k, int) and not isinstance(k, bool) and k > 0 for k in topks
    ):
        parser.error(f"Invalid --topks value {args.topks!r}: must be a non-empty list of positive ints.")
    args.topks = topks
    return args


def main():
    """Run sequential LightGCN training and plot dataset/metric visualizations."""
    args = parse_args()
    all_histories = []

    for dataset_name in args.datasets:
        trainer = LightGCNTrainer(
            dataset_name=dataset_name,
            data_root=args.data_root,
            save_dir=args.save_dir,
            plot_dir=args.plot_dir,
            log_dir=args.log_dir,
            embedding_dir=args.emb_dir,
            latent_dim=args.recdim,
            n_layers=args.layer,
            lr=args.lr,
            decay=args.decay,
            bpr_batch_size=args.bpr_batch,
            test_u_batch_size=args.testbatch,
            dropout=bool(args.dropout),
            keep_prob=args.keepprob,
            a_split=bool(args.a_split),
            a_n_fold=args.a_fold,
            topks=args.topks,
            seed=args.seed,
            use_tensorboard=bool(args.tensorboard),
        )
        try:
            history = trainer.fit(
                epochs=args.epochs,
                eval_every=args.eval_every,
                resume=args.resume,
                save_plots=False,
                save_emb_every=args.save_emb_every,
            )
            if not args.no_plot:
                trainer.loader.plot_dataset_distribution(plot_dir=args.plot_dir, show=False)
            all_histories.append(history)
        finally:
            trainer.cleanup()

    if not args.no_plot:
        LightGCNDataLoader.plot_training_metrics(
            all_histories, plot_dir=args.plot_dir, show=args.show_plots
        )


if __name__ == "__main__":
    main()
