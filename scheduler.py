import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryPartAlignmentHead(nn.Module):
    """Align query parts to temporal video evidence.

    Inputs use batch-first tensors:
        video_feats: [B, T, C]
        text_feats:  [B, L, C] token features, or [B, C] sentence features
        gt_segments: [B, 2] normalized [start, end]
    """

    def __init__(
        self,
        hidden_dim=256,
        num_query_parts=3,
        num_heads=4,
        topk=3,
        alpha=1.0,
        order_margin=0.02,
        contrast_margin=0.2,
        lambda_inside=1.0,
        lambda_order=0.5,
        lambda_contrast=0.5,
        lambda_cover=1.0,
        soft_center=False,
        tau=0.1,
        log_interval=100,
        evidence_hypothesis_mode="ced",
        evidence_mode="ced",
        dtee_mode="none",
        dtee_num_anchors=3,
        dtee_num_candidates=5,
        dtee_temperature=0.05,
        dtee_suppression_sigma=0.08,
        dtee_search_radius=0.15,
        dtee_candidate_mode="learned",
        dtee_gamma1=1.0,
        dtee_gamma2=1.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_query_parts = num_query_parts
        self.topk = topk
        self.alpha = alpha
        self.order_margin = order_margin
        self.contrast_margin = contrast_margin
        self.lambda_inside = lambda_inside
        self.lambda_order = lambda_order
        self.lambda_contrast = lambda_contrast
        self.lambda_cover = lambda_cover
        self.soft_center = soft_center
        self.tau = max(float(tau), 1e-6)
        self.log_interval = log_interval
        self.evidence_hypothesis_mode = evidence_hypothesis_mode
        self.evidence_mode = evidence_mode
        self.dtee_mode = dtee_mode
        self.dtee_num_anchors = int(dtee_num_anchors)
        self.dtee_num_candidates = int(dtee_num_candidates)
        self.dtee_temperature = max(float(dtee_temperature), 1e-6)
        self.dtee_suppression_sigma = max(float(dtee_suppression_sigma), 1e-6)
        self.dtee_search_radius = float(dtee_search_radius)
        self.dtee_candidate_mode = dtee_candidate_mode
        self.dtee_gamma1 = float(dtee_gamma1)
        self.dtee_gamma2 = float(dtee_gamma2)

        self.part_queries = nn.Parameter(torch.randn(num_query_parts, hidden_dim) * 0.02)
        if hidden_dim % num_heads != 0:
            num_heads = 1
        self.text_part_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True)
        self.sentence_part_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_query_parts * hidden_dim),
        )
        self.part_norm = nn.LayerNorm(hidden_dim)
        self.video_norm = nn.LayerNorm(hidden_dim)
        if dtee_mode != "none" and dtee_candidate_mode == "learned":
            self.offset_predictor = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, self.dtee_num_candidates),
            )
        else:
            self.offset_predictor = None

        # DMPT-style deformation weights for |dt| and |dt|^2.
        self.deformation_params = nn.Parameter(
            torch.tensor([1.0, 1.0]).view(1, 2).repeat(num_query_parts, 1))

    def _zero_outputs(self, video_feats):
        B, T, C = video_feats.shape
        zero = video_feats.sum() * 0.0
        sim_maps = video_feats.new_zeros(B, self.num_query_parts, T)
        centers = video_feats.new_zeros(B, self.num_query_parts)
        evidence = video_feats.new_zeros(B, self.num_query_parts, C)
        return {
            "part_loss": zero,
            "sim_maps": sim_maps,
            "part_logits": sim_maps,
            "matched_part_centers": centers,
            "part_evidence_feats": evidence,
            "soft_anchors": None,
            "candidate_positions": None,
            "candidate_weights": None,
            "token_assignment": None,
            "debug": {},
        }

    def _make_query_parts(self, text_feats, text_mask):
        if text_feats is None:
            return None
        if text_feats.dim() == 2:
            B = text_feats.shape[0]
            parts = self.sentence_part_mlp(text_feats).view(
                B, self.num_query_parts, self.hidden_dim)
            return self.part_norm(parts)

        B = text_feats.shape[0]
        part_queries = self.part_queries.unsqueeze(0).expand(B, -1, -1)
        if self.evidence_hypothesis_mode in ("global", "replicated_global"):
            if text_mask is None:
                pooled = text_feats.mean(dim=1)
            else:
                valid = text_mask.to(text_feats.dtype)
                pooled = (
                    (text_feats * valid[:, :, None]).sum(dim=1) /
                    valid.sum(dim=1, keepdim=True).clamp_min(1.0))
            count = 1 if self.evidence_hypothesis_mode == "global" else self.num_query_parts
            return self.part_norm(pooled)[:, None, :].expand(-1, count, -1)
        if self.evidence_mode == "collapsed_global":
            if text_mask is None:
                valid = text_feats.new_ones(text_feats.shape[:2])
            else:
                valid = text_mask.to(text_feats.dtype)
            pooled = (
                (text_feats * valid[:, :, None]).sum(dim=1) /
                (valid.sum(dim=1, keepdim=True) + 1e-6))
            pooled = self.part_norm(pooled)
            return pooled[:, None, :].repeat(1, self.num_query_parts, 1)
        if self.evidence_hypothesis_mode == "learnable_slots":
            return self.part_norm(part_queries)
        key_padding_mask = None
        if text_mask is not None:
            key_padding_mask = ~text_mask.bool()
        parts, assignment = self.text_part_attn(
            query=part_queries,
            key=text_feats,
            value=text_feats,
            key_padding_mask=key_padding_mask,
            need_weights=True,
        )
        parts = self.part_norm(parts)
        if self.evidence_mode == "collapsed_ced_mean":
            parts = parts.mean(dim=1, keepdim=True).repeat(
                1, self.num_query_parts, 1)
        return parts, assignment

    @staticmethod
    def _collapsed_slot_diagnostics(parts):
        """Return max slot difference and mean off-diagonal cosine."""
        if parts.shape[1] < 2:
            return parts.new_zeros(()), parts.new_ones(())
        max_diff = (
            parts[:, :, None, :] - parts[:, None, :, :]).abs().amax()
        normalized = F.normalize(parts.float(), p=2, dim=-1)
        cosine = torch.matmul(normalized, normalized.transpose(1, 2))
        upper = torch.triu(torch.ones(
            parts.shape[1], parts.shape[1], dtype=torch.bool,
            device=parts.device), diagonal=1)
        pairwise_cosine = cosine.masked_select(
            upper[None, :, :].expand(parts.shape[0], -1, -1)).mean()
        return max_diff, pairwise_cosine.to(parts.dtype)

    @staticmethod
    def _linear_sample(memory, position):
        """Sample [B,T,C] memory at normalized positions [...]."""
        B, T, C = memory.shape
        frame = position.clamp(0, 1) * max(T - 1, 1)
        left = frame.floor().long().clamp(0, T - 1)
        right = (left + 1).clamp(0, T - 1)
        weight = (frame - left.to(frame.dtype)).unsqueeze(-1)
        batch = torch.arange(B, device=memory.device).view(
            B, *([1] * (left.dim() - 1))).expand_as(left)
        return memory[batch, left] * (1 - weight) + memory[batch, right] * weight

    def _soft_anchors(self, response, valid, grid):
        survival = torch.ones_like(response)
        anchors = []
        sigma2 = 2 * self.dtee_suppression_sigma ** 2
        for _ in range(self.dtee_num_anchors):
            logits = response / self.dtee_temperature + torch.log(
                survival.clamp_min(1e-6))
            logits = logits.masked_fill(~valid[:, None, :], -1e4)
            distribution = torch.softmax(logits, dim=-1)
            anchor = (distribution * grid[None, None, :]).sum(dim=-1)
            suppression = torch.exp(
                -(grid[None, None, :] - anchor[:, :, None]).pow(2) / sigma2)
            survival = (survival * (1 - suppression)).clamp_min(1e-6)
            anchors.append(anchor)
        return torch.stack(anchors, dim=2)

    def _dtee(self, parts, video, response, valid, grid):
        if self.dtee_mode == "hard":
            anchors = grid[response.argmax(dim=-1)].unsqueeze(-1).detach()
        else:
            anchors = self._soft_anchors(response, valid, grid)
        B, P, M = anchors.shape
        anchor_feat = self._linear_sample(video, anchors)
        if self.dtee_candidate_mode == "anchor_only":
            offsets = anchors.new_zeros(B, P, M, 1)
        elif self.dtee_candidate_mode == "fixed":
            offsets = torch.linspace(
                -self.dtee_search_radius, self.dtee_search_radius,
                self.dtee_num_candidates, device=video.device,
                dtype=video.dtype).view(1, 1, 1, -1).expand(B, P, M, -1)
        else:
            expanded = parts[:, :, None, :].expand(-1, -1, M, -1)
            offsets = self.dtee_search_radius * torch.tanh(
                self.offset_predictor(torch.cat([expanded, anchor_feat], dim=-1)))
        positions = (anchors[:, :, :, None] + offsets).clamp(0, 1)
        candidate = self._linear_sample(video, positions)
        semantic = torch.einsum(
            "bpc,bpmkc->bpmk", F.normalize(parts, dim=-1),
            F.normalize(self.video_norm(candidate), dim=-1))
        cost = (
            1 - semantic + self.dtee_gamma1 * offsets.abs() +
            self.dtee_gamma2 * offsets.pow(2))
        weights = torch.softmax((-cost / self.tau).flatten(2), dim=-1).view_as(cost)
        evidence = torch.einsum("bpmk,bpmkc->bpc", weights, candidate)
        centers = (weights * positions).sum(dim=(2, 3))
        return evidence, centers, anchors, positions, weights

    def forward(
        self,
        video_feats,
        text_feats=None,
        gt_segments=None,
        text_mask=None,
        video_mask=None,
        global_step=None,
        is_training=False,
    ):
        if video_feats is None or video_feats.dim() != 3:
            raise ValueError("video_feats must be [B, T, C]")

        query_part_pack = self._make_query_parts(text_feats, text_mask)
        if isinstance(query_part_pack, tuple):
            query_parts, token_assignment = query_part_pack
        else:
            query_parts, token_assignment = query_part_pack, None
        if query_parts is None:
            return self._zero_outputs(video_feats)
        evidence_max_diff, evidence_pairwise_cosine = (
            self._collapsed_slot_diagnostics(query_parts))
        if self.evidence_mode != "ced":
            if float(evidence_max_diff.detach()) >= 1e-6:
                raise RuntimeError(
                    f"{self.evidence_mode} sanity check failed: "
                    f"max_diff={float(evidence_max_diff.detach()):.9g}")

        B, T, C = video_feats.shape
        device = video_feats.device

        video_norm = F.normalize(self.video_norm(video_feats), p=2, dim=-1)
        part_norm = F.normalize(query_parts, p=2, dim=-1)
        sim_maps = torch.einsum("bpc,btc->bpt", part_norm, video_norm)

        valid_video = (video_mask.bool() if video_mask is not None else
                       torch.ones(B, T, dtype=torch.bool, device=device))
        sim_maps = sim_maps.masked_fill(~valid_video[:, None, :], -1e4)

        if T == 1:
            time_grid = video_feats.new_zeros(1)
        else:
            time_grid = torch.linspace(0.0, 1.0, T, device=device)
        expected_pos = (
            torch.arange(self.num_query_parts, device=device).float() + 0.5
        ) / float(self.num_query_parts)
        dt = torch.abs(time_grid[None, :] - expected_pos[:, None])
        deform_feat = torch.stack([dt, dt.pow(2)], dim=-1)
        deform_weights = F.softplus(self.deformation_params)
        deformation_cost = (deform_feat * deform_weights[:, None, :]).sum(-1)
        part_logits = sim_maps - self.alpha * deformation_cost[None, :, :]

        if self.soft_center:
            prob = torch.softmax(part_logits / self.tau, dim=-1)
            matched_part_centers = (
                prob * time_grid[None, None, :]).sum(dim=-1)
            part_evidence_feats = torch.einsum(
                "bpt,btc->bpc", prob, video_feats)
        else:
            topk = min(self.topk, T)
            _, topk_indices = torch.topk(part_logits, k=topk, dim=-1)
            best_indices = topk_indices[..., 0]
            matched_part_centers = time_grid[best_indices]

            gather_idx = best_indices[:, :, None].expand(-1, -1, C)
            part_evidence_feats = torch.gather(video_feats, 1, gather_idx)
        soft_anchors = candidate_positions = candidate_weights = None
        if self.dtee_mode != "none":
            (part_evidence_feats, matched_part_centers, soft_anchors,
             candidate_positions, candidate_weights) = self._dtee(
                query_parts, video_feats, sim_maps, valid_video, time_grid)

        if gt_segments is None:
            out = self._zero_outputs(video_feats)
            out.update({
                "sim_maps": sim_maps,
                "part_logits": part_logits,
                "matched_part_centers": matched_part_centers,
                "part_evidence_feats": part_evidence_feats,
                "soft_anchors": soft_anchors,
                "candidate_positions": candidate_positions,
                "candidate_weights": candidate_weights,
                "token_assignment": token_assignment,
                "evidence_max_diff": evidence_max_diff,
                "evidence_pairwise_cosine": evidence_pairwise_cosine,
            })
            return out

        gt_segments = gt_segments.to(device=device, dtype=video_feats.dtype)
        gt_segments = gt_segments.clamp(0.0, 1.0)
        gt_start = torch.minimum(gt_segments[:, 0], gt_segments[:, 1])
        gt_end = torch.maximum(gt_segments[:, 0], gt_segments[:, 1])

        inside_left = F.relu(gt_start[:, None] - matched_part_centers)
        inside_right = F.relu(matched_part_centers - gt_end[:, None])
        loss_inside = (inside_left + inside_right).mean()

        if matched_part_centers.shape[1] > 1:
            order_delta = (
                matched_part_centers[:, :-1] -
                matched_part_centers[:, 1:] +
                self.order_margin)
            loss_order = F.relu(order_delta).mean()
        else:
            order_delta = matched_part_centers[:, :0]
            loss_order = matched_part_centers.sum() * 0.0

        inside_mask = (
            (time_grid[None, :] >= gt_start[:, None]) &
            (time_grid[None, :] <= gt_end[:, None]) &
            valid_video)
        outside_mask = valid_video & ~inside_mask
        inside_den = inside_mask[:, None, :].sum(dim=-1).clamp_min(1)
        outside_den = outside_mask[:, None, :].sum(dim=-1).clamp_min(1)
        sim_inside = (
            sim_maps.masked_fill(~inside_mask[:, None, :], 0.0).sum(dim=-1) /
            inside_den)
        sim_outside = (
            sim_maps.masked_fill(~outside_mask[:, None, :], 0.0).sum(dim=-1) /
            outside_den)
        valid_contrast = (inside_mask.any(dim=-1) & outside_mask.any(dim=-1))
        contrast_raw = F.relu(
            self.contrast_margin - sim_inside + sim_outside).mean(dim=-1)
        loss_contrast = (
            (contrast_raw * valid_contrast.float()).sum() /
            valid_contrast.float().sum().clamp_min(1.0))

        part_start = matched_part_centers.min(dim=1).values
        part_end = matched_part_centers.max(dim=1).values
        part_segment = torch.stack([part_start, part_end], dim=-1)
        gt_xx = torch.stack([gt_start, gt_end], dim=-1)
        loss_cover = F.l1_loss(part_segment, gt_xx)

        part_loss = (
            self.lambda_inside * loss_inside +
            self.lambda_order * loss_order +
            self.lambda_contrast * loss_contrast +
            self.lambda_cover * loss_cover)

        debug = self._debug_stats(
            matched_part_centers, gt_start, gt_end, part_segment, gt_xx,
            order_delta)
        if (is_training and self.log_interval > 0 and global_step is not None
                and int(global_step) % self.log_interval == 0):
            print(
                "[QueryPartAlignment] "
                f"step={int(global_step)} "
                f"mean_centers={debug['mean_part_centers']} "
                f"order_violation={debug['order_violation_ratio']:.3f} "
                f"inside={debug['inside_ratio']:.3f} "
                f"cover_iou={debug['cover_iou']:.3f}")
            print(
                "[EvidenceMode] "
                f"mode={self.evidence_mode} "
                f"max_diff={float(evidence_max_diff.detach()):.9g} "
                f"pairwise_cosine="
                f"{float(evidence_pairwise_cosine.detach()):.9g}")

        return {
            "part_loss": part_loss,
            "sim_maps": sim_maps,
            "part_logits": part_logits,
            "matched_part_centers": matched_part_centers,
            "part_evidence_feats": part_evidence_feats,
            "soft_anchors": soft_anchors,
            "candidate_positions": candidate_positions,
            "candidate_weights": candidate_weights,
            "token_assignment": token_assignment,
            "evidence_max_diff": evidence_max_diff,
            "evidence_pairwise_cosine": evidence_pairwise_cosine,
            "debug": debug,
        }

    @torch.no_grad()
    def _debug_stats(self, centers, gt_start, gt_end, part_segment, gt_xx,
                     order_delta):
        inside = (centers >= gt_start[:, None]) & (centers <= gt_end[:, None])
        order_violation = order_delta > 0
        left = torch.maximum(part_segment[:, 0], gt_xx[:, 0])
        right = torch.minimum(part_segment[:, 1], gt_xx[:, 1])
        inter = (right - left).clamp_min(0)
        union = (
            (part_segment[:, 1] - part_segment[:, 0]).clamp_min(0) +
            (gt_xx[:, 1] - gt_xx[:, 0]).clamp_min(0) - inter)
        iou = inter / union.clamp_min(1e-6)
        return {
            "mean_part_centers": [
                round(v, 4) for v in centers.mean(dim=0).detach().cpu().tolist()
            ],
            "order_violation_ratio": (
                float(order_violation.float().mean().item())
                if order_violation.numel() else 0.0),
            "inside_ratio": float(inside.float().mean().item()),
            "cover_iou": float(iou.mean().item()),
        }
