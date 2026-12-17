"""KERNEL-M3 model and multi-task training objective."""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class CAC_Net(nn.Module):
    """Predict the confidence of each memory token given the fused context."""

    def __init__(self, knowledge_dim: int, context_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(knowledge_dim + context_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, knowledge_vectors: torch.Tensor, context_vector: torch.Tensor) -> torch.Tensor:
        batch_size, num_knowledge, _ = knowledge_vectors.shape
        context_vector_expanded = context_vector.unsqueeze(1).expand(-1, num_knowledge, -1)
        combined_input = torch.cat([knowledge_vectors, context_vector_expanded], dim=2)
        confidence_scores = self.network(combined_input)
        return confidence_scores


class FocalLoss(nn.Module):
    """Focal loss on human labels."""

    def __init__(self, alpha=1.0, gamma=2.0, reduction="mean", weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.weight = weight

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs, targets, reduction="none", weight=self.weight if self.weight is not None else None
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class MemoryAttention(nn.Module):
    """Use confidence before attention in one direction and after attention in the other."""

    def __init__(self, hidden_dim=1024, num_heads=8):
        super(MemoryAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        # Feature-to-Memory attention projections
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)

        # Memory-to-Feature attention projections
        self.memory_to_stage3_query = nn.Linear(hidden_dim, hidden_dim)
        self.memory_to_stage3_key = nn.Linear(hidden_dim, hidden_dim)
        self.memory_to_stage3_value = nn.Linear(hidden_dim, hidden_dim)

        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, stage3_features, memory_features, memory_confidence):
        """
        Args:
            stage3_features: [B, D] - unified representation F_unified
            memory_features: [B, N_k, D] - knowledge memory bank
            memory_confidence: [B, N_k, 1] - confidence scores S from CAC-Net

        Returns:
            enhanced_features: [B, D] - F_enhanced
        """
        batch_size = stage3_features.size(0)
        num_memory = memory_features.size(1)
        eps = 1e-8  # for numerical stability

        # ============= Feature-to-Memory Stream (F→M) =============

        stage3_expanded = stage3_features.unsqueeze(1)  # [B, 1, D]

        # Project to Q, K, V
        q1 = self.query_proj(stage3_expanded)  # [B, 1, D]
        k1 = self.key_proj(memory_features)  # [B, N_k, D]
        v1 = self.value_proj(memory_features)  # [B, N_k, D]

        # Reshape for multi-head attention
        q1 = q1.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, 1, D/H]
        k1 = k1.view(batch_size, num_memory, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [B, H, N_k, D/H]
        v1 = v1.view(batch_size, num_memory, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [B, H, N_k, D/H]

        # Compute attention scores
        scores1 = torch.matmul(q1, k1.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, 1, N_k]

        # confidence: [B, N_k, 1] -> log_confidence: [B, 1, 1, N_k]
        # The log confidence acts as a prior on the attention logits.
        log_confidence = torch.log(memory_confidence.squeeze(-1) + eps)  # [B, N_k]
        log_confidence = log_confidence.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, N_k]

        # Add log confidence to attention logits (prior gating)
        scores1 = scores1 + log_confidence  # [B, H, 1, N_k]

        # Apply softmax to get attention weights
        attn_weights1 = F.softmax(scores1, dim=-1)  # [B, H, 1, N_k]
        attn_weights1 = self.dropout(attn_weights1)

        # Apply attention to values
        context1 = torch.matmul(attn_weights1, v1)  # [B, H, 1, D/H]
        context1 = context1.transpose(1, 2).contiguous().view(batch_size, 1, self.hidden_dim)  # [B, 1, D]
        F_f_to_m = context1.squeeze(1)  # [B, D] - This is F_{f→m} from equation (13)

        # ============= Memory-to-Feature Stream (M→F) =============

        q2 = self.memory_to_stage3_query(memory_features)  # [B, N_k, D]
        k2 = self.memory_to_stage3_key(stage3_expanded)  # [B, 1, D]
        v2 = self.memory_to_stage3_value(stage3_expanded)  # [B, 1, D]

        # Reshape for multi-head attention
        q2 = q2.view(batch_size, num_memory, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [B, H, N_k, D/H]
        k2 = k2.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, 1, D/H]
        v2 = v2.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, 1, D/H]

        # Compute attention scores
        scores2 = torch.matmul(q2, k2.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, N_k, 1]

        # Apply softmax
        attn_weights2 = F.softmax(scores2, dim=-2)  # Softmax over N_k dimension
        attn_weights2 = self.dropout(attn_weights2)

        # Apply attention to values - each memory token gets contextualized
        context2 = torch.matmul(attn_weights2, v2)  # [B, H, N_k, D/H]
        context2 = (
            context2.transpose(1, 2).contiguous().view(batch_size, num_memory, self.hidden_dim)
        )  # [B, N_k, D]
        F_m_to_f = context2  # This is the collection of (F_{m→f})_i from equation (15)

        # ============= Final Fusion (Equation 17) =============
        # F_enhanced = OutputProj(F_unified + F_{f→m} + Σ_i s_i * (F_{m→f})_i)

        # memory_confidence: [B, N_k, 1]
        F_tilde_m_to_f = (F_m_to_f * memory_confidence).sum(dim=1)  # [B, D]

        enhanced_features = stage3_features + F_f_to_m + F_tilde_m_to_f  # [B, D]

        # Final projection
        enhanced_features = self.output_proj(enhanced_features)  # [B, D]

        return enhanced_features


class ConditionalMoERouter(nn.Module):
    """Condition each task's expert weights on its Task-CoT vector."""

    def __init__(self, hidden_dim=1024, num_experts=4):
        super(ConditionalMoERouter, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts

        self.task_gates = nn.ModuleDict(
            {
                "metaphor": nn.Sequential(
                    nn.Linear(hidden_dim + 2 + 768, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim // 2, num_experts),
                    nn.Softmax(dim=-1),
                ),
                "intention": nn.Sequential(
                    nn.Linear(hidden_dim + 5 + 768, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim // 2, num_experts),
                    nn.Softmax(dim=-1),
                ),
                "offensive": nn.Sequential(
                    nn.Linear(hidden_dim + 4 + 768, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim // 2, num_experts),
                    nn.Softmax(dim=-1),
                ),
                "sentiment": nn.Sequential(
                    nn.Linear(hidden_dim + 7 + 768, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim // 2, num_experts),
                    nn.Softmax(dim=-1),
                ),
            }
        )

        self.task_experts = nn.ModuleDict(
            {
                "metaphor": nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim),
                            nn.ReLU(),
                            nn.Dropout(0.1),
                            nn.LayerNorm(hidden_dim),
                        )
                        for _ in range(num_experts)
                    ]
                ),
                "intention": nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim),
                            nn.ReLU(),
                            nn.Dropout(0.1),
                            nn.LayerNorm(hidden_dim),
                        )
                        for _ in range(num_experts)
                    ]
                ),
                "offensive": nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim),
                            nn.ReLU(),
                            nn.Dropout(0.1),
                            nn.LayerNorm(hidden_dim),
                        )
                        for _ in range(num_experts)
                    ]
                ),
                "sentiment": nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim),
                            nn.ReLU(),
                            nn.Dropout(0.1),
                            nn.LayerNorm(hidden_dim),
                        )
                        for _ in range(num_experts)
                    ]
                ),
            }
        )

    def forward(self, shared_features, task_cot_conclusions):
        task_features = {}
        for task_name in ["metaphor", "intention", "offensive", "sentiment"]:
            task_input = torch.cat([shared_features, task_cot_conclusions[task_name]], dim=-1)
            gate_weights = self.task_gates[task_name](task_input)
            expert_outputs = torch.stack(
                [expert(shared_features) for expert in self.task_experts[task_name]], dim=1
            )
            weighted_output = torch.sum(expert_outputs * gate_weights.unsqueeze(-1), dim=1)
            task_features[task_name] = weighted_output
        return task_features


class CausalSelfAttention(nn.Module):
    """Apply a triangular mask to metaphor, intention and offensiveness in that order."""

    def __init__(self, hidden_dim=1024, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden_dim)

        self.register_buffer("causal_mask", self._create_causal_mask())

    def _create_causal_mask(self):
        mask = torch.tril(torch.ones(3, 3))
        return mask

    def forward(self, task_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        batch_size = task_features["metaphor"].size(0)

        stacked_features = torch.stack(
            [task_features["metaphor"], task_features["intention"], task_features["offensive"]], dim=1
        )  # [B, 3, D]

        Q = self.q_proj(stacked_features)  # [B, 3, D]
        K = self.k_proj(stacked_features)  # [B, 3, D]
        V = self.v_proj(stacked_features)  # [B, 3, D]

        # [B, 3, D] -> [B, 3, H, D/H] -> [B, H, 3, D/H]
        Q = Q.view(batch_size, 3, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, 3, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, 3, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, 3, 3]

        mask = self.causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, 3, 3]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)  # [B, H, 3, 3]
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, V)  # [B, H, 3, D/H]

        # [B, H, 3, D/H] -> [B, 3, H, D/H] -> [B, 3, D]
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, 3, self.hidden_dim)

        output = self.out_proj(context)  # [B, 3, D]

        output = self.ln(stacked_features + output)  # [B, 3, D]

        enhanced_features = {
            "metaphor": output[:, 0, :],  # [B, D]
            "intention": output[:, 1, :],
            "offensive": output[:, 2, :],
        }

        return enhanced_features


class ConditionalCascadeClassifier(nn.Module):
    """Decode the three ordered tasks and classify sentiment independently."""

    def __init__(self, hidden_dim=1024):
        super(ConditionalCascadeClassifier, self).__init__()
        self.hidden_dim = hidden_dim

        self.causal_self_attention = CausalSelfAttention(hidden_dim=hidden_dim, num_heads=8, dropout=0.1)

        self.metaphor_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2),
        )

        self.intention_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 5),
        )

        self.offensive_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 4),
        )

        self.sentiment_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 7),
        )

    def forward(self, task_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        enhanced_features = self.causal_self_attention(
            {
                "metaphor": task_features["metaphor"],
                "intention": task_features["intention"],
                "offensive": task_features["offensive"],
            }
        )

        metaphor_logits = self.metaphor_classifier(enhanced_features["metaphor"])
        intention_logits = self.intention_classifier(enhanced_features["intention"])
        offensive_logits = self.offensive_classifier(enhanced_features["offensive"])

        sentiment_logits = self.sentiment_classifier(task_features["sentiment"])

        return {
            "metaphor": metaphor_logits,
            "intention": intention_logits,
            "offensive": offensive_logits,
            "sentiment": sentiment_logits,
        }


class RaCOSModel(nn.Module):
    """KERNEL-M3 main model. The class name is retained from the training code."""

    def __init__(self, hidden_dim=1024):
        super(RaCOSModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.img_proj = nn.Linear(512, hidden_dim)
        self.text_proj = nn.Linear(768, hidden_dim)
        self.gemini_proj = nn.Linear(768, hidden_dim)
        self.memory_proj = nn.Linear(768, hidden_dim)
        self.stage1_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.1), nn.LayerNorm(hidden_dim)
        )
        self.stage2_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.1), nn.LayerNorm(hidden_dim)
        )
        self.stage3_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.ReLU(), nn.Dropout(0.1), nn.LayerNorm(hidden_dim)
        )
        self.memory_attention = MemoryAttention(hidden_dim)
        self.confidence_net = CAC_Net(knowledge_dim=hidden_dim, context_dim=hidden_dim)
        self.moe_router = ConditionalMoERouter(hidden_dim, num_experts=4)
        self.cascade_classifier = ConditionalCascadeClassifier(hidden_dim)
        self.focal_loss = FocalLoss(alpha=2.0, gamma=3.0)
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")

    def forward(self, batch_data):
        img_features = batch_data["img_features"]
        text_features = batch_data["text_features"]
        gemini_image_features = batch_data["gemini_image_features"]
        gemini_text_features = batch_data["gemini_text_features"]
        gemini_mix_features = batch_data["gemini_mix_features"]
        memory_features = batch_data["memory_features"]
        text_mask = torch.sum(text_features.abs(), dim=-1) > 0
        img_proj = self.img_proj(img_features)
        text_proj = self.text_proj(text_features)
        gemini_image_proj = self.gemini_proj(gemini_image_features)
        gemini_text_proj = self.gemini_proj(gemini_text_features)
        gemini_mix_proj = self.gemini_proj(gemini_mix_features)
        batch_size, max_tokens, memory_dim_raw = memory_features.shape
        memory_proj = self.memory_proj(memory_features.view(-1, memory_dim_raw))
        memory_proj = memory_proj.view(batch_size, max_tokens, self.hidden_dim)

        stage1_input = torch.cat([text_proj, gemini_text_proj], dim=-1)
        stage1_output = self.stage1_fusion(stage1_input)
        text_weight = text_mask.float().unsqueeze(-1)
        stage1_output = stage1_output * text_weight + text_proj * (1 - text_weight)
        stage1_output = stage1_output + text_proj
        stage2_input = torch.cat([img_proj, gemini_image_proj], dim=-1)
        stage2_output = self.stage2_fusion(stage2_input)
        stage2_output = stage2_output + img_proj
        stage3_input = torch.cat([stage1_output, stage2_output, gemini_mix_proj], dim=-1)
        stage3_output = self.stage3_fusion(stage3_input)
        stage3_output = stage3_output + stage1_output + stage2_output

        dynamic_confidence = self.confidence_net(memory_proj, stage3_output)
        enhanced_features = self.memory_attention(stage3_output, memory_proj, dynamic_confidence)

        task_cot_conclusions = batch_data["task_cot_conclusions"]
        task_features = self.moe_router(enhanced_features, task_cot_conclusions)
        logits = self.cascade_classifier(task_features)
        outputs = {"logits": logits, "enhanced_features": enhanced_features}
        if "human_hard_labels" in batch_data:
            outputs["loss"] = self._compute_loss(
                batch_data, logits, enhanced_features, task_cot_conclusions, dynamic_confidence
            )
        return outputs

    def _compute_loss(
        self, batch_data, logits, enhanced_features, task_cot_conclusions, dynamic_confidence
    ):
        human_hard_labels = batch_data["human_hard_labels"]
        task_cot_onehot_labels = batch_data["task_cot_onehot_labels"]
        total_loss = 0.0
        task_configs = [("metaphor", 0), ("intention", 1), ("offensive", 2), ("sentiment", 3)]
        for task_name, label_idx in task_configs:
            human_labels = human_hard_labels[:, label_idx]
            human_focal_loss = self.focal_loss(logits[task_name], human_labels)
            task_cot_onehot = task_cot_onehot_labels[task_name]
            log_probs = F.log_softmax(logits[task_name], dim=-1)
            cot_kl_loss = self.kl_loss(log_probs, task_cot_onehot)

            if task_name == "offensive":
                task_loss = 2.5 * human_focal_loss + 0.3 * cot_kl_loss
            elif task_name == "metaphor":
                task_loss = 2.0 * human_focal_loss + 0.3 * cot_kl_loss
            else:
                task_loss = human_focal_loss + 0.3 * cot_kl_loss

            total_loss += task_loss
        memory_features = batch_data["memory_features"]

        memory_align_loss = 0.0
        batch_size = enhanced_features.size(0)
        # Preserve the original initialization order. This projection is created
        # after the optimizer and stays fixed during training.
        if not hasattr(self, "memory_align_proj"):
            self.memory_align_proj = (
                nn.Linear(self.hidden_dim, 768).to(enhanced_features.device).requires_grad_(False)
            )
        for i in range(batch_size):
            valid_indices = dynamic_confidence[i].squeeze(-1) > 0.1
            if valid_indices.sum() > 0:
                valid_memory = memory_features[i][valid_indices]
                projected_features = self.memory_align_proj(enhanced_features[i : i + 1])
                projected_features = projected_features.expand(valid_memory.size(0), -1)
                valid_confidence = dynamic_confidence[i][valid_indices]
                align_loss = ((projected_features - valid_memory) ** 2 * valid_confidence).mean()
                memory_align_loss += align_loss
        memory_align_loss = memory_align_loss / batch_size if batch_size > 0 else 0.0
        total_loss += 0.1 * memory_align_loss
        return total_loss


def create_model(hidden_dim=1024, state_dict=None):
    model = RaCOSModel(hidden_dim=hidden_dim)
    if state_dict is not None:
        # A trained checkpoint includes the projection created on the first loss call.
        if "memory_align_proj.weight" in state_dict:
            model.memory_align_proj = nn.Linear(hidden_dim, 768).requires_grad_(False)
        model.load_state_dict(state_dict, strict=True)
    return model
