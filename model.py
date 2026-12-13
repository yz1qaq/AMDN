"""AMDN model definition. See README.md for the input contract."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

Tensor = torch.Tensor


@dataclass
class AMDNOutput:
    loss: Optional[Tensor] = None
    metaphor_logits: Optional[Tensor] = None
    sentiment_logits: Optional[Tensor] = None
    intensity_logits: Optional[Tensor] = None
    similarities: Optional[Tensor] = None
    gaps: Optional[Tensor] = None
    confidences: Optional[Tensor] = None
    view_attention: Optional[Tensor] = None
    final_weights: Optional[Tensor] = None
    lower: Optional[Tensor] = None
    upper: Optional[Tensor] = None
    boundary_loss: Optional[Tensor] = None
    fused_features: Optional[Tensor] = None


def masked_mean(sequence: Tensor, attention_mask: Tensor) -> Tensor:
    mask = attention_mask.to(dtype=sequence.dtype).unsqueeze(-1)
    denominator = mask.sum(dim=1).clamp_min(1.0)
    return (sequence * mask).sum(dim=1) / denominator


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad = False


class DualCLIPEncoder(nn.Module):

    def __init__(
        self,
        clip_model_name_or_path: str,
        *,
        frozen_clip_name_or_path: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        frozen_path = frozen_clip_name_or_path or clip_model_name_or_path
        self.frozen_clip = AutoModel.from_pretrained(
            frozen_path, local_files_only=local_files_only
        )
        self.trainable_clip = AutoModel.from_pretrained(
            clip_model_name_or_path, local_files_only=local_files_only
        )
        self._validate_clip_interface(self.frozen_clip, "frozen_clip")
        self._validate_clip_interface(self.trainable_clip, "trainable_clip")
        freeze_module(self.frozen_clip)

    @staticmethod
    def _validate_clip_interface(model: nn.Module, model_name: str) -> None:
        required = ("get_image_features", "text_model", "text_projection")
        missing = [name for name in required if not hasattr(model, name)]
        if missing:
            raise TypeError(
                f"{model_name} 缺少 CLIP 所需接口: {missing}。请确认加载的是 CLIPModel 或 ChineseCLIPModel 一类模型。"
            )

    def train(self, mode: bool = True) -> "DualCLIPEncoder":
        super().train(mode)
        self.frozen_clip.eval()
        return self

    @staticmethod
    def _normalize(features: Tensor) -> Tensor:
        return F.normalize(features.float(), p=2, dim=-1)

    @staticmethod
    def _safe_text_features(
        model: nn.Module, input_ids: Tensor, attention_mask: Tensor
    ) -> Tensor:
        text_outputs = model.text_model(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        )
        pooled_output = getattr(text_outputs, "pooler_output", None)
        if pooled_output is None:
            last_hidden_state = getattr(text_outputs, "last_hidden_state", None)
            if last_hidden_state is None:
                raise RuntimeError(
                    "CLIP 文本编码器既没有返回 pooler_output，也没有返回 last_hidden_state，无法生成文本对齐特征。"
                )
            pooled_output = last_hidden_state[:, 0]
        return model.text_projection(pooled_output)

    @torch.no_grad()
    def frozen_similarities(
        self, pixel_values: Tensor, input_ids: Tensor, attention_mask: Tensor
    ) -> Tensor:
        batch_size, num_views, seq_len = input_ids.shape
        if num_views != 3:
            raise ValueError(f"当前模型要求恰好3个文本视角，实际得到 {num_views} 个。")
        image_features = self.frozen_clip.get_image_features(pixel_values=pixel_values)
        image_features = self._normalize(image_features)
        flat_ids = input_ids.reshape(batch_size * num_views, seq_len)
        flat_mask = attention_mask.reshape(batch_size * num_views, seq_len)
        text_features = self._safe_text_features(
            model=self.frozen_clip, input_ids=flat_ids, attention_mask=flat_mask
        )
        text_features = self._normalize(text_features)
        text_features = text_features.reshape(batch_size, num_views, -1)
        similarities = torch.einsum("bd,bvd->bv", image_features, text_features)
        return similarities.clamp(-1.0, 1.0)

    def trainable_features(
        self, pixel_values: Tensor, input_ids: Tensor, attention_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        batch_size, num_views, seq_len = input_ids.shape
        if num_views != 3:
            raise ValueError(f"当前模型要求恰好3个文本视角，实际得到 {num_views} 个。")
        image_features = self.trainable_clip.get_image_features(
            pixel_values=pixel_values
        )
        flat_ids = input_ids.reshape(batch_size * num_views, seq_len)
        flat_mask = attention_mask.reshape(batch_size * num_views, seq_len)
        text_outputs = self.trainable_clip.text_model(
            input_ids=flat_ids, attention_mask=flat_mask, return_dict=True
        )
        text_tokens = text_outputs.last_hidden_state
        text_tokens = text_tokens.reshape(
            batch_size, num_views, seq_len, text_tokens.size(-1)
        )
        return (image_features, text_tokens)


class AnchorGapEstimator(nn.Module):

    def __init__(self, *, gap_mode: str) -> None:
        super().__init__()
        if gap_mode not in {"directional", "absolute"}:
            raise ValueError("gap_mode 必须为 'directional' 或 'absolute'。")
        self.gap_mode = gap_mode

    def forward(self, similarities: Tensor) -> Tensor:
        if similarities.ndim != 2 or similarities.size(1) != 3:
            raise ValueError("similarities 必须为 [B, 3]。")
        anchor = similarities[:, 0:1]
        target = similarities[:, 1:3]
        difference = anchor - target
        if self.gap_mode == "directional":
            gaps = F.relu(difference) / 2.0
        else:
            gaps = difference.abs() / 2.0
        return gaps.clamp(0.0, 1.0)


class AdaptiveConfidenceInterval(nn.Module):

    def __init__(
        self,
        *,
        initial_lower: float,
        initial_upper: float,
        initial_temperature: float,
        min_bandwidth: float,
    ) -> None:
        super().__init__()
        if not 0.0 < initial_lower < initial_upper < 1.0:
            raise ValueError("必须满足 0 < initial_lower < initial_upper < 1。")
        if not 0.0 <= min_bandwidth < 1.0:
            raise ValueError("min_bandwidth 必须位于 [0, 1) 内。")
        self.min_bandwidth = float(min_bandwidth)
        lower_logit = torch.logit(
            torch.tensor(initial_lower).clamp(0.0001, 1.0 - 0.0001)
        )
        available = max(1.0 - initial_lower - self.min_bandwidth, 0.0001)
        width_ratio = (initial_upper - initial_lower - self.min_bandwidth) / available
        width_ratio = min(max(width_ratio, 0.0001), 1.0 - 0.0001)
        width_logit = torch.logit(torch.tensor(width_ratio))
        temp_target = max(initial_temperature - 1.0, 0.0001)
        raw_temperature = torch.log(torch.expm1(torch.tensor(temp_target)))
        self.lower_logit = nn.Parameter(lower_logit)
        self.width_logit = nn.Parameter(width_logit)
        self.raw_temperature = nn.Parameter(raw_temperature)

    def boundaries(self) -> Tuple[Tensor, Tensor]:
        lower = torch.sigmoid(self.lower_logit)
        remaining = (1.0 - lower - self.min_bandwidth).clamp_min(1e-06)
        upper = lower + self.min_bandwidth + remaining * torch.sigmoid(self.width_logit)
        upper = upper.clamp(max=1.0 - 1e-06)
        return (lower, upper)

    def forward(self, gaps: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        lower, upper = self.boundaries()
        temperature = F.softplus(self.raw_temperature) + 1.0
        left = torch.sigmoid(temperature * (gaps - lower))
        right = torch.sigmoid(temperature * (upper - gaps))
        confidences = left * right
        bandwidth = upper - lower
        bandwidth_penalty = F.relu(self.min_bandwidth - bandwidth).pow(2)
        center_penalty = 0.01 * (
            F.relu(0.01 - lower).pow(2) + F.relu(upper - 0.99).pow(2)
        )
        boundary_loss = bandwidth_penalty + center_penalty
        return (confidences, lower, upper, boundary_loss)


class DiscrepancyConfidenceWeighter(nn.Module):

    def __init__(self, *, initial_temperature: float, eps: float = 1e-08) -> None:
        super().__init__()
        if initial_temperature <= 0:
            raise ValueError("initial_temperature 必须大于0。")
        raw = torch.log(torch.expm1(torch.tensor(initial_temperature)))
        self.raw_temperature = nn.Parameter(raw)
        self.eps = float(eps)

    def forward(self, gaps: Tensor, confidences: Tensor) -> Tuple[Tensor, Tensor]:
        temperature = F.softplus(self.raw_temperature).clamp_min(0.0001)
        scores = gaps + torch.log(confidences.clamp_min(self.eps))
        view_attention = F.softmax(scores / temperature, dim=-1)
        final_weights = view_attention * confidences
        return (view_attention, final_weights)


class AnchorGuidedCrossAttention(nn.Module):

    def __init__(
        self, input_dim: int, *, fusion_dim: int, num_heads: int, dropout: float
    ) -> None:
        super().__init__()
        if fusion_dim % num_heads != 0:
            raise ValueError("fusion_dim 必须能够被 num_heads 整除。")
        self.query_projection = nn.Linear(input_dim, fusion_dim)
        self.anchor_projection = nn.Linear(input_dim, fusion_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(fusion_dim)
        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 4, fusion_dim),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(fusion_dim)

    def forward(
        self,
        target_tokens: Tensor,
        anchor_tokens: Tensor,
        target_attention_mask: Tensor,
        anchor_attention_mask: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        query = self.query_projection(target_tokens)
        key_value = self.anchor_projection(anchor_tokens)
        key_padding_mask = ~anchor_attention_mask.bool()
        attended, attention_weights = self.cross_attention(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        enhanced = self.attention_norm(query + attended)
        enhanced = self.output_norm(enhanced + self.ffn(enhanced))
        enhanced = enhanced * target_attention_mask.unsqueeze(-1).to(enhanced.dtype)
        return (enhanced, attention_weights)


class FusionClassifier(nn.Module):

    def __init__(self, *, fusion_dim: int, dropout: float) -> None:
        super().__init__()
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim * 3),
            nn.Linear(fusion_dim * 3, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(fusion_dim),
        )

    def forward(
        self, image_feature: Tensor, view2_feature: Tensor, view3_feature: Tensor
    ) -> Tensor:
        fused = torch.cat([image_feature, view2_feature, view3_feature], dim=-1)
        return self.fusion(fused)


class Task1Head(nn.Module):

    def __init__(self, fusion_dim: int, dropout: float) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, 2),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.classifier(features)


class Task2Head(nn.Module):

    def __init__(self, fusion_dim: int, dropout: float) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.sentiment_classifier = nn.Linear(fusion_dim, 3)
        self.intensity_classifier = nn.Linear(fusion_dim, 3)

    def forward(self, features: Tensor) -> Tuple[Tensor, Tensor]:
        shared = self.shared(features)
        return (self.sentiment_classifier(shared), self.intensity_classifier(shared))


def class_weights(labels: Tensor, num_classes: int, power: float) -> Tensor:
    """Normalize inverse-frequency weights over classes present in the training split."""
    counts = torch.bincount(labels.long().cpu(), minlength=num_classes).double()
    if counts.numel() != num_classes or not labels.numel():
        raise ValueError("Expected nonempty, zero-based training labels in range.")
    present = counts > 0
    weights = torch.zeros_like(counts)
    inverse = counts.sum() / (present.sum() * counts[present])
    weights[present] = inverse.pow(power)
    weights[present] /= weights[present].mean()
    return weights.float()


class AMDN(nn.Module):

    def __init__(
        self,
        *,
        clip_model_name_or_path: str = "model/chinese-clip-vit-base-patch16",
        task_type: str = "task1",
        frozen_clip_name_or_path: Optional[str] = None,
        fusion_dim: int,
        num_heads: int,
        dropout: float,
        gap_mode: str,
        initial_lower: float,
        initial_upper: float,
        boundary_temperature: float,
        weight_temperature: float,
        min_bandwidth: float,
        boundary_loss_weight: float,
        intensity_loss_weight: float,
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        task_type = task_type.lower()
        if task_type not in {"task1", "task2"}:
            raise ValueError("task_type 必须为 'task1' 或 'task2'。")
        self.task_type = task_type
        self.boundary_loss_weight = float(boundary_loss_weight)
        self.intensity_loss_weight = float(intensity_loss_weight)
        self.encoder = DualCLIPEncoder(
            clip_model_name_or_path=clip_model_name_or_path,
            frozen_clip_name_or_path=frozen_clip_name_or_path,
            local_files_only=local_files_only,
        )
        text_hidden_dim = int(self.encoder.trainable_clip.text_model.config.hidden_size)
        clip_config = self.encoder.trainable_clip.config
        image_output_dim = int(
            getattr(
                clip_config,
                "projection_dim",
                getattr(
                    getattr(clip_config, "vision_config", None),
                    "projection_dim",
                    fusion_dim,
                ),
            )
        )
        self.image_projection = nn.Sequential(
            nn.LayerNorm(image_output_dim), nn.Linear(image_output_dim, fusion_dim)
        )
        self.gap_estimator = AnchorGapEstimator(gap_mode=gap_mode)
        self.confidence_interval = AdaptiveConfidenceInterval(
            initial_lower=initial_lower,
            initial_upper=initial_upper,
            initial_temperature=boundary_temperature,
            min_bandwidth=min_bandwidth,
        )
        self.view_weighter = DiscrepancyConfidenceWeighter(
            initial_temperature=weight_temperature
        )
        self.view2_cross_attention = AnchorGuidedCrossAttention(
            input_dim=text_hidden_dim,
            fusion_dim=fusion_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.view3_cross_attention = AnchorGuidedCrossAttention(
            input_dim=text_hidden_dim,
            fusion_dim=fusion_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.fusion_classifier = FusionClassifier(
            fusion_dim=fusion_dim, dropout=dropout
        )
        if self.task_type == "task1":
            self.task_head: Union[Task1Head, Task2Head] = Task1Head(
                fusion_dim=fusion_dim, dropout=dropout
            )
        else:
            self.task_head = Task2Head(fusion_dim=fusion_dim, dropout=dropout)

        for name in ("metaphor", "sentiment", "intensity", "joint"):
            self.register_buffer(f"{name}_weights", None, persistent=False)

    def configure_loss(
        self,
        *,
        class_weight_power: float,
        label_smoothing: float,
        focal_gamma: float,
        metaphor_labels: Optional[Tensor] = None,
        sentiment_labels: Optional[Tensor] = None,
        intensity_labels: Optional[Tensor] = None,
        task2_joint_loss_weight: Optional[float] = None,
    ) -> None:
        """Configure once from zero-based labels for the entire training split."""
        if class_weight_power < 0 or focal_gamma < 0 or not 0 <= label_smoothing < 1:
            raise ValueError("Invalid class weight power, focal gamma or label smoothing.")
        device = next(self.task_head.parameters()).device
        if self.task_type == "task1":
            if metaphor_labels is None:
                raise ValueError("Task 1 requires training metaphor labels.")
            self.metaphor_weights = class_weights(metaphor_labels, 2, class_weight_power).to(device)
        else:
            if sentiment_labels is None or intensity_labels is None or sentiment_labels.shape != intensity_labels.shape:
                raise ValueError("Task 2 requires paired training sentiment and intensity labels.")
            if task2_joint_loss_weight is None or task2_joint_loss_weight < 0:
                raise ValueError("Task 2 requires a nonnegative task2_joint_loss_weight.")
            self.sentiment_weights = class_weights(sentiment_labels, 3, class_weight_power).to(device)
            self.intensity_weights = class_weights(intensity_labels, 3, class_weight_power).to(device)
            pairs = sentiment_labels.long() * 3 + intensity_labels.long()
            self.joint_weights = class_weights(pairs, 9, class_weight_power).to(device)
            self.task2_joint_loss_weight = task2_joint_loss_weight
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma

    def _focal_loss(self, logits: Tensor, labels: Tensor, weights: Optional[Tensor]) -> Tensor:
        if weights is None:
            raise RuntimeError("Call configure_loss with training labels before passing batch labels.")
        labels = labels.long()
        ce = F.cross_entropy(
            logits, labels, weight=weights, label_smoothing=self.label_smoothing, reduction="none"
        )
        if self.focal_gamma == 0:
            return ce.mean()
        p_true = F.softmax(logits.float(), dim=-1).gather(1, labels[:, None]).squeeze(1)
        return ((1.0 - p_true).pow(self.focal_gamma) * ce.float()).mean()

    def forward(
        self,
        pixel_values: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        metaphor_labels: Optional[Tensor] = None,
        sentiment_labels: Optional[Tensor] = None,
        intensity_labels: Optional[Tensor] = None,
    ) -> AMDNOutput:
        self._validate_inputs(input_ids, attention_mask)
        similarities = self.encoder.frozen_similarities(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        gaps = self.gap_estimator(similarities)
        confidences, lower, upper, boundary_loss = self.confidence_interval(gaps)
        view_attention, final_weights = self.view_weighter(
            gaps=gaps, confidences=confidences
        )
        image_feature_raw, text_tokens = self.encoder.trainable_features(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        image_feature = self.image_projection(image_feature_raw.float())
        anchor_tokens = text_tokens[:, 0]
        view2_tokens = text_tokens[:, 1]
        view3_tokens = text_tokens[:, 2]
        anchor_mask = attention_mask[:, 0]
        view2_mask = attention_mask[:, 1]
        view3_mask = attention_mask[:, 2]
        enhanced_view2_tokens, _ = self.view2_cross_attention(
            target_tokens=view2_tokens,
            anchor_tokens=anchor_tokens,
            target_attention_mask=view2_mask,
            anchor_attention_mask=anchor_mask,
        )
        enhanced_view3_tokens, _ = self.view3_cross_attention(
            target_tokens=view3_tokens,
            anchor_tokens=anchor_tokens,
            target_attention_mask=view3_mask,
            anchor_attention_mask=anchor_mask,
        )
        enhanced_view2 = masked_mean(enhanced_view2_tokens, view2_mask)
        enhanced_view3 = masked_mean(enhanced_view3_tokens, view3_mask)
        weighted_view2 = enhanced_view2 * final_weights[:, 0:1]
        weighted_view3 = enhanced_view3 * final_weights[:, 1:2]
        fused_features = self.fusion_classifier(
            image_feature=image_feature,
            view2_feature=weighted_view2,
            view3_feature=weighted_view3,
        )
        if self.task_type == "task1":
            metaphor_logits = self.task_head(fused_features)
            loss = None
            if metaphor_labels is not None:
                classification_loss = self._focal_loss(
                    metaphor_logits, metaphor_labels, self.metaphor_weights
                )
                loss = classification_loss + self.boundary_loss_weight * boundary_loss
            return AMDNOutput(
                loss=loss,
                metaphor_logits=metaphor_logits,
                similarities=similarities,
                gaps=gaps,
                confidences=confidences,
                view_attention=view_attention,
                final_weights=final_weights,
                lower=lower,
                upper=upper,
                boundary_loss=boundary_loss,
                fused_features=fused_features,
            )
        sentiment_logits, intensity_logits = self.task_head(fused_features)
        loss = None
        if sentiment_labels is not None and intensity_labels is not None:
            sentiment_loss = self._focal_loss(sentiment_logits, sentiment_labels, self.sentiment_weights)
            intensity_loss = self._focal_loss(intensity_logits, intensity_labels, self.intensity_weights)
            joint_logits = (sentiment_logits.unsqueeze(2) + intensity_logits.unsqueeze(1)).reshape(-1, 9)
            joint_labels = sentiment_labels.long() * 3 + intensity_labels.long()
            joint_loss = self._focal_loss(joint_logits, joint_labels, self.joint_weights)
            loss = (
                sentiment_loss
                + self.intensity_loss_weight * intensity_loss
                + self.task2_joint_loss_weight * joint_loss
                + self.boundary_loss_weight * boundary_loss
            )
        return AMDNOutput(
            loss=loss,
            sentiment_logits=sentiment_logits,
            intensity_logits=intensity_logits,
            similarities=similarities,
            gaps=gaps,
            confidences=confidences,
            view_attention=view_attention,
            final_weights=final_weights,
            lower=lower,
            upper=upper,
            boundary_loss=boundary_loss,
            fused_features=fused_features,
        )

    @staticmethod
    def _validate_inputs(input_ids: Tensor, attention_mask: Tensor) -> None:
        if input_ids.ndim != 3:
            raise ValueError(
                f"input_ids 应为 [B, 3, L]，实际形状为 {tuple(input_ids.shape)}。"
            )
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask 必须与 input_ids 形状完全一致。")
        if input_ids.size(1) != 3:
            raise ValueError("文本视角数量必须为3，顺序为 literal/social/symbolic。")
