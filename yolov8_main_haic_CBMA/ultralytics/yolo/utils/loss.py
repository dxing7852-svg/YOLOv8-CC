# Ultralytics YOLO 🚀, GPL-3.0 license

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .metrics import bbox_iou
from .tal import bbox2dist


class VarifocalLoss(nn.Module):
    # Varifocal loss by Zhang et al. https://arxiv.org/abs/2008.13367
    def __init__(self):
        super().__init__()

    def forward(self, pred_score, gt_score, label, alpha=0.75, gamma=2.0):
        weight = alpha * pred_score.sigmoid().pow(gamma) * (1 - label) + gt_score * label
        with torch.cuda.amp.autocast(enabled=False):
            loss = (F.binary_cross_entropy_with_logits(pred_score.float(), gt_score.float(), reduction='none') *
                    weight).sum()
        return loss


class WIoUv3Loss(nn.Module):
    """
    WIoU-v3 (Wise-IoU v3) Loss Implementation
    Based on the formulas and text description in the image:
    
    Key concepts from the text:
    - L*IoU: monotonically increasing focus coefficient of the original L_WIoU-v1
    - L_IoU: sliding average with momentum m
    - β: degree of outliers in anchor boxes
    - r: non-monotonic focus coefficient constructed using β
    - When β is small: anchor box has high quality, assign smaller gradient gain
    - When β is large: anchor box has low quality, also assign smaller gradient gain
    
    Formulas:
    - L_WIoUv3 = r * L_WIoUv1, where r = β / (δ * α^β - δ)
    - β = L*IoU / L_IoU ∈ [0, +∞)  # L*IoU is L_WIoU-v1, L_IoU is sliding average
    - m = 1 - (m-th root of 0.05)
    - R_WIoU = exp(( (x - x_gt)^2 + (y - y_gt)^2 ) / (W_g^2 + H_g^2)^* )
    - L_WIoU-v1 = R_WIoU * L_IoU
    """
    
    def __init__(self, alpha=2.0, delta=2.0, momentum=0.95):
        super().__init__()
        self.alpha = alpha  # hyperparameter α
        self.delta = delta  # hyperparameter δ
        # Calculate momentum from the formula: m = 1 - (m-th root of 0.05)
        # For practical purposes, we use the provided momentum value
        self.momentum = momentum  # sliding average momentum m
        self.register_buffer('l_wiou_v1_avg', torch.tensor(0.0))  # L_WIoU-v1 sliding average (L_IoU)
        
    def forward(self, pred_bboxes, target_bboxes, eps=1e-7):
        """
        Args:
            pred_bboxes: [N, 4] predicted bounding boxes in xyxy format
            target_bboxes: [N, 4] target bounding boxes in xyxy format
            eps: small value to avoid division by zero
        Returns:
            WIoU-v3 loss
        """
        # Calculate basic IoU
        iou = self._calculate_iou(pred_bboxes, target_bboxes, eps)
        l_iou = 1.0 - iou  # L_IoU = 1 - IoU
        
        # Calculate R_WIoU (Wise IoU weight)
        r_wiou = self._calculate_r_wiou(pred_bboxes, target_bboxes, eps)
        
        # Calculate L_WIoU-v1 (this is L*IoU in the text)
        l_wiou_v1 = r_wiou * l_iou
        
        # Update sliding average of L_WIoU-v1 (this is L_IoU in the text)
        with torch.no_grad():
            if self.l_wiou_v1_avg == 0.0:
                self.l_wiou_v1_avg = l_wiou_v1.mean()
            else:
                self.l_wiou_v1_avg = self.momentum * self.l_wiou_v1_avg + (1 - self.momentum) * l_wiou_v1.mean()
        
        # Ensure sliding average is not zero to avoid numerical issues
        l_wiou_v1_avg = torch.clamp(self.l_wiou_v1_avg, min=eps)
        
        # Calculate β (degree of outliers): β = L*IoU / L_IoU
        # L*IoU is L_WIoU-v1, L_IoU is the sliding average of L_WIoU-v1
        beta = l_wiou_v1 / (l_wiou_v1_avg + eps)
        
        # Calculate non-monotonic focus coefficient r
        # This implements the gradient allocation strategy described in the text:
        # - When β is small (high quality): r is small, smaller gradient gain
        # - When β is large (low quality): r is also small, smaller gradient gain
        r = beta / (self.delta * (self.alpha ** beta) - self.delta + eps)
        
        # Calculate L_WIoU-v3
        l_wiou_v3 = r * l_wiou_v1
        
        return l_wiou_v3.mean()
    
    def _calculate_iou(self, pred_bboxes, target_bboxes, eps=1e-7):
        """Calculate IoU between predicted and target bounding boxes"""
        # Get coordinates
        pred_x1, pred_y1, pred_x2, pred_y2 = pred_bboxes.chunk(4, dim=1)
        target_x1, target_y1, target_x2, target_y2 = target_bboxes.chunk(4, dim=1)
        
        # Calculate intersection
        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)
        
        inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
        
        # Calculate union
        pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
        target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
        union_area = pred_area + target_area - inter_area
        
        # Calculate IoU
        iou = inter_area / (union_area + eps)
        
        return iou.squeeze(1)
    
    def _calculate_r_wiou(self, pred_bboxes, target_bboxes, eps=1e-7):
        """
        Calculate R_WIoU = exp(( (x - x_gt)^2 + (y - y_gt)^2 ) / (W_g^2 + H_g^2)^* )
        
        The * in (W_g^2 + H_g^2)^* likely indicates normalization or a power operation.
        Based on the context, we interpret it as normalization by the diagonal length.
        """
        # Get center coordinates
        pred_x = (pred_bboxes[:, 0] + pred_bboxes[:, 2]) / 2
        pred_y = (pred_bboxes[:, 1] + pred_bboxes[:, 3]) / 2
        target_x = (target_bboxes[:, 0] + target_bboxes[:, 2]) / 2
        target_y = (target_bboxes[:, 1] + target_bboxes[:, 3]) / 2
        
        # Calculate center distance squared
        center_dist_sq = (pred_x - target_x) ** 2 + (pred_y - target_y) ** 2
        
        # Calculate ground truth box dimensions
        gt_w = target_bboxes[:, 2] - target_bboxes[:, 0]
        gt_h = target_bboxes[:, 3] - target_bboxes[:, 1]
        
        # Calculate W_g^2 + H_g^2 (denominator)
        # The * likely indicates normalization by diagonal length or similar
        gt_diag_sq = gt_w ** 2 + gt_h ** 2
        
        # Calculate R_WIoU with proper normalization
        # Normalize by diagonal length to make it scale-invariant
        r_wiou = torch.exp(center_dist_sq / (gt_diag_sq + eps))
        
        return r_wiou


class BboxLoss(nn.Module):

    def __init__(self, reg_max, use_dfl=False, use_wiou_v3=False):
        super().__init__()
        self.reg_max = reg_max
        self.use_dfl = use_dfl
        self.use_wiou_v3 = use_wiou_v3
        if use_wiou_v3:
            self.wiou_v3_loss = WIoUv3Loss()

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        # IoU loss
        weight = torch.masked_select(target_scores.sum(-1), fg_mask).unsqueeze(-1)
        
        if self.use_wiou_v3:
            # Use WIoU-v3 loss
            loss_iou = self.wiou_v3_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask])
            loss_iou = loss_iou * weight.mean()  # Apply weight scaling
        else:
            # Use original CIoU loss
            iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.use_dfl:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.reg_max)
            loss_dfl = self._df_loss(pred_dist[fg_mask].view(-1, self.reg_max + 1), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl

    @staticmethod
    def _df_loss(pred_dist, target):
        # Return sum of left and right DFL losses
        # Distribution Focal Loss (DFL) proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
        tl = target.long()  # target left
        tr = tl + 1  # target right
        wl = tr - target  # weight left
        wr = 1 - wl  # weight right
        return (F.cross_entropy(pred_dist, tl.view(-1), reduction='none').view(tl.shape) * wl +
                F.cross_entropy(pred_dist, tr.view(-1), reduction='none').view(tl.shape) * wr).mean(-1, keepdim=True)
