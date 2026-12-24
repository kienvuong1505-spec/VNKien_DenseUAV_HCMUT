from torch import nn
import torch
from torch.nn import functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, num_classes = 3, size_average=True):
        """
        Focal loss: -alpha * (1 - y_i)^gamma * ce_loss(x_i, y_i)
        :param alpha:   class weights; if a list of length num_classes, per-class weights;
                        if a scalar, sets [alpha, 1-alpha, 1-alpha, ...] (e.g. 0.25 in RetinaNet).
        :param gamma:   focusing parameter for hard/easy examples (e.g. 2 in RetinaNet).
        :param num_classes:  number of classes.
        :param size_average: whether to average (True) or sum (False) the loss.
        """
        super(FocalLoss,self).__init__()
        self.size_average = size_average
        if isinstance(alpha,list):
            assert len(alpha)==num_classes   # per-class weights of shape [num_classes]
            self.alpha = torch.Tensor(alpha)
        else:
            assert alpha<1   # scalar alpha down-weights the first class
            self.alpha = torch.zeros(num_classes)
            self.alpha[0] += alpha
            self.alpha[1:] += (1-alpha) # [alpha, 1-alpha, ..., 1-alpha] of shape [num_classes]

        self.gamma = gamma

    def forward(self, preds, labels):
        """
        Compute focal loss.
        :param preds:   predicted logits, shape [B, N, C] or [B, C]
        :param labels:  target labels, shape [B, N] or [B]
        :return: scalar focal loss
        """
        # assert preds.dim()==2 and labels.dim()==1
        preds = preds.view(-1,preds.size(-1))
        self.alpha = self.alpha.to(preds.device)
        preds_logsoft = F.log_softmax(preds, dim=1) # log_softmax
        preds_softmax = torch.exp(preds_logsoft)    # softmax

        preds_softmax = preds_softmax.gather(1,labels.reshape(-1,1))   # NLL gathering (cross_entropy = log_softmax + nll)
        preds_logsoft = preds_logsoft.gather(1,labels.reshape(-1,1))
        alpha = self.alpha.gather(0,labels.reshape(-1))
        loss = -torch.mul(torch.pow((1-preds_softmax), self.gamma), preds_logsoft)  # focal factor (1 - p_t)^gamma

        loss = torch.mul(alpha, loss.t())
        if self.size_average:
            loss = loss.mean()
        else:
            loss = loss.sum()
        return loss