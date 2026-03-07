import torch
import torch.nn as nn
import torch.nn.functional as F
# from audtorch.metrics.functional import pearsonr

class Loss(nn.Module):
    def __init__(self, t, Nlabel, device):
        super(Loss, self).__init__()


        self.Nlabel = Nlabel
        self.t = t
        self.device = device
        self.CE = nn.CrossEntropyLoss(reduction="sum")
        self.mse = nn.MSELoss()
        self.loss_fn = nn.KLDivLoss(reduction='mean')

    def wmse_loss(self,input, target, weight, reduction='mean'):
        ret = (torch.diag(weight).mm(target - input)) ** 2
        ret = torch.mean(ret)
        return ret



    def cont_loss(self,S,V,inc_V_ind,inc_labels,inc_L_ind,alpha,beta):
        if isinstance(S,list):
            S = torch.stack(S,1) #[n v d]

        if isinstance(V,list):
            V = torch.stack(V,1) #[n v d]
        loss_view_temp=0
        loss_Cont_temp=0
        n = S.size(0)
        v = S.size(1)
        d=S.size(-1)
        if n == 1:
            return 0
        valid_labels_sum = torch.matmul(inc_L_ind.float(), inc_L_ind.float().T)  # [n, n] 样本间标签同时不缺失的元素设为1,计算两样本不缺失视图的数量
        labels = (torch.matmul(inc_labels, inc_labels.T) / (valid_labels_sum + 1e-9)).fill_diagonal_(0)  # 标签相关性矩阵（n,n）

        x = F.normalize(S, p=2, dim=-1)  # 对最后一个维度进行l2归一化
        x = x.transpose(0, 1)  # [v,n,d]
        x_T = torch.transpose(x, -1, -2)  # [v,d,n]   
        sim = (1 + torch.matmul(x, x_T)) / 2  # [v, n, n]                  
        sim =torch.matmul(x, x_T)                                                  
        sim[sim > 1] = 1
  
        assert torch.sum(torch.isnan(labels)).item() == 0
        assert torch.sum(torch.isnan(sim)).item() == 0

        for i in range(len(sim)):
            vaild_ind_ij = inc_V_ind[:,i].mul(inc_V_ind[:,i].T).unsqueeze(-1)                                         
            loss_ij = (sim[i]-labels).square().mul(vaild_ind_ij).sum()                           
            loss_view_temp += loss_ij/(d*vaild_ind_ij.sum()+1e-10)

        for i in range(S.size(0)):
            loss_Cont_temp += self.forward_contrast(S[i], V[i], inc_V_ind[i,:])
        

        loss_Cont=alpha*loss_Cont_temp+beta*loss_view_temp
        return loss_Cont

        
    def forward_contrast(self, si, vi, wei):
        si = si[wei.bool()]
        vi = vi[wei.bool()]
        n = si.size(0)
        N = 2 * n
        if n <= 1:
            return 0
        si = F.normalize(si, p=2, dim=1)
        vi = F.normalize(vi, p=2, dim=1)
        if si.shape[0]<=1 and vi.shape[0]<=1:
            return 0

        svi = torch.cat((si, vi), dim=0)

        sim = torch.matmul(svi, svi.T)

        pos_mask = torch.zeros((N, N),device=sim.device)
        pos_mask[:n,:n] = torch.ones((n, n),device=sim.device)
        neg_mask = 1-pos_mask
        pos_mask = pos_mask.fill_diagonal_(0)
        neg_mask = neg_mask.fill_diagonal_(0)
        pos_pairs = sim.masked_select(pos_mask.bool())
        neg_pairs = sim.masked_select(neg_mask.bool())

        loss = (neg_pairs).square().mean()-(((pos_pairs+1+1e-6)/2).mean())


        assert torch.sum(torch.isnan(loss)).item() == 0
        return loss/2


 
    def weighted_BCE_loss(self,target_pre,sub_target,inc_L_ind,reduction='mean'):
        assert torch.sum(torch.isnan(torch.log(target_pre))).item() == 0
        assert torch.sum(torch.isnan(torch.log(1 - target_pre + 1e-5))).item() == 0

        res=torch.abs((sub_target.mul(torch.log(target_pre + 1e-5)) \
                                                + (1-sub_target).mul(torch.log(1 - target_pre + 1e-5))).mul(inc_L_ind))

        if reduction=='mean':
            return torch.sum(res)/torch.sum(inc_L_ind)
        elif reduction=='sum':
            return torch.sum(res)
        elif reduction=='none':
            return res



    




