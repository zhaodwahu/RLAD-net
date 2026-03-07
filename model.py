import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear
import torch.nn.init as init
from random import sample
import numpy as np

class encoder(nn.Module):
    def __init__(self, n_dim, dims, n_z):
        super(encoder, self).__init__()
        self.enc_1 = Linear(n_dim, dims[0])
        self.enc_2 = Linear(dims[0], dims[1])
        self.enc_3 = Linear(dims[1], dims[2])
        self.z_layer = Linear(dims[2], n_z)
        self.z_b0 = nn.BatchNorm1d(n_z)

    def forward(self, x):
        enc_h1 = F.relu(self.enc_1(x))
        enc_h2 = F.relu(self.enc_2(enc_h1))
        enc_h3 = F.relu(self.enc_3(enc_h2))
        z = self.z_b0(self.z_layer(enc_h3))
        return z


class decoder(nn.Module):
    def __init__(self, n_dim, dims, n_z):
        super(decoder, self).__init__()
        self.dec_0 = Linear(n_z, n_z)
        self.dec_1 = Linear(n_z, dims[2])
        self.dec_2 = Linear(dims[2], dims[1])
        self.dec_3 = Linear(dims[1], dims[0])
        self.x_bar_layer = Linear(dims[0], n_dim)

    def forward(self, z):
        r = F.relu(self.dec_0(z))
        dec_h1 = F.relu(self.dec_1(r))
        dec_h2 = F.relu(self.dec_2(dec_h1))
        dec_h3 = F.relu(self.dec_3(dec_h2))
        x_bar = self.x_bar_layer(dec_h3)
        return x_bar


class net(nn.Module):

    def __init__(self, n_stacks, n_input, n_z, nLabel,class_freq,num):
        super(net, self).__init__()

        self.training_step = 0
        dims = []
        for n_dim in n_input:

            linshidims = []
            for idim in range(n_stacks - 2):
                linshidim = round(n_dim * 0.8)
                linshidim = int(linshidim)
                linshidims.append(linshidim)
            linshidims.append(1500)
            dims.append(linshidims)

        self.encoder_list = nn.ModuleList([encoder(n_input[i], dims[i], n_z) for i in range(len(n_input))])
        self.decoder_list = nn.ModuleList([decoder(n_input[i], dims[i], 1*n_z) for i in range(len(n_input))])
        self.encoder2_list = nn.ModuleList([encoder(n_input[i], dims[i], n_z) for i in range(len(n_input))])
        self.decoder2_list = nn.ModuleList([decoder(n_input[i], dims[i], 1*n_z) for i in range(len(n_input))])

        self.regression_s = Linear(1*n_z, nLabel)
        self.regression = Linear(1*n_z, nLabel)
        
        self.act = nn.Sigmoid()
        self.nLabel = nLabel
        self.BN = nn.BatchNorm1d(n_z)

        irc_threshold = 50
        eps = 1e-9
        pos = class_freq.float()
        n_samples_t = torch.tensor(float(num), device=pos.device, dtype=pos.dtype)
        neg = n_samples_t - pos

        self.alpha = nn.Parameter(
            torch.tensor(0.1)
        )
        irc = (neg) / (pos+ eps) 
        self.rare_mask = (irc > irc_threshold).float()  
        self.init_bias = (torch.log(irc + eps) / irc_threshold) * self.rare_mask
        self.rare_bias = nn.Parameter(torch.zeros(nLabel))

        with torch.no_grad():
            self.rare_bias.copy_(self.init_bias)  

 

    def forward(self, mul_X, we,mode,sigma,theta):

        batch_size = mul_X[0].shape[0]
        summ = 0
        prop = sigma
        share_zs = []
        if mode =='train':
            for i,X in enumerate(mul_X):
                mask_len = int(prop*X.size(-1))

                st = torch.randint(low=0,high=X.size(-1)-mask_len-1,size=(X.size(0),))
                mask = torch.ones_like(X)
                for j,e in enumerate(mask): 
                    mask[j,st[j]:st[j]+mask_len] = 0
                mul_X[i] = mul_X[i].mul(mask)

                

        for enc_i, enc in enumerate(self.encoder_list):
            z_i = enc(mul_X[enc_i])
            share_zs.append(z_i)
            summ += torch.diag(we[:, enc_i]).mm(z_i)
        wei = 1 / torch.sum(we, 1)
        s_z = torch.diag(wei).mm(summ)
        
        summvz = 0
        viewsp_zs = []
        for enc_i, enc in enumerate(self.encoder2_list):
            z_i = enc(mul_X[enc_i])
            viewsp_zs.append(z_i)
            summvz += torch.diag(we[:, enc_i]).mm(z_i)
        wei = 1 / torch.sum(we, 1)
        v_z = torch.diag(wei).mm(summvz)
                
        share_zs_new=torch.stack(share_zs, 1)
        p_sp = self.regression(F.relu(share_zs_new))

        viewsp_zs_new = torch.stack(viewsp_zs, 1)  


        z_new = viewsp_zs_new.mul(s_z.sigmoid_().unsqueeze(1))
        z= torch.diag(wei).mm((we.unsqueeze(-1) * share_zs_new).sum(1))
        logi = self.regression(F.relu(z_new))
        combined = theta * logi + (1-theta) * p_sp

        logi = torch.diag(wei).mm((we.unsqueeze(-1) * combined).sum(1))
        yLable = torch.sigmoid(logi + self.rare_bias)
        p_sp = self.act(p_sp)
        x_bar_list=[]

        for dec_i, dec in enumerate(self.decoder_list):
            x_bar_list.append(dec(viewsp_zs[dec_i]+share_zs[dec_i]))

        return x_bar_list, yLable, share_zs, viewsp_zs , p_sp



def get_model(n_stacks,n_input,n_z,Nlabel,device,class_freq,num):
    model = net(n_stacks=n_stacks,n_input=n_input,n_z=n_z,nLabel=Nlabel,class_freq=class_freq,num=num).to(device)
    return model




