"""Point-wise DEM-residual model for Model2_2 v1."""
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, a, b, d, drop=.1):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(a,b,3,padding=d,dilation=d),nn.BatchNorm1d(b),nn.GELU(),nn.Dropout(drop),
                               nn.Conv1d(b,b,3,padding=d,dilation=d),nn.BatchNorm1d(b),nn.GELU(),nn.Dropout(drop))
        self.skip=nn.Identity() if a==b else nn.Conv1d(a,b,1)
    def forward(self,x): return self.net(x)+self.skip(x)

class Model2V1ResidualTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.past=nn.Sequential(Block(3,64,1),Block(64,96,2),Block(96,128,4),Block(128,128,8))
        self.future=nn.Sequential(Block(5,64,1),Block(64,96,2),Block(96,96,4))
        self.fuse=nn.Sequential(nn.Conv1d(352,192,3,padding=1),nn.GELU(),nn.Dropout(.1),
                                nn.Conv1d(192,128,3,padding=1),nn.GELU(),nn.Dropout(.1),
                                nn.Conv1d(128,64,3,padding=1),nn.GELU(),nn.Conv1d(64,1,1))
    def forward(self,past_sequence,future_dem_sequence):
        p=self.past(past_sequence.transpose(1,2))
        c=torch.cat((p.mean(2),p[:,:,-1]),1).unsqueeze(-1)
        f=self.future(future_dem_sequence.transpose(1,2))
        return self.fuse(torch.cat((f,c.expand(-1,-1,f.shape[-1])),1)).transpose(1,2)

def build_model(): return Model2V1ResidualTCN()
def count_parameters(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
