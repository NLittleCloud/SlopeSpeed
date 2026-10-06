"""Evaluate canonical internal-test checkpoint."""
import torch
from torch.utils.data import DataLoader
from ML.Model2_2.model_v1 import path_config as C
from ML.Model2_2.model_v1.dataset import Model2V1Dataset,load_normalization
from ML.Model2_2.model_v1.model import build_model
from ML.Model2_2.model_v1.train import evaluate
def main():
    d=torch.device("cuda" if torch.cuda.is_available() else "cpu"); n=load_normalization()
    ds=Model2V1Dataset("test",True,True); L=DataLoader(ds,batch_size=64,num_workers=0)
    m=build_model().to(d); x=torch.load(C.MODEL_ROOT/"checkpoints"/"best_model2_2_v1.pt",map_location=d,weights_only=False)
    m.load_state_dict(x["model_state"]); print("epoch",x["epoch"]); print(evaluate(m,L,d,n))
if __name__=="__main__": main()
