"""DEM-only baseline helpers."""
import numpy as np
def dem_prediction(future,norm):
    s=norm["future_dem_sequence"]; i=s["features"].index("dem_slope_30m")
    return future[...,i:i+1]*float(s["std"][i])+float(s["mean"][i])
def metrics(y,p):
    y=np.asarray(y).ravel(); p=np.asarray(p).ravel(); e=np.abs(p-y)
    return {"mae":float(e.mean()),"rmse":float(np.sqrt(np.mean((p-y)**2))),
            "median_ae":float(np.median(e)),"p95_ae":float(np.percentile(e,95))}
def hills(y,p,t=3.):
    y=np.asarray(y).ravel()>=t; p=np.asarray(p).ravel()>=t
    tp=int((y&p).sum()); fp=int((~y&p).sum()); fn=int((y&~p).sum()); tn=int((~y&~p).sum())
    pr=tp/(tp+fp) if tp+fp else 0.; rc=tp/(tp+fn) if tp+fn else 0.
    f=2*pr*rc/(pr+rc) if pr+rc else 0.
    return {"precision":pr,"recall":rc,"f1":f,"tp":tp,"fp":fp,"fn":fn,"tn":tn}
