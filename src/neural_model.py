"""A direct 19-output neural forecast with separate order frequency and order size heads."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from advanced_model import model_features
from cleaning import require
from forecasting import H


def inputs(panel, origin, config):
    base=model_features(panel,origin,{'structural':config['structural']})
    scale=base[0,:,0]
    past=panel.y[:origin].copy()
    no_history=~np.isfinite(past).any(axis=0)
    inherit=no_history&(panel.predecessor>=0)
    past[:,inherit]=past[:,panel.predecessor[inherit]]
    lookback=config['lookback']
    raw=np.full((lookback,len(scale)),np.nan,dtype='float32')
    width=min(lookback,origin)
    raw[-width:]=past[-width:]
    values=np.log1p(np.clip(raw/scale,0,10)).T
    meta=[np.eye(int(values_.max())+1,dtype='float32')[values_] for values_ in
          [panel.family,panel.region,panel.application]]
    history=np.column_stack([np.nan_to_num(values,nan=-1),*meta,
                             np.log1p(scale)/5,no_history,inherit]).astype('float32')
    # Scale dimensioned inputs into comparable ranges for gradient training.
    exog=base.copy()
    exog[:,:,0]=np.log1p(exog[:,:,0])/5
    exog[:,:,17]=np.log1p(exog[:,:,17])/5
    exog[:,:,18]=np.log1p(np.maximum(exog[:,:,18],0))/4
    exog[:,:,19:23]/=np.array([7.,6.,3.,12.],dtype='float32')
    exog[:,:,25]/=H
    if config['structural']:
        exog[:,:,-3]/=120
    exog=np.nan_to_num(exog,nan=-1.).clip(-4.,6.)
    return history,exog.transpose(1,0,2).astype('float32'),scale


class MultiHorizonNet(nn.Module):
    def __init__(self, historic, exog, width, dropout):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(historic,width),nn.LayerNorm(width),nn.SiLU(),
                                   nn.Dropout(dropout),nn.Linear(width,width),nn.SiLU())
        self.decoder=nn.Sequential(nn.Linear(width+exog,width),nn.LayerNorm(width),nn.SiLU(),
                                   nn.Dropout(dropout),nn.Linear(width,width//2),nn.SiLU(),
                                   nn.Linear(width//2,2))

    def forward(self, past, future):
        state=self.encoder(past).unsqueeze(1).expand(-1,H,-1)
        raw=self.decoder(torch.cat([state,future],dim=2))
        likelihood=raw[:,:,0]
        size=F.softplus(raw[:,:,1])
        return torch.sigmoid(likelihood)*size,likelihood,size


def forecast(panel, cutoff, config):
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config.get('threads',2))
    rng=np.random.default_rng(config['seed'])
    history=[]; exog=[]; targets=[]; weights=[]
    for origin in range(18,cutoff,config['stride']):
        length=min(H,cutoff-origin)
        h,x,scale=inputs(panel,origin,config)
        actual=np.full((len(scale),H),np.nan,dtype='float32')
        active=panel.active[origin:origin+length]
        actual[:,:length]=np.where(active,panel.y[origin:origin+length],np.nan).T/scale[:,None]
        keys=np.flatnonzero(np.isfinite(actual).any(axis=1))
        take=rng.choice(keys,min(len(keys),config['samples']),replace=False)
        history.append(h[take]);exog.append(x[take].astype('float16'))
        targets.append(actual[take])
        weights.append(np.asarray(scale[take]**config['volume_weight'] *
                                  2**(-(cutoff-origin)/config['half_life']),dtype='float32'))
    hist=torch.from_numpy(np.concatenate(history))
    dynamic=torch.from_numpy(np.concatenate(exog))
    labels=torch.from_numpy(np.concatenate(targets))
    weight=torch.from_numpy(np.concatenate(weights))
    del history,exog,targets,weights
    weight=weight/weight.mean()
    net=MultiHorizonNet(hist.shape[1],dynamic.shape[-1],config['width'],config['dropout'])
    optim=torch.optim.AdamW(net.parameters(),lr=config['rate'],weight_decay=.002)
    epochs=config['epochs']
    for epoch in range(epochs):
        for group in optim.param_groups:
            group['lr']=config['rate']*(.15+.85*(1+np.cos(np.pi*epoch/epochs))/2)
        for ids in torch.randperm(len(hist)).split(320):
            pred,logits,size=net(hist[ids],dynamic[ids].float())
            raw=labels[ids]
            mask=torch.isfinite(raw)
            y=torch.nan_to_num(raw).clamp(0,10)
            active=y>0
            w=weight[ids,None]*mask
            point=F.smooth_l1_loss(pred,y,reduction='none',beta=config['huber'])
            occur=F.binary_cross_entropy_with_logits(logits,active.float(),reduction='none')
            amount=F.smooth_l1_loss(size,y,reduction='none',beta=.2)
            denom=w.sum().clamp_min(1.)
            loss=((point+.06*occur+.15*active*amount)*w).sum()/denom
            loss=loss+config['bias_penalty']*(((pred-y)*w).sum()/denom).square()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optim.step()
    hist,x,scale=inputs(panel,cutoff,config)
    net.eval()
    with torch.no_grad():
        out=[]
        for first in range(0,len(hist),512):
            pred,_,_=net(torch.from_numpy(hist[first:first+512]),torch.from_numpy(x[first:first+512]))
            out.append(pred.numpy())
    pred=np.concatenate(out).T*scale
    require(np.isfinite(pred).all(),'Neural forecast contains nonfinite values')
    return np.where(panel.active[cutoff:cutoff+H],pred,0)
