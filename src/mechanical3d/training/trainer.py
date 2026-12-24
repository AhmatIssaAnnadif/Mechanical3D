"""Short, reusable optimizer engine. Equal weight per nonempty microbatch.
Checkpoint only at accumulation-window boundaries; no dataset access.
"""
import math
import os
from pathlib import Path
import torch
from .losses import KEYS, training_objective

DEFAULTS = dict(lr=3e-4, weight_decay=1e-4, accumulation=2, clip_norm=1., lambda_geo=.1, lambda_smooth=.01, seed=2026)

class Trainer:
    def __init__(self, model, *, amp=False, config=None):
        self.config = dict(DEFAULTS if config is None else config)
        if set(self.config) != set(DEFAULTS): raise ValueError('Config keys differ')
        c=self.config
        if type(c['accumulation']) is not int or c['accumulation']<1 or any(not math.isfinite(c[k]) or c[k]<0 for k in ('lr','weight_decay','clip_norm','lambda_geo','lambda_smooth')) or min(c['lr'],c['clip_norm'])<=0: raise ValueError('Invalid training configuration')
        self.model=model; self.device=next(model.parameters()).device
        self.amp=bool(amp)
        if self.amp and self.device.type!='cuda': raise ValueError('AMP FP16 requires CUDA')
        self.optimizer=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        self.scaler=torch.amp.GradScaler('cuda', enabled=self.amp, init_scale=1024.)
        self.windows=0; self.steps=0; self.microbatches=0; self.empty=0; self.overflows=0

    def train_window(self, batches):
        batches=list(batches)
        if not 1<=len(batches)<=self.config['accumulation']: raise ValueError('Invalid accumulation window')
        self.model.train(); self.optimizer.zero_grad(set_to_none=True)
        rows=[]; accepted=0; c=self.config
        try:
            for b in batches:
                a={k:b[k].to(self.device) for k in KEYS}
                y=b['depth_ref_pseudo'].to(self.device); w=b['supervision_weight'].to(self.device)
                with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.amp):
                    loss,terms,o,pairs=training_objective(self.model,a,y,w,lambda_geo=c['lambda_geo'],lambda_smooth=c['lambda_smooth'])
                if not torch.isfinite(loss) or any(not torch.isfinite(t.value) for t in terms.values()): raise FloatingPointError('Nonfinite loss')
                count=int(terms['supervised'].count.item()); row={'total':float(loss.detach()), 'terms':{k:dict(value=float(t.value.detach()),numerator=float(t.numerator.detach()),denominator=float(t.denominator.detach()),count=int(t.count.detach())) for k,t in terms.items()},'target_pixels':int((w>0).sum()),'used':bool(count)}
                rows.append(row)
                if count:
                    # Normalize after unscale by actual accepted count, including partial windows.
                    self.scaler.scale(loss).backward(); accepted+=1
                del loss,terms,o,pairs,a,y,w
            updated=False; overflow=False; norm=None
            if accepted:
                self.scaler.unscale_(self.optimizer)
                params=[p for p in self.model.parameters() if p.requires_grad]
                if any(p.grad is None for p in params): raise RuntimeError('Missing gradient')
                finite=all(torch.isfinite(p.grad).all().item() for p in params)
                if finite:
                    for p in params: p.grad.div_(accepted)
                    norm=float(torch.nn.utils.clip_grad_norm_(params,c['clip_norm'],error_if_nonfinite=True))
                    self.scaler.step(self.optimizer); self.scaler.update(); updated=True
                    if not all(torch.isfinite(p).all().item() for p in params): raise FloatingPointError('Nonfinite parameters after step; discard run')
                elif self.amp:
                    # unscale_ registered inf; scaler skips optimizer step.
                    self.scaler.step(self.optimizer); self.scaler.update(); overflow=True
                else: raise FloatingPointError('Nonfinite FP32 gradient')
            self.windows+=1; self.microbatches+=len(batches); self.empty+=len(batches)-accepted
            self.steps+=int(updated); self.overflows+=int(overflow)
            return dict(window=self.windows,optimizer_steps=self.steps,accepted=accepted,empty=len(batches)-accepted,updated=updated,overflow=overflow,gradient_norm_before_clip=norm,scale=float(self.scaler.get_scale()),microbatches=rows)
        finally: self.optimizer.zero_grad(set_to_none=True)

    def save(self, path, provenance):
        if any(p.grad is not None for p in self.model.parameters()): raise RuntimeError('Checkpoint requires clean window boundary')
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
        payload=dict(format_version=1,config=self.config,amp=self.amp,device_type=self.device.type,provenance=provenance,model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),scaler=self.scaler.state_dict(),counters={k:getattr(self,k) for k in ('windows','steps','microbatches','empty','overflows')},cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else None)
        try: torch.save(payload,tmp); os.replace(tmp,path)
        finally:
            if tmp.exists(): tmp.unlink()

    def restore(self,path,provenance):
        p=torch.load(path,map_location='cpu',weights_only=True)
        if (p['format_version'],p['config'],p['amp'],p['device_type'],p['provenance'])!=(1,self.config,self.amp,self.device.type,provenance): raise ValueError('Checkpoint provenance or configuration mismatch')
        self.model.load_state_dict(p['model'],strict=True); self.optimizer.load_state_dict(p['optimizer']); self.scaler.load_state_dict(p['scaler'])
        for k in ('windows','steps','microbatches','empty','overflows'): setattr(self,k,int(p['counters'][k]))
        torch.set_rng_state(p['cpu_rng']);
        if self.device.type=='cuda': torch.cuda.set_rng_state(p['cuda_rng'],self.device)
        self.optimizer.zero_grad(set_to_none=True)
