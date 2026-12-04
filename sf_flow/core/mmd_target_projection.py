"""Soft boundaries and contrast-preserving target shifts for the MMD solver."""
import math
import torch
from sf_flow.core.appearance_projection import gaussian,lowpass
from sf_flow.core.mmd_projection import MMDConstraintController


class TargetMMDController(MMDConstraintController):
    def __init__(self,*args,target_sigma=0.,shared_shift_8bit=0.,**kwargs):
        super().__init__(*args,**kwargs)
        if not math.isfinite(target_sigma) or not 0<=target_sigma<=5:
            raise ValueError('Target sigma must be in [0,5] pixels')
        if not math.isfinite(shared_shift_8bit) or not 0<=shared_shift_8bit<=8:
            raise ValueError('Shared offset bound must be in [0,8] uint8 levels')
        self.sigma=target_sigma
        self.shift_bound=shared_shift_8bit/127.5  # model units [-1,1]
        self.soft_target=None
        self.shift=None

    @torch.no_grad()
    def fit_target(self,anchor,target):
        if self.soft_target is None:
            self.soft_target=gaussian(target.float(),self.sigma)
            self.shift=anchor.new_zeros(anchor.shape[0],dtype=torch.float32)
        if self.shift_bound:
            # Solve mean-square low-pass fitting + .01*s² + .05*(s-s_prev)².
            # All classes share one scalar: their pairwise intensity gaps are fixed.
            direction=lowpass(torch.ones_like(self.soft_target),self.response)
            residual=lowpass(anchor.float()-self.soft_target,self.response)
            rhs=(direction*residual).flatten(1).mean(1)+.05*self.shift
            denom=direction.square().flatten(1).mean(1)+.01+.05
            self.shift=(rhs/denom).clamp(-self.shift_bound,self.shift_bound)
        return self.soft_target+self.shift[:,None,None,None]

    @torch.no_grad()
    def project(self,anchor,target,step_index,t):
        fitted=self.fit_target(anchor,target)
        projected=super().project(anchor,fitted,step_index,t)
        diagnostics=self.events[-1][2]
        diagnostics['shared_shift_8bit']=(self.shift*127.5).cpu().tolist()
        diagnostics['hard_target_residual_after']=lowpass(projected.float()-target.float(),
            self.response).square().flatten(1).mean(1).sqrt().cpu().tolist()
        return projected
