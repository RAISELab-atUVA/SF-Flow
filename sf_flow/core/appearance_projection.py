"""Bounded appearance targets and spatially weighted spectral RMS projection.

All image intensities and fitted coefficients use model units [-1,1].
No paired image or segmentation predictor is used to fit the target.
"""
import math
import torch
from torch.nn import functional as F
from sf_flow.core.adaptive_spectral import ResidualBudgetController, residual_ball_projection


def lowpass(x,h):
    return torch.fft.irfft2(torch.fft.rfft2(x,norm='ortho')*h,s=x.shape[-2:],norm='ortho')


def gaussian(x,sigma):
    if sigma==0:return x
    radius=math.ceil(3*sigma)
    t=torch.arange(-radius,radius+1,device=x.device,dtype=x.dtype)
    k=torch.exp(-t.square()/(2*sigma*sigma));k=k/k.sum()
    c=x.shape[1]
    x=F.conv2d(F.pad(x,(radius,radius,0,0),mode='replicate'),k.reshape(1,1,1,-1).expand(c,1,1,-1),groups=c)
    return F.conv2d(F.pad(x,(0,0,radius,radius),mode='replicate'),k.reshape(1,1,-1,1).expand(c,1,-1,1),groups=c)


def cg_solve(operator,rhs,iterations=100,tolerance=2e-6):
    x=torch.zeros_like(rhs);r=rhs.clone();p=r.clone()
    dims=tuple(range(1,r.ndim))
    rr=r.square().sum(dims,keepdim=True)
    initial=rr.clone()
    for _ in range(iterations):
        active=rr>initial*tolerance**2+1e-22
        if not bool(active.any()):break
        ap=operator(p)
        alpha=torch.where(active,rr/(p*ap).sum(dims,keepdim=True).clamp_min(1e-30),0.)
        x=x+alpha*p;r=r-alpha*ap
        new=r.square().sum(dims,keepdim=True)
        beta=torch.where(active,new/rr.clamp_min(1e-30),0.)
        p=r+beta*p;rr=new
    return x


@torch.no_grad()
def weighted_projection(anchor,target,h,weight,epsilon):
    """Minimum displacement with RMS(weight*L(x-target)) <= epsilon.

    CG solves (I+lambda L W² L)d=-lambda L W² L(anchor-target).
    Bisection finds a per-image multiplier. Feasibility and stationarity are checked.
    """
    x=anchor.float() if anchor.dtype!=torch.float64 else anchor
    y=target.to(x);h=h.to(x);weight=weight.to(x)
    eps=torch.as_tensor(epsilon,device=x.device,dtype=x.dtype).expand(x.shape[0])
    if not bool((eps>0).all()) or not bool(torch.isfinite(eps).all()):raise ValueError('Invalid epsilon')
    def rms(v):return (weight*lowpass(v,h)).square().flatten(1).mean(1).sqrt()
    def normal(v):return lowpass(weight.square()*lowpass(v,h),h)
    residual=x-y;before=rms(residual);active=before>eps
    nres=normal(residual)
    def solve(lam):
        l=lam[:,None,None,None]
        d=cg_solve(lambda v:v+l*normal(v),-l*nres,
            tolerance=1e-10 if x.dtype==torch.float64 else 2e-6)
        return d,rms(residual+d)
    lo=torch.zeros_like(eps);hi=torch.ones_like(eps)
    for _ in range(30):
        _,v=solve(hi);bad=active&(v>eps)
        if not bool(bad.any()):break
        hi=torch.where(bad,hi*2,hi)
    else:raise RuntimeError('Weighted projection could not bracket epsilon')
    for _ in range(20):
        mid=(lo+hi)/2;_,v=solve(mid);bad=v>eps
        lo=torch.where(bad,mid,lo);hi=torch.where(bad,hi,mid)
    lam=torch.where(active,hi,0.);d,after=solve(lam)
    l=lam[:,None,None,None]
    stationarity=(d+l*normal(residual+d)).square().flatten(1).mean(1).sqrt()
    rhs_rms=(l*nres).square().flatten(1).mean(1).sqrt()
    if bool((after>eps+3e-6).any()):raise RuntimeError('Weighted projection failed feasibility')
    if bool((stationarity>2e-5*(1+rhs_rms)).any()):raise RuntimeError('CG stationarity tolerance exceeded')
    return (x+d).to(anchor.dtype),dict(penalty_lambda=lam,epsilon=eps,residual_before=before,
        residual_after=after,correction_rms=d.square().flatten(1).mean(1).sqrt(),stationarity_rms=stationarity)


class AppearanceController(ResidualBudgetController):
    def __init__(self,response,ratio,masks,means,variant,sigma=1.,mean_shift=.03,
                 plane_bound=.02,boundary_floor=.25,**kwargs):
        super().__init__(response,ratio,**kwargs)
        if variant not in ('hard','soft','means','field'):raise ValueError('Unknown target variant')
        self.variant=variant
        means=means.to(masks.device).float()
        if not bool((means[1:]>means[:-1]).all()):raise ValueError('Require ordered material means')
        q=F.one_hot(masks.long(),len(means)).permute(0,3,1,2).float()
        q=gaussian(q,0. if variant=='hard' else sigma)
        self.base=(q*(2*means-1)[None,:,None,None]).sum(1,keepdim=True)
        self.weight=torch.ones_like(self.base)
        gap=(means[1:]-means[:-1]).min()
        # Every class moves by at most 1/4 of the smallest original gap.
        bound=min(float(mean_shift),float(gap)*.25)*2
        self.design=q
        bounds=[bound]*len(means)
        if variant=='field':
            height,width=masks.shape[-2:]
            yy,xx=torch.meshgrid(torch.linspace(-1,1,height,device=masks.device),
                torch.linspace(-1,1,width,device=masks.device),indexing='ij')
            plane=torch.stack([xx,yy])[None].expand(len(masks),-1,-1,-1)
            self.design=torch.cat([q,plane],1);bounds.extend([2*plane_bound]*2)
            edge=torch.zeros_like(masks,dtype=torch.bool)
            dh=masks[:,1:]!=masks[:,:-1];dw=masks[:,:,1:]!=masks[:,:,:-1]
            edge[:,1:]|=dh;edge[:,:-1]|=dh;edge[:,:,1:]|=dw;edge[:,:,:-1]|=dw
            band=F.max_pool2d(edge[:,None].float(),5,stride=1,padding=2)
            self.weight=1-(1-boundary_floor)*gaussian(band,1.)
        self.bounds=torch.tensor(bounds,device=masks.device)[None]
        self.coefficients=torch.zeros(len(masks),len(bounds),device=masks.device)
        self.features=(self.weight*lowpass(self.design,response)).flatten(2)
        self.gram=self.features@self.features.transpose(1,2)/self.features.shape[-1]
        self.eye=torch.eye(len(bounds),device=masks.device)[None]

    @torch.no_grad()
    def fit(self,anchor):
        if self.variant in ('hard','soft'):return self.base
        residual=(self.weight*lowpass(anchor-self.base,self.response)).flatten(2)
        rhs=(self.features@residual.transpose(1,2)).squeeze(-1)/self.features.shape[-1]
        # Regularize to the baseline and previous event: no extra constant field.
        prior,temporal=.01,.05
        matrix=self.gram+(prior+temporal)*self.eye
        rhs=rhs+temporal*self.coefficients
        step=1/torch.linalg.eigvalsh(matrix).amax(1,keepdim=True)
        coeff=self.coefficients.clone()
        for _ in range(80):
            grad=(matrix@coeff[:,:,None]).squeeze(-1)-rhs
            coeff=torch.maximum(torch.minimum(coeff-step*grad,self.bounds),-self.bounds)
        self.coefficients=coeff.detach()
        return self.base+(self.design*coeff[:,:,None,None]).sum(1,keepdim=True)

    @torch.no_grad()
    def project(self,anchor,target,step_index,t):
        fitted=self.fit(anchor)
        _,progress=self.budget(anchor,fitted,t)
        if self.variant=='field':
            projected,values=weighted_projection(anchor,fitted,self.response,self.weight,self.epsilon)
        else:
            projected,values=residual_ball_projection(anchor,fitted,self.response,self.epsilon)
        values.update(initial_residual=self.initial_residual,epsilon_final=self.epsilon_final,
            schedule_progress=torch.full_like(self.epsilon,progress),
            structure_satisfied=values['residual_after']<=self.epsilon+3e-6,
            unweighted_residual_after=lowpass(projected-fitted,self.response).square().flatten(1).mean(1).sqrt(),
            hard_target_residual_after=lowpass(projected-target,self.response).square().flatten(1).mean(1).sqrt(),
            fitted_coefficients=self.coefficients)
        self.events.append((step_index,t,{k:v.detach().cpu().tolist() for k,v in values.items()}))
        return projected
