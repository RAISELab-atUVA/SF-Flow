"""Two-constraint primal-dual endpoint optimization (experimental).

Minimize image displacement with a feature-distribution bound and per-image
spectral residual bounds. Finite iterations do NOT guarantee feasibility.
"""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from sf_flow.core.adaptive_spectral import ResidualBudgetController, _spectral_energy


def regularized_covariance(features, shrinkage=.05, ridge=1e-4):
    features = features.double()
    centered = features - features.mean(0)
    covariance = centered.T @ centered / max(features.shape[0]-1, 1)
    identity = torch.eye(features.shape[1], device=features.device, dtype=features.dtype)
    return ((1-shrinkage)*covariance +
            (shrinkage*covariance.trace()/features.shape[1]+ridge)*identity)


def matrix_sqrt(matrix):
    eig, vectors = torch.linalg.eigh(matrix)
    return (vectors * eig.clamp_min(1e-12).sqrt().unsqueeze(0)) @ vectors.T


def feature_frechet(features, real_mean, real_covariance, real_sqrt):
    features = features.double()
    covariance = regularized_covariance(features)
    middle = real_sqrt @ covariance @ real_sqrt
    # Only the eigenvalues are differentiated; the trace of the square root is
    # invariant to eigenvector choices at repeated eigenvalues.
    cross_trace = torch.linalg.eigvalsh((middle+middle.T)/2).clamp_min(1e-12).sqrt().sum()
    value = ((features.mean(0)-real_mean).square().sum() + covariance.trace()
             + real_covariance.trace() - 2*cross_trace)
    return value.clamp_min(0).float()


class FeatureFidelity(nn.Module):
    def __init__(self, extractor, cache, device, chunk_size=4):
        super().__init__()
        self.extractor = extractor.to(device).eval().requires_grad_(False)
        for name in ('center','basis','real_mean','real_covariance','real_sqrt'):
            self.register_buffer(name,cache[name].to(device))
        self.chunk_size = chunk_size

    def forward(self, images):
        features=[]
        for chunk in images.split(self.chunk_size):
            inputs=(chunk+1)/2
            if inputs.requires_grad:
                values=checkpoint(self.extractor, inputs, use_reentrant=False)
            else:
                values=self.extractor(inputs)
            features.append((values-self.center) @ self.basis)
        return feature_frechet(torch.cat(features), self.real_mean, self.real_covariance, self.real_sqrt)


def solve_two_constraints(anchor, target, response, epsilon, fidelity, fidelity_limit,
                          iterations=12, primal_lr=.01, dual_lr=.2, distance_scale=.1,
                          structure_enabled=True, fidelity_enabled=True,
                          extra_objective=None, image_transform=None):
    """Projected (pixel-domain) primal descent with nonnegative dual ascent.

    Normalized inequalities: spectral_MSE / epsilon² - 1 <= 0, and
    feature_distance / fidelity_limit - 1 <= 0. The only objective is
    normalized squared pixel displacement, plus optional extra_objective(image).
    image_transform parameterizes hard pixel constraints; all objectives and
    feasibility checks use the transformed image, including iterate selection.
    Return minimum-displacement feasible iterate if one exists, otherwise the
    least-violating iterate. Report violations explicitly; no spectral repair
    is applied afterward because it could invalidate the fidelity bound.
    """
    if fidelity_limit<=0 or not math.isfinite(fidelity_limit):
        raise ValueError('Fidelity limit must be positive and finite')
    if iterations<1 or min(primal_lr,dual_lr,distance_scale)<=0:
        raise ValueError('Invalid solver settings')
    if not (structure_enabled or fidelity_enabled):
        raise ValueError('At least one constraint must be enabled')
    with torch.enable_grad():
        a=anchor.detach().float()
        z=a.clamp(-1,1).clone().requires_grad_(True)
        optimizer=torch.optim.Adam([z],lr=primal_lr)
        lambda_s=torch.zeros(a.shape[0],device=a.device)
        lambda_f=torch.zeros((),device=a.device)
        eps=epsilon.detach().float()
        best=None; best_rank=None; best_stats=None
        history=[]

        def quantities():
            image=z if image_transform is None else image_transform(z)
            residual=_spectral_energy(response*torch.fft.rfft2(image-target.float(),norm='ortho'),image.shape)
            distance=.5*((image-a)/distance_scale).square().mean()
            penalty=image.new_zeros(()) if extra_objective is None else extra_objective(image)
            if penalty.ndim != 0:
                raise ValueError('Extra objective must be scalar')
            fid=fidelity(image) if fidelity_enabled else image.new_zeros(())
            return image, residual, distance, penalty, fid, residual/eps.square()-1, fid/fidelity_limit-1

        for iteration in range(iterations+1):
            image,residual,distance,penalty,fid,gs,gf=quantities()
            objective=distance+penalty
            if not bool(torch.isfinite(residual).all() & torch.isfinite(objective) & torch.isfinite(fid)):
                raise FloatingPointError('Non-finite primal-dual objective')
            with torch.no_grad():
                violation=float((gs.clamp_min(0).mean() if structure_enabled else 0)
                                +(gf.clamp_min(0) if fidelity_enabled else 0))
                feasible=bool((not structure_enabled or (gs<=1e-4).all())
                              and (not fidelity_enabled or gf<=1e-4))
                rank=(0,float(objective)) if feasible else (1,violation)
                history.append(dict(iteration=iteration,objective=float(objective),
                    fidelity=float(fid),fidelity_violation=float(gf),
                    max_structure_violation=float(gs.max()),dual_fidelity=float(lambda_f),
                    mean_dual_structure=float(lambda_s.mean()),feasible=feasible))
                if extra_objective is not None:
                    history[-1].update(displacement=float(distance),extra_objective=float(penalty))
                if best_rank is None or rank<best_rank:
                    best_rank=rank; best=image.detach().clone()
                    best_stats=dict(residual_after=residual.sqrt().detach(),
                        fidelity_after=float(fid),fidelity_constraint_satisfied=bool(gf<=1e-4),
                        structure_satisfied=(gs<=1e-4).detach(),
                        selected_iteration=iteration,both_satisfied=feasible)
                if iteration==iterations:
                    break
                # Dual ascent uses the currently observed constraint violations.
                if structure_enabled:
                    lambda_s=(lambda_s+dual_lr*gs.detach()).clamp_min(0)
                if fidelity_enabled:
                    lambda_f=(lambda_f+dual_lr*gf.detach()).clamp_min(0)
            loss=objective+(lambda_s*gs).mean()+lambda_f*gf
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if z.grad is None or not bool(torch.isfinite(z.grad).all()):
                raise FloatingPointError('Non-finite primal gradient')
            optimizer.step()
            with torch.no_grad():
                z.clamp_(-1,1)
    best_stats.update(dual_structure=lambda_s,dual_fidelity=float(lambda_f),history=history,
        fidelity_before=history[0]['fidelity'],fidelity_limit=fidelity_limit,
        correction_rms=(best-a).square().flatten(1).mean(1).sqrt())
    return best.to(anchor.dtype),best_stats


class TwoConstraintController(ResidualBudgetController):
    def __init__(self, response, ratio, fidelity, fidelity_limit, options, **kwargs):
        super().__init__(response,ratio,**kwargs)
        self.fidelity,self.fidelity_limit,self.options=fidelity,fidelity_limit,options
        self.dual_events=[]

    def project(self,anchor,target,step_index,t):
        eps,progress=self.budget(anchor,target,t)
        result,stats=solve_two_constraints(anchor,target,self.response,eps,self.fidelity,
                                          self.fidelity_limit,**self.options)
        initial=_spectral_energy(self.response*torch.fft.rfft2(anchor.float()-target.float(),norm='ortho'),anchor.shape).sqrt()
        values=dict(epsilon=eps,epsilon_final=self.epsilon_final,initial_residual=self.initial_residual,
            residual_before=initial,residual_after=stats['residual_after'],
            correction_rms=stats['correction_rms'],dual_structure=stats['dual_structure'],
            structure_satisfied=stats['structure_satisfied'],schedule_progress=torch.full_like(eps,progress))
        self.events.append((step_index,t,{k:v.detach().cpu().tolist() for k,v in values.items()}))
        self.dual_events.append(dict(step=step_index,t=t,dual_fidelity=stats['dual_fidelity'],
            fidelity_before=stats['fidelity_before'],fidelity_after=stats['fidelity_after'],
            fidelity_limit=stats['fidelity_limit'],fidelity_constraint_satisfied=stats['fidelity_constraint_satisfied'],
            both_satisfied=stats['both_satisfied'],selected_iteration=stats['selected_iteration'],
            iterations=stats['history']))
        return result

    def save(self,path,sample_names,batch_index):
        import json
        from pathlib import Path
        super().save(path,sample_names,batch_index)
        with Path(path).with_name('primal_dual_batch_trace.jsonl').open('a') as handle:
            for row in self.dual_events:
                handle.write(json.dumps(dict(row,batch_index=batch_index),allow_nan=False)+'\n')
