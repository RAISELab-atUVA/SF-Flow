"""Terminal two-constraint correction and pre/post-quantization diagnostics."""
import json
from pathlib import Path
import torch

from sf_flow.core.adaptive_spectral import _spectral_energy
from sf_flow.core.mmd_target_projection import TargetMMDController
from sf_flow.core.primal_dual_projection import solve_two_constraints


class TerminalMMDController(TargetMMDController):
    def __init__(self,*args,terminal_enabled,diagnostic_dir,**kwargs):
        super().__init__(*args,**kwargs)
        self.terminal_enabled=terminal_enabled
        self.diagnostic_dir=Path(diagnostic_dir)

    @torch.no_grad()
    def finalize(self,images,target,sample_names,batch_index):
        if len(images)!=self.active_batch_size:
            raise ValueError('Terminal batch differs from trajectory batch')
        # Compare to the continuous valid-range output the ordinary sampler saves.
        anchor=images.clamp(-1,1)
        fitted=self.fit_target(anchor,target)
        eps=anchor.new_full((len(anchor),),self.absolute_final)
        limit=self.fidelity.limit(len(anchor),self.factor)
        stats=None
        if self.terminal_enabled:
            final,stats=solve_two_constraints(anchor,fitted,self.response,eps,
                self.fidelity,limit,**self.options)
        else:
            final=anchor
        final=final.clamp(-1,1)
        if hasattr(self, 'encode_boundary_output'):
            final=self.encode_boundary_output(final)
        encoded=(((final+1)*127.5).add(.5).floor().clamp(0,255)/127.5-1)
        stages={}
        features={}
        for name,image in [('before_terminal',anchor),('final_float',final),('final_uint8',encoded)]:
            feat=self.fidelity.features(image).detach()
            features[name]=feat.cpu()
            residual=_spectral_energy(self.response*torch.fft.rfft2(image.float()-fitted.float(),norm='ortho'),image.shape).sqrt()
            hard=_spectral_energy(self.response*torch.fft.rfft2(image.float()-target.float(),norm='ortho'),image.shape).sqrt()
            mmd=float(self.fidelity.distance(feat))
            stages[name]=dict(residual=residual.cpu().tolist(),hard_target_residual=hard.cpu().tolist(),
                structure_satisfied=(residual.square()/eps.square()-1<=1e-4).cpu().tolist(),
                prefix_mmd_squared=mmd,prefix_mmd_satisfied=mmd/limit-1<=1e-4)
            if getattr(self, 'boundary', None) is not None:
                stages[name].update(self.boundary.audit(image))
        payload=dict(batch_index=batch_index,sample_names=list(sample_names),batch_size=len(anchor),
            completed_before=len(self.fidelity.history),terminal_enabled=self.terminal_enabled,
            epsilon_final=self.absolute_final,fidelity_limit=limit,stages=stages,
            selected_iteration=stats['selected_iteration'] if stats else None,
            solver_both_satisfied=stats['both_satisfied'] if stats else None,
            correction_rms=(final-anchor).square().flatten(1).mean(1).sqrt().cpu().tolist(),
            target_sigma=self.sigma,terminal_t=1.,integration_after_terminal=False)
        if getattr(self.fidelity, 'history_mode', None) == 'rolling':
            payload.update(mmd_history_mode='rolling', mmd_cohort_size=self.fidelity.cohort_size,
                           mmd_history_source='encoded_final_corrected_outputs',
                           mmd_stage_scope='fixed rolling cohort, including unconditional initialization until evicted')
        self.diagnostic_dir.mkdir(parents=True,exist_ok=True)
        output=self.diagnostic_dir/f'batch_{batch_index:06d}.pt'
        if output.exists():raise RuntimeError('Terminal diagnostic batch already exists; refusing to overwrite')
        temp=output.with_suffix('.tmp')
        torch.save(dict(features=features,metadata=payload),temp);temp.replace(output)
        output.with_suffix('.json').write_text(json.dumps(payload,indent=2,allow_nan=False))
        # History is updated exactly once by the sampler, after this hook returns.
        return final


class PairedTerminalMMDController(TerminalMMDController):
    """Save a terminal correction without changing the baseline trajectory/history.

    Each corrected image is a postprocessing branch of its saved uncorrected image.
    Terminal prefix diagnostics use baseline history; evaluate the two complete
    saved cohorts separately to measure their actual final MMD.
    """
    def __init__(self,*args,pair_output_dir,**kwargs):
        super().__init__(*args,**kwargs)
        if not self.terminal_enabled:
            raise ValueError('Paired output requires terminal correction')
        self.pair_output_dir=Path(pair_output_dir)
        self.baseline_output=None

    @torch.no_grad()
    def finalize(self,images,target,sample_names,batch_index):
        from PIL import Image
        self.baseline_output=images.clamp(-1,1).detach().clone()
        final=super().finalize(images,target,sample_names,batch_index)
        encoded=((self.baseline_output+1)*127.5).add(.5).floor().clamp(0,255).byte().cpu()
        if encoded.shape[1]!=1:
            raise ValueError('Paired XCT output requires one image channel')
        self.pair_output_dir.mkdir(parents=True,exist_ok=True)
        start=len(self.fidelity.history)
        for i,array in enumerate(encoded[:,0].numpy()):
            path=self.pair_output_dir/f'sample_{start+i:06d}.png'
            if path.exists():raise RuntimeError('Refusing to overwrite paired image')
            if getattr(self, 'boundary', None) is not None and self.boundary.mode == 'hard':
                from sf_flow.core.boundary_projection import save_boundary_png
                save_boundary_png((self.baseline_output[i] + 1) / 2, path,
                                  getattr(self.boundary_args, 'boundary_output_bits', 8))
            else:
                Image.fromarray(array).save(path)
        return final

    def on_sample_complete(self,images):
        if self.baseline_output is None or images.shape!=self.baseline_output.shape:
            raise ValueError('Missing matching baseline batch')
        super().on_sample_complete(self.baseline_output)
        self.baseline_output=None


class BoundaryControllerMixin:
    """Bind the actual batch masks/sources, never infer labels from mean targets."""
    def __init__(self, *args, boundary_args, boundary_segmenter=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.boundary_args = boundary_args
        self.boundary_segmenter = boundary_segmenter
        self.boundary = None

    def bind_batch(self, masks, simulated_target, class_means, class_stds):
        from sf_flow.core.boundary_projection import BoundaryConstraint, GaussianMaterialSegmenter, freeze_segmenter
        a = self.boundary_args
        predictor = self.boundary_segmenter
        if a.boundary_mode == 'soft':
            if predictor is None:
                predictor = GaussianMaterialSegmenter(class_means, class_stds)
            predictor = freeze_segmenter(predictor.to(masks.device))
        self.boundary = BoundaryConstraint(a.boundary_mode, masks, source=simulated_target,
            segmenter=predictor, lambda_boundary=a.lambda_boundary, width=a.boundary_width,
            blend_width=a.boundary_blend_width, temperature=a.boundary_temperature,
            segmenter_channels=a.boundary_segmenter_channels,
            segmenter_input=a.boundary_segmenter_input)
        if a.boundary_mode == 'soft':
            self.options['extra_objective'] = self.boundary.objective
        else:
            self.options['image_transform'] = self.boundary.transform

    @torch.no_grad()
    def encode_boundary_output(self, images):
        if self.boundary.mode == 'hard':
            from sf_flow.core.boundary_projection import quantize_output
            return quantize_output(images, getattr(self.boundary_args, 'boundary_output_bits', 8))
        return images

    @torch.no_grad()
    def finalize(self, images, target, sample_names, batch_index):
        if self.boundary is None:
            raise ValueError('Boundary controller was not bound to conditioning inputs')
        if self.boundary.mode == 'hard':
            # Integration after an endpoint correction can move protected pixels.
            # Restore the core for both saved branches; the terminal solver applies
            # the optional outside taper while auditing spectral and MMD bounds.
            images = torch.where(self.boundary.band, self.boundary.source, images)
            images = self.encode_boundary_output(images)
        return super().finalize(images, target, sample_names, batch_index)


class BoundaryTerminalMMDController(BoundaryControllerMixin, TerminalMMDController):
    pass


class PairedBoundaryTerminalMMDController(BoundaryControllerMixin, PairedTerminalMMDController):
    pass
