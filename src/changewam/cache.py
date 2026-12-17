"""Cached teacher targets for the unchanged training loss."""
import types

def install_cache(model):
    """Original build_inputs still runs all its shape checks/conditioning logic."""
    original_build = model.build_inputs
    original_vae = model._encode_video_latents
    original_trace = model._maybe_extract_traceanything_features
    active = None
    calls = {'cached_build_inputs': 0, 'cached_vae': 0, 'cached_trace': 0}

    def vae(self, video, *a, **kw):
        if active is None:
            return original_vae(video, *a, **kw)  # Validation/inference image/video encoding.
        assert video.shape[0] == active['vae'].shape[0]
        calls['cached_vae'] += 1
        return active['vae'].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

    def trace(self, video, *a, **kw):
        if active is None:
            return original_trace(video, *a, **kw)
        calls['cached_trace'] += 1
        return active['trace'].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

    def build(self, sample, tiled=False):
        nonlocal active
        assert active is None and not tiled
        assert 'frozen_features' in sample, 'Refusing silent online fallback during training loss'
        active = sample['frozen_features']
        before = (calls['cached_vae'], calls['cached_trace'])
        try:
            result = original_build(sample, tiled=False)
            assert calls['cached_vae'] == before[0] + 1 and calls['cached_trace'] == before[1] + 1
            calls['cached_build_inputs'] += 1
            return result
        finally:
            active = None

    model._encode_video_latents = types.MethodType(vae, model)
    model._maybe_extract_traceanything_features = types.MethodType(trace, model)
    model.build_inputs = types.MethodType(build, model)
    return calls
