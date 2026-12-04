import torch


@torch.no_grad()
def sample_flow(
    model,
    shape,
    steps=80,
    sampler="heun",
    device=None,
    clamp=True,
    progress=False,
    state_callback=None,
):
    """Integrate dx/dt = v_theta(x, t) from t=0 to t=1."""

    if device is None:
        device = next(model.parameters()).device
    x = torch.randn(shape, device=device)
    steps = int(steps)
    if steps <= 0:
        raise ValueError("steps must be positive")

    iterator = range(steps)
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc="Sampling")

    dt = 1.0 / steps
    sampler = sampler.lower()
    if state_callback is not None:
        state_callback(x, step_index=0, t=0.0, phase="initial_state")
    for step in iterator:
        t_value = step / steps
        t = torch.full((shape[0],), t_value, device=device)

        if sampler == "euler":
            velocity = model(x, t)
            x = x + dt * velocity
        elif sampler == "heun":
            velocity = model(x, t)
            x_euler = x + dt * velocity
            t_next = torch.full((shape[0],), min(t_value + dt, 1.0), device=device)
            velocity_next = model(x_euler, t_next)
            x = x + 0.5 * dt * (velocity + velocity_next)
        else:
            raise ValueError("--sampler must be 'euler' or 'heun'")

        if state_callback is not None:
            state_callback(
                x,
                step_index=step + 1,
                t=min(t_value + dt, 1.0),
                phase="accepted_state",
            )

    if clamp:
        x = x.clamp(-1.0, 1.0)
    return x


@torch.no_grad()
def sample_flow_from_xt(
    model,
    x,
    start_t=0.8,
    steps=40,
    sampler="heun",
    clamp=True,
    progress=False,
    state_callback=None,
):
    """Integrate dx/dt = v_theta(x, t) from an existing x(start_t) to t=1."""

    start_t = float(start_t)
    if not 0.0 <= start_t <= 1.0:
        raise ValueError("start_t must be in [0, 1]")

    steps = int(steps)
    if steps <= 0:
        raise ValueError("steps must be positive")

    if start_t >= 1.0:
        if state_callback is not None:
            state_callback(x, step_index=0, t=start_t, phase="initial_state")
        return x.clamp(-1.0, 1.0) if clamp else x

    iterator = range(steps)
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc="Flow edit")

    dt = (1.0 - start_t) / steps
    sampler = sampler.lower()
    if state_callback is not None:
        state_callback(x, step_index=0, t=start_t, phase="initial_state")
    for step in iterator:
        t_value = start_t + step * dt
        t = torch.full((x.shape[0],), t_value, device=x.device)

        if sampler == "euler":
            velocity = model(x, t)
            x = x + dt * velocity
        elif sampler == "heun":
            velocity = model(x, t)
            x_euler = x + dt * velocity
            t_next = torch.full((x.shape[0],), min(t_value + dt, 1.0), device=x.device)
            velocity_next = model(x_euler, t_next)
            x = x + 0.5 * dt * (velocity + velocity_next)
        else:
            raise ValueError("--sampler must be 'euler' or 'heun'")

        if state_callback is not None:
            state_callback(
                x,
                step_index=step + 1,
                t=min(t_value + dt, 1.0),
                phase="accepted_state",
            )

    if clamp:
        x = x.clamp(-1.0, 1.0)
    return x
