"""Single-group optimizer state for fresh CUDA training. Resume uses torch.optim."""
from collections import defaultdict
import torch
from torch.optim.adamw import adamw


class Group:
    def __init__(self, params, **options):
        self.param_groups = [dict(params=params, **options)]
        self.state = defaultdict(dict)

    def state_dict(self):
        # torch.optim serializes parameter IDs in registration order, not by address.
        group, = self.param_groups
        params = group['params']
        states = {i: self.state[p] for i, p in enumerate(params) if p in self.state}
        return dict(state=states, param_groups=[dict(group, params=list(range(len(params))))])


class FusedAdamW(Group):
    @torch.no_grad()
    def step(self):
        group, = self.param_groups
        params = [p for p in group['params'] if p.grad is not None]
        if not params:
            return
        states = [self.state[p] for p in params]
        for p, state in zip(params, states, strict=True):
            if not state:
                state.update(step=torch.zeros((), dtype=torch.float32, device=p.device),
                             exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
        adamw(params, [p.grad for p in params], [s['exp_avg'] for s in states],
              [s['exp_avg_sq'] for s in states], [], [s['step'] for s in states],
              capturable=True, fused=True, amsgrad=False, maximize=False,
              beta1=group['betas'][0], beta2=group['betas'][1], lr=group['lr'],
              eps=group['eps'], weight_decay=group['weight_decay'])
