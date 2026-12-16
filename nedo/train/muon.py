"""Capture-safe Muon for the matrix group, with the learning rate kept on device."""
import math
import torch


def orthogonalize(value, group):
    a, b, c = group['ns_coefficients']
    tall = value.size(0) > value.size(1)
    x = value.bfloat16()
    if tall:
        x = x.T
    x.div_(x.norm().clamp_min(group['eps']))
    for _ in range(group['ns_steps']):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    return x.T if tall else x


@torch.no_grad()
def update(group, state, param):
    assert group['adjust_lr_fn'] == 'match_rms_adamw'
    lr, momentum = group['lr'], group['momentum']
    grad = param.grad
    if grad is None:
        return
    buf = state[param]['momentum_buffer']
    buf.lerp_(grad, 1 - momentum)
    direction = grad.lerp(buf, momentum) if group['nesterov'] else buf
    delta = orthogonalize(direction, group)
    scale = lr * (-0.2 * math.sqrt(max(param.shape)))
    param.mul_(1 - lr * group['weight_decay']).addcmul_(delta.float(), scale)


class ParallelStep:
    """Each matrix and its momentum buffer are owned by one independent stream."""

    def __init__(self, optimizer, device):
        self.optimizer = optimizer
        self.lanes = [(torch.cuda.Stream(device=device), group, param)
                      for group in optimizer.param_groups
                      for param in sorted(group['params'], key=lambda p: p.numel())]

    def __call__(self):
        main = torch.cuda.current_stream()
        for stream, _, _ in self.lanes:
            stream.wait_stream(main)
        for stream, group, param in self.lanes:
            with torch.cuda.stream(stream):
                update(group, self.optimizer.state, param)
        for stream, _, _ in self.lanes:
            main.wait_stream(stream)
