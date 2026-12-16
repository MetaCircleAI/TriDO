"""Quota-based replay. Store episode inputs, never a diverged solver state."""
import math
import random
import torch


class Exposure:
    # Fresh, difficult and failed replay slots; counts are part of the recipe.
    groups = ((range(7), 5), (range(7, 10), 2), (range(10, 12), 1))
    size = sum(len(slots) for slots, _ in groups)
    batch_size = sum(count for _, count in groups)

    def __init__(self, seed, saved):
        self.rng = random.Random(seed + 17)
        self.memory = dict(stats={}, failures=[], inputs=[None]*self.size, initial=[None]*self.size,
                           draws=[0, 0, 0], entries=[0, 0, 0], rejected=0)
        if saved is not None:
            self.memory = saved['exposure']
            self.rng.setstate(self.memory['rng'])

    def checkpoint(self):
        return dict(self.memory, rng=self.rng.getstate())

    def _draw(self, rng):
        result = []
        for slots, count in self.groups:
            result.extend(rng.sample(slots, count))
        rng.shuffle(result)
        return result

    def batch(self):
        result = self._draw(self.rng)
        for j, (_, count) in enumerate(self.groups):
            self.memory['draws'][j] += count
        return result

    def peek(self):
        preview = random.Random(0)
        preview.setstate(self.rng.getstate())
        return self._draw(preview)

    def choose(self, slot):
        m = self.memory
        self.slot = slot
        m['initial'][slot] = None
        if slot in self.groups[2][0] and m['failures']:
            m['entries'][2] += 1
            return self.rng.choice(m['failures'])
        if slot not in self.groups[0][0] and m['stats']:
            leaders = sorted(m['stats'].values(), key=lambda x: -x['score'])[:3]
            m['entries'][1] += 1
            return self.rng.choice(self.rng.choice(leaders)['examples'])[1]
        m['entries'][0] += 1
        return None

    def remember(self, descriptor, materials, iterations):
        self.memory['inputs'][self.slot] = dict(**descriptor, materials=materials, iterations=iterations)

    def record(self, index, score, failure=False):
        m = self.memory
        item = m['inputs'][index]
        if failure or not math.isfinite(score):
            m['rejected'] += 1
            if item not in m['failures']:
                m['failures'].append(item)
                m['failures'] = m['failures'][-128:]
            score = 1.
        group = m['stats'].setdefault(item['name'], dict(score=score, examples=[]))
        group['score'] = .9 * group['score'] + .1 * score
        examples = group['examples']
        examples[:] = [(s*.97, x) for s, x in examples if x != item]
        examples.append((score, item))
        examples.sort(key=lambda x: -x[0])
        del examples[16:]

    @torch.no_grad()
    def stage(self, group, completed, gradients):
        # Keep sampling state untouched until the whole backward is accepted.
        initial, indices, scores = [], [], []
        for episode, (index, result), g in zip(group, completed, gradients, strict=True):
            if episode.state.iteration == 0:
                initial.append((index, result.history.last_gradient[..., :3].norm()))
            elif episode.state.iteration == 9:
                g = g.masked_fill(episode.solver.model.pinned[:, None], 0)
                start = self.memory['initial'][index]
                ratio = g.norm() / start.to(g.device).clamp_min(1e-7)
                indices.append(index)
                scores.append((ratio / 2).clamp_max(1))
        if not scores:
            return initial, indices, None, None
        host = torch.stack(scores).to('cpu', non_blocking=True)
        return initial, indices, host, torch.cuda.current_stream(g.device).record_event()

    def commit(self, staged):
        initial, indices, host, ready = staged
        for index, value in initial:
            self.memory['initial'][index] = value
        if ready is not None:
            ready.synchronize()
            for index, score in zip(indices, host.tolist(), strict=True):
                self.record(index, score)

    @torch.no_grad()
    def observe(self, pool, completed):
        # Compare at a fixed iteration even when the frame budget is 20 or 30.
        for index, result in completed:
            episode = pool.episodes[index]
            iteration = episode.state.iteration
            if iteration == 0:
                self.memory['initial'][index] = result.history.last_gradient[..., :3].norm()
            if iteration == 9:
                g = episode._cache.pending_grad[1]
                g = g.masked_fill(episode.sequence.pin_mask.to(g.device)[:, None], 0)
                start = self.memory['initial'][index]
                ratio = g.norm() / start.to(g.device).clamp_min(1e-7)
                self.record(index, float((ratio / 2).clamp_max(1)))
