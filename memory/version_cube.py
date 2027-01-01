"""VersionCube extracted from the reference deployment, restricted to CPU."""
import threading
import torch


class VersionCube:
    def __init__(self, batch, device="cpu"):
        if device != "cpu":
            raise ValueError("This release supports CPU only")
        self.lock = threading.RLock()
        self.state = torch.full((batch, 32, 3), -1, device=device, dtype=torch.long)

    def reset(self):
        self.state.fill_(-1)

    def apply(self, address, version, value, source):
        with self.lock:
            self.apply_checked(address, version, value, source)
            return self.read(address)

    def apply_checked(self, address, version, value, source):
        with self.lock:
            return self._commit(address, version, value, source)

    def _commit(self, address, version, value, source):
        slot = self.state[:, address]
        incoming = torch.stack([
            torch.as_tensor(item, device=slot.device, dtype=slot.dtype).expand(slot.size(0))
            for item in (value, version, source)
        ], dim=1)
        newer = incoming[:, 1] > slot[:, 1]
        accepted = newer | ((incoming == slot).all(dim=1) & (slot[:, 1] >= 0))
        slot.copy_(torch.where(newer[:, None], incoming, slot))
        return accepted

    def status(self):
        active = (self.state[..., 0] >= 0) & (self.state[..., 2] >= 0)
        return (self.state[..., 1] >= 0).long() * (2 - active.long())

    def read(self, address):
        slot = self.state[:, address]
        visible = (slot[:, 0] >= 0) & (slot[:, 2] >= 0)
        return torch.where(visible[:, None], slot, -1)

    def resonate(self, address, device):
        """Exact address query using orthogonal phases and a hard visibility gate."""
        if device != "cpu":
            raise ValueError("This release supports CPU only")
        state = self.state
        phases = torch.eye(state.size(1), device=state.device)
        scores = phases @ phases[address]
        active = (state[..., 0] >= 0) & (state[..., 2] >= 0)
        match = active & (scores == 1)
        return torch.where(match[..., None], state, -1).amax(dim=1)
