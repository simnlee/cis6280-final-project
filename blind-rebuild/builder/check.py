"""Offline action-interface and objective-budget checks across all development pairs."""
import numpy as np
from fit import initial
from policy import Policy


def check():
    p = Policy()
    lengths = []
    for i in range(200):
        rgb = initial(i)
        p.reset()
        chunks = []
        for _ in range(1795//5):
            command = p.step(rgb)
            assert command.shape == (5, 25)
            assert command.dtype == np.float32
            chunks.append(command)
        actions = np.vstack(chunks)
        assert np.isfinite(actions).all() and (abs(actions) <= 1).all()
        assert (actions[-10:] == 0).all()
        lengths.append(len(p.commands))
        p.reset()
        assert np.array_equal(p.step(rgb), actions[:5])
    print("Passed 200 full action streams. Planned lengths", min(lengths), max(lengths))


if __name__ == '__main__':
    check()
