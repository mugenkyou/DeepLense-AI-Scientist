"""Regenerate the 300 nominal images of the #360 benchmark ([360, 2]) for loader validation.

Uses the generator's own recipe. Each file's SHA-256 is compared with the benchmark manifest
hashes when that manifest is given.

    python render_nominal.py <out.npz>
"""

import io
import sys
from hashlib import sha256

import numpy as np
from render import build, gen, group_streams


def main():
    images, digests = [], []
    for group in range(100):
        streams = group_streams(group, 2)
        for label in gen.CLASSES:
            lens = build(streams, label)
            np.random.seed(streams["observation"])
            lens.simple_sim()
            x = np.asarray(lens.image_real, np.float32)
            buf = io.BytesIO()
            np.save(buf, x)
            digests.append(sha256(buf.getvalue()).hexdigest())
            images.append(x)
    np.savez_compressed(sys.argv[1], images=np.stack(images),
                        labels=np.tile(np.arange(3), 100), sha256=np.array(digests))
    print(len(images), "images")


if __name__ == "__main__":
    main()
