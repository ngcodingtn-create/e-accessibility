"""Turns Ayhem's sign_gru.pt into the JSON file the Sign tab can open. Needs only Python, not PyTorch.

    python scripts/export-sign-model.py path/to/sign_gru.pt path/to/tounes-sign-209.json

Keep the output private: the model was trained on SooSL videos (CC BY-NC-ND), so it is not part of this repository or site.
"""
import base64
import io
import json
import pickle
import struct
import sys
import zipfile


class Tensor:
    def __init__(self, storage, offset, size, stride):
        n = 1
        for s in size:
            n *= s
        expect, step = [], 1
        for s in reversed(size):
            expect.insert(0, step)
            step *= s
        assert all(a == b or s == 1 for a, b, s in zip(stride, expect, size)), "tensor is not contiguous"
        self.data = storage[4 * offset:4 * (offset + n)]
        assert len(self.data) == 4 * n


def rebuild(storage, offset, size, stride, *_):
    return Tensor(storage, offset, size, stride)


class State(dict):
    """An OrderedDict that accepts the extra attributes PyTorch saves with it."""


class Reader(pickle.Unpickler):
    """Only builds plain containers and float tensors; anything else in the file is refused."""

    def __init__(self, z, root):
        super().__init__(io.BytesIO(z.read(f"{root}/data.pkl")))
        self.z, self.root = z, root

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return rebuild
        if (module, name) == ("collections", "OrderedDict"):
            return State
        if (module, name) == ("torch", "FloatStorage"):
            return "float32"
        raise pickle.UnpicklingError(f"unexpected {module}.{name}")

    def persistent_load(self, pid):
        assert pid[1] == "float32"
        return self.z.read(f"{self.root}/data/{pid[2]}")


def main(src, dst):
    assert struct.pack("=f", 1.0) == struct.pack("<f", 1.0)
    with zipfile.ZipFile(src) as z:
        ck = Reader(z, z.namelist()[0].split("/")[0]).load()
    assert ck["arch"] == "gru" and ck["layers"] == 2 and ck["T"] == 32 and ck["in_dim"] == 483
    out = dict(format="tounes-sign-gru-1", words=ck["labels"], hidden=ck["hidden"],
               weights={k: base64.b64encode(v.data).decode() for k, v in ck["state"].items()})
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(len(ck["labels"]), "signs,", len(out["weights"]), "tensors ->", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
