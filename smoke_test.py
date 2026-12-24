"""Run from the project directory with python smoke_test.py."""
import json
import numpy as np
import vision as v


def main():
    data = json.loads((v.ROOT / "metrics.json").read_text(encoding="utf-8"))
    assert len(data) == 11
    for n, rec in enumerate(data,1):
        m = np.array(rec["matrix"])
        assert m.shape == (8,8) and m.sum()==3100 and rec["id"]==f"E{n}"
        assert abs(rec["accuracy"] - m.trace()/3100) < 1e-8
        assert abs(rec["f1"] - np.mean(2*m.diagonal()/(m.sum(1)+m.sum(0)))) < 1e-8
    available = v.available_models()
    for i in range(8):
        src = v.decode((v.ROOT/"samples"/f"{i}.png").read_bytes())
        views = v.treatments(src)
        assert all(im.shape == (224,224,3) for im in views)
        assert abs(v.metrics(views[0],views[0])[-1]-1) < 1e-7
        assert v.hog(views[0])[0].shape==(8100,)
        assert v.histogram(views[0]).shape==(3,256)
        for n in available:
            scores = v.predict(n,views)
            assert scores.shape==(8,) and np.all(np.isfinite(scores))
            if n>7:
                assert abs(scores.sum()-1)<1e-5
            if n in (7,9,11):
                assert scores.argmax()==i,(i,n,scores)
    try:
        v.decode(b"corrupt data")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid file was accepted")
    print(f"OK - {len(available)} models, 8 samples, scores, metrics and input checks")


if __name__=="__main__":
    main()
