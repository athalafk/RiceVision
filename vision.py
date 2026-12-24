"""CPU inference for the 11 frozen RiceVision experiments. Input arrays are BGR."""
from importlib.util import find_spec
from pathlib import Path
from functools import lru_cache
from io import BytesIO
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
CODES = ("NOR", "F&S", "SD", "MY", "AP", "BN", "UN", "IM")
LABELS = ("Normal", "Fusarium atau keriput", "Berkecambah", "Berjamur",
          "Terserang hama", "Patah", "Belum matang", "Benda asing")
METHODS = ("Citra asli", "Bilateral", "CLAHE", "Bilateral + CLAHE")
FEATURES = ("BGR", "HSV", "HOG") + ("HSV + HOG",)*4 + ("RGB",)*4
MODES = (0, 0, 0, 0, 1, 2, 3, 0, 1, 2, 3)
cv2.setNumThreads(1)


def available_models():
    """The seven bundled SVMs work without PyTorch. CNN checkpoints are optional."""
    ids = list(range(1, 8))
    if find_spec("torch") is not None:
        ids.extend(n for n in range(8, 12) if (ROOT / "models" / f"E{n}_best.pt").is_file())
    return ids


def decode(raw):
    if not raw or len(raw) > 8*1024**2:
        raise ValueError("Gunakan gambar PNG atau JPEG berukuran maksimal 8 MB.")
    try:
        with Image.open(BytesIO(raw)) as probe:
            if (probe.format not in ("PNG", "JPEG") or min(probe.size) < 24
                    or max(probe.size) > 6000 or probe.width*probe.height > 12_000_000
                    or getattr(probe, "is_animated", False)):
                raise ValueError("Pilih satu PNG atau JPEG berukuran 24–6.000 piksel per sisi, maksimal 12 megapiksel.")
            probe.verify()
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("Gambar rusak atau tidak bisa dibaca.")
        return im
    except (Image.DecompressionBombError, OSError, SyntaxError, cv2.error, UnidentifiedImageError, RuntimeError) as exc:
        raise ValueError("Berkas tidak dapat dibaca. Pilih gambar PNG atau JPEG lain.") from exc


def resize(img, size):
    method = cv2.INTER_AREA if min(img.shape[:2]) >= size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=method)


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def treatments(original):
    x = resize(original, 224)
    smooth = cv2.bilateralFilter(x, 5, 50, 50)
    return x, smooth, clahe(x), clahe(smooth)


def gray(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)


def metrics(img, ref):
    a, b = gray(img).astype(float), gray(ref).astype(float)
    # Same uniform 7x7 window and sample covariance as the notebook's SSIM.
    def avg(x):
        return cv2.blur(x, (7, 7))[3:-3, 3:-3]
    ma, mb = avg(a), avg(b)
    va = (avg(a*a) - ma*ma) * 49/48
    vb = (avg(b*b) - mb*mb) * 49/48
    cov = (avg(a*b) - ma*mb) * 49/48
    c1, c2 = (.01*255)**2, (.03*255)**2
    ssim = ((2*ma*mb+c1)*(2*cov+c2) / ((ma**2+mb**2+c1)*(va+vb+c2))).mean()
    hist = np.bincount(a.astype(np.uint8).ravel(), minlength=256) / a.size
    p = hist[hist > 0]
    grad = np.hypot(cv2.Sobel(a, -1, 1, 0), cv2.Sobel(a, -1, 0, 1))
    return [float(x) for x in (a.std(), -(p*np.log2(p)).sum(), grad.mean(), ssim)]


def histogram(img, hsv=True):
    if hsv:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV_FULL)
    return np.stack([cv2.calcHist([img], [i], None, [256], [0, 256]).ravel()
                     for i in range(3)]) / (img.shape[0]*img.shape[1])


def hog(img):
    # Unsigned orientations. Central differences at internal pixels only.
    a = resize(gray(img), 128).astype(float)
    gy, gx = np.zeros_like(a), np.zeros_like(a)
    gy[1:-1] = a[2:] - a[:-2]
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    mag = np.hypot(gx, gy)
    direction = ((np.degrees(np.arctan2(gy, gx)) % 180) // 20).astype(int) % 9
    cell = (np.arange(128)//8)
    idx = (cell[:,None]*16 + cell[None,:])*9 + direction
    bins = np.zeros(16*16*9, dtype=np.float32)
    np.add.at(bins, idx.ravel(), mag.ravel())
    bins = bins.reshape(16, 16, 9).astype(float) / 64
    blocks = np.stack([bins[i:i+15, j:j+15] for i in (0,1) for j in (0,1)], axis=2)
    def norm(x):
        return x / np.sqrt((x*x).sum(axis=(2,3), keepdims=True) + 1e-10)
    vectors = norm(np.minimum(norm(blocks), 0.2))
    return vectors.ravel().astype(np.float32), bins


def hog_view(bins):
    canvas = np.zeros((512,512), np.float32)
    for y,x,k in zip(*np.where(bins>0)):
        angle = (k+.5)*np.pi/9
        dx,dy = round(-12*np.sin(angle)), round(12*np.cos(angle))
        cx,cy = 32*x+16,32*y+16
        tile = np.zeros((32,32),np.float32)
        cv2.line(tile,(16-dx,16-dy),(16+dx,16+dy),float(bins[y,x,k]),2)
        canvas[cy-16:cy+16,cx-16:cx+16] += tile
    canvas = np.sqrt(np.clip(canvas / max(np.percentile(canvas,99.5),1e-5),0,1))
    return (canvas*255).astype(np.uint8)


@lru_cache(maxsize=7)
def svm_params(n):
    with np.load(ROOT / "models" / f"E{n}.npz", allow_pickle=False) as z:
        assert tuple(z["codes"]) == CODES
        return tuple(z[k] for k in ("mean", "scale", "coef", "bias"))


def svm(n, x):
    mean, scale, coef, bias = svm_params(n)
    parts = []
    if n != 3:
        parts.append(histogram(x, n != 1).ravel())
    if n >= 3:
        parts.append(hog(x)[0])
    # The training ColumnTransformer normalized each group independently.
    j = 0
    for v in parts:
        v -= mean[j:j+v.size]
        v /= scale[j:j+v.size]
        v /= max(np.linalg.norm(v),1e-12)
        j += v.size
    return coef @ np.concatenate(parts) + bias


@lru_cache(maxsize=4)
def cnn_params(n):
    import torch
    torch.set_num_threads(2)
    return torch.load(ROOT / "models" / f"E{n}_best.pt", map_location="cpu", weights_only=True)


def cnn(n, batch):
    """ConvNeXt V2 Atto in eval mode with native PyTorch ops and timm state keys."""
    import torch
    from torch.nn import functional as F
    w = cnn_params(n)
    def pair(name):
        return w[name+".weight"], w[name+".bias"]
    def norm(x, name):
        return F.layer_norm(x.permute(0,2,3,1), (x.shape[1],), *pair(name), eps=1e-6).permute(0,3,1,2)
    with torch.inference_mode():
        rgb = torch.from_numpy(np.ascontiguousarray(np.asarray(batch)[...,::-1])).float()/255.
        x = ((rgb - torch.tensor([.485,.456,.406])) / torch.tensor([.229,.224,.225])).permute(0,3,1,2)
        x = norm(F.conv2d(x, *pair("stem.0"), stride=4), "stem.1")
        for i in range(4):
            prefix = f"stages.{i}."
            if i:
                x = norm(x, prefix+"downsample.0")
                x = F.conv2d(x,*pair(prefix+"downsample.1"),stride=2)
            j = 0
            while prefix+f"blocks.{j}.conv_dw.weight" in w:
                key = prefix+f"blocks.{j}."
                h = F.conv2d(x,*pair(key+"conv_dw"),padding=3,groups=x.shape[1])
                h = F.gelu(F.conv2d(norm(h,key+"norm"),*pair(key+"mlp.fc1")))
                energy = torch.linalg.vector_norm(h,dim=(2,3),keepdim=True)
                relative = energy/(energy.mean(1,keepdim=True)+1e-6)
                weight, bias = pair(key+"mlp.grn")
                h = h + weight[None,:,None,None]*(h*relative) + bias[None,:,None,None]
                x = x + F.conv2d(h,*pair(key+"mlp.fc2"))
                j += 1
        x = F.layer_norm(x.mean((2,3)),(x.shape[1],),*pair("head.norm"),eps=1e-6)
        return F.linear(x,*pair("head.fc")).softmax(-1).numpy()


def predict(n, views):
    x = views[MODES[n-1]]
    return cnn(n, [x])[0] if n >= 8 else svm(n,x)
