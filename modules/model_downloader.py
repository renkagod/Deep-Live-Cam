import os
import ssl
import threading
import urllib.error
import urllib.request
from typing import Dict, List, Optional

import certifi
from tqdm import tqdm

from modules.paths import MODELS_DIR

HF_REPO_ID = "hacksider/deep-live-cam"
HF_RESOLVE_BASE = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/"

MODEL_SIZES: Dict[str, int] = {
    "inswapper_128.onnx": 554253681,
    "inswapper_128_fp16.onnx": 277680638,
    "gfpgan-1024.onnx": 365875079,
    "GPEN-BFR-256.onnx": 75715262,
    "GPEN-BFR-512.onnx": 284244491,
    "buffalo_l/buffalo_l/1k3d68.onnx": 143607619,
    "buffalo_l/buffalo_l/2d106det.onnx": 5030888,
    "buffalo_l/buffalo_l/det_10g.onnx": 16923827,
    "buffalo_l/buffalo_l/genderage.onnx": 1322532,
    "buffalo_l/buffalo_l/w600k_r50.onnx": 174383860,
}

# Swap models that live outside the hacksider repo: FaceFusion's own
# releases (facefusion/facefusion-assets), VisoMaster's (visomaster/visomaster-assets)
# and ReSwapper (somanchiu).
_FF = "https://github.com/facefusion/facefusion-assets/releases/download/"
_VM = "https://github.com/visomaster/visomaster-assets/releases/download/v0.1.0/"
EXTRA_URLS: Dict[str, str] = {
    "hyperswap_1a_256.onnx": _FF + "models-3.3.0/hyperswap_1a_256.onnx",
    "hyperswap_1b_256.onnx": _FF + "models-3.3.0/hyperswap_1b_256.onnx",
    "hyperswap_1c_256.onnx": _FF + "models-3.3.0/hyperswap_1c_256.onnx",
    "alphaface_256.onnx": _FF + "models-3.9.0/alphaface_256.onnx",
    "ghost_1_256.onnx": _FF + "models-3.0.0/ghost_1_256.onnx",
    "ghost_2_256.onnx": _FF + "models-3.0.0/ghost_2_256.onnx",
    "ghost_3_256.onnx": _FF + "models-3.0.0/ghost_3_256.onnx",
    "hififace_unofficial_256.onnx": _FF + "models-3.1.0/hififace_unofficial_256.onnx",
    "simswap_256.onnx": _FF + "models-3.0.0/simswap_256.onnx",
    "simswap_unofficial_512.onnx": _FF + "models-3.0.0/simswap_unofficial_512.onnx",
    "uniface_256.onnx": _FF + "models-3.0.0/uniface_256.onnx",
    "blendswap_256.onnx": _FF + "models-3.0.0/blendswap_256.onnx",
    "crossface_ghost.onnx": _FF + "models-3.4.0/crossface_ghost.onnx",
    "crossface_hififace.onnx": _FF + "models-3.4.0/crossface_hififace.onnx",
    "crossface_simswap.onnx": _FF + "models-3.4.0/crossface_simswap.onnx",
    "reswapper_256.onnx": "https://huggingface.co/somanchiu/reswapper/resolve/main/"
                          "reswapper_256-1567500_originalInswapperClassCompatible.onnx",
    "instyleswapper_256_a.onnx": _VM + "InStyleSwapper256_Version_A.fp16.onnx",
    "instyleswapper_256_b.onnx": _VM + "InStyleSwapper256_Version_B.fp16.onnx",
    "instyleswapper_256_c.onnx": _VM + "InStyleSwapper256_Version_C.fp16.onnx",
    "cscs_256.onnx": _VM + "cscs_256.onnx",
    "cscs_arcface_model.onnx": _VM + "cscs_arcface_model.onnx",
    "cscs_id_adapter.onnx": _VM + "cscs_id_adapter.onnx",
}
MODEL_SIZES.update({
    "hyperswap_1a_256.onnx": 402742682,
    "hyperswap_1b_256.onnx": 402742682,
    "hyperswap_1c_256.onnx": 402742682,
    "alphaface_256.onnx": 555624110,
    "ghost_1_256.onnx": 514902950,
    "ghost_2_256.onnx": 738727769,
    "ghost_3_256.onnx": 855514631,
    "hififace_unofficial_256.onnx": 203784742,
    "simswap_256.onnx": 220368724,
    "simswap_unofficial_512.onnx": 239249034,
    "uniface_256.onnx": 406964143,
    "blendswap_256.onnx": 1661432957,
    "crossface_ghost.onnx": 22083800,
    "crossface_hififace.onnx": 22083800,
    "crossface_simswap.onnx": 22083800,
    "reswapper_256.onnx": 554298280,
    "instyleswapper_256_a.onnx": 277295431,
    "instyleswapper_256_b.onnx": 277295431,
    "instyleswapper_256_c.onnx": 277295431,
    "cscs_256.onnx": 738639216,
    "cscs_arcface_model.onnx": 261029411,
    "cscs_id_adapter.onnx": 262080575,
})

_LOCKS: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()

CHUNK_SIZE = 1024 * 256


def _ssl_context() -> ssl.SSLContext:
    """TLS context for model downloads.

    Always verifies certificates against the certifi CA bundle, on every
    platform. Previously macOS used an unverified context, which let a
    network-position attacker substitute model files in transit (#1890).
    """
    return ssl.create_default_context(cafile=certifi.where())


def _lock_for(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        if key not in _LOCKS:
            _LOCKS[key] = threading.Lock()
        return _LOCKS[key]


def resolve_url(name: str) -> str:
    name = name.replace(os.sep, "/")
    return EXTRA_URLS.get(name) or HF_RESOLVE_BASE + name


def local_path(name: str, dest_dir: Optional[str] = None) -> str:
    if dest_dir is not None:
        return os.path.join(dest_dir, os.path.basename(name))
    return os.path.join(MODELS_DIR, *name.replace("/", os.sep).split(os.sep))


def expected_size(name: str) -> Optional[int]:
    return MODEL_SIZES.get(name.replace(os.sep, "/"))


def is_present(name: str, dest_dir: Optional[str] = None) -> bool:
    path = local_path(name, dest_dir)
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _download(name: str, url: str, target: str, size: Optional[int]) -> bool:
    os.makedirs(os.path.dirname(target) or MODELS_DIR, exist_ok=True)
    partial = target + ".part"
    resume_from = os.path.getsize(partial) if os.path.isfile(partial) else 0

    headers = {"User-Agent": "Deep-Live-Cam"}
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"

    try:
        request = urllib.request.Request(url, headers=headers)
        response = urllib.request.urlopen(request, context=_ssl_context(), timeout=60)
    except urllib.error.HTTPError as error:
        if resume_from and error.code in (416, 501):
            try:
                os.remove(partial)
            except OSError:
                pass
            return _download(name, url, target, size)
        print(f"[DLC.MODELS] Failed to download {name}: HTTP {error.code}")
        return False
    except (urllib.error.URLError, OSError) as error:
        print(f"[DLC.MODELS] Failed to download {name}: {error}")
        return False

    with response:
        if resume_from and getattr(response, "status", 200) != 206:
            resume_from = 0
        remaining = int(response.headers.get("Content-Length", 0) or 0)
        total = size or (resume_from + remaining) or None
        mode = "ab" if resume_from else "wb"
        try:
            with open(partial, mode) as handle:
                with tqdm(
                    total=total,
                    initial=resume_from,
                    desc=f"Downloading {os.path.basename(name)}",
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                ) as progress:
                    while True:
                        buffer = response.read(CHUNK_SIZE)
                        if not buffer:
                            break
                        handle.write(buffer)
                        progress.update(len(buffer))
        except (urllib.error.URLError, OSError) as error:
            print(f"[DLC.MODELS] Download of {name} interrupted: {error}")
            return False

    downloaded = os.path.getsize(partial)
    if size is not None and downloaded != size:
        print(f"[DLC.MODELS] {name} is {downloaded} bytes, expected {size}. Discarding.")
        try:
            os.remove(partial)
        except OSError:
            pass
        return False

    try:
        os.replace(partial, target)
    except OSError as error:
        print(f"[DLC.MODELS] Could not finalise {name}: {error}")
        return False
    return True


def ensure_model(
    name: str, quiet: bool = False, dest_dir: Optional[str] = None
) -> Optional[str]:
    name = name.replace(os.sep, "/")
    target = local_path(name, dest_dir)

    with _lock_for(target):
        if is_present(name, dest_dir):
            return target
        if not quiet:
            print(f"[DLC.MODELS] {name} not found in models folder, downloading...")
        if _download(name, resolve_url(name), target, expected_size(name)):
            return target
    return None


def ensure_any(names: List[str]) -> Optional[str]:
    for name in names:
        if is_present(name):
            return local_path(name)
    for name in names:
        path = ensure_model(name)
        if path is not None:
            return path
    return None


def ensure_insightface_pack(name: str = "buffalo_l") -> bool:
    members = [n for n in MODEL_SIZES if n.startswith(f"{name}/")]
    if not members:
        return False

    dest_dir = os.path.join(os.path.expanduser("~"), ".insightface", "models", name)
    if all(is_present(member, dest_dir) for member in members):
        return True

    print(f"[DLC.MODELS] insightface pack '{name}' is missing, downloading...")
    ok = True
    for member in members:
        if ensure_model(member, quiet=True, dest_dir=dest_dir) is None:
            ok = False
    if not ok:
        print(f"[DLC.MODELS] Could not pre-fill '{name}'; insightface will retry.")
    return ok
