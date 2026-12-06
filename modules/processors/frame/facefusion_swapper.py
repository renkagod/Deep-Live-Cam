"""Face swappers beyond inswapper_128: FaceFusion's (HyperSwap, AlphaFace,
Ghost, SimSwap, ...), VisoMaster's (InStyleSwapper, CSCS) and ReSwapper, an
open copy of inswapper at 256 px.

Each model is fed the way FaceFusion 3.x feeds it (processors/modules/
face_swapper/core.py there): the target face aligned to the model's
template and size, pixels as RGB normalised with the model's mean and
standard deviation, and the source either as an ArcFace embedding (plain,
normalised, projected like inswapper's, or mapped into the model's own
space by a "crossface" converter) or as an aligned crop of the source photo.

HyperSwap and HiFiFace also return a soft face mask that leaves out hands
and objects in front of the face; ``swap_aligned`` returns it too (None for
the other models).
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from modules.typing import Face, Frame

# FaceFusion face_helper.WARP_TEMPLATE_SET, unit square.
TEMPLATES = {
    "arcface_112_v1": [[0.35473214, 0.45658929], [0.64526786, 0.45658929], [0.50000000, 0.61154464],
                       [0.37913393, 0.77687500], [0.62086607, 0.77687500]],
    "arcface_112_v2": [[0.34191607, 0.46157411], [0.65653393, 0.45983393], [0.50022500, 0.64050536],
                       [0.37097589, 0.82469196], [0.63151696, 0.82325089]],
    "arcface_128": [[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                    [0.38710391, 0.72160547], [0.61507734, 0.72034453]],
    "ffhq_512": [[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                 [0.39308822, 0.72541100], [0.61150205, 0.72490465]],
    "mtcnn_512": [[0.36562865, 0.46733799], [0.63305391, 0.46585885], [0.50019127, 0.61942959],
                  [0.39032951, 0.77598822], [0.61178945, 0.77476328]],
}
TEMPLATES = {k: np.array(v, dtype=np.float32) for k, v in TEMPLATES.items()}
ARCFACE_128 = TEMPLATES["arcface_128"]

_HALF = (0.5, 0.5, 0.5)
_ZERO = (0.0, 0.0, 0.0)
_ONE = (1.0, 1.0, 1.0)

# source: how the source face goes in.
#   norm       normalised ArcFace embedding
#   raw        ArcFace embedding as the recognizer returns it
#   emap       normalised embedding through the model's emap matrix, as
#              inswapper takes it
#   convert    raw embedding through the model's crossface converter
#   convert_n  the same, normalised afterwards
#   image112   source photo aligned to arcface_112_v2, 112 px, RGB 0..1
#   image256   source photo aligned to ffhq_512, 256 px, RGB 0..1
#   cscs       source photo aligned to ffhq_512 at 512, resized to 112, through
#              CSCS's own recognizer and ID adapter, each normalised, summed
#              (VisoMaster's recognize_cscs)
# inputs: (target, source) input names, if not "target" and "source".
# denorm: the output is in the input's normalised range (else RGB 0..1).
SPECS: Dict[str, Dict[str, Any]] = {
    "hyperswap_1a_256": dict(template="arcface_128", size=256, mean=_HALF, std=_HALF, source="norm", denorm=True),
    "hyperswap_1b_256": dict(template="arcface_128", size=256, mean=_HALF, std=_HALF, source="norm", denorm=True),
    "hyperswap_1c_256": dict(template="arcface_128", size=256, mean=_HALF, std=_HALF, source="norm", denorm=True),
    "alphaface_256": dict(template="arcface_128", size=256, mean=_ZERO, std=_ONE, source="raw", denorm=False),
    "ghost_1_256": dict(template="arcface_112_v1", size=256, mean=_HALF, std=_HALF, source="convert",
                        converter="crossface_ghost", denorm=True),
    "ghost_2_256": dict(template="arcface_112_v1", size=256, mean=_HALF, std=_HALF, source="convert",
                        converter="crossface_ghost", denorm=True),
    "ghost_3_256": dict(template="arcface_112_v1", size=256, mean=_HALF, std=_HALF, source="convert",
                        converter="crossface_ghost", denorm=True),
    "hififace_unofficial_256": dict(template="mtcnn_512", size=256, mean=_HALF, std=_HALF, source="convert_n",
                                    converter="crossface_hififace", denorm=True),
    "simswap_256": dict(template="arcface_112_v1", size=256, mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225), source="convert_n", converter="crossface_simswap",
                        denorm=False),
    "simswap_unofficial_512": dict(template="arcface_112_v1", size=512, mean=_ZERO, std=_ONE,
                                   source="convert_n", converter="crossface_simswap", denorm=False),
    "uniface_256": dict(template="ffhq_512", size=256, mean=_HALF, std=_HALF, source="image256", denorm=True),
    "blendswap_256": dict(template="ffhq_512", size=256, mean=_ZERO, std=_ONE, source="image112", denorm=False),
    # somanchiu/ReSwapper, reswapper_256-1567500_originalInswapperClassCompatible.onnx
    "reswapper_256": dict(template="arcface_128", size=256, mean=_ZERO, std=_ONE, source="emap", denorm=False),
    # VisoMaster (visomaster/visomaster-assets v0.1.0): InStyleSwapper256 A/B/C
    # are inswapper-type models at 256 px; CSCS has its own recognizers.
    "instyleswapper_256_a": dict(template="arcface_128", size=256, mean=_ZERO, std=_ONE, source="emap",
                                 denorm=False),
    "instyleswapper_256_b": dict(template="arcface_128", size=256, mean=_ZERO, std=_ONE, source="emap",
                                 denorm=False),
    "instyleswapper_256_c": dict(template="arcface_128", size=256, mean=_ZERO, std=_ONE, source="emap",
                                 denorm=False),
    "cscs_256": dict(template="ffhq_512", size=256, mean=_HALF, std=_HALF, source="cscs", denorm=True,
                     inputs=("input_1", "input_2"), recognizers=("cscs_arcface_model", "cscs_id_adapter")),
}
MODELS = tuple(SPECS)


def _graph_providers(providers: List[Any]) -> List[Any]:
    """The same providers with CUDA graph capture turned on for the first one
    (TensorRT or CUDA); others are left as they are."""
    first, *rest = providers
    name, opts = first if isinstance(first, tuple) else (first, {})
    flag = {"TensorrtExecutionProvider": ("trt_cuda_graph_enable", True),
            "CUDAExecutionProvider": ("enable_cuda_graph", "1")}[name]
    return [(name, {**opts, flag[0]: flag[1]}), *rest]


class _Runner:
    """One ONNX Runtime session for a fixed target batch. When the first
    provider is TensorRT or CUDA it runs through one fixed io binding, so
    ONNX Runtime replays a captured CUDA graph instead of launching every
    kernel: 9.1 -> 7.0 ms on CUDA, 3.9 -> 3.2 ms on TensorRT fp16 (HyperSwap,
    RTX 4070), same output. The device buffers are shared, hence the lock."""

    def __init__(self, path: str, providers: List[Any], batch: int, size: int, label: str,
                 inputs: Tuple[str, str] = ("target", "source")) -> None:
        import onnxruntime as ort

        self.batch, self.graph = batch, False
        self.target_name, self.source_name = inputs
        self._lock = threading.Lock()
        first = providers[0] if providers else None
        first = first[0] if isinstance(first, tuple) else first
        if first in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            try:
                self.session = ort.InferenceSession(path, providers=_graph_providers(providers))
                self._bind(size)
                self.graph = True
                # The graph is captured on the first runs; fail here, not mid-Live.
                for _ in range(2):
                    self.run(np.zeros(self.source_shape, np.float32),
                             np.zeros((batch, 3, size, size), np.float32))
            except Exception as e:
                print(f"{label}: CUDA graph unavailable ({e}), running without it")
                self.graph = False
        if not self.graph:
            self.session = ort.InferenceSession(path, providers=providers)
            self._names()

    def _names(self) -> None:
        outputs = [o.name for o in self.session.get_outputs()]
        self.output_name = outputs[0]
        self.mask_name = "mask" if "mask" in outputs else None
        src = next(i for i in self.session.get_inputs() if i.name == self.source_name)
        self.source_shape = tuple(d if isinstance(d, int) else 1 for d in src.shape)

    def _bind(self, size: int) -> None:
        from onnxruntime import OrtValue

        self._names()
        f32, n = np.float32, self.batch
        self._source = OrtValue.ortvalue_from_numpy(np.zeros(self.source_shape, f32), "cuda", 0)
        self._target = OrtValue.ortvalue_from_numpy(np.zeros((n, 3, size, size), f32), "cuda", 0)
        self._output = OrtValue.ortvalue_from_shape_and_type([n, 3, size, size], f32, "cuda", 0)
        self._mask = None
        self._io = self.session.io_binding()
        self._io.bind_ortvalue_input(self.source_name, self._source)
        self._io.bind_ortvalue_input(self.target_name, self._target)
        self._io.bind_ortvalue_output(self.output_name, self._output)
        if self.mask_name:
            self._mask = OrtValue.ortvalue_from_shape_and_type([n, 1, size, size], f32, "cuda", 0)
            self._io.bind_ortvalue_output(self.mask_name, self._mask)

    def run(self, source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if not self.graph:
            names = [self.output_name] + ([self.mask_name] if self.mask_name else [])
            res = self.session.run(names, {self.source_name: source, self.target_name: target})
            return res[0], (res[1] if self.mask_name else None)
        with self._lock:
            self._source.update_inplace(source)
            self._target.update_inplace(target)
            self.session.run_with_iobinding(self._io)
            return self._output.numpy(), (self._mask.numpy() if self._mask is not None else None)


def batch_model_path(model_path: str, batch: int, source_name: str = "source") -> str:
    """The model with a target batch of ``batch`` (the source stays one
    face), written next to it once. The exports have the batch fixed at 1,
    but where the source only enters through broadcasting ops the same
    weights run a batch; FaceFusionSwapper checks the output before use."""
    root, ext = os.path.splitext(model_path)
    path = f"{root}_b{batch}{ext}"
    if not os.path.exists(path):
        import onnx

        m = onnx.load(model_path)
        for v in list(m.graph.input) + list(m.graph.output):
            if v.name != source_name:
                v.type.tensor_type.shape.dim[0].dim_value = batch
        del m.graph.value_info[:]
        onnx.save(m, path + ".tmp")
        os.replace(path + ".tmp", path)
    return path


def fp16_safe_model_path(model_path: str, scale: float = 64.0) -> str:
    """The model with its instance-norm variances computed in an fp16-safe
    form, written next to it once. AlphaFace squares activations of up to
    ~1200 before averaging them (x*x -> ReduceMean -> +eps -> Sqrt), past
    the fp16 limit of 65504, so a TensorRT fp16 engine of the export gives
    a wrong face. Here x is divided by ``scale`` before the square, eps by
    scale^2, and the root multiplied back: the same maths, in range."""
    root, ext = os.path.splitext(model_path)
    path = f"{root}_f16safe{ext}"
    if os.path.exists(path):
        return path
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(model_path)
    g = m.graph
    consumers: Dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    constants = {n.output[0]: n.attribute[0].t for n in g.node if n.op_type == "Constant"}
    constants.update({i.name: i for i in g.initializer})

    def only(name, op):
        c = consumers.get(name, [])
        return c[0] if len(c) == 1 and c[0].op_type == op else None

    added, before, after = [], {}, {}
    for n in g.node:
        if n.op_type != "Mul" or n.input[0] != n.input[1]:
            continue
        mean = only(n.output[0], "ReduceMean")
        add = mean and only(mean.output[0], "Add")
        sqrt = add and only(add.output[0], "Sqrt")
        eps_name = add and next((i for i in add.input if i != mean.output[0]), None)
        if not sqrt or eps_name not in constants:
            continue
        p = n.name.replace("/", "_") + "_f16safe"
        eps = numpy_helper.to_array(constants[eps_name]).astype(np.float32) / (scale * scale)
        added += [numpy_helper.from_array(np.array(1.0 / scale, np.float32), p + "_inv"),
                  numpy_helper.from_array(np.array(scale, np.float32), p + "_scale"),
                  numpy_helper.from_array(eps, p + "_eps")]
        before[n.output[0]] = helper.make_node("Mul", [n.input[0], p + "_inv"], [p + "_x"], name=p + "_pre")
        n.input[0] = n.input[1] = p + "_x"
        add.input[list(add.input).index(eps_name)] = p + "_eps"
        out = sqrt.output[0]
        sqrt.output[0] = p + "_root"
        after[p + "_root"] = helper.make_node("Mul", [p + "_root", p + "_scale"], [out], name=p + "_post")
    nodes = []
    for n in g.node:
        key = n.output[0] if n.output else None
        nodes += [x for x in (before.get(key), n, after.get(key)) if x is not None]
    del g.node[:]
    g.node.extend(nodes)
    # New constants go first: readers that take the last initializer (the
    # emap of inswapper-type models) still find it.
    inits = added + list(g.initializer)
    del g.initializer[:]
    g.initializer.extend(inits)
    onnx.save(m, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def model_name(model_path: str) -> str:
    return os.path.splitext(os.path.basename(model_path))[0]


def needed_files(name: str) -> List[str]:
    """Model files (in the models folder) a swapper needs."""
    spec = SPECS[name]
    extra = ([spec["converter"]] if spec.get("converter") else []) + list(spec.get("recognizers", ()))
    return [f"{name}.onnx"] + [f"{e}.onnx" for e in extra]


class FaceFusionSwapper:
    def __init__(self, model_path: str, providers: List[Any], name: Optional[str] = None) -> None:
        import onnxruntime as ort

        self.name = name or model_name(model_path)
        spec = SPECS[self.name]
        self.spec = spec
        self.model_file = model_path
        size = spec["size"]
        self.input_size = (size, size)
        self._template = TEMPLATES[spec["template"]] * size
        self._mean = np.array(spec["mean"], np.float32)
        self._std = np.array(spec["std"], np.float32)
        self._converter = None
        if spec.get("converter"):
            conv = os.path.join(os.path.dirname(model_path), spec["converter"] + ".onnx")
            # 512 -> 512 MLP, run once per source face: CUDA is plenty.
            conv_providers = [p for p in ort.get_available_providers()
                              if p in ("CUDAExecutionProvider", "CPUExecutionProvider")]
            self._converter = ort.InferenceSession(conv, providers=conv_providers)
        self._recognizers = [ort.InferenceSession(os.path.join(os.path.dirname(model_path), r + ".onnx"),
                                                  providers=[p for p in ort.get_available_providers()
                                                             if p in ("CUDAExecutionProvider", "CPUExecutionProvider")])
                             for r in spec.get("recognizers", ())]
        self._emap = None
        if spec["source"] == "emap":
            import onnx
            from onnx import numpy_helper
            # inswapper keeps its 512x512 emap as the graph's last initializer.
            self._emap = numpy_helper.to_array(onnx.load(model_path).graph.initializer[-1]).astype(np.float32)
        self._source_cache: Tuple[Any, Optional[np.ndarray]] = (None, None)

        self._providers = providers
        self._inputs = spec.get("inputs", ("target", "source"))
        self._runner = _Runner(model_path, providers, 1, size, self.name, self._inputs)
        self.session = self._runner.session
        # batch -> _Runner for the pixel boost tiles in one pass; False if
        # the model can't run batched; absent until prepare_boost built it.
        self._batched: Dict[int, Any] = {}
        self._batched_building: set = set()
        self._batched_lock = threading.Lock()

    @property
    def has_mask(self) -> bool:
        return self._runner.mask_name is not None

    def run_model(self, source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """The swap model on a (n, 3, size, size) blob; n is 1 or a prepared batch."""
        runner = self._runner if target.shape[0] == 1 else self._batched[target.shape[0]]
        return runner.run(source, target)

    # ── source ───────────────────────────────────────────────────────────

    def source_input(self, source_face: Face) -> np.ndarray:
        """The model's source input for this face, cached for the last face."""
        kind = self.spec["source"]
        key_arr = source_face.normed_embedding if kind in ("norm", "emap") else source_face.embedding
        key = (id(source_face), kind, None if key_arr is None else np.asarray(key_arr).tobytes())
        if self._source_cache[0] == key:
            return self._source_cache[1]
        if kind == "norm":
            value = np.asarray(source_face.normed_embedding, np.float32).reshape(1, -1)
        elif kind == "emap":
            value = np.asarray(source_face.normed_embedding, np.float32).reshape(1, -1) @ self._emap
            value = value / np.linalg.norm(value)
        elif kind == "raw":
            value = np.asarray(source_face.embedding, np.float32).reshape(1, -1)
        elif kind in ("convert", "convert_n"):
            raw = np.asarray(source_face.embedding, np.float32).reshape(1, 512)
            value = self._converter.run(None, {"input": raw})[0].reshape(1, -1).astype(np.float32)
            if kind == "convert_n":
                value = value / np.linalg.norm(value)
        elif kind == "cscs":
            img = getattr(source_face, "source_image", None)
            if img is None:
                raise ValueError(f"{self.name} needs the source photo (Face.source_image)")
            M = cv2.estimateAffinePartial2D(np.asarray(source_face.kps, np.float32), TEMPLATES["ffhq_512"] * 512,
                                            method=cv2.RANSAC, ransacReprojThreshold=100)[0]
            crop = cv2.resize(cv2.warpAffine(img, M, (512, 512)), (112, 112), interpolation=cv2.INTER_LINEAR)
            blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            value = np.zeros((1, 512), np.float32)
            for rec in self._recognizers:
                e = rec.run(None, {"input": blob})[0].reshape(1, -1).astype(np.float32)
                value += e / np.linalg.norm(e)
        else:
            img = getattr(source_face, "source_image", None)
            if img is None:
                raise ValueError(f"{self.name} needs the source photo (Face.source_image)")
            template, size = ("arcface_112_v2", 112) if kind == "image112" else ("ffhq_512", 256)
            M = cv2.estimateAffinePartial2D(np.asarray(source_face.kps, np.float32),
                                            TEMPLATES[template] * size, method=cv2.RANSAC,
                                            ransacReprojThreshold=100)[0]
            crop = cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REPLICATE,
                                  flags=cv2.INTER_AREA)
            value = cv2.dnn.blobFromImage(crop, 1.0 / 255.0, (size, size), swapRB=True)
        value = np.ascontiguousarray(value, dtype=np.float32)
        self._source_cache = (key, value)
        return value

    def balanced_source(self, source_face: Face, target_face: Optional[Face], weight: float) -> np.ndarray:
        """The source input pushed away from (weight > 0.5) or towards
        (weight < 0.5) the face in the frame, as FaceFusion's face swapper
        weight does: source * (1 - w) + target * w with w from 0.35 at
        weight 0 to -0.35 at weight 1; 0.5 leaves the source as it is.
        Embedding sources only, and only with the target's embedding."""
        source = self.source_input(source_face)
        kind = self.spec["source"]
        if (abs(weight - 0.5) < 1e-6 or kind.startswith("image") or target_face is None
                or getattr(target_face, "embedding", None) is None):
            return source
        w = float(np.interp(weight, [0.0, 1.0], [0.35, -0.35]))
        # The target embedding on the source's own scale: raw for models fed
        # the raw (or converted raw) embedding, length ~20, normalised for
        # the rest; a normalised target barely moves a raw source.
        raw = kind in ("convert", "raw")
        target = np.asarray(target_face.embedding if raw else target_face.normed_embedding,
                            np.float32).reshape(1, -1)
        return np.ascontiguousarray(source * (1.0 - w) + target * w, dtype=np.float32)

    # ── target ───────────────────────────────────────────────────────────

    def align(self, img: Frame, kps: np.ndarray, boost: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Aligned crop (size * boost square) and the frame -> crop affine matrix."""
        kps = np.asarray(kps, dtype=np.float32)
        # RANSAC with a huge threshold keeps every point: a plain least
        # squares similarity fit, as FaceFusion does.
        M = cv2.estimateAffinePartial2D(kps, self._template * boost, method=cv2.RANSAC,
                                        ransacReprojThreshold=100)[0]
        size = (self.input_size[0] * boost, self.input_size[1] * boost)
        aimg = cv2.warpAffine(img, M, size, borderMode=cv2.BORDER_REPLICATE,
                              flags=cv2.INTER_AREA)
        return aimg, M

    def _blob(self, aimg: np.ndarray) -> np.ndarray:
        """(1, 3, h, w) model input for an aligned BGR crop."""
        if np.all(self._std == self._std[0]):
            # (x/255 - mean) / std == (x - 255 mean) / (255 std): one cv2 call.
            return cv2.dnn.blobFromImage(aimg, 1.0 / (255.0 * float(self._std[0])), aimg.shape[1::-1],
                                         tuple(float(m) * 255.0 for m in self._mean), swapRB=True)
        rgb = cv2.cvtColor(aimg, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb * (1.0 / 255.0) - self._mean) / self._std
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])

    def _to_bgr(self, out: np.ndarray) -> np.ndarray:
        """uint8 BGR crop from one (3, h, w) model output: per channel
        x * scale + offset, saturated to uint8 by cv2 (a numpy transpose,
        clip and cast took 4.2 ms at 512 px, this ~0.5 ms)."""
        if self.spec["denorm"]:
            scale, offset = self._std * 255.0, self._mean * 255.0
        else:
            scale, offset = np.full(3, 255.0, np.float32), np.zeros(3, np.float32)
        channels = [cv2.addWeighted(np.ascontiguousarray(out[c]), float(scale[c]), out[c], 0.0,
                                    float(offset[c]), dtype=cv2.CV_8U) for c in (2, 1, 0)]
        return cv2.merge(channels)

    def swap_aligned(self, aimg: np.ndarray, source_face: Face, source: Optional[np.ndarray] = None
                     ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Swapped BGR crop (uint8) and the model's face mask (float32, 0..1,
        or None if the model has none). ``source`` overrides the model's
        source input (see balanced_source)."""
        if source is None:
            source = self.source_input(source_face)
        out, mask = self.run_model(source, self._blob(aimg))
        return self._to_bgr(out[0]), (None if mask is None else np.clip(mask[0, 0], 0.0, 1.0))

    # ── pixel boost ──────────────────────────────────────────────────────

    def prepare_boost(self, boost: int, wait: bool = False) -> bool:
        """Build the batched model for ``boost`` (boost^2 tiles in one pass)
        in a background thread, or here if ``wait``. Until it is ready, or if
        the model can't run batched, the tiles go through one by one.
        Returns whether the batched model is ready."""
        n = boost * boost
        with self._batched_lock:
            if n in self._batched:
                return bool(self._batched[n])
            if n in self._batched_building:
                building = True
            else:
                self._batched_building.add(n)
                building = False
        if not building:
            if wait:
                self._build_batched(n)
            else:
                threading.Thread(target=self._build_batched, args=(n,), daemon=True).start()
        return bool(self._batched.get(n))

    def _build_batched(self, n: int) -> None:
        runner: Any = False
        try:
            path = batch_model_path(self.model_file, n, self._inputs[1])
            candidate = _Runner(path, self._providers, n, self.input_size[0], f"{self.name} x{n}", self._inputs)
            # Same tiles through both: a model whose source path doesn't
            # broadcast gives a different face (or fails) and is not used.
            rng = np.random.default_rng(0)
            size = self.input_size[0]
            base = cv2.GaussianBlur(rng.integers(0, 256, (size, size, 3), dtype=np.uint8), (0, 0), 3)
            tiles = [np.roll(base, 17 * i, axis=1) for i in range(n)]
            src = np.zeros(self._runner.source_shape, np.float32)
            src.flat[::7] = 0.1
            batch_out, _ = candidate.run(src, np.concatenate([self._blob(t) for t in tiles]))
            worst = 0.0
            for i, t in enumerate(tiles):
                one, _ = self._runner.run(src, self._blob(t))
                worst = max(worst, float(np.abs(one[0] - batch_out[i]).mean()))
            if worst < 0.01:
                runner = candidate
            else:
                print(f"{self.name}: batched pixel boost differs ({worst:.4f}), not used")
        except Exception as e:
            print(f"{self.name}: batched pixel boost unavailable ({e})")
        with self._batched_lock:
            self._batched[n] = runner
            self._batched_building.discard(n)

    def swap(self, img: Frame, target_face: Face, source_face: Face, boost: int = 1,
             weight: float = 0.5) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Swapped crop, its affine matrix and the model's mask.

        ``weight`` is the identity weight of balanced_source (needs the
        target face's embedding when it isn't 0.5).

        ``boost`` > 1 is FaceFusion's pixel boost: the crop is taken at
        size * boost and split into boost^2 interleaved crops of the model's
        size (every boost-th pixel, each a whole face), each is swapped, and
        the results are woven back together, so the face keeps more of the
        camera's resolution. The tiles go through in one batched pass once
        prepare_boost has built it, else one by one.
        """
        aimg, M = self.align(img, target_face.kps, boost)
        source = self.balanced_source(source_face, target_face, weight)
        if boost == 1:
            bgr, mask = self.swap_aligned(aimg, source_face, source)
            return bgr, M, mask
        # Normalise the whole crop once, cut the tiles out of the blob and
        # weave the outputs back before the one conversion to uint8.
        # Tile (i, j) is every boost-th pixel from row i, column j: one
        # reshape + transpose cuts them all out, the inverse weaves them back.
        n, size = boost * boost, self.input_size[0]
        full = self._blob(aimg)[0]
        tiles = np.ascontiguousarray(
            full.reshape(3, size, boost, size, boost).transpose(2, 4, 0, 1, 3).reshape(n, 3, size, size))
        if self.prepare_boost(boost):
            outs, masks = self.run_model(source, tiles)
        else:
            runs = [self.run_model(source, tiles[k:k + 1]) for k in range(n)]
            outs = np.concatenate([o for o, _ in runs])
            masks = None if runs[0][1] is None else np.concatenate([m for _, m in runs])
        woven = outs.reshape(boost, boost, 3, size, size).transpose(2, 3, 0, 4, 1).reshape(3, size * boost,
                                                                                         size * boost)
        mask = None
        if masks is not None:
            mask = masks.reshape(boost, boost, size, size).transpose(2, 0, 3, 1).reshape(size * boost, size * boost)
            mask = np.clip(mask, 0.0, 1.0)
        return self._to_bgr(woven), M, mask
