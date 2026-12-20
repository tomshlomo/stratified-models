"""Versioned prediction artifacts containing JSON and checked numerical arrays.

Artifacts never import classes named in their manifest. Custom components are
decoded only through codecs explicitly supplied by the caller.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
import zipfile
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Protocol, cast, get_origin

import attrs
import cattrs
import numpy as np
from cattrs.errors import ForbiddenExtraKeysError
from cattrs.gen import make_dict_structure_fn
from cattrs.strategies import configure_tagged_union
from numpy.typing import NDArray

from stratified_models.errors import ArtifactError, ValidationError
from stratified_models.predict import FittedBinaryClassifier, FittedRegressor
from stratified_models.preprocessing import (
    AddIntercept,
    FittedAddIntercept,
    FittedFixedWidthBins,
    FittedStandardize,
    FittedTransform,
    FittedTransformChain,
    FixedWidthBins,
    Standardize,
    TransformChain,
    TransformRecipe,
)
from stratified_models.specs import (
    L1,
    L2,
    Axis,
    BinaryLogisticSpec,
    Graph,
    Laplacian,
    ModelSpec,
    Penalty,
    Pipeline,
    RegressionSpec,
)

type JsonValue = (
    None | bool | int | float | str | Sequence[JsonValue] | Mapping[str, JsonValue]
)
type Predictor = FittedRegressor | FittedBinaryClassifier

_FORMAT = "stratified-models-predictor"
_VERSION = 1
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_DEFAULT_MAX_BYTES = 512 * 1024 * 1024


class Codec(Protocol):
    """An explicitly installed codec; artifact files cannot install codecs."""

    @property
    def name(self) -> str: ...

    def matches(self, value: object) -> bool: ...

    def encode_value(self, value: object) -> Mapping[str, JsonValue]: ...

    def decode_value(self, state: Mapping[str, JsonValue]) -> object: ...


@attrs.frozen(kw_only=True)
class ComponentCodec[T]:
    name: str
    component_type: type[T]
    encode: Callable[[T], Mapping[str, JsonValue]]
    decode: Callable[[Mapping[str, JsonValue]], T]

    def __attrs_post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name
            or self.name.strip() != self.name
        ):
            msg = "A custom codec needs a nonempty, stable name."
            raise ArtifactError(msg)

    def matches(self, value: object) -> bool:
        return type(value) is self.component_type

    def encode_value(self, value: object) -> Mapping[str, JsonValue]:
        if not isinstance(value, self.component_type):
            msg = f"Codec {self.name!r} received an incompatible component."
            raise ArtifactError(msg)
        return self.encode(value)

    def decode_value(self, state: Mapping[str, JsonValue]) -> T:
        component = self.decode(state)
        if not isinstance(component, self.component_type):
            msg = f"Codec {self.name!r} returned an incompatible component."
            raise ArtifactError(msg)
        return component


@attrs.frozen(kw_only=True)
class CodecRegistry:
    codecs: tuple[Codec, ...] = attrs.field(factory=tuple, converter=tuple)

    def __attrs_post_init__(self) -> None:
        names = [_string(codec.name, "codec name") for codec in self.codecs]
        if any(not name or name.strip() != name for name in names):
            msg = "Custom codecs need nonempty, stable names."
            raise ArtifactError(msg)
        if len(set(names)) != len(names):
            msg = "Custom codec names must be unique."
            raise ArtifactError(msg)

    def encode(self, component: object) -> dict[str, JsonValue]:
        matches = [codec for codec in self.codecs if codec.matches(component)]
        if len(matches) != 1:
            msg = f"Provide one explicit codec for component {type(component).__qualname__!r}."
            raise ArtifactError(msg)
        codec = matches[0]
        return {
            "type": "custom",
            "codec": codec.name,
            "state": _mapping(dict(codec.encode_value(component)), "custom state"),
        }

    def decode(self, name: str, state: Mapping[str, JsonValue]) -> object:
        for codec in self.codecs:
            if codec.name == name:
                return codec.decode_value(state)
        msg = f"Artifact requires custom codec {name!r}; supply it explicitly."
        raise ArtifactError(msg)


_BUILTIN_REGISTRY = CodecRegistry()


def _mapping(value: object, name: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        msg = f"Artifact {name} must be a JSON object."
        raise ArtifactError(msg)
    return cast("dict[str, JsonValue]", value)


def _sequence(value: object, name: str) -> list[JsonValue]:
    if not isinstance(value, list):
        msg = f"Artifact {name} must be a JSON array."
        raise ArtifactError(msg)
    return cast("list[JsonValue]", value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        msg = f"Artifact {name} must be a string."
        raise ArtifactError(msg)
    return value


def _number(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        msg = f"Artifact {name} must be a finite number."
        raise ArtifactError(msg)
    return float(value)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"Artifact {name} must be an integer."
        raise ArtifactError(msg)
    return value


def _json_float(value: str) -> float:
    return _number(float(value), "JSON number")


def _invalid_json_constant(value: str) -> JsonValue:
    msg = f"Artifact JSON contains nonfinite constant {value!r}."
    raise ArtifactError(msg)


def _unique_json_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for name, value in pairs:
        if name in result:
            msg = f"Artifact JSON repeats key {name!r}."
            raise ArtifactError(msg)
        result[name] = value
    return result


def _node(value: object) -> str | int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        msg = "Artifact axis nodes must be strings or integers."
        raise ArtifactError(msg)
    return value


type _BuiltinTransform = (
    Standardize
    | FittedStandardize
    | AddIntercept
    | FittedAddIntercept
    | FixedWidthBins
    | FittedFixedWidthBins
)


@attrs.frozen(kw_only=True)
class _GraphReference:
    axis: str
    edges: tuple[tuple[str | int, str | int, float], ...]


def _json_object_hook(
    hook: Callable[[object, object], object],
) -> Callable[[object, object], object]:
    def structure(value: object, target: object) -> object:
        return hook(_mapping(value, "record"), target)

    return structure


def _schema_converter() -> cattrs.Converter:
    """Keep JSON primitives strict: cattrs' default scalar hooks coerce input."""
    converter = cattrs.Converter(
        forbid_extra_keys=True,
        detailed_validation=False,
        unstruct_collection_overrides={tuple: list},
    )
    converter.register_structure_hook(str, lambda value, _: _string(value, "string"))
    converter.register_structure_hook(int, lambda value, _: _integer(value, "integer"))
    converter.register_structure_hook(float, lambda value, _: _number(value, "number"))
    converter.register_structure_hook(str | int, lambda value, _: _node(value))
    generating: set[object] = set()

    def is_tuple(target: object) -> bool:
        return get_origin(target) is tuple and target not in generating

    def tuple_hook(target: object) -> Callable[[object, object], object]:
        # Delegate tuple arity and elements to cattrs while keeping nested
        # tuples subject to this same JSON-array boundary.
        generating.add(target)
        try:
            hook = converter.get_structure_hook(target, cache_result=False)
        finally:
            generating.remove(target)

        def structure(value: object, expected: object) -> object:
            return hook(_sequence(value, "tuple"), expected)

        return structure

    def record_hook(target: type[object]) -> Callable[[object, object], object]:
        hook = make_dict_structure_fn(target, converter)

        def structure(value: object, _: object) -> object:
            return hook(_mapping(value, "record"))

        return structure

    converter.register_structure_hook_factory(is_tuple, tuple_hook)
    converter.register_structure_hook_factory(attrs.has, record_hook)
    return converter


def _is_array_type(value: object) -> bool:
    return value is np.ndarray or get_origin(value) is np.ndarray


@attrs.frozen(kw_only=True)
class _ArtifactState:
    """Own one artifact's array table and its bidirectional schema converter."""

    registry: CodecRegistry
    arrays: dict[str, NDArray] = attrs.field(converter=dict)
    axes: tuple[Axis, ...]

    def array(self, value: NDArray, *, name: str | None = None) -> str:
        key = name if name is not None else f"array_{len(self.arrays)}"
        array = np.asarray(value)
        if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            msg = "Artifact arrays must have finite numerical values."
            raise ArtifactError(msg)
        self.arrays[key] = array
        return key

    def _restore_array(self, value: object, _: object) -> NDArray:
        return self.arrays[_string(value, "array reference")]

    @cached_property
    def converter(self) -> cattrs.Converter:
        converter = _schema_converter()
        converter.register_unstructure_hook_factory(
            _is_array_type, lambda _: self.array
        )
        converter.register_structure_hook_factory(
            _is_array_type, lambda _: self._restore_array
        )
        by_name = {axis.name: axis for axis in self.axes}

        def encode_graph(graph: Graph) -> object:
            return converter.unstructure(
                _GraphReference(axis=graph.axis.name, edges=graph.edges)
            )

        def decode_graph(value: object, _: object) -> Graph:
            reference = converter.structure(value, _GraphReference)
            return Graph(axis=by_name[reference.axis], edges=reference.edges)

        converter.register_unstructure_hook(Graph, encode_graph)
        converter.register_structure_hook(Graph, decode_graph)
        tags: Mapping[type[object], str] = {
            L1: "l1",
            L2: "l2",
            Laplacian: "laplacian",
            RegressionSpec: "regression",
            BinaryLogisticSpec: "binary",
            Standardize: "standardize",
            FittedStandardize: "fitted_standardize",
            AddIntercept: "intercept",
            FittedAddIntercept: "fitted_intercept",
            FixedWidthBins: "bins",
            FittedFixedWidthBins: "fitted_bins",
        }
        for union, tag in (
            (Penalty.__value__, "type"),
            (ModelSpec.__value__, "task"),
            (_BuiltinTransform.__value__, "type"),
        ):
            configure_tagged_union(
                union, converter, tag_name=tag, tag_generator=tags.__getitem__
            )
            converter.register_structure_hook(
                union, _json_object_hook(converter.get_structure_hook(union))
            )
        return converter

    def step(self, step: object) -> dict[str, JsonValue]:
        if isinstance(
            step,
            (
                Standardize,
                FittedStandardize,
                AddIntercept,
                FittedAddIntercept,
                FixedWidthBins,
                FittedFixedWidthBins,
            ),
        ):
            return _mapping(
                self.converter.unstructure(step, unstructure_as=_BuiltinTransform),
                "transform",
            )
        return self.registry.encode(step)

    def decode_step(self, value: object) -> object:
        state = _mapping(value, "transform")
        if state.get("type") == "custom":
            return self.registry.decode(
                _string(state["codec"], "custom codec"),
                _mapping(state["state"], "custom state"),
            )
        return self.converter.structure(state, _BuiltinTransform.__value__)


def _atomic_write(path: Path, content: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_artifact(
    predictor: Predictor,
    path: str | Path,
    *,
    registry: CodecRegistry = _BUILTIN_REGISTRY,
    overwrite: bool = False,
) -> Path:
    """Save prediction state to a directory, without training data or caches."""
    if not isinstance(predictor, (FittedRegressor, FittedBinaryClassifier)):
        msg = "Only fitted native predictors can be persisted."
        raise ArtifactError(msg)
    destination = Path(path)
    if destination.exists() and not destination.is_dir():
        msg = "An artifact destination must be a directory."
        raise ArtifactError(msg)
    if not overwrite and any(
        (destination / name).exists() for name in ("manifest.json", "arrays.npz")
    ):
        msg = "Artifact already exists; pass overwrite=True to replace it."
        raise ArtifactError(msg)
    encoder = _ArtifactState(
        registry=registry, arrays={}, axes=predictor.pipeline.model.axes
    )
    encoder.array(predictor.coefficients, name="coefficients")
    preprocessing = [
        encoder.step(step) for step in predictor.pipeline.preprocessing.steps
    ]
    fitted = [encoder.step(step) for step in predictor.transformers.steps]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, array in encoder.arrays.items():
            array_buffer = io.BytesIO()
            np.save(array_buffer, array, allow_pickle=False)
            archive.writestr(f"{name}.npy", array_buffer.getvalue())
    payload = buffer.getvalue()
    manifest = {
        "format": _FORMAT,
        "version": _VERSION,
        "model": encoder.converter.unstructure(
            predictor.pipeline.model, unstructure_as=ModelSpec
        ),
        "preprocessing": preprocessing,
        "transformers": fitted,
        "weights": dict(predictor.weights),
        "coefficients": "coefficients",
        "arrays": {
            name: {"shape": list(array.shape), "dtype": array.dtype.str}
            for name, array in encoder.arrays.items()
        },
        "payload": {
            "file": "arrays.npz",
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }
    try:
        encoded_manifest = json.dumps(
            manifest, allow_nan=False, ensure_ascii=False, indent=2
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        msg = "A component codec returned state that is not finite JSON data."
        raise ArtifactError(msg) from error
    destination.mkdir(parents=True, exist_ok=True)
    _atomic_write(destination / "arrays.npz", payload)
    _atomic_write(destination / "manifest.json", encoded_manifest)
    return destination


def _checked_arrays(
    payload: bytes, metadata: object, max_bytes: int
) -> dict[str, NDArray]:
    descriptions = _mapping(metadata, "arrays")
    arrays: dict[str, NDArray] = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        if len(members) != len(descriptions) or len(
            {member.filename for member in members}
        ) != len(members):
            msg = "Artifact array entries do not match their manifest."
            raise ArtifactError(msg)
        if sum(member.file_size for member in members) > max_bytes:
            msg = "Artifact arrays exceed the configured memory budget."
            raise ArtifactError(msg)
        for name, description in descriptions.items():
            if not name or not name.replace("_", "").isalnum():
                msg = "Artifact array names must be simple identifiers."
                raise ArtifactError(msg)
            expected = _mapping(description, "array description")
            shape = tuple(
                _integer(part, "array dimension")
                for part in _sequence(expected["shape"], "array shape")
            )
            dtype = np.dtype(_string(expected["dtype"], "array dtype"))
            if (
                any(size < 0 for size in shape)
                or dtype.kind not in "fiu"
                or math.prod(shape) * dtype.itemsize > max_bytes
            ):
                msg = "Artifact array shape or dtype is unsupported or exceeds its budget."
                raise ArtifactError(msg)
            member = archive.getinfo(f"{name}.npy")
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    actual_shape, _, actual_dtype = np.lib.format.read_array_header_1_0(
                        stream
                    )
                elif version == (2, 0):
                    actual_shape, _, actual_dtype = np.lib.format.read_array_header_2_0(
                        stream
                    )
                else:
                    msg = "Unsupported NumPy array format version."
                    raise ArtifactError(msg)
                if (
                    actual_shape != shape
                    or actual_dtype != dtype
                    or stream.tell() + math.prod(shape) * dtype.itemsize
                    != member.file_size
                ):
                    msg = (
                        "Artifact array header does not match its declared shape/dtype."
                    )
                    raise ArtifactError(msg)
            with archive.open(member) as stream:
                array = np.load(stream, allow_pickle=False)
            if not isinstance(array, np.ndarray) or not np.isfinite(array).all():
                msg = "Artifact arrays must contain finite numerical values."
                raise ArtifactError(msg)
            array.flags.writeable = False
            arrays[name] = array
    return arrays


def _read_bounded(path: Path, limit: int, kind: str) -> bytes:
    # Bound the read itself so a changing file cannot bypass a prior size check.
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        msg = f"Artifact {kind} exceeds its supported byte budget."
        raise ArtifactError(msg)
    return payload


def _load(path: Path, registry: CodecRegistry, max_bytes: int) -> Predictor:
    manifest_path = path / "manifest.json"
    manifest = _mapping(
        json.loads(
            _read_bounded(manifest_path, _MAX_MANIFEST_BYTES, "manifest").decode(
                "utf-8"
            ),
            parse_constant=_invalid_json_constant,
            parse_float=_json_float,
            object_pairs_hook=_unique_json_object,
        ),
        "manifest",
    )
    if (
        manifest.get("format") != _FORMAT
        or _integer(manifest.get("version"), "format version") != _VERSION
    ):
        msg = "Unsupported artifact format or version."
        raise ArtifactError(msg)
    payload_description = _mapping(manifest["payload"], "payload")
    if payload_description["file"] != "arrays.npz":
        msg = "Artifact payload must be arrays.npz in the artifact directory."
        raise ArtifactError(msg)
    payload_path = path / "arrays.npz"
    payload = _read_bounded(payload_path, max_bytes, "payload")
    if hashlib.sha256(payload).hexdigest() != payload_description["sha256"]:
        msg = "Artifact payload checksum does not match its manifest."
        raise ArtifactError(msg)
    arrays = _checked_arrays(payload, manifest["arrays"], max_bytes)
    model_state = _mapping(manifest["model"], "model")
    axes = _schema_converter().structure(model_state["axes"], tuple[Axis, ...])
    decoder = _ArtifactState(registry=registry, arrays=arrays, axes=axes)
    model: object = decoder.converter.structure(model_state, ModelSpec.__value__)
    assert isinstance(model, (RegressionSpec, BinaryLogisticSpec))
    recipe_steps = tuple(
        decoder.decode_step(step)
        for step in _sequence(manifest["preprocessing"], "preprocessing")
    )
    if any(
        not isinstance(step, (FittedTransform, TransformRecipe))
        for step in recipe_steps
    ):
        msg = (
            "Decoded preprocessing components do not implement the transform protocol."
        )
        raise ArtifactError(msg)
    fitted_steps = tuple(
        decoder.decode_step(step)
        for step in _sequence(manifest["transformers"], "transformers")
    )
    if any(not isinstance(step, FittedTransform) for step in fitted_steps):
        msg = (
            "Decoded fitted components do not implement the fitted-transform protocol."
        )
        raise ArtifactError(msg)
    transformers = FittedTransformChain(
        steps=cast("tuple[FittedTransform, ...]", fitted_steps)
    )
    preprocessing = TransformChain(
        steps=cast("tuple[FittedTransform | TransformRecipe, ...]", recipe_steps)
    )
    weights = {
        name: _number(weight, "effective weight")
        for name, weight in _mapping(manifest["weights"], "weights").items()
    }
    if set(weights) != {penalty.name for penalty in model.penalties} or any(
        weight < 0 for weight in weights.values()
    ):
        msg = "Artifact effective weights must match its named nonnegative penalties."
        raise ArtifactError(msg)
    coefficients = arrays[_string(manifest["coefficients"], "coefficients array")]
    expected_shape = (math.prod(axis.size for axis in model.axes), len(model.features))
    if coefficients.shape != expected_shape or coefficients.dtype.kind != "f":
        msg = "Artifact coefficient shape/dtype does not match its model schema."
        raise ArtifactError(msg)
    if isinstance(model, RegressionSpec):
        return FittedRegressor(
            pipeline=Pipeline(preprocessing=preprocessing, model=model),
            transformers=transformers,
            coefficients=coefficients,
            weights=weights,
            training_diagnostics=None,
        )
    return FittedBinaryClassifier(
        pipeline=Pipeline(preprocessing=preprocessing, model=model),
        transformers=transformers,
        coefficients=coefficients,
        weights=weights,
        training_diagnostics=None,
    )


def load_artifact(
    path: str | Path,
    *,
    registry: CodecRegistry = _BUILTIN_REGISTRY,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> Predictor:
    """Load checked prediction state; no pickles or dynamic imports are used."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        msg = "max_bytes must be a positive integer."
        raise ArtifactError(msg)
    try:
        return _load(Path(path), registry, max_bytes)
    except ArtifactError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        EOFError,
        RecursionError,
        zipfile.BadZipFile,
        NotImplementedError,
        ForbiddenExtraKeysError,
        ValidationError,
    ) as error:
        msg = f"Invalid prediction artifact: {error}"
        raise ArtifactError(msg) from error


def load_regressor(
    path: str | Path,
    *,
    registry: CodecRegistry = _BUILTIN_REGISTRY,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> FittedRegressor:
    predictor = load_artifact(path, registry=registry, max_bytes=max_bytes)
    if not isinstance(predictor, FittedRegressor):
        msg = "Artifact contains a binary classifier, not a regressor."
        raise ArtifactError(msg)
    return predictor


def load_binary_classifier(
    path: str | Path,
    *,
    registry: CodecRegistry = _BUILTIN_REGISTRY,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> FittedBinaryClassifier:
    predictor = load_artifact(path, registry=registry, max_bytes=max_bytes)
    if not isinstance(predictor, FittedBinaryClassifier):
        msg = "Artifact contains a regressor, not a binary classifier."
        raise ArtifactError(msg)
    return predictor
