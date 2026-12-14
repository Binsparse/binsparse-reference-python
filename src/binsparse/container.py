"""Container adapters for reading and writing Binsparse data."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import MutableMapping
import json
import re
from typing import Any

import numpy as np

from .errors import BinsparseParseError

BINSPARSE_HEADER = "binsparse"


def _wrap_header(value: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {BINSPARSE_HEADER: value}


def _unwrap_header(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BinsparseParseError("Binsparse metadata must be a JSON object")
    try:
        header = value[BINSPARSE_HEADER]
    except KeyError as error:
        raise BinsparseParseError("missing 'binsparse' JSON namespace") from error
    if not isinstance(header, dict):
        raise BinsparseParseError("the 'binsparse' JSON namespace must be an object")
    return header


dtype_to_str = {
    np.dtype("int8"): "int8",
    np.dtype("int16"): "int16",
    np.dtype("int32"): "int32",
    np.dtype("int64"): "int64",
    np.dtype("uint8"): "uint8",
    np.dtype("uint16"): "uint16",
    np.dtype("uint32"): "uint32",
    np.dtype("uint64"): "uint64",
    np.dtype("float32"): "float32",
    np.dtype("float64"): "float64",
    np.dtype("bool"): "bint8",
}

str_to_dtype = {value: key for key, value in dtype_to_str.items()}


class BinsparseContainer(ABC):
    """Common interface to a Binsparse binary container or container group."""

    def __init__(self, mmap: bool = False) -> None:
        self.data_types: dict[str, str] = {}
        self.mmap: bool = mmap

    def read_header(self) -> dict[str, Any]:
        """Return the decoded Binsparse JSON descriptor."""
        header = self._read_header()
        if not isinstance(header.get("data_types"), dict):
            raise BinsparseParseError("data_types must be an object")
        return header

    @abstractmethod
    def _read_header(self) -> dict[str, Any]:
        """Read and decode the Binsparse header from the backend."""

    def write_header(self, value: dict[str, Any]) -> None:
        """Store a Binsparse JSON descriptor."""
        if not isinstance(value, dict):
            raise TypeError("the binsparse header must be a dictionary")
        header = {**value, "data_types": self.data_types.copy()}
        json.dumps(header)
        self._write_header(header)

    @abstractmethod
    def _write_header(self, value: dict[str, Any]) -> None:
        """Write a validated Binsparse header to the backend."""

    def read_buffer(
        self,
        key: str,
        expected_size: int | None = None,
        *,
        copy: bool | None = None,
    ) -> np.ndarray:
        """Read and decode a named binary array."""
        header = self.read_header()
        try:
            declared = header["data_types"][key]
        except KeyError as error:
            raise BinsparseParseError(f"missing data type for buffer {key!r}") from error
        if not isinstance(declared, str):
            raise BinsparseParseError(f"data type for buffer {key!r} must be a string")
        def decode(data_type: str, data: np.ndarray) -> np.ndarray:
            if (match := re.fullmatch(r"iso\[(.*)\]", data_type)) is not None:
                if expected_size is None:
                    raise BinsparseParseError(
                        "expected_size is required when reading an ISO buffer"
                    )
                decoded = decode(match.group(1), data)
                if decoded.size != 1:
                    raise BinsparseParseError("an ISO buffer must contain one value")
                return np.broadcast_to(decoded.reshape(1), (expected_size,))
            if (match := re.fullmatch(r"complex\[(.*)\]", data_type)) is not None:
                decoded = decode(match.group(1), data)
                if decoded.dtype not in {np.dtype("float32"), np.dtype("float64")}:
                    raise BinsparseParseError("complex values require float32 or float64")
                if decoded.ndim != 1 or decoded.size % 2 != 0:
                    raise BinsparseParseError("invalid complex value buffer")
                complex_dtype = (
                    np.complex64 if decoded.dtype == np.float32 else np.complex128
                )
                return np.ascontiguousarray(decoded).view(complex_dtype)
            if re.fullmatch(r"[^\[\]]+", data_type) is None:
                raise BinsparseParseError(f"unknown Binsparse type wrapper {data_type!r}")
            try:
                dtype = str_to_dtype[data_type]
            except KeyError as error:
                raise BinsparseParseError(f"unknown Binsparse type {data_type!r}") from error
            return np.asanyarray(data, dtype=dtype)  # type: ignore[call-overload]
        encoded = self._mmap_buffer(key) if self.mmap else self._read_buffer(key)
        data = decode(declared, encoded)
        if expected_size is not None and data.size != expected_size:
            raise BinsparseParseError(
                f"buffer {key!r} has size {data.size}, expected {expected_size}"
            )
        shares_memory = np.shares_memory(data, encoded)
        if copy is False and data.size > 0 and not shares_memory:
            raise ValueError(f"copy=False cannot decode buffer {key!r} without copying")
        if copy is True and shares_memory:
            return data.copy()
        return data

    @abstractmethod
    def _read_buffer(self, key: str) -> np.ndarray:
        """Read a named binary array without applying Binsparse decoding."""

    def _mmap_buffer(self, key: str) -> np.ndarray:
        """Map a named binary array into memory without applying Binsparse decoding."""
        raise NotImplementedError("memory mapping is not supported by this container")

    def write_buffer(
        self,
        key: str,
        value: np.ndarray,
        *,
        copy: bool | None = None,
    ) -> None:
        """Encode, create or replace a named array and record its data type."""
        def encode(
            data: np.ndarray,
            copy: bool | None,
            *,
            detect_iso: bool = True,
        ) -> tuple[np.ndarray, str]:
            if (
                detect_iso
                and data.size > 0
                and data.ndim == 1
                and data.strides == (0,)
            ):
                encoded, data_type = encode(data[:1], copy, detect_iso=False)
                return encoded, f"iso[{data_type}]"
            if data.dtype == np.bool_:
                encoded = data.view(np.uint8)
                return encoded.copy() if copy is True else encoded, "bint8"
            if np.issubdtype(data.dtype, np.complexfloating):
                if data.dtype not in {np.dtype("complex64"), np.dtype("complex128")}:
                    raise TypeError(f"unsupported complex dtype: {data.dtype}")
                if not data.flags.c_contiguous:
                    if copy is False:
                        raise ValueError(
                            f"copy=False cannot encode buffer {key!r} without copying"
                        )
                    data = np.ascontiguousarray(data)
                dtype = np.dtype("float32" if data.dtype == np.complex64 else "float64")
                encoded, data_type = encode(data.view(dtype), copy, detect_iso=False)
                return encoded, f"complex[{data_type}]"
            try:
                data_type = dtype_to_str[data.dtype]
            except KeyError as error:
                raise TypeError(f"unsupported Binsparse dtype: {data.dtype}") from error
            return data.copy() if copy is True else data, data_type

        if not isinstance(value, np.ndarray):
            raise TypeError("buffer value must be a NumPy ndarray")
        encoded, data_type = encode(value, copy)
        self._write_buffer(key, encoded)
        self.data_types[key] = data_type

    @abstractmethod
    def _write_buffer(self, key: str, value: np.ndarray) -> None:
        """Write an already encoded named binary array."""


class InMemoryBinsparseContainer(BinsparseContainer):
    """Store a Binsparse descriptor and its arrays directly in memory."""

    def __init__(
        self,
        header: dict[str, Any] | None = None,
        buffers: list[np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.header = {} if header is None else header
        self.buffers = [] if buffers is None else buffers
        data_types = self.header.get("data_types")
        if isinstance(data_types, dict):
            self.data_types.update(data_types)

    def _read_header(self) -> dict[str, Any]:
        return self.header

    def _write_header(self, value: dict[str, Any]) -> None:
        self.header.clear()
        self.header.update(value)

    def _read_buffer(self, key: str) -> np.ndarray:
        try:
            index = list(self.header["data_types"]).index(key)
        except (KeyError, ValueError) as error:
            raise KeyError(f"in-memory container has no buffer {key!r}") from error
        try:
            return self.buffers[index]
        except IndexError as error:
            raise KeyError(f"in-memory container has no buffer {key!r}") from error

    def _write_buffer(self, key: str, value: np.ndarray) -> None:
        if key in self.data_types:
            self.buffers[list(self.data_types).index(key)] = value
        else:
            self.buffers.append(value)


class HDF5BinsparseContainer(BinsparseContainer):
    """Adapt an h5py ``Container`` or ``Group``."""

    def __init__(self, group: Any, mmap: bool = False):
        super().__init__(mmap=mmap)
        self.group = group

    def _read_header(self) -> dict[str, Any]:
        try:
            value = self.group.attrs[BINSPARSE_HEADER]
        except KeyError as error:
            raise KeyError("HDF5 group has no 'binsparse' attribute") from error
        return _unwrap_header(json.loads(value))

    def _write_header(self, value: dict[str, Any]) -> None:
        self.group.attrs[BINSPARSE_HEADER] = json.dumps(
            _wrap_header(value), indent=2, sort_keys=True, separators=(",", ": ")
        )

    def _read_buffer(self, key: str) -> np.ndarray:
        return np.asarray(self.group[key][()])

    def _check_mmapable(self, dataset: Any) -> bool:
        """Raises if the dataset is not mmapable, returns file offset otherwise"""
        import h5py

        if dataset.compression is not None:
            raise ValueError(
                f"HDF5 dataset {dataset.name!r} is compressed "
                "and cannot be memory-mapped"
            )
        if dataset.id.get_create_plist().get_layout() != h5py.h5d.CONTIGUOUS:
            raise ValueError(
                f"HDF5 dataset {dataset.name!r} is not stored contiguously"
                "and cannot be memory-mapped"
            )
        offset = dataset.id.get_offset()
        if offset is None:
            raise ValueError(f"HDF5 dataset {dataset.name!r} reported no file offset")
        return offset

    def _mmap_buffer(self, key: str) -> np.ndarray:
        dataset = self.group[key]
        offset = self._check_mmapable(dataset)
        return np.memmap(
            dataset.file.filename,
            dtype=dataset.dtype,
            mode="r",
            offset=offset,
            shape=dataset.shape,
        )

    def _write_buffer(self, key: str, value: np.ndarray) -> None:
        if key in self.group:
            del self.group[key]
        self.group.create_dataset(key, data=value)

class ZarrBinsparseContainer(BinsparseContainer):
    """Adapt a Zarr group without requiring Zarr as a dependency."""

    def __init__(self, group: Any):
        super().__init__()
        self.group = group

    def _read_header(self) -> dict[str, Any]:
        try:
            return _unwrap_header(self.group.attrs[BINSPARSE_HEADER])
        except KeyError as error:
            raise KeyError("Zarr group has no 'binsparse' attribute") from error

    def _write_header(self, value: dict[str, Any]) -> None:
        self.group.attrs[BINSPARSE_HEADER] = _wrap_header(value)

    def _read_buffer(self, key: str) -> np.ndarray:
        return np.asarray(self.group[key][...])

    def _write_buffer(self, key: str, value: np.ndarray) -> None:
        if key in self.group:
            del self.group[key]
        if hasattr(self.group, "create_array"):
            self.group.create_array(key, data=value)
        else:
            self.group.create_dataset(key, data=value)

class NPZBinsparseContainer(BinsparseContainer):
    """Adapt a mutable mapping of NPZ entry names to NumPy arrays."""

    def __init__(self, file: MutableMapping[str, np.ndarray]):
        super().__init__()
        self.file = file

    def _read_header(self) -> dict[str, Any]:
        try:
            value = self.file[BINSPARSE_HEADER]
        except KeyError as error:
            raise KeyError("NPZ archive has no 'binsparse' entry") from error
        return _unwrap_header(json.loads(str(value.item())))

    def _write_header(self, value: dict[str, Any]) -> None:
        self.file[BINSPARSE_HEADER] = np.asarray(
            json.dumps(
                _wrap_header(value),
                indent=2,
                sort_keys=True,
                separators=(",", ": "),
            )
        )

    def _read_buffer(self, key: str) -> np.ndarray:
        if key == BINSPARSE_HEADER:
            raise KeyError("use read_header() to access binsparse metadata")
        return self.file[key]

    def _write_buffer(self, key: str, value: np.ndarray) -> None:
        if key == BINSPARSE_HEADER:
            raise KeyError("use write_header() to set binsparse metadata")
        self.file[key] = value

__all__ = [
    "BINSPARSE_HEADER",
    "BinsparseContainer",
    "HDF5BinsparseContainer",
    "InMemoryBinsparseContainer",
    "ZarrBinsparseContainer",
    "NPZBinsparseContainer",
]
