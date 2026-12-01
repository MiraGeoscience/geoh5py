# ''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
#  Copyright (c) 2020-2026 Mira Geoscience Ltd.                                '
#                                                                              '
#  This file is part of geoh5py.                                               '
#                                                                              '
#  geoh5py is free software: you can redistribute it and/or modify             '
#  it under the terms of the GNU Lesser General Public License as published by '
#  the Free Software Foundation, either version 3 of the License, or           '
#  (at your option) any later version.                                         '
#                                                                              '
#  geoh5py is distributed in the hope that it will be useful,                  '
#  but WITHOUT ANY WARRANTY; without even the implied warranty of              '
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the               '
#  GNU Lesser General Public License for more details.                         '
#                                                                              '
#  You should have received a copy of the GNU Lesser General Public License    '
#  along with geoh5py.  If not, see <https://www.gnu.org/licenses/>.           '
# ''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''


from __future__ import annotations

from io import BytesIO

import numpy as np
from h5py import special_dtype
from PIL import Image

from geoh5py.shared.utils import find_unique_name


class ReferenceValueMap:
    """
    Maps from reference index to reference value of ReferencedData.

    :param value_map: A mapping of positive integers to strings.
        The key '0' is reserved for 'Unknown'.
    :param name: The name of the value map.
    :param main: Whether this is the main value map for the data.
        If True, it will be used for mapping values to strings.
        If False, it will be stored as an auxiliary value map.
    """

    MAP_DTYPE = np.dtype([("Key", "<u4"), ("Value", special_dtype(vlen=str))])
    PATTERN_DTYPE = np.dtype([("Key", "<u4"), ("PatternIndex", "<i4")])

    def __init__(
        self,
        value_map: dict[int, str] | np.ndarray | tuple,
        *,
        name: str = "Value map",
        main: bool = False,
        pattern_map: dict | None = None,
        pattern_names: list[str] | None = None,
        patterns: list | None = None,
    ):
        self._main = bool(main)
        self._map: np.ndarray = self.validate_value_map(value_map, self._main)
        self._pattern_map: dict[int, int] = {} if pattern_map is None else pattern_map
        self._pattern_names: list[str] = [] if pattern_names is None else pattern_names
        self._patterns: list[bytes] = [] if patterns is None else patterns
        self.name = name

    def __getitem__(self, item: int) -> str:
        return dict(self._map)[item]

    def __len__(self) -> int:
        return len(self._map)

    def __call__(self) -> dict:
        try:
            map_string = self._map.astype(self.MAP_DTYPE)
        except UnicodeDecodeError:
            map_string = self._map

        return dict(map_string)

    @classmethod
    def validate_value_map(
        cls, value_map: np.ndarray | dict, main: bool = False
    ) -> np.ndarray:
        """
        Verify that the key and value are valid.
        It raises errors if there is an issue

        :param value_map: Array of key, value pairs.
        :param main: Whether this is the main value map for the data.
            If True, it will be used for mapping values to strings.
            If False, it will be stored as an auxiliary value map.

        :return: A validated value map as a numpy recarray.
        """
        if isinstance(value_map, tuple):
            value_map = dict(value_map)

        if isinstance(value_map, np.ndarray) and value_map.dtype.names is None:
            if value_map.ndim == 1:
                value_map = cls._dict_map_from_value_array(value_map)
            value_map = dict(value_map)

        if isinstance(value_map, dict):
            if not np.all(np.asarray(list(value_map)) >= 0):
                raise KeyError("Key must be an positive integer")

            value_map = np.array(list(value_map.items()), dtype=cls.MAP_DTYPE)

        if not isinstance(value_map, np.ndarray):
            raise TypeError("Value map must be a numpy array or dict.")

        # Check that names are strings, are unique for the "main" value map
        unique_names: list[str] = []
        for ind, (key, value) in enumerate(value_map):
            if isinstance(value, bytes):
                value = value.decode("utf-8")

            if isinstance(value, str) and main:
                value = find_unique_name(value, unique_names, case_sensitive=False)
                unique_names.append(value)

            value_map[ind] = (key, str(value))

        if value_map.dtype != cls.MAP_DTYPE:
            raise ValueError(f"Array of 'value_map' must be of dtype = {cls.MAP_DTYPE}")

        return value_map

    @property
    def map(self) -> np.ndarray:
        """
        A reference array mapping values to strings.
        The keys are positive integers, and the values description.
        The key '0' is always 'Unknown'.
        """
        return self._map

    def map_values(self, values: np.ndarray) -> np.ndarray:
        """
        Map the values to the reference values.

        :param values: The values to map.

        :return: The mapped values.
        """
        mapper = np.sort(self.map, order="Key")
        indices = np.searchsorted(mapper["Key"], values)
        return mapper["Value"][indices]

    def get_pattern(self, index: int | str) -> Image.Image:
        """
        Get the pattern name for a given index.

        :param index: The index of the pattern.

        :return: The pattern image.
        """
        if isinstance(index, str):
            try:
                index = self.pattern_names.index(index)
            except ValueError as error:
                raise ValueError("Pattern name not found in pattern names.") from error

        if index > len(self.patterns) or index < 0:
            raise ValueError("Index out of range.")

        return Image.open(BytesIO(self.patterns[index]))

    def set_pattern(self, index: int, name: str, pattern: Image.Image):
        """
        Set a pattern to the value map.

        :param index: The index of the value map to associate the pattern with.
        :param name: The name of the pattern.
        :param pattern: The pattern image.

        :return: The index of the added pattern.
        """
        if name in self.pattern_names:
            raise ValueError("Pattern name already exists.")

        if index > len(self.map):
            raise ValueError("Index out of range.")

        buffer = BytesIO()
        pattern.save(BytesIO(), format="PNG")
        png_bytes = buffer.getvalue()

        pattern_index = self.pattern_map.get(index, None)
        if pattern_index is None:
            self._pattern_names.append(name)
            self._patterns = np.append(self._patterns, [png_bytes])
        else:
            self._pattern_names[pattern_index] = name
            self._patterns[pattern_index] = png_bytes

        self.pattern_map[index] = len(self.pattern_names) - 1

    @property
    def pattern_map(self) -> dict[int, int]:
        """
        Return a dictionary mapping the pattern keys to the values.
        """
        return self._pattern_map

    @property
    def pattern_names(self) -> list[str]:
        """
        Return a list of pattern names.
        """
        return self._pattern_names

    @property
    def patterns(self) -> np.typing.NDArray[np.bytes_]:
        """
        Return an array of patterns.
        """
        return self._patterns

    @staticmethod
    def _dict_map_from_value_array(value_array: np.ndarray) -> dict:
        """
        Create a map from an array of values.

        :param value_array: The array of values to map.

        :return: A dictionary mapping indices to values.
        """
        unique_set = set(value_array)

        if np.issubdtype(value_array.dtype, np.number):
            unique_set.discard(0)
            return {int(val): f"Unit {val}" for val in unique_set}

        return {i + 1: str(value) for i, value in enumerate(value_array)}


BOOLEAN_VALUE_MAP = np.array(
    [(0, "False"), (1, "True")],
    dtype=ReferenceValueMap.MAP_DTYPE,
)
