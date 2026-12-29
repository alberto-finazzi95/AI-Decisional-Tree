"""
@brief Define names for voxel features and neighborhood columns.
"""

from enum import StrEnum

import src.common.data_structures.feature_prefix as fp


def pixel_name(dx: int, dy: int, dz: int) -> str:
    """
    @brief Format a neighborhood column name from its relative coordinates.
    @param dx: Relative x-coordinate of the neighbor.
    @param dy: Relative y-coordinate of the neighbor.
    @param dz: Relative z-coordinate of the neighbor.
    @return: The str produced by this operation.
    """
    return f"{fp.FeaturePrefix.PIXEL}x_{dx}_y_{dy}_z_{dz}"


class ParamName(StrEnum):
    """
    @brief Names of voxel coordinates, metadata, statistics, and target columns.
    """

    META_X = "metadata_x"
    META_Y = "metadata_y"
    META_Z = "metadata_z"
    META_NORM = "metadata_z_norm"
    STAT_MEAN_3D = f"{fp.FeaturePrefix.STAT}local_mean_3d"
    STAT_MEAN_STD = f"{fp.FeaturePrefix.STAT}local_std_3d"
    TARGET = "target_class"
    PREDICTED = "predicted_class"


# Define sets of required and optional column names for voxel records
COORDINATE_COLUMNS: set[ParamName] = {ParamName.META_X, ParamName.META_Y, ParamName.META_Z, ParamName.META_NORM}
COORDINATE_WITH_TARGET_COLUMNS: set[ParamName] = COORDINATE_COLUMNS | {ParamName.TARGET}
REQUIRED_COORDINATE_COLUMNS: set[ParamName] = {ParamName.META_X, ParamName.META_Y, ParamName.META_Z}
REQUIRED_COORDINATE_WITH_TARGET_COLUMNS: set[ParamName] = REQUIRED_COORDINATE_COLUMNS | {ParamName.TARGET}

# Convert sets of ParamName enums to lists of strings for easier use in DataFrame operations
REQUIRED_COORDINATE_WITH_TARGET_COLUMNS_LIST: list[str] = [
    name.value for name in REQUIRED_COORDINATE_WITH_TARGET_COLUMNS
]
