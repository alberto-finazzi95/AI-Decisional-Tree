from enum import StrEnum


class FeaturePrefix(StrEnum):
    PIXEL = "pixel_"
    STAT = "stat_"


def is_feature_column(column_name: str) -> bool:
    """
    @brief Check if a column name is a feature column based on its prefix.
    @param column_name: The name of the column to check.
    @return: True if the column name starts with a recognized feature prefix, False otherwise.
    """
    return any(column_name.startswith(prefix.value) for prefix in FeaturePrefix)
