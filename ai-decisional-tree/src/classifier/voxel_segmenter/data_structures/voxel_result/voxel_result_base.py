from dataclasses import dataclass, fields


@dataclass(frozen=True)
class VoxelResultBase:
    """
    @brief Base class for voxel-level results.
    """

    def to_dict(self) -> dict[str, object]:
        """
        @brief Return a dictionary representation of the dataclass.
        @return: The dataclass field names mapped to their values.
        """
        return {field.name: getattr(self, field.name) for field in fields(self)}
