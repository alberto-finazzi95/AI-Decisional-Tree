class VolumeShapeMismatchError(ValueError):
    """Raised when the image and mask volumes have different shapes."""

    def __init__(self):
        super().__init__("Image and mask volumes must have identical shapes when target labels are included.")
