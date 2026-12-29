"""
@brief Assemble image slices into volumes and extract voxel-level records.
"""

import numpy as np
import pandas as pd
import scipy.ndimage as ndimg
from numba import njit

import src.common.data_structures as ds
import src.volume_manager.exceptions as ex


class VolumeManager:
    # Window len for the uniform filter
    """
    @brief Assemble 3D image and mask volumes and derive voxel records.
    """

    UNIFORM_FILTER_W: int = 3
    # Cube 3x3x3 of the pixel
    # Range for the neighborhood
    WINDOW_RANGE: tuple[int, ...] = (-1, 0, 1)

    def __init__(self):
        # List of tacs
        """
        @brief Initialize empty slice buffers, volumes, and voxel records.
        """
        self._img_list: list[np.ndarray] = []
        self._msk_list: list[np.ndarray] = []
        # Volume
        self._vol_img: np.ndarray = np.array([])
        self._vol_msk: np.ndarray = np.array([])
        # Dimensions
        self.x: int = 0
        self.y: int = 0
        self.z: int = 0
        # The elaborated data
        self._records: pd.DataFrame = pd.DataFrame()

    def clean(self):
        # List of tacs
        """
        @brief Clear stored slices, volumes, dimensions, and extracted records.
        """
        self._img_list = []
        self._msk_list = []
        # Volume
        self._vol_img = np.array([])
        self._vol_msk = np.array([])
        # Dimensions
        self.x = 0
        self.y = 0
        self.z = 0
        # The elaborated data
        self._records = pd.DataFrame()

    @property
    def vol_img(self) -> np.ndarray:
        """
        @brief Return the assembled image volume.
        @return: The np.ndarray produced by this operation.
        """
        return self._vol_img

    @property
    def vol_msk(self) -> np.ndarray:
        """
        @brief Return the assembled mask volume.
        @return: The np.ndarray produced by this operation.
        """
        return self._vol_msk

    @property
    def records(self) -> pd.DataFrame:
        """
        @brief Return the extracted voxel records DataFrame.
        @return: The pd.DataFrame produced by this operation.
        """
        return self._records

    def add_img(self, img_matrix: np.ndarray):
        """
        @brief Append one image slice to the pending volume.
        @param img_matrix: Image matrix for the operation.
        """
        self._img_list.append(img_matrix)

    def add_msk(self, msk_matrix: np.ndarray):
        """
        @brief Append one mask slice to the pending volume.
        @param msk_matrix: Segmentation-mask matrix to append.
        """
        self._msk_list.append(msk_matrix)

    def clean_vol_img(self):
        """
        @brief Clear stored image slices and the assembled image volume.

        Clear the entire CT image volume and release memory.
        """
        self._img_list.clear()
        self._vol_img = np.array([])
        # Resetting the dimensions
        self.x = 0
        self.y = 0
        self.z = 0

    def clean_vol_msk(self):
        """
        @brief Clear stored mask slices and the assembled mask volume.

        Clear the entire clinical mask volume.
        """
        self._msk_list.clear()
        self._vol_msk = np.array([])

    def reset_all(self):
        """
        @brief Clear stored image and mask volume state.

        Reset the manager for a new patient.
        """
        self.clean_vol_img()
        self.clean_vol_msk()

    def uniform_filter(self, img: np.ndarray) -> np.ndarray:
        """
        @brief Apply the configured 3D uniform filter to an image array.
        @param img: Image data or image-output flag, as appropriate.
        @return: The np.ndarray produced by this operation.
        """
        return ndimg.uniform_filter(img, size=self.UNIFORM_FILTER_W)

    @property
    def mean_volume(self) -> np.ndarray:
        """
        @brief Return local mean intensities computed over the image volume.


            Pre-compute the 3D statistical matrices over the entire volume for maximum speed
            A 3x3x3 uniform filter computes the local mean in a cube around each pixel
        Returns: mean volume


        @return: The np.ndarray produced by this operation.
        """
        return self.uniform_filter(self._vol_img)

    @property
    def mean_sq_volume(self) -> np.ndarray:
        """
        @brief Return local means of squared image intensities.
        @return: The np.ndarray produced by this operation.
        """
        return self.uniform_filter(self._vol_img**2)

    # Fast calculation of the local 3D standard deviation: sqrt(E[X^2] - (E[X])^2)
    @property
    def std_volume(self) -> np.ndarray:
        """
        @brief Return local standard deviations derived from local moments.
        @return: The np.ndarray produced by this operation.
        """
        return np.sqrt(np.clip(self.mean_sq_volume - self.mean_volume**2, 0, None))

    @property
    def num_slices(self) -> int:
        """
        @brief Return the number of image slices currently stored.
        @return: The int produced by this operation.
        """
        return len(self._img_list)

    def build(self, include_target: bool = True):
        # Rebuild the full 3D volume from the per-slice CT images and masks.
        # This is the compact representation used for all subsequent processing.
        """
        @brief Assemble the image volume and optionally include voxel-level mask labels.
        @param include_target: Whether to include labels from the known segmentation mask.
        """
        self.set_target(include_target)

        # Store the volume dimensions with axes ordered as (Z, Y, X).
        # These values are used later as metadata and for neighborhood access.
        self.z, self.y, self.x = self._vol_img.shape

        # Compute local statistics once: mean and std over the 3D neighborhood.
        # Doing it once avoids repeating the expensive filter for each voxel.
        num_slices: int = self.num_slices
        mean_volume: np.ndarray = self.mean_volume
        std_volume: np.ndarray = self.std_volume

        # Keep only the voxels that are relevant for training/inference:
        # non-empty voxels or voxels adjacent to non-empty ones.
        # This removes a large amount of background-only data from the pipeline.
        z_idx: np.ndarray
        y_idx: np.ndarray
        x_idx: np.ndarray
        means: np.ndarray
        stds: np.ndarray
        z_idx, y_idx, x_idx, means, stds = _extract_valid_voxels(
            self._vol_img,
            mean_volume,
            std_volume,
        )

        # Reset the record list before filling it with the new patient volume.
        # This prevents stale records from previous builds from remaining in memory.
        self._records = pd.DataFrame()

        # Convert to fixed-size integer arrays to improve indexing efficiency.
        z_idx = z_idx.astype(np.int32)
        y_idx = y_idx.astype(np.int32)
        x_idx = x_idx.astype(np.int32)

        # Precompute all 27 neighborhood offsets used by the 3x3x3 cube.
        # Each tuple represents the relative displacement in (z, y, x) coordinates.
        offsets: list[tuple[int, int, int]] = [
            (dz, dy, dx) for dz in self.WINDOW_RANGE for dy in self.WINDOW_RANGE for dx in self.WINDOW_RANGE
        ]

        # neighborhood shape: (N_valid_voxels, 27)
        # We fill one column per offset so we avoid the Python-level for-loop over voxels.
        neighborhood: np.ndarray = np.empty((len(z_idx), len(offsets)), dtype=np.float32)
        for i, (dz, dy, dx) in enumerate(offsets):
            neighborhood[:, i] = self._vol_img[z_idx + dz, y_idx + dy, x_idx + dx]

        # Build the DataFrame columns directly as NumPy arrays.
        # This keeps the output compatible with downstream code while avoiding per-voxel
        # Python object creation.
        data: dict[str, np.ndarray] = {
            ds.ParamName.META_X: x_idx,
            ds.ParamName.META_Y: y_idx,
            ds.ParamName.META_Z: z_idx,
            ds.ParamName.META_NORM: z_idx.astype(np.float32) / num_slices,
            ds.ParamName.STAT_MEAN_3D: means.astype(np.float32),
            ds.ParamName.STAT_MEAN_STD: stds.astype(np.float32),
        }
        if include_target:
            data[ds.ParamName.TARGET] = self._vol_msk[z_idx, y_idx, x_idx].astype(np.int16)

        for i, (dz, dy, dx) in enumerate(offsets):
            data[ds.pixel_name(dx, dy, dz)] = neighborhood[:, i]

        # Convert the columnar representation to row-oriented records in one final pass.
        self._records = pd.DataFrame(data)

    def set_target(self, include_target: bool):
        """
        @brief Assemble the image volume and optionally include voxel-level mask labels.
        Args:
            include_target: boolean flag indicating whether to include target labels from the mask volume.

        Returns:

        """
        self._vol_img = np.array(self._img_list)
        if include_target:
            self._vol_msk = np.array(self._msk_list)
            if self._vol_msk.shape != self._vol_img.shape:
                raise ex.VolumeShapeMismatchError()
            return
        self._vol_msk = np.array([])


@njit(cache=True)
def _extract_valid_voxels(
    vol_img: np.ndarray,
    mean_vol: np.ndarray,
    std_vol: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    @brief Extract valid voxels and their local statistics without a large temporary array.

    @param vol_img: Three-dimensional image volume.
    @param mean_vol: Volume of local intensity means.
    @param std_vol: Volume of local intensity standard deviations.
    @return: Valid voxel coordinates, local means, and local standard deviations.
    """
    # Validity condition: keep voxels that are non-zero or have a non-zero neighbor
    # in the previous/next slice. This matches the original semantics while using a
    # vectorized mask for better cache locality and lower branch overhead.
    valid_mask: np.ndarray = (
        (vol_img[1:-1, 1:-1, 1:-1] != 0) | (vol_img[:-2, 1:-1, 1:-1] != 0) | (vol_img[2:, 1:-1, 1:-1] != 0)
    )

    z_valid: np.ndarray
    y_valid: np.ndarray
    x_valid: np.ndarray
    z_valid, y_valid, x_valid = np.nonzero(valid_mask)

    # Re-map the sliced indices back to the original volume coordinates.
    z_idx: np.ndarray = z_valid + 1
    y_idx: np.ndarray = y_valid + 1
    x_idx: np.ndarray = x_valid + 1

    # Read statistics once for the selected voxels.
    means: np.ndarray = mean_vol[z_idx, y_idx, x_idx]
    stds: np.ndarray = std_vol[z_idx, y_idx, x_idx]

    return z_idx, y_idx, x_idx, means, stds
