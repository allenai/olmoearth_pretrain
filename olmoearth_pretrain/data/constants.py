"""Constants shared across the OlmoEarth Pretrain package.

Warning: this is only developed for raster data currently.
"""

from dataclasses import dataclass
from enum import Enum

# The highest resolution that we are working at.
# Everything else is a factor (which is a power of 2) coarser than this resolution.
BASE_RESOLUTION = 0.625

# The default image tile size.
# Some images may be smaller if they are stored at a coarser resolution compared to the
# resolution that the grid is based on.
IMAGE_TILE_SIZE = 256

PROJECTION_CRS = "EPSG:4326"

# Default missing value for raster data.
MISSING_VALUE = -99999

# Default maximum sequence length.
MAX_SEQUENCE_LENGTH = 12

# Resolution of the input data in meters
BASE_GSD = 10
# Default nodata value for Sentinel-1 data.
SENTINEL1_NODATA = -32768

# Number of timesteps for YEAR data.
YEAR_NUM_TIMESTEPS = 12

# Raw ESA WorldCover class codes, in canonical order. The worldcover modality stores
# a single band holding one of these codes per pixel. The derived worldcover_onehot
# modality expands that band into one channel per class (in this order).
WORLDCOVER_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]


def get_resolution(resolution_factor: int) -> float | int:
    """Compute the resolution.

    If it is an integer, then we cast it to int so that it works with the raw OlmoEarth Pretrain
    dataset, where some files are named based on the integer. We may want to change
    this in the future to avoid the extra code here.
    """
    resolution = BASE_RESOLUTION * resolution_factor
    if float(int(resolution)) == resolution:
        return int(resolution)
    return resolution


@dataclass(frozen=True)
class BandSet:
    """A group of bands that is stored at the same resolution.

    Many modalities only have one band set, but some have different bands at different
    resolutions.
    """

    # List of band names.
    bands: list[str]

    # Resolution is BASE_RESOLUTION * resolution_factor.
    # If resolution == 0, this means the data
    # does not vary in space (e.g. latlons)
    resolution_factor: int

    def __hash__(self) -> int:
        """Hash this BandSet."""
        return hash((tuple(self.bands), self.resolution_factor))

    def get_resolution(self) -> float:
        """Compute the resolution."""
        return get_resolution(self.resolution_factor)

    def get_expected_image_size(self, modality_resolution_factor: int) -> int:
        """Get the expected size of images containing these bands.

        Args:
            modality_resolution_factor: the resolution factor of the modality.

        Returns:
            the expected image size.
        """
        return IMAGE_TILE_SIZE // (self.resolution_factor // modality_resolution_factor)


class TimeSpan(str, Enum):
    """Enum to distinguish data that is valid for different time ranges."""

    # Only one data point (not time series).
    STATIC = "static"

    # Monthly over one year.
    YEAR = "year"

    # Every data point in a two-week period.
    TWO_WEEK = "two_week"

    def get_suffix(self) -> str:
        """Returns the suffix used for this timespan in raw OlmoEarth Pretrain dataset."""
        if self == TimeSpan.STATIC:
            return ""
        if self == TimeSpan.YEAR:
            return "_monthly"
        if self == TimeSpan.TWO_WEEK:
            return "_freq"
        raise ValueError("invalid TimeSpan")


@dataclass(frozen=True)
class ModalitySpec:
    """Modality specification.

    Args:
        name: the name of the modality.
        tile_resolution_factor: the factor of how much more ground area is covered by the tile compared with a tile
                        of IMAGE_TILE_SIZE x IMAGE_TILE_SIZE pixels at the base resolution.
        band_sets: the band sets of the modality, ie the units of tokenization.
        is_multitemporal: whether the modality is multitemporal.
        ignore_when_parsing: whether to ignore the modality when parsing the data form the csv file.
        image_tile_size_factor: the factor of how much bigger the dimensions of the image tile are compared with the base tile size.
        skip_normalization: whether to skip normalization for this modality. Used for
                        categorical modalities that are already one-hot encoded (e.g. worldcover_onehot).
        token_pixels: if set, every token of this modality is embedded from a fixed
                        token_pixels x token_pixels input regardless of the patch size. The
                        dataset resamples the cropped image so that each token covers
                        token_pixels pixels (patch_size * image_tile_size_factor stored pixels
                        are averaged down or interpolated up), so the in-memory pixel grid is
                        token_pixels per token instead of patch_size * image_tile_size_factor.
                        The token grid may be an integer multiple (the fine factor) of the
                        base token grid.
        max_present_timesteps: for a sparse multitemporal modality (present at only a few
                        timesteps of a sample), the most timesteps it can be present at. The
                        token budget charges it as max_present_timesteps fixed timesteps
                        instead of one per sampled timestep.
    """

    name: str
    tile_resolution_factor: int
    band_sets: list[BandSet]
    is_multitemporal: bool
    ignore_when_parsing: bool  # If true this modality is not parsed from the csv file and not loaded form a file
    image_tile_size_factor: int = 1
    skip_normalization: bool = False
    token_pixels: int | None = None
    max_present_timesteps: int | None = None

    def __hash__(self) -> int:
        """Hash this Modality."""
        return hash(self.name)

    def patch_pixels(self, patch_size: int) -> int:
        """Pixels per token side of this modality's in-memory data at a patch size.

        Args:
            patch_size: the patch size in base (10 m/pixel) pixels.
        """
        if self.token_pixels is not None:
            return self.token_pixels
        return patch_size * self.image_tile_size_factor

    def get_tile_resolution(self) -> float:
        """Compute the tile resolution."""
        return get_resolution(self.tile_resolution_factor)

    def bandsets_as_indices(self) -> list[list[int]]:
        """Return band sets as indices."""
        indices = []
        offset = 0
        for band_set in self.band_sets:
            num_bands = len(band_set.bands)
            indices.append(list(range(offset, offset + num_bands)))
            offset += num_bands
        return indices

    @property
    def band_order(self) -> list[str]:
        """Get all bands."""
        return sum((list(band_set.bands) for band_set in self.band_sets), [])

    @property
    def num_band_sets(self) -> int:
        """Get the number of band sets."""
        return len(self.band_sets)

    @property
    def num_bands(self) -> int:
        """Get the number of channels.

        The number of channels is the sum of the number of bands in all the band sets.
        """
        return sum(len(band_set.bands) for band_set in self.band_sets)

    def get_expected_tile_size(self) -> int:
        """Get the expected size of the tile."""
        if self.image_tile_size_factor < 0:
            return IMAGE_TILE_SIZE // abs(self.image_tile_size_factor)
        else:
            return IMAGE_TILE_SIZE * self.image_tile_size_factor

    @property
    def is_spatial(self) -> bool:
        """Does the modality have spatial data."""
        # Tile size must be greater than 1 to have spatial varying data.
        return self.get_tile_resolution() > 0 and self.get_expected_tile_size() > 1

    @property
    def is_spacetime_varying(self) -> bool:
        """Does the modality vary in space and time."""
        return self.is_spatial and self.is_multitemporal

    @property
    def is_space_only_varying(self) -> bool:
        """Does the modality vary in space and not time."""
        return self.is_spatial and not self.is_multitemporal

    @property
    def is_time_only_varying(self) -> bool:
        """Does the modality vary in time and not space."""
        return not self.is_spatial and self.is_multitemporal

    @property
    def is_static_in_space_and_time(self) -> bool:
        """Does the modality vary in neither space or space."""
        return not self.is_spatial and not self.is_multitemporal


class Modality:
    """Enum-like access to ModalitySpecs."""

    NAIP = ModalitySpec(
        name="naip",
        tile_resolution_factor=1,
        band_sets=[BandSet(["R", "G", "B", "IR"], 1)],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    # NAIP_10 is the NAIP data that covers the same extent as a IMAGE_TILE_SIZE x IMAGE_TILE_SIZE tile
    # at 10 m/pixel resolution but is still stored at NAIP resolution.
    NAIP_10 = ModalitySpec(
        name="naip_10",
        tile_resolution_factor=16,
        band_sets=[BandSet(["R", "G", "B", "IR"], 1)],
        is_multitemporal=False,
        ignore_when_parsing=False,
        # Currently this is set to 4x (2.5 m/pixel) so that it is more feasible to
        # train with NAIP_10. This way we end up with 512x512 NAIP images in the
        # 128x128 H5 files instead of 2048x2048, which slows down data loading.
        image_tile_size_factor=4,
    )

    # Very high resolution imagery from many sources (aerial orthophotos, commercial
    # satellites, NAIP, ...) stored at 0.625 m/pixel (16x the 10 m grid) as 8-bit display
    # RGB, at up to max_present_timesteps of the sample's monthly timesteps. NIR is a
    # separate modality since only some sources have it. Each token is embedded from a
    # fixed 16x16 input (see token_pixels; 8x8 on favyen/20261223-highres-fine, 16 on
    # favyen/20261229-highres-large for the ViT-L 16 px run). The tokens sit on their own
    # grid nested in the base grid: a base token holds m x m highres tokens (m = the
    # batch's fine factor, read off the tensor shapes), each covering patch_size * 10 / m
    # metres. Native resolution (0.625 m/pixel) is m = patch_size; coarser tokens are
    # averaged down and finer ones interpolated up.
    HIGHRES = ModalitySpec(
        name="highres",
        tile_resolution_factor=16,
        band_sets=[BandSet(["R", "G", "B"], 1)],
        is_multitemporal=True,
        ignore_when_parsing=True,
        image_tile_size_factor=16,
        token_pixels=16,
        max_present_timesteps=3,
    )

    HIGHRES_NIR = ModalitySpec(
        name="highres_nir",
        tile_resolution_factor=16,
        band_sets=[BandSet(["NIR"], 1)],
        is_multitemporal=True,
        ignore_when_parsing=True,
        image_tile_size_factor=16,
        token_pixels=16,
        max_present_timesteps=3,
    )

    SENTINEL1 = ModalitySpec(
        name="sentinel1",
        tile_resolution_factor=16,
        band_sets=[BandSet(["vv", "vh"], 16)],
        is_multitemporal=True,
        ignore_when_parsing=False,
    )

    # NISAR L-band L2 GCOV backscatter (linear gamma0 in the rslearn data, converted to
    # dB in the H5 files like Sentinel-1). Ascending and descending passes are separate
    # modalities since their look geometries differ. The band names are the GCOV
    # covariance terms; 20 MHz (20 m) scenes are resampled to 10 m.
    NISAR_ASC = ModalitySpec(
        name="nisar_asc",
        tile_resolution_factor=16,
        band_sets=[BandSet(["HHHH", "HVHV"], 16)],
        is_multitemporal=True,
        ignore_when_parsing=False,
    )

    NISAR_DESC = ModalitySpec(
        name="nisar_desc",
        tile_resolution_factor=16,
        band_sets=[BandSet(["HHHH", "HVHV"], 16)],
        is_multitemporal=True,
        ignore_when_parsing=False,
    )

    SENTINEL2 = ModalitySpec(
        name="sentinel2",
        tile_resolution_factor=16,
        band_sets=[
            # 10 m/pixel bands.
            BandSet(["B02", "B03", "B04", "B08"], 16),
            # 20 m/pixel bands.
            BandSet(["B05", "B06", "B07", "B8A", "B11", "B12"], 32),
            # 60 m/pixel bands that we store at 40 m/pixel.
            BandSet(["B01", "B09", "B10"], 64),
        ],
        is_multitemporal=True,
        ignore_when_parsing=False,
    )

    SENTINEL2_L2A = ModalitySpec(
        name="sentinel2_l2a",
        tile_resolution_factor=16,
        band_sets=[
            # 10 m/pixel bands.
            BandSet(["B02", "B03", "B04", "B08"], 16),
            # 20 m/pixel bands.
            BandSet(["B05", "B06", "B07", "B8A", "B11", "B12"], 32),
            # 60 m/pixel bands that we store at 40 m/pixel.
            BandSet(["B01", "B09"], 64),
        ],
        is_multitemporal=True,
        ignore_when_parsing=False,
    )

    LANDSAT = ModalitySpec(
        name="landsat",
        tile_resolution_factor=16,
        band_sets=[
            # 15 m/pixel bands that we store at 10 m/pixel.
            BandSet(["B8"], 16),
            # 30 m/pixel bands that we store at 20 m/pixel.
            BandSet(["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"], 32),
        ],
        is_multitemporal=True,
        ignore_when_parsing=False,
    )

    WORLDCOVER = ModalitySpec(
        name="worldcover",
        tile_resolution_factor=16,
        band_sets=[BandSet(["B1"], 16)],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    # One-hot encoded version of WORLDCOVER. This is a derived modality: it is not stored
    # on disk or parsed from the csv (ignore_when_parsing=True). Instead it is computed at
    # load time from the raw worldcover class codes (see OlmoEarthDataset). One channel per
    # class in WORLDCOVER_CLASSES order; values are already 0/1 so normalization is skipped.
    WORLDCOVER_ONEHOT = ModalitySpec(
        name="worldcover_onehot",
        tile_resolution_factor=16,
        band_sets=[BandSet([f"class_{c}" for c in WORLDCOVER_CLASSES], 16)],
        is_multitemporal=False,
        ignore_when_parsing=True,
        skip_normalization=True,
    )

    WORLDCEREAL = ModalitySpec(
        name="worldcereal",
        tile_resolution_factor=16,
        band_sets=[
            BandSet(
                [
                    "tc-annual-temporarycrops-classification",
                    "tc-maize-main-irrigation-classification",
                    "tc-maize-main-maize-classification",
                    "tc-maize-second-irrigation-classification",
                    "tc-maize-second-maize-classification",
                    "tc-springcereals-springcereals-classification",
                    "tc-wintercereals-irrigation-classification",
                    "tc-wintercereals-wintercereals-classification",
                ],
                16,
            )
        ],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    SRTM = ModalitySpec(
        name="srtm",
        tile_resolution_factor=16,
        band_sets=[BandSet(["srtm"], 16)],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    OPENSTREETMAP = ModalitySpec(
        name="openstreetmap",
        tile_resolution_factor=16,
        band_sets=[
            BandSet(
                [
                    "aerialway_pylon",
                    "aerodrome",
                    "airstrip",
                    "amenity_fuel",
                    "building",
                    "chimney",
                    "communications_tower",
                    "crane",
                    "flagpole",
                    "fountain",
                    "generator_wind",
                    "helipad",
                    "highway",
                    "leisure",
                    "lighthouse",
                    "obelisk",
                    "observatory",
                    "parking",
                    "petroleum_well",
                    "power_plant",
                    "power_substation",
                    "power_tower",
                    "river",
                    "runway",
                    "satellite_dish",
                    "silo",
                    "storage_tank",
                    "taxiway",
                    "water_tower",
                    "works",
                ],
                1,
            )
        ],
        is_multitemporal=False,
        ignore_when_parsing=True,
    )

    OPENSTREETMAP_RASTER = ModalitySpec(
        name="openstreetmap_raster",
        tile_resolution_factor=16,
        band_sets=[
            BandSet(
                [
                    "aerialway_pylon",
                    "aerodrome",
                    "airstrip",
                    "amenity_fuel",
                    "building",
                    "chimney",
                    "communications_tower",
                    "crane",
                    "flagpole",
                    "fountain",
                    "generator_wind",
                    "helipad",
                    "highway",
                    "leisure",
                    "lighthouse",
                    "obelisk",
                    "observatory",
                    "parking",
                    "petroleum_well",
                    "power_plant",
                    "power_substation",
                    "power_tower",
                    "river",
                    "runway",
                    "satellite_dish",
                    "silo",
                    "storage_tank",
                    "taxiway",
                    "water_tower",
                    "works",
                ],
                4,
            )
        ],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    ERA5 = ModalitySpec(
        name="era5",
        # 9 km/pixel bands that we store at 150 m/pixel.
        tile_resolution_factor=256,
        band_sets=[
            BandSet(
                [
                    "2m-temperature",
                    "2m-dewpoint-temperature",
                    "surface-pressure",
                    "10m-u-component-of-wind",
                    "10m-v-component-of-wind",
                    "total-precipitation",
                ],
                256,
            ),
        ],
        is_multitemporal=True,
        ignore_when_parsing=True,
    )

    ERA5_10 = ModalitySpec(
        name="era5_10",
        # 9 km/pixel bands that we store at 2.56 km/pixel.
        tile_resolution_factor=16,
        band_sets=[
            BandSet(
                [
                    "2m-temperature",
                    "2m-dewpoint-temperature",
                    "surface-pressure",
                    "10m-u-component-of-wind",
                    "10m-v-component-of-wind",
                    "total-precipitation",
                ],
                4096,
            ),
        ],
        is_multitemporal=True,
        ignore_when_parsing=False,
        image_tile_size_factor=-256,
    )

    ERA5L_DAY_10 = ModalitySpec(
        name="era5l_day_10",
        # ERA5-Land daily 9 km/pixel bands that we store at 2.56 km/pixel, T=720 daily timesteps, non-spatial.
        tile_resolution_factor=16,
        band_sets=[
            BandSet(
                [
                    "d2m",  # 2m dewpoint temperature (K)
                    "e",  # Evaporation (m of water equivalent)
                    "pev",  # Potential evaporation (m of water equivalent)
                    "ro",  # Runoff (m)
                    "sp",  # Surface pressure (Pa)
                    "ssr",  # Surface net solar radiation (J m-2)
                    "ssrd",  # Surface solar radiation downwards (J m-2)
                    "str",  # Surface net thermal radiation (J m-2)
                    "swvl1",  # Volumetric soil water layer 1 (m3 m-3)
                    "swvl2",  # Volumetric soil water layer 2 (m3 m-3)
                    "t2m",  # 2m temperature (K)
                    "tp",  # Total precipitation (m)
                    "u10",  # 10m u-component of wind (m s-1)
                    "v10",  # 10m v-component of wind (m s-1)
                ],
                4096,
            ),
        ],
        is_multitemporal=True,
        ignore_when_parsing=False,
        image_tile_size_factor=-256,
    )

    LATLON = ModalitySpec(
        name="latlon",
        tile_resolution_factor=0,
        band_sets=[BandSet(["lat", "lon"], 0)],
        is_multitemporal=False,
        ignore_when_parsing=True,
    )

    GSE = ModalitySpec(
        name="gse",
        tile_resolution_factor=16,
        band_sets=[
            BandSet(
                [f"A{idx:02d}" for idx in range(64)],
                16,
            ),
        ],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    # Tessera v2 student embeddings (128-dim Matryoshka), produced by running
    # the released v2 inference ourselves (evals/datasets/tessera_v2_export.py) —
    # no precomputed v2 product is published yet. The student size used is
    # recorded in the provenance manifest, not the modality name.
    TESSERA_V2 = ModalitySpec(
        name="tessera_v2",
        tile_resolution_factor=16,
        band_sets=[
            BandSet(
                [f"T{idx:03d}" for idx in range(128)],
                16,
            ),
        ],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    CDL = ModalitySpec(
        name="cdl",
        tile_resolution_factor=16,
        band_sets=[BandSet(["cdl"], 16)],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    WORLDPOP = ModalitySpec(
        name="worldpop",
        tile_resolution_factor=16,
        band_sets=[BandSet(["B1"], 16)],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    WRI_CANOPY_HEIGHT_MAP = ModalitySpec(
        name="wri_canopy_height_map",
        tile_resolution_factor=16,
        band_sets=[BandSet(["B1"], 16)],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    NDVI = ModalitySpec(
        name="ndvi",
        tile_resolution_factor=16,
        band_sets=[BandSet(["ndvi"], 16)],
        is_multitemporal=True,
        ignore_when_parsing=True,  # computed from S2 L2A, not loaded from file
    )

    EUROCROPS = ModalitySpec(
        name="eurocrops",
        tile_resolution_factor=16,
        band_sets=[BandSet(["B1"], 16)],
        is_multitemporal=False,
        ignore_when_parsing=False,
    )

    @classmethod
    def get(self, name: str) -> ModalitySpec:
        """Get the ModalitySpec with the specified name."""
        modality = getattr(Modality, name.upper())
        assert modality.name == name
        return modality

    @classmethod
    def values(self) -> list[ModalitySpec]:
        """Get all of the ModalitySpecs."""
        modalities = []
        for k in dir(Modality):
            modality = getattr(Modality, k)
            if not isinstance(modality, ModalitySpec):
                continue
            modalities.append(modality)
        return modalities

    @classmethod
    def names(self) -> list[str]:
        """Get all of the modality names."""
        return [modality.name for modality in self.values()]


# Latlon and timestamps
LATLON = ["lat", "lon"]
TIMESTAMPS = ["day", "month", "year"]

# Modalities that carry precomputed embedding products (e.g. AlphaEarth/GSE,
# Tessera) rather than imagery. Eval loaders consume these exactly as stored —
# imagery normalization does not apply to them.
EMBEDDING_PRODUCT_MODALITIES = frozenset(
    {
        Modality.GSE.name,
        Modality.TESSERA_V2.name,
    }
)


def get_modality_specs_from_names(names: list[str]) -> list[ModalitySpec]:
    """Get the modality specs from the names."""
    return [Modality.get(name) for name in names]
