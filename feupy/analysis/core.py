# Licensed under a 3-clause BSD style license - see LICENSE
"""High-level interfaces for ROI and CTAO analyses."""

import html
import logging

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from gammapy.data import FixedPointingInfo, Observation, Observations
from gammapy.datasets import (
    Datasets,
    FluxPointsDataset,
    SpectrumDataset,
    SpectrumDatasetOnOff,
)
from gammapy.estimators import FluxPoints, FluxPointsEstimator, SensitivityEstimator
from gammapy.makers import (
    FoVBackgroundMaker,
    ReflectedRegionsBackgroundMaker,
    RingBackgroundMaker,
    SafeMaskMaker,
    SpectrumDatasetMaker,
)
from gammapy.maps import MapAxis, RegionGeom
from gammapy.modeling import Fit
from gammapy.modeling.models import DatasetModels, FoVBackgroundModel, Models, SkyModel
from gammapy.utils.scripts import make_path
from regions import CircleSkyRegion

from feupy.analysis.config import CTAOAnalysisConfig, ROIAnalysisConfig
from feupy.catalogs.fermi import get_flux_points_2PC, get_flux_points_3PC
from feupy.catalogs.hawc import get_flux_points_2hwc, get_flux_points_3hwc
from feupy.catalogs.lhaaso import get_flux_points_1lhaaso
from feupy.catalogs.utils import get_catalog_tag, load_catalogs
from feupy.catalogs.veritas import generate_unique_name
from feupy.core.sources import Sources
from feupy.irf import CTAOIRFManager
from feupy.utils.coordinates import convert_pos_config_to_skycoord
from feupy.utils.datasets import (
    cut_energy_flux_points_datasets,
)
from feupy.utils.tables.io import read_table, write_table

__all__ = ["ROIAnalysis", "CTAOAnalysis"]

log = logging.getLogger(__name__)


class ROIAnalysis:
    """Config-driven high-level simulation interface.

    It is initialized by default with a set of configuration parameters
    and values declared in an internal high-level interface model.
    The user can also provide configuration parameters as a nested
    dictionary at instantiation time. In that case, these parameters
    overwrite the default values defined in the configuration file.

    Parameters
    ----------
    config : dict or `ROIAnalysisConfig`
        Configuration options following `ROIAnalysisConfig` schema
    """
    def __init__(self, config):
        self.config = config
        self.config.set_logging()
        self.datasets = None
        self.sources = None
        self._has_fp = None
        self.catalog = None


    def _repr_html_(self):
        try:
            return self.to_html()
        except AttributeError:
            return f"<pre>{html.escape(str(self))}</pre>"

    @property
    def models(self):
        if not self.datasets:
            raise RuntimeError("No datasets defined. Impossible to set models.")
        return self.datasets.models

    @models.setter
    def models(self, models):
        self.set_models(models, extend=False)

    @property
    def config(self):
        """Simulation configuration (`ROIAnalysisConfig`)"""
        return self._config

    @config.setter
    def config(self, value):
        if isinstance(value, dict):
            self._config = ROIAnalysisConfig(**value)
        elif isinstance(value, ROIAnalysisConfig):
            self._config = value
        else:
            raise TypeError("config must be dict or ROIAnalysisConfig.")

    def _get_catalogs(self):
        """Load source catalogs and filter sources within the ROI."""
        catalogs = []
        config_settings = self.config
        all_catalogs = load_catalogs()
        position = convert_pos_config_to_skycoord(config_settings.roi)
        radius = config_settings.roi.radius

        for catalog in all_catalogs:
            separation = position.separation(catalog.positions)
            mask_roi = separation < radius

            if len(catalog[mask_roi].table):
                catalogs.append(catalog[mask_roi])
        return catalogs

    def _get_sources(self):
        """Retrieve sources from catalogs within the ROI."""
        sources = []
        for catalog in self._get_catalogs():
            sources.extend(catalog)
        self.sources = Sources(sources)

    def _get_catalog_roi(self):
        """Compute source separations from the target position.

        Returns
        -------
        result_table : `~astropy.table.Table`
            Table containing source name, catalog, coordinates, and
            angular separation from the target.
        """
        names, ras, decs, separations, catalogs, has_fp = [], [], [], [], [], []
        sources = self.sources
        config_settings = self.config
        target_position = convert_pos_config_to_skycoord(config_settings.roi)

        for source in sources:
            source_name = source.name
            source_pos = source.position
            ra, dec = source_pos.ra.deg, source_pos.dec.deg
            catalog = get_catalog_tag(source)
            sep = source_pos.separation(target_position).deg

            names.append(source_name)
            ras.append(ra)
            decs.append(dec)
            catalogs.append(catalog)
            separations.append(sep)
            has_fp.append(self._has_fp[source.name])

        result_table = Table()
        result_table["index"] = list(range(len(names)))
        result_table["source_name"] = names
        result_table["source_label"] = sources.labels
        result_table["catalog"] = catalogs
        result_table["ra"] = ras * u.deg
        result_table["dec"] = decs * u.deg
        result_table["separation"] = separations * u.deg
        result_table["has_fp"] = has_fp

        for column in result_table.colnames:
            if column.startswith(("ra", "dec", "sep")):
                result_table[column].format = ".3f"

        # Add meta (columns descriptions)
        result_table.meta["description"] = {
            "index": "Unique identifier for each source.",
            "source_name": ("Name of the source as listed in the catalog."),
            "source_label": (
                "User-defined label for the source, often used for plotting."
            ),
            "has_fp": ("Boolean flag indicating whether flux points are available."),
            "catalog": "Catalog from which the source originates.",
            "ra": (
                "Right Ascension (RA) of the source in degrees, "
                "formatted to 3 decimal places."
            ),
            "dec": (
                "Declination (Dec) of the source in degrees, "
                "formatted to 3 decimal places."
            ),
            "separation": (
                "Angular separation from a reference position in degrees, "
                "formatted to 3 decimal places."
            ),
        }
        self.catalog = result_table

    def run(self):
        """Run the ROI analysis, initializing datasets."""
        self._get_sources()
        self._get_flux_points_datasets()
        self._get_catalog_roi()

    def _get_flux_points_datasets(self):
        """Generate FluxPointsDataset objects from sources within the ROI."""
        models = Models()
        datasets = Datasets()
        dict_fp = {}
        sources = self.sources
        log.info("Generating FluxPointsDataset.")

        for index, source in enumerate(sources):
            label = sources.labels[index]
            tag = get_catalog_tag(source)
            if tag == "psrcat":
                dict_fp[source.name] = False
                log.info("Flux points unavailable for ATNF Pulsar Catalog.")
                continue

            try:
                which = None

                if tag == "2PC":
                    spectral_model = self._create_spectral_model(source, which)
                    flux_points = get_flux_points_2PC(source)
                    dict_fp[source.name] = True
                    self._create_flux_points_dataset(
                        f"PSR {label}", models, datasets, spectral_model, flux_points
                    )

                elif tag == "3PC":
                    spectral_model = self._create_spectral_model(source, which)
                    flux_points = get_flux_points_3PC(source)
                    dict_fp[source.name] = True
                    self._create_flux_points_dataset(
                        f"{label}", models, datasets, spectral_model, flux_points
                    )

                elif tag == "3hwc":
                    spectral_model = self._create_spectral_model(source, which)
                    flux_points = get_flux_points_3hwc(source)
                    dict_fp[source.name] = True
                    self._create_flux_points_dataset(
                        f"{label}", models, datasets, spectral_model, flux_points
                    )

                elif tag == "2hwc":
                    for model_type in ["point", "extended"]:
                        spectral_model = self._create_spectral_model(source, model_type)
                        flux_points = get_flux_points_2hwc(source, model_type)
                        dict_fp[source.name] = True
                        self._create_flux_points_dataset(
                            f"{label} ({model_type})",
                            models,
                            datasets,
                            spectral_model,
                            flux_points,
                        )

                elif tag == "1LHAASO":
                    for model_type in ["KM2A", "WCDA"]:
                        spectral_model = self._create_spectral_model(source, model_type)
                        flux_points = get_flux_points_1lhaaso(source, model_type)
                        dict_fp[source.name] = True
                        self._create_flux_points_dataset(
                            f"{label} ({model_type})",
                            models,
                            datasets,
                            spectral_model,
                            flux_points,
                        )

                elif tag == "vtscat":
                    unique_names = [source.name]
                    for flux_points in source.flux_points():
                        reference_id = flux_points.meta["reference_id"]
                        model_name = generate_unique_name(
                            source.name, reference_id, unique_names
                        )
                        unique_names.append(model_name)
                        model = flux_points.reference_model
                        dict_fp[source.name] = True
                        spectral_model = model.spectral_model
                        label = model_name
                        self._create_flux_points_dataset(
                            label, models, datasets, spectral_model, flux_points
                        )

                else:
                    spectral_model = source.spectral_model()
                    flux_points = source.flux_points
                    dict_fp[source.name] = True
                    self._create_flux_points_dataset(
                        label, models, datasets, spectral_model, flux_points
                    )

            except Exception as error:
                dict_fp[source.name] = False
                log.info(f"Unable to create dataset for {source.name}. Error: {error}")

        self.datasets = datasets
        self.datasets.models = models
        self._has_fp = dict_fp

    @staticmethod
    def _create_spectral_model(source, which=None):
        """Helper function to create a FluxPointsDataset for a source."""
        return source.spectral_model(which=which) if which else source.spectral_model()

    def _create_flux_points_dataset(
        self, name, models, datasets, spectral_model, flux_points
    ):
        """Helper function to create a FluxPointsDataset for a source."""

        e_ref_min = self.config.energy_range.min
        e_ref_max = self.config.energy_range.max
        log.info("Getting FluxPointsDataset.")

        model = SkyModel(name=name, spectral_model=spectral_model, datasets_names=name)
        dataset = FluxPointsDataset(models=model, data=flux_points, name=name)

        if any([e_ref_min is not None, e_ref_max is not None]):
            dataset = cut_energy_flux_points_datasets(dataset, e_ref_min, e_ref_max)

        models.append(model)
        datasets.append(dataset)
        log.info(f"Dataset created: {dataset}")

    def set_models(self, models, extend=True):
        """Set models on datasets.
        Adds `FoVBackgroundModel` if not present already

        Parameters
        ----------
        models : `~gammapy.modeling.models.Models` or str
            Models object or YAML models string
        extend : bool
            Extend the exiting models on the datasets or replace them.
        """
        if not self.datasets or len(self.datasets) == 0:
            raise RuntimeError("Missing datasets")

        log.info("Reading model.")
        if isinstance(models, str):
            models = Models.from_yaml(models)
        elif isinstance(models, Models):
            pass
        elif isinstance(models, (DatasetModels, list)):
            models = Models(models)
        else:
            raise TypeError(f"Invalid type: {models!r}")

        if extend:
            models.extend(self.datasets.models)

        self.datasets.models = models

        log.info(models)

    def read_models(self, path, extend=True):
        """Read models from YAML file.

        Parameters
        ----------
        path : str
        Path to the model file.
        extend : bool, optional
        Extend the exiting models on the datasets or replace them.
        Default is True.
        """
        path = make_path(path)
        models = Models.read(path)
        self.set_models(models, extend=extend)
        log.info(f"Models loaded from {path}.")

    def read_sources(self, path):
        """Read sources from YAML file.

        Parameters
        ----------
        path : str
        Path to the model file.
        extend : bool, optional
        Extend the exiting sources on the datasets or replace them.
        Default is True.
        """
        path = make_path(path)
        _sources = Sources()
        _sources.read(path)
        self.sources = Sources(_sources)
        log.info(f"sources loaded from {path}.")

    def write_sources(self, overwrite=True):
        """Write sources to YAML file.

        File name is taken from the configuration file.
        """
        filename_sources = self.config.general.sources_file
        if filename_sources is not None:
            self.sources.write(filename_sources, overwrite=overwrite)
            log.info(f"sources loaded from {filename_sources}.")
        else:
            raise RuntimeError("Missing sources_file in config.general")

    def write_models(self, overwrite=True, write_covariance=True):
        """Write models to YAML file.

        File name is taken from the configuration file.
        """
        filename_models = self.config.general.models_file
        if filename_models is not None:
            self.models.write(
                filename_models, overwrite=overwrite, write_covariance=write_covariance
            )
            log.info(f"Models loaded from {filename_models}.")
        else:
            raise RuntimeError("Missing models_file in config.general")

    def read_datasets(self):
        """Read datasets from YAML file.

        File names are taken from the configuration file.
        """
        filename = self.config.general.datasets_file
        filename_models = self.config.general.models_file
        if filename is not None:
            self.datasets = Datasets.read(filename)
            log.info(f"Datasets loaded from {filename}.")
            if filename_models is not None:
                self.read_models(filename_models, extend=False)
        else:
            raise RuntimeError("Missing datasets_file in config.general")

    def write_datasets(self, overwrite=True, write_covariance=True):
        """Write datasets to YAML file.

        File names are taken from the configuration file.

        Parameters
        ----------
        overwrite : bool, optional
            Overwrite existing file. Default is True.
        write_covariance : bool, optional
            Save covariance or not. Default is True.
        """
        filename = self.config.general.datasets_file
        filename_models = self.config.general.models_file
        if filename is not None:
            self.datasets.write(
                filename,
                filename_models,
                overwrite=overwrite,
                write_covariance=write_covariance,
            )
            log.info(f"Datasets stored to {filename}.")
            log.info(f"Datasets stored to {filename_models}.")
        else:
            raise RuntimeError("Missing datasets_file in config.general")


class CTAOAnalysis:
    """Config-driven high-level CTAO analysis interface (ON/OFF 1D only)."""

    def __init__(self, config):
        self.config = config
        self.config.set_logging()

        self.observations = Observations()

        # Instrumental metadata associated with each observation.
        self.observation_irf_metadata = {}

        # Observation parameters used when creating each observation.
        self.observation_metadata = {}

        # Dataset state and provenance.
        self.datasets = None
        self.spectrum_dataset = None
        self.spectrum_dataset_obs_id = None
        self.spectrum_dataset_metadata = None

        self.fit = Fit()
        self.fit_result = None

        self.flux_points = None

        # Sensitivity results and their original filename.
        self.table_sens = None
        self.table_sens_file_name = None

        self.irf_manager = CTAOIRFManager(
            production=self.config.observation.irf_production,
            condition=self.config.observation.irf_condition,
            version=self.config.observation.irf_version,
        )

    # ============================================================
    # Configuration
    # ============================================================

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, value):
        if isinstance(value, dict):
            self._config = CTAOAnalysisConfig(**value)

        elif isinstance(value, CTAOAnalysisConfig):
            self._config = value

        else:
            raise TypeError(
                "config must be dict or CTAOAnalysisConfig."
            )

    def update_config(self, config):
        """Update the configuration and IRF manager."""

        self.config = self.config.update(config=config)

        self.irf_manager = CTAOIRFManager(
            production=self.config.observation.irf_production,
            condition=self.config.observation.irf_condition,
            version=self.config.observation.irf_version,
        )

    # ============================================================
    # Models
    # ============================================================

    @property
    def models(self):
        if not self.datasets:
            raise RuntimeError(
                "No datasets defined. Impossible to set models."
            )

        return self.datasets.models

    @models.setter
    def models(self, models):
        self.set_models(models, extend=False)

    def set_models(self, models, extend=True):
        """Set models on datasets.

        Adds `FoVBackgroundModel` if not present already.

        Parameters
        ----------
        models : `~gammapy.modeling.models.Models` or str
            Models object or YAML models string.
        extend : bool, optional
            Extend the existing models on the datasets or replace them.
            Default is True.
        """
        if not self.datasets or len(self.datasets) == 0:
            raise RuntimeError("Missing datasets")

        log.info("Reading model.")

        if isinstance(models, str):
            models = Models.from_yaml(models)

        elif isinstance(models, Models):
            pass

        elif isinstance(models, (DatasetModels, list)):
            models = Models(models)

        else:
            raise TypeError(f"Invalid type: {models!r}")

        if extend:
            models.extend(self.datasets.models)

        self.datasets.models = models

        bkg_models = []

        for dataset in self.datasets:
            if (
                dataset.tag == "MapDataset"
                and dataset.background_model is None
            ):
                bkg_models.append(
                    FoVBackgroundModel(
                        dataset_name=dataset.name
                    )
                )

        if bkg_models:
            models.extend(bkg_models)
            self.datasets.models = models

        log.info(models)

    def read_models(self, path, extend=True):
        """Read models from YAML file.

        Parameters
        ----------
        path : str
            Path to the model file.
        extend : bool, optional
            Extend the existing models on the datasets or replace them.
            Default is True.
        """
        path = make_path(path)

        models = Models.read(path)

        self.set_models(
            models,
            extend=extend,
        )

        log.info(f"Models loaded from {path}.")

    def write_models(
        self,
        overwrite=True,
        write_covariance=True,
    ):
        """Write models to YAML file.

        File name is taken from the configuration file.
        """
        filename_models = self.config.general.models_file

        if filename_models is not None:
            self.models.write(
                filename_models,
                overwrite=overwrite,
                write_covariance=write_covariance,
            )

            log.info(
                f"Models written to {filename_models}."
            )

        else:
            raise RuntimeError(
                "Missing models_file in config.general"
            )

    # ============================================================
    # Observation
    # ============================================================

    def simulate_observation(self, obs_id=0):
        """Create a simulated CTAO observation using configured IRFs.

        Parameters
        ----------
        obs_id : int, optional
            Unique observation identifier.
        """
        if str(obs_id) in self.observations.ids:
            raise ValueError(
                "Observation ids must be unique."
            )

        obs_cfg = self.config.observation
        on_region = self.config.datasets.on_region

        # --------------------------------------------------------
        # ON-region center
        # --------------------------------------------------------

        on_center = SkyCoord(
            on_region.lon,
            on_region.lat,
            frame=on_region.frame,
        )

        # --------------------------------------------------------
        # Pointing position
        # --------------------------------------------------------

        pointing_pos = self._create_pointing_position(
            on_center,
            obs_cfg.position_angle,
            obs_cfg.offset,
        )

        pointing = self._create_pointing(
            pointing_pos
        )

        # --------------------------------------------------------
        # Instrument response functions
        # --------------------------------------------------------

        irf_data = self.irf_manager.get_irf(
            obs_cfg.required_irfs
        )

        # --------------------------------------------------------
        # Observation
        # --------------------------------------------------------

        observation = Observation.create(
            pointing=pointing,
            livetime=obs_cfg.livetime,
            irfs=irf_data["irf"],
            location=irf_data["obs_location"],
            obs_id=obs_id,
        )

        self.observations.append(observation)

        # --------------------------------------------------------
        # Preserve original instrumental metadata
        # --------------------------------------------------------

        self.observation_irf_metadata[obs_id] = {
            key: value
            for key, value in irf_data.items()
            if key != "irf"
        }

        # --------------------------------------------------------
        # Preserve original observation parameters
        # --------------------------------------------------------

        self.observation_metadata[obs_id] = {
            "offset": obs_cfg.offset,
            "livetime": obs_cfg.livetime,
            "position_angle": obs_cfg.position_angle,
            "on_radius": on_region.radius,
        }

        log.info(
            "Observation %s created using %s IRFs.",
            obs_id,
            irf_data["production"],
        )

    @staticmethod
    def _create_pointing_position(
        position,
        position_angle,
        separation,
    ):
        return position.directional_offset_by(
            position_angle,
            separation,
        )

    @staticmethod
    def _create_pointing(pointing_position):
        return FixedPointingInfo(
            fixed_icrs=pointing_position.icrs
        )

    def _get_observation(self, obs_id):
        """Return an observation by its observation identifier."""

        for observation in self.observations:
            if observation.obs_id == obs_id:
                return observation

        raise ValueError(
            f"Observation {obs_id} not found."
        )

    # ============================================================
    # Dataset
    # ============================================================

    def get_spectrum_dataset(
        self,
        model=None,
        obs_id=0,
        random_state=42,
    ):
        """Create a spectrum dataset from a simulated observation."""

        if not self.observations:
            raise RuntimeError(
                "No observations defined."
            )

        if self.config.datasets.type != "1d":
            raise ValueError(
                "Only 1D ON/OFF supported."
            )

        self._spectrum_extraction(
            model=model,
            obs_id=obs_id,
            random_state=random_state,
        )

    def _spectrum_extraction(
        self,
        model=None,
        obs_id=0,
        random_state=42,
    ):
        """Extract a spectrum dataset from an observation."""

        obs = self._get_observation(obs_id)

        ds_cfg = self.config.datasets

        obs_metadata = self.observation_metadata[obs_id]

        # --------------------------------------------------------
        # Dataset reduction
        # --------------------------------------------------------

        dataset = self._create_dataset_maker().run(
            self._create_reference_dataset(
                str(obs.obs_id)
            ),
            obs,
        )

        # --------------------------------------------------------
        # Optional containment correction
        # --------------------------------------------------------

        if (
            not ds_cfg.containment_correction
            and ds_cfg.custom_containment_correction
        ):

            offset = obs_metadata["offset"]

            energy_axis = self._make_energy_axis(
                ds_cfg.geom.axes.energy
            )

            on_region_radius = ds_cfg.on_region.radius

            dataset.exposure *= containment

            log.info(
                "\nCorrected exposure "
                "(containment: %s):\n%s\n",
                containment,
                dataset,
            )

            on_radii = obs.psf.containment_radius(
                energy_true=energy_axis.center,
                offset=offset,
                fraction=containment,
            )

            factor = (
                (1 - np.cos(on_radii))
                / (1 - np.cos(on_region_radius))
            )

            dataset.background *= factor.value.reshape(
                (-1, 1, 1)
            )

            log.info(
                "\nCorrected background "
                "(containment: %s):\n%s\n",
                containment,
                dataset,
            )

        # --------------------------------------------------------
        # Background estimation
        # --------------------------------------------------------

        bkg_maker = self._create_background_maker()

        if bkg_maker:
            dataset = bkg_maker.run(
                dataset,
                obs,
            )

        # --------------------------------------------------------
        # Safe mask
        # --------------------------------------------------------

        dataset = self._create_safe_mask_maker().run(
            dataset,
            obs,
        )

        # --------------------------------------------------------
        # Simulated counts
        # --------------------------------------------------------

        if model is not None:
            dataset.models = model

            dataset.fake(
                random_state=random_state
            )

        # --------------------------------------------------------
        # Store dataset and provenance
        # --------------------------------------------------------

        self.spectrum_dataset = dataset

        self.spectrum_dataset_obs_id = obs_id

        self.spectrum_dataset_metadata = {
            "irf": self.observation_irf_metadata[obs_id].copy(),
            "observation": {
                **obs_metadata,
                "on_radius": ds_cfg.on_region.radius,
            },
        }

        # A new spectrum dataset invalidates derived results.
        self.datasets = None
        self.fit_result = None
        self.flux_points = None
        self.table_sens = None
        self.table_sens_file_name = None

        log.info(
            "Spectrum dataset created from observation %s.",
            obs_id,
        )

    # ============================================================
    # ON/OFF
    # ============================================================

    def get_datasets(self):
        """Create ON/OFF datasets from the spectrum dataset."""

        if self.spectrum_dataset is None:
            raise RuntimeError(
                "No spectrum dataset."
            )

        self._run_on_off()

    def _run_on_off(self):
        """Generate ON/OFF realizations."""

        cfg = self.config

        dataset_on_off = self._create_dataset_on_off(
            self.spectrum_dataset,
            cfg.datasets.on_off.acceptance,
            cfg.datasets.on_off.acceptance_off,
        )

        datasets = Datasets()

        for i in range(cfg.statistics.n_obs):
            dataset_on_off.fake(
                random_state=i,
                npred_background=(
                    self.spectrum_dataset.npred_background()
                ),
            )

            ds = dataset_on_off.copy(
                name=f"obs-{i}"
            )

            ds.meta_table["OBS_ID"] = [i]

            datasets.append(ds)

        self.datasets = datasets

        if cfg.datasets.stack:
            self.datasets = Datasets(
                [
                    self.datasets.stack_reduce(
                        name="stacked"
                    )
                ]
            )

        self.fit_result = None
        self.flux_points = None

    @staticmethod
    def _create_dataset_on_off(
        dataset,
        acceptance,
        acceptance_off,
    ):
        """Create an ON/OFF spectrum dataset."""

        ds = SpectrumDatasetOnOff.from_spectrum_dataset(
            dataset=dataset,
            acceptance=acceptance,
            acceptance_off=acceptance_off,
        )

        ds.fake(
            random_state="random-seed",
            npred_background=dataset.npred_background(),
        )

        return ds

    # ============================================================
    # Makers
    # ============================================================

    def _create_dataset_maker(self):
        """Create the spectrum dataset maker."""

        cfg = self.config.datasets

        return SpectrumDatasetMaker(
            selection=cfg.map_selection,
            use_region_center=cfg.use_region_center,
            containment_correction=cfg.containment_correction,
        )

    def _create_safe_mask_maker(self):
        """Create the safe-mask maker."""

        return SafeMaskMaker(
            methods=self.config.datasets.safe_mask.methods,
            **self.config.datasets.safe_mask.parameters,
        )

    def _create_background_maker(self):
        """Create the configured background maker."""

        cfg = self.config.datasets.background

        if cfg.method == "reflected":
            return ReflectedRegionsBackgroundMaker(
                **cfg.parameters
            )

        if cfg.method == "ring":
            return RingBackgroundMaker(
                **cfg.parameters
            )

        if cfg.method == "fov_background":
            return FoVBackgroundMaker(
                **cfg.parameters
            )

        return None

    # ============================================================
    # Geometry
    # ============================================================

    def _create_reference_dataset(self, name=None):
        """Create the reference spectrum dataset."""
        
        energy_axis_true = self._make_energy_axis(
            self.config.datasets.geom.axes.energy_true,
            name="energy_true",
        )
    
        return SpectrumDataset.create(
            geom=self._create_geometry(),
            energy_axis_true=energy_axis_true,
            name=name,
        )

    @staticmethod
    def _create_region_geometry(on_region_settings, axes):
        """Create the region geometry."""
        on_lon = on_region_settings.lon
        on_lat = on_region_settings.lat
        on_center = SkyCoord(on_lon, on_lat, frame=on_region_settings.frame)
        on_region = CircleSkyRegion(on_center, on_region_settings.radius)

        return RegionGeom.create(region=on_region, axes=axes)
        
    def _create_geometry(self):
        """Create the ON-region geometry."""
        datasets_settings = self.config.datasets
        geom_settings = datasets_settings.geom
        
        axes = [self._make_energy_axis(
            geom_settings.axes.energy
        )]

        return self._create_region_geometry(datasets_settings.on_region, axes)

    # ============================================================
    # Fit and estimators
    # ============================================================

    def run_fit(self):
        """Fit the models to the datasets."""

        if not self.datasets:
            raise RuntimeError(
                "No datasets."
            )

        self.fit_result = self.fit.run(
            datasets=self.datasets
        )

    def get_flux_points(self):
        """Compute flux points."""

        cfg = self.config.flux_points

        estimator = FluxPointsEstimator(
            energy_edges=self._make_energy_axis(
                cfg.energy
            ).edges,
            source=cfg.source,
            fit=self.fit,
        )

        fp = estimator.run(
            self.datasets
        )

        self.flux_points = FluxPointsDataset(
            data=fp,
            models=self.models[cfg.source],
        )

    # ============================================================
    # Sensitivity
    # ============================================================

    def compute_sensitivity(self):
        """Compute differential and integral sensitivity."""

        if self.spectrum_dataset is None:
            raise RuntimeError(
                "No spectrum dataset."
            )

        cfg = self.config

        dataset_on_off = self._create_dataset_on_off(
            self.spectrum_dataset,
            cfg.datasets.on_off.acceptance,
            cfg.datasets.on_off.acceptance_off,
        )

        estimator = SensitivityEstimator(
            gamma_min=cfg.sensitivity.gamma_min,
            n_sigma=cfg.sensitivity.n_sigma,
            bkg_syst_fraction=cfg.sensitivity.bkg_syst_fraction,
        )

        # --------------------------------------------------------
        # Differential sensitivity
        # --------------------------------------------------------

        table = estimator.run(
            dataset_on_off
        )

        # --------------------------------------------------------
        # Integral sensitivity
        # --------------------------------------------------------

        table_img = estimator.run(
            dataset_on_off.to_image()
        )

        flux_points = FluxPoints.from_table(
            table_img,
            sed_type="e2dnde",
            reference_model=estimator.spectral_model,
        )

        int_sens = np.squeeze(
            flux_points.flux.quantity
        )

        # --------------------------------------------------------
        # Metadata
        # --------------------------------------------------------

        table.meta = self._get_table_meta()

        table.meta["INT_SENS"] = f"{int_sens:.2e}"

        self.table_sens = table

        # Preserve the filename associated with this result.
        self.table_sens_file_name = self.get_file_name()

    # ============================================================
    # File handling
    # ============================================================

    def write_table_sensitivity(self, overwrite=True):
        """Write the sensitivity table to file."""

        if self.table_sens is None:
            raise RuntimeError(
                "Missing table_sens."
            )

        path_file = self.config.sensitivity.data_path
        file_format = self.config.sensitivity.table_format

        file_name = (
            self.table_sens_file_name
            or self.get_file_name()
        )

        full_name = f"{file_name}.{file_format}"

        write_table(
            self.table_sens,
            path_file,
            full_name,
            overwrite=overwrite,
        )

        log.info(
            "Table (%s) stored to %s.",
            full_name,
            path_file,
        )

    def read_table_sensitivity(self):
        """Read a sensitivity table from file."""

        path_file = self.config.sensitivity.data_path
        file_format = self.config.sensitivity.table_format

        file_name = (
            self.table_sens_file_name
            or self.get_file_name()
        )

        full_name = f"{file_name}.{file_format}"

        try:
            return read_table(
                path_file,
                full_name,
            )

        except Exception as error:
            log.error(
                "Error reading sensitivity table: %s",
                error,
            )
            raise

    # ============================================================
    # Utilities
    # ============================================================

    @staticmethod
    def _make_energy_axis(axis, name="energy"):
        """Create a logarithmic energy axis."""

        if axis.min is None or axis.max is None:
            return None

        return MapAxis.from_bounds(
            name=name,
            lo_bnd=axis.min.value,
            hi_bnd=axis.max.to_value(
                axis.min.unit
            ),
            nbin=axis.nbins,
            unit=axis.min.unit,
            interp="log",
        )

    def _get_table_meta(self):
        """Return metadata for the current spectrum dataset.

        Metadata are obtained from the observation and IRFs
        used to create the dataset, rather than from the
        current analysis configuration.
        """
        if self.spectrum_dataset_metadata is None:
            raise RuntimeError(
                "No spectrum dataset metadata available."
            )

        metadata = self.spectrum_dataset_metadata

        irf_data = metadata["irf"]
        obs_data = metadata["observation"]

        irfs = irf_data["option"]

        return {
            "ONRADIUS": (
                f"{obs_data['on_radius'].to('deg').value} deg"
            ),
            "OFFSET": obs_data["offset"].to_string(),
            "LIVETIME": obs_data["livetime"].to_string(),
            "IRF_NAME": irf_data["name"],
            "IRF_LABEL": irf_data["label"],
            "IRF_PROD": irf_data["production"],
            "IRF_VER": irf_data["version"],
            "IRF_COND": irf_data.get("condition") or "",
            "IRF_ARR": irfs[0],
            "IRF_AZ": irfs[1],
            "IRF_ZEN": irfs[2],
            "IRF_LT": irfs[3],
        }

    def get_file_name(self):
        """Return the sensitivity filename for the current dataset.

        Uses the original IRF metadata when a spectrum dataset
        exists. Otherwise, uses the current configuration.
        """
        if self.spectrum_dataset_metadata is not None:
            metadata = self.spectrum_dataset_metadata

            irf_data = metadata["irf"]
            obs_data = metadata["observation"]

            irf_name = irf_data["name"]
            production = irf_data["production"]
            condition = irf_data.get("condition")

            livetime = obs_data["livetime"]

        else:
            obs_cfg = self.config.observation

            irf_data = self.irf_manager.get_irf(
                obs_cfg.required_irfs
            )

            irf_name = irf_data["name"]
            production = irf_data["production"]
            condition = irf_data.get("condition")

            livetime = obs_cfg.livetime

        livetime_str = (
            livetime.to_string().replace(" ", "")
        )

        # Avoid duplicating the production or condition if
        # CTAOIRFManager already includes them in its IRF name.
        parts = [f"sens_{irf_name}"]

        if production not in irf_name:
            parts.append(production)

        if condition and condition not in irf_name:
            parts.append(condition)

        parts.append(f"livetime{livetime_str}")

        return "_".join(parts)
