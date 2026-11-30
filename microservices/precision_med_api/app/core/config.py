import glob
import logging
import os
import re
from typing import List, Dict, Optional, Sequence, Tuple
from pydantic import BaseModel, Field, field_validator, ConfigDict
from functools import cached_property, lru_cache

logger = logging.getLogger(__name__)

# Chromosome aliases: a file may spell mitochondrial DNA either way
_CHROM_ALIASES = {"MT": ("MT", "M")}


@lru_cache(maxsize=512)
def _pgen_basenames(directory: str) -> Tuple[str, ...]:
    """Basenames (extension stripped) of every .pgen file in `directory`.

    Cached per directory for the life of the process: PLINK filesets do not
    appear or vanish mid-run, and these directories live on gcsfuse mounts
    where a listing is far from free.
    """
    try:
        return tuple(sorted(
            name[:-len(".pgen")] for name in os.listdir(directory)
            if name.endswith(".pgen")
        ))
    except OSError:
        return ()


def _matches_chromosome(basename: str, chrom: str) -> bool:
    """True when `basename` carries a chr token for `chrom`.

    Matches chr1, CHR1, chr01, gp2_chr1_EUR, chr1_EUR_release13_vwb. Rejects
    chr19 for chromosome 1 (and chr21/22 for 2) by requiring that no digit
    follows the token.
    """
    for token in _CHROM_ALIASES.get(chrom.upper(), (chrom,)):
        pattern = rf"(?:^|[^A-Za-z0-9])chr0*{re.escape(token)}(?![0-9])"
        if re.search(pattern, basename, re.IGNORECASE):
            return True
    return False


class Settings(BaseModel):
    release: str = Field(default="11", description="GP2 release version")
    mnt_path: str = Field(
        default=os.path.expanduser("~/gcs_mounts"),
        description="Mount path for GCS buckets"
    )
    nba_base_path: Optional[str] = Field(
        default=None,
        description="Override base path for NBA files (e.g. ~/gcs_mounts/gp2_release12/variant_report_files/nba)"
    )
    wgs_base_path: Optional[str] = Field(
        default=None,
        description="Override base path for WGS files (e.g. ~/gcs_mounts/gp2_release12/variant_report_files/wgs/joint-calling/plink)"
    )
    imputed_base_path: Optional[str] = Field(
        default=None,
        description="Override base path for IMPUTED files (e.g. ~/gcs_mounts/gp2_release12/variant_report_files/imputed_genotypes)"
    )
    exomes_base_path: Optional[str] = Field(
        default=None,
        description="Override base path for clinical exome files (e.g. ~/gcs_mounts/gp2_release12/variant_report_files/clinical_exomes/plink)"
    )
    master_key_path: Optional[str] = Field(
        default=None,
        description="Override path for master key file (e.g. ~/gcs_mounts/gp2_release12/individual_releases/GP2_R12_master_key.txt)"
    )
    cnv_path: Optional[str] = Field(
        default=None,
        description=(
            "Path to CNV carrier calls to fold into the variant report: either a "
            "directory of CSVs or a single CSV. Each file needs GP2ID, Interval "
            "(gene), Type (deletion/duplication/multiplication) and Exonic columns; "
            "Exons and Homozygous are used when present."
        )
    )
    
    # Available ancestries in GP2 data
    ANCESTRIES: List[str] = Field(
        default=['AAC', 'AFR', 'AJ', 'AMR', 'CAH', 'CAS', 'EAS', 'EUR', 'FIN', 'MDE', 'SAS'],
        description="Available ancestry groups"
    )
    
    # Valid chromosomes
    CHROMOSOMES: List[str] = Field(
        default=[str(i) for i in range(1, 23)] + ["X", "Y", "MT"],
        description="Valid chromosome identifiers"
    )
    
    # Output formats
    output_format: str = Field(default="parquet", description="Default output format")
    
    # Performance parameters - Auto-detects based on machine specs
    chunk_size: int = Field(default=50000, description="Chunk size for processing large files")
    max_workers: int = Field(default=28, description="Maximum number of parallel workers")
    process_cap: int = Field(default=30, description="Maximum concurrent processes allowed")
    cpu_reservation: int = Field(default=2, description="CPU cores to reserve for OS")
    cache_enabled: bool = Field(default=True, description="Enable variant index caching")
    
    # Timeout parameters (seconds)
    plink_timeout_short: int = Field(default=10, description="Short PLINK operations timeout")
    plink_timeout_medium: int = Field(default=300, description="Medium PLINK operations timeout")
    plink_timeout_long: int = Field(default=600, description="Long PLINK operations timeout")

    # Dosage thresholds for genotype calling (for imputed data with continuous 0.0-2.0 values)
    # Defaults (0.5, 1.5, 1.5) = "soft call" / rounding to nearest integer
    # For stricter "hard calls", use values like (0.9, 1.1, 1.9)
    dosage_het_min: float = Field(default=0.5, description="Minimum dosage to call heterozygous")
    dosage_het_max: float = Field(default=1.5, description="Maximum dosage to call heterozygous")
    dosage_hom_min: float = Field(default=1.5, description="Minimum dosage to call homozygous")

    # PLINK QC filters applied during extraction (Step 1 --make-pgen)
    geno_filter: Optional[float] = Field(
        default=None,
        description="Max per-variant missingness rate (PLINK --geno). E.g. 0.05 excludes variants missing in >5% of samples. None = no filter."
    )

    @field_validator('release')
    @classmethod
    def validate_release(cls, v: str) -> str:
        try:
            release_num = int(v)
            if release_num < 1 or release_num > 100:
                raise ValueError
        except ValueError:
            raise ValueError(f"Invalid release: {v}. Must be a valid release number")
        return v
    
    @field_validator('mnt_path')
    @classmethod
    def validate_mnt_path(cls, v: str) -> str:
        return os.path.expanduser(v)

    @field_validator('nba_base_path', 'wgs_base_path', 'imputed_base_path', 'exomes_base_path', 'cnv_path', mode='before')
    @classmethod
    def validate_override_paths(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            return os.path.expanduser(v)
        return v
    
    @classmethod
    def auto_detect_performance_settings(cls) -> Dict[str, int]:
        """Auto-detect optimal performance settings based on machine specs.

        Worker count is capped by available RAM, not just CPU count, because
        PLINK extraction is memory-bound (each worker memory-maps a PGEN file).
        Assumes ~20 GB RAM per worker to safely handle large WGS joint-calling files.
        Exceeding this leads to OOM kills. Use --max-workers to override.
        """
        import psutil

        cpu_count = os.cpu_count() or 4
        total_ram_gb = psutil.virtual_memory().total / (1024**3)

        # RAM-based worker cap: each PLINK worker can use ~20 GB for large WGS files.
        # Use 80% of total RAM to leave headroom for the OS and other processes.
        RAM_GB_PER_WORKER = 20
        ram_based_cap = max(1, int(total_ram_gb * 0.8 / RAM_GB_PER_WORKER))

        # Performance tier detection
        if cpu_count <= 4 and total_ram_gb <= 16:
            # Small: Development/laptop
            return {
                'chunk_size': 15000,
                'max_workers': min(ram_based_cap, max(2, cpu_count - 2)),
                'process_cap': min(6, cpu_count),
                'cpu_reservation': 2
            }
        elif cpu_count <= 8 and total_ram_gb <= 32:
            # Medium: Small production
            return {
                'chunk_size': 25000,
                'max_workers': min(ram_based_cap, max(4, cpu_count - 2)),
                'process_cap': min(12, cpu_count + 2),
                'cpu_reservation': 2
            }
        elif cpu_count <= 16 and total_ram_gb <= 64:
            # Large: Medium production
            return {
                'chunk_size': 40000,
                'max_workers': min(ram_based_cap, max(8, cpu_count - 2)),
                'process_cap': min(20, cpu_count + 4),
                'cpu_reservation': 2
            }
        elif cpu_count <= 32 and total_ram_gb <= 128:
            # XLarge: High-end production
            return {
                'chunk_size': 50000,
                'max_workers': min(ram_based_cap, max(16, cpu_count - 4)),
                'process_cap': min(30, cpu_count - 2),
                'cpu_reservation': 4
            }
        else:
            # XXLarge: Workstation/Server
            # ram_based_cap on a 503 GB machine = int(503 * 0.8 / 20) = 20 workers
            return {
                'chunk_size': 75000,
                'max_workers': min(ram_based_cap, max(8, cpu_count - 6)),
                'process_cap': min(ram_based_cap, cpu_count - 4),
                'cpu_reservation': 6
            }
    
    def get_optimal_workers(self, total_files: int) -> int:
        """Get optimal worker count for given number of files.

        Capped by available RAM at runtime in addition to CPU and configured limits,
        because PLINK extraction is memory-bound. Each worker may use ~20 GB for
        large WGS joint-calling files. If you hit OOM errors, reduce --max-workers.
        """
        import psutil
        cpu_count = os.cpu_count() or 4
        available_ram_gb = psutil.virtual_memory().available / (1024**3)
        ram_based_cap = max(1, int(available_ram_gb * 0.8 / 20))
        return min(
            total_files,
            max(1, cpu_count - self.cpu_reservation),
            self.max_workers,
            self.process_cap,
            ram_based_cap
        )
    
    @cached_property
    def carriers_path(self) -> str:
        return os.path.join(self.mnt_path, "genotools_server", "precision_med")
    
    @cached_property
    def snp_list_path(self) -> str:
        return os.path.join(self.carriers_path, "summary_data", "precision_med_snp_list.csv")
    
    def get_snp_chromosomes(self, snp_list_path: Optional[str] = None) -> List[str]:
        """
        Extract chromosome list from SNP list file.
        
        Args:
            snp_list_path: Path to SNP list file. Uses default if None.
            
        Returns:
            List of chromosomes that contain variants in the SNP list
        """
        import pandas as pd
        
        if snp_list_path is None:
            snp_list_path = self.snp_list_path
            
        try:
            # Load SNP list
            snp_list = pd.read_csv(snp_list_path)
            
            # Extract chromosomes from hg38 coordinates  
            if 'hg38' in snp_list.columns:
                coords = snp_list['hg38'].str.split(':', expand=True)
                if coords.shape[1] >= 1:
                    chromosomes = coords[0].str.replace('chr', '').str.upper().dropna().unique()
                    return sorted(chromosomes.tolist())
            
            # Fallback to all chromosomes if extraction fails
            return self.CHROMOSOMES
            
        except Exception:
            # Return all chromosomes if SNP list can't be loaded
            return self.CHROMOSOMES
    
    @cached_property
    def release_path(self) -> str:
        """Get release directory path, handling date suffixes (e.g., release8_13092024)."""
        import glob
        base_dir = os.path.join(self.mnt_path, "gp2tier2_vwb")

        # Try exact match first (e.g., release10)
        exact_path = os.path.join(base_dir, f"release{self.release}")
        if os.path.isdir(exact_path):
            return exact_path

        # Try pattern match for date suffix (e.g., release8_13092024)
        pattern = os.path.join(base_dir, f"release{self.release}_*")
        matches = glob.glob(pattern)
        if matches:
            return matches[0]  # Return first match

        # Fall back to exact path (will fail gracefully later if doesn't exist)
        return exact_path
    
    def list_pgen_basenames(self, directory: str) -> Tuple[str, ...]:
        """Basenames of the .pgen filesets in `directory` (empty if unreadable).

        Exposed so preflight checks can ask "does this directory actually hold
        PLINK files?" with a single directory listing.
        """
        return _pgen_basenames(directory)

    def _resolve_chrom_fileset(
        self,
        directory: str,
        chrom: str,
        preferred_names: Sequence[str],
        label: str,
    ) -> str:
        """Resolve one chromosome's PLINK fileset prefix inside `directory`.

        The names GP2 is known to use are tried first, so the common case costs
        a single os.path.exists. Only when none of them is present does this
        fall back to listing the directory and matching any .pgen whose name
        denotes `chrom`, which is what makes an unfamiliar naming convention
        work instead of silently yielding nothing.

        Args:
            directory: Directory holding the per-chromosome filesets.
            chrom: Chromosome the caller wants.
            preferred_names: Known basenames, best first.
            label: Data type name, for log messages only.

        Returns:
            Path prefix (no extension). Falls back to the first preferred name
            when the directory holds no fileset for this chromosome, so callers
            keep reporting a concrete expected path.
        """
        for name in preferred_names:
            if os.path.exists(os.path.join(directory, f"{name}.pgen")):
                return os.path.join(directory, name)

        matches = [b for b in _pgen_basenames(directory) if _matches_chromosome(b, chrom)]
        if matches:
            if len(matches) > 1:
                logger.warning(
                    f"{label} chr{chrom}: {len(matches)} candidate filesets in "
                    f"{directory}, using {matches[0]} "
                    f"(others: {', '.join(matches[1:])})"
                )
            else:
                logger.debug(
                    f"{label} chr{chrom}: using discovered fileset "
                    f"{matches[0]} in {directory}"
                )
            return os.path.join(directory, matches[0])

        return os.path.join(directory, preferred_names[0])

    def get_nba_dir(self, ancestry: str) -> str:
        """Get the directory holding this ancestry's NBA fileset."""
        base = (
            self.nba_base_path if self.nba_base_path is not None
            else os.path.join(self.release_path, "raw_genotypes")
        )
        return os.path.join(base, ancestry)

    def nba_filename_candidates(self, ancestry: str) -> List[str]:
        """Known NBA fileset basenames, in preference order.

        GP2 has shipped the per-ancestry NBA fileset under several names across
        releases and across the staging / data-return directories:

            GP2_r13_data_return_AAC          data return files
            AAC_release13_vwb               staging raw_genotypes
            GP2_r13_v2_gp2id_post_genotools_AAC   older releases

        Preference order only decides which to use when a directory somehow
        holds more than one; normally exactly one exists.
        """
        return [
            f"GP2_r{self.release}_data_return_{ancestry}",
            f"{ancestry}_release{self.release}_vwb",
            f"GP2_r{self.release}_v2_gp2id_post_genotools_{ancestry}",
        ]

    def get_nba_path(self, ancestry: str) -> str:
        """Get the path prefix (no extension) of this ancestry's NBA fileset.

        The basename is discovered rather than assumed: the known names above
        are tried first, then any other ``*.pgen`` in the directory. Hardcoding
        one name meant a --nba-path pointing at a directory that uses a
        different convention silently yielded zero NBA files - the ancestry
        directories exist, so nothing complained, and NBA was simply dropped
        from the extraction plan.

        Returns:
            Path prefix of the fileset found. When the directory holds no
            ``.pgen`` at all, the first candidate name is returned so callers
            keep reporting a concrete expected path.
        """
        if ancestry not in self.ANCESTRIES:
            raise ValueError(f"Invalid ancestry: {ancestry}. Must be one of {self.ANCESTRIES}")

        ancestry_dir = self.get_nba_dir(ancestry)
        candidates = self.nba_filename_candidates(ancestry)

        for name in candidates:
            if os.path.exists(os.path.join(ancestry_dir, f"{name}.pgen")):
                return os.path.join(ancestry_dir, name)

        # Unknown naming convention: accept any single .pgen in the directory
        found = sorted(glob.glob(os.path.join(ancestry_dir, "*.pgen")))
        if found:
            if len(found) > 1:
                logging.getLogger(__name__).warning(
                    f"NBA {ancestry}: {len(found)} .pgen files in {ancestry_dir}, "
                    f"using {os.path.basename(found[0])} "
                    f"(others: {', '.join(os.path.basename(f) for f in found[1:])})"
                )
            else:
                logging.getLogger(__name__).debug(
                    f"NBA {ancestry}: using discovered fileset "
                    f"{os.path.basename(found[0])} in {ancestry_dir}"
                )
            return found[0][: -len(".pgen")]

        # Nothing there - return the canonical name so errors name a real path
        return os.path.join(ancestry_dir, candidates[0])
    
    def get_wgs_path(self, ancestry: str, chrom: str) -> str:
        """
        Get path to WGS PLINK files (per-chromosome, per-ancestry).

        Args:
            ancestry: Ancestry code (e.g., 'EUR')
            chrom: Chromosome (1-22, X, Y, MT)

        Returns:
            Base path to PLINK file set (without extension)
        """
        if ancestry not in self.ANCESTRIES:
            raise ValueError(f"Invalid ancestry: {ancestry}. Must be one of {self.ANCESTRIES}")
        if chrom not in self.CHROMOSOMES:
            raise ValueError(f"Invalid chromosome: {chrom}. Must be one of {self.CHROMOSOMES}")

        return self._resolve_chrom_fileset(
            directory=self.get_wgs_ancestry_dir(ancestry),
            chrom=chrom,
            preferred_names=[
                f"chr{chrom}",
                f"chr{chrom}_{ancestry}_release{self.release}",
                f"chr{chrom}_{ancestry}_release{self.release}_vwb",
            ],
            label="WGS",
        )

    def get_wgs_ancestry_dir(self, ancestry: str) -> str:
        """
        Get the directory holding one ancestry's per-chromosome WGS PLINK files.

        Some layouts nest the file sets in a 'plink' subdirectory under each ancestry
        ({base}/{ancestry}/plink/chr{chrom}) rather than placing them directly in it
        ({base}/{ancestry}/chr{chrom}). The extra level is used when present.
        """
        if self.wgs_base_path is not None:
            ancestry_dir = os.path.join(self.wgs_base_path, ancestry)
        else:
            ancestry_dir = os.path.join(
                self.release_path,
                "wgs",
                "deepvariant_joint_calling",
                "plink",
                ancestry
            )

        nested = os.path.join(ancestry_dir, "plink")
        if os.path.isdir(nested):
            return nested
        return ancestry_dir
    
    def get_imputed_base_dir(self) -> str:
        """Get the directory holding per-ancestry IMPUTED subdirectories."""
        if self.imputed_base_path is not None:
            return self.imputed_base_path

        return os.path.join(self.release_path, "imputed_genotypes")

    def get_imputed_path(self, ancestry: str, chrom: str) -> str:
        if ancestry not in self.ANCESTRIES:
            raise ValueError(f"Invalid ancestry: {ancestry}. Must be one of {self.ANCESTRIES}")

        if chrom not in self.CHROMOSOMES:
            raise ValueError(f"Invalid chromosome: {chrom}. Must be one of {self.CHROMOSOMES}")

        return self._resolve_chrom_fileset(
            directory=os.path.join(self.get_imputed_base_dir(), ancestry),
            chrom=chrom,
            preferred_names=[
                f"chr{chrom}_{ancestry}_release{self.release}_vwb",
                f"chr{chrom}_{ancestry}_release{self.release}",
                f"chr{chrom}",
            ],
            label="IMPUTED",
        )

    def get_exomes_base_dir(self, require_exists: bool = False) -> Optional[str]:
        """
        Get the directory holding clinical exome PLINK files (chr{N}.{pgen|pvar|psam}).

        Args:
            require_exists: If True, return None when no candidate directory exists

        Returns:
            Base directory path, or None if require_exists and nothing was found
        """
        # Explicit override wins over release-layout detection
        if self.exomes_base_path is not None:
            if require_exists and not os.path.isdir(self.exomes_base_path):
                return None
            return self.exomes_base_path

        # Try new structure first (release 11+): clinical_exomes/plink/
        new_base_dir = os.path.join(
            self.release_path,
            "clinical_exomes",
            "plink"
        )

        # Legacy structure: clinical_exomes/deepvariant_joint_calling/plink/
        legacy_base_dir = os.path.join(
            self.release_path,
            "clinical_exomes",
            "deepvariant_joint_calling",
            "plink"
        )

        # Determine which base directory exists
        if os.path.isdir(new_base_dir):
            return new_base_dir
        if os.path.isdir(legacy_base_dir):
            return legacy_base_dir

        return None if require_exists else legacy_base_dir

    def get_exomes_path(self, chrom: str) -> str:
        """
        Get path to clinical exomes PLINK files (per-chromosome).

        Args:
            chrom: Chromosome (1-22, X, Y, MT)

        Returns:
            Base path to PLINK file set (without extension)

        Note:
            Clinical exomes only available starting from release 8.
        """
        # Check if EXOMES is available for this release
        if int(self.release) < 8:
            raise ValueError(f"Clinical exomes not available for release {self.release}. Available from release 8+")

        if chrom not in self.CHROMOSOMES:
            raise ValueError(f"Invalid chromosome: {chrom}. Must be one of {self.CHROMOSOMES}")

        return self._resolve_chrom_fileset(
            directory=self.get_exomes_base_dir(),
            chrom=chrom,
            preferred_names=[
                f"chr{chrom}",
                f"chr{chrom}_release{self.release}",
                f"chr{chrom}_release{self.release}_vwb",
            ],
            label="EXOMES",
        )

    def list_available_exomes_chromosomes(self, filter_by_snp_list: bool = True) -> List[str]:
        """List available chromosomes for EXOMES data."""
        # Check if EXOMES is available for this release
        if int(self.release) < 8:
            return []

        base_dir = self.get_exomes_base_dir(require_exists=True)
        if base_dir is None:
            return []

        # Use SNP-based chromosome filtering by default
        chromosomes_to_check = self.get_snp_chromosomes() if filter_by_snp_list else self.CHROMOSOMES

        available = []
        for chrom in chromosomes_to_check:
            # Via get_exomes_path so an unfamiliar naming convention is found
            if os.path.exists(self.get_exomes_path(chrom) + ".pgen"):
                available.append(chrom)

        return available
    
    def get_clinical_paths(self) -> Dict[str, str]:
        clinical_base = os.path.join(self.release_path, "clinical_data")

        return {
            "master_key": self.master_key_path if self.master_key_path else os.path.join(
                clinical_base,
                f"master_key_release{self.release}_final_vwb.csv"
            ),
            "data_dictionary": os.path.join(
                clinical_base,
                f"master_key_release{self.release}_data_dictionary.csv"
            ),
            "extended_clinical": os.path.join(
                clinical_base,
                f"r{self.release}_extended_clinical_data_vwb.csv"
            )
        }
    
    def get_output_path(self, job_id: str) -> str:
        return os.path.join(
            self.carriers_path,
            "results",
            f"release{self.release}",
            job_id
        )
    
    @cached_property
    def results_path(self) -> str:
        """Base results directory for current release."""
        return os.path.join(
            self.carriers_path,
            "results", 
            f"release{self.release}"
        )
    
    def get_cache_path(self) -> str:
        return os.path.join(
            self.carriers_path,
            "cache"
        )
    
    def get_pvar_file_path(self, data_type: str, ancestry: Optional[str] = None,
                          chrom: Optional[str] = None) -> str:
        """Get path to PVAR file for given data type and parameters."""
        if data_type == "WGS":
            if not ancestry or not chrom:
                raise ValueError("Ancestry and chromosome required for WGS PVAR file")
            return self.get_wgs_path(ancestry, chrom) + ".pvar"
        elif data_type == "NBA":
            if not ancestry:
                raise ValueError("Ancestry required for NBA PVAR file")
            return self.get_nba_path(ancestry) + ".pvar"
        elif data_type == "IMPUTED":
            if not ancestry or not chrom:
                raise ValueError("Ancestry and chromosome required for IMPUTED PVAR file")
            return self.get_imputed_path(ancestry, chrom) + ".pvar"
        else:
            raise ValueError(f"Invalid data type: {data_type}")

    def get_pgen_file_path(self, data_type: str, ancestry: Optional[str] = None,
                          chrom: Optional[str] = None) -> str:
        """Get path to PGEN file for given data type and parameters."""
        if data_type == "WGS":
            if not ancestry or not chrom:
                raise ValueError("Ancestry and chromosome required for WGS PGEN file")
            return self.get_wgs_path(ancestry, chrom) + ".pgen"
        elif data_type == "NBA":
            if not ancestry:
                raise ValueError("Ancestry required for NBA PGEN file")
            return self.get_nba_path(ancestry) + ".pgen"
        elif data_type == "IMPUTED":
            if not ancestry or not chrom:
                raise ValueError("Ancestry and chromosome required for IMPUTED PGEN file")
            return self.get_imputed_path(ancestry, chrom) + ".pgen"
        else:
            raise ValueError(f"Invalid data type: {data_type}")
    
    
    def validate_file_paths(self, data_type: str, ancestry: Optional[str] = None, 
                           chrom: Optional[str] = None) -> Dict[str, bool]:
        """Validate that required PLINK files exist."""
        results = {}
        
        try:
            pgen_path = self.get_pgen_file_path(data_type, ancestry, chrom)
            pvar_path = self.get_pvar_file_path(data_type, ancestry, chrom)
            psam_path = pgen_path.replace('.pgen', '.psam')
            
            results['pgen_exists'] = os.path.exists(pgen_path)
            results['pvar_exists'] = os.path.exists(pvar_path)
            results['psam_exists'] = os.path.exists(psam_path)
            results['all_files_exist'] = all(results.values())
            
            results['pgen_path'] = pgen_path
            results['pvar_path'] = pvar_path
            results['psam_path'] = psam_path
            
        except Exception as e:
            results['error'] = str(e)
            results['all_files_exist'] = False
        
        return results
    
    def list_available_ancestries(self, data_type: str) -> List[str]:
        if data_type == "WGS":
            base_path = (
                self.wgs_base_path if self.wgs_base_path is not None
                else os.path.join(self.release_path, "wgs", "deepvariant_joint_calling", "plink")
            )
            if not os.path.exists(base_path):
                return []
            available = []
            for ancestry in self.ANCESTRIES:
                ancestry_path = os.path.join(base_path, ancestry)
                if os.path.exists(ancestry_path):
                    available.append(ancestry)
            return available

        if data_type == "NBA":
            base_path = (
                self.nba_base_path if self.nba_base_path is not None
                else os.path.join(self.release_path, "raw_genotypes")
            )
        elif data_type == "IMPUTED":
            base_path = self.get_imputed_base_dir()
        else:
            raise ValueError(f"Invalid data type: {data_type}")

        if not os.path.exists(base_path):
            return []

        available = []
        for ancestry in self.ANCESTRIES:
            ancestry_path = os.path.join(base_path, ancestry)
            if os.path.exists(ancestry_path):
                available.append(ancestry)

        return available
    
    def list_available_chromosomes(self, ancestry: str, filter_by_snp_list: bool = True, data_type: str = "IMPUTED") -> List[str]:
        """
        List available chromosomes for a given ancestry and data type.

        Args:
            ancestry: Ancestry code (e.g., 'EUR')
            filter_by_snp_list: If True, only check chromosomes present in SNP list
            data_type: Data type - 'IMPUTED' or 'WGS'

        Returns:
            List of available chromosome identifiers
        """
        if data_type == "WGS":
            # Use get_wgs_path so any override is automatically respected
            pass
        else:  # IMPUTED
            base_path = os.path.join(self.get_imputed_base_dir(), ancestry)
            if not os.path.exists(base_path):
                return []

        # Use SNP-based chromosome filtering by default
        chromosomes_to_check = self.get_snp_chromosomes() if filter_by_snp_list else self.CHROMOSOMES

        # Add validation logging for chromosome filtering
        if filter_by_snp_list and len(chromosomes_to_check) < len(self.CHROMOSOMES):
            import logging
            logger = logging.getLogger(__name__)
            logger.info(f"Chromosome filtering active: checking {len(chromosomes_to_check)} SNP-list chromosomes ({chromosomes_to_check}) for {data_type} ancestry {ancestry}")

        available = []
        for chrom in chromosomes_to_check:
            # Both go through the path builders, so a directory using an
            # unfamiliar naming convention is discovered rather than skipped
            if data_type == "WGS":
                pgen_file = self.get_wgs_path(ancestry, chrom) + ".pgen"
            else:
                pgen_file = self.get_imputed_path(ancestry, chrom) + ".pgen"
            if os.path.exists(pgen_file):
                available.append(chrom)

        # Add validation warning if no chromosomes match
        if not available and filter_by_snp_list:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"No available chromosomes found for {data_type} ancestry {ancestry} after SNP-list filtering. Target chromosomes were: {chromosomes_to_check}")

        return available
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "release": "10",
                "mnt_path": "~/gcs_mounts",
                "output_format": "parquet",
                "chunk_size": 50000,
                "max_workers": 28,
                "process_cap": 30,
                "cpu_reservation": 2,
                "cache_enabled": True,
                "plink_timeout_short": 10,
                "plink_timeout_medium": 300,
                "plink_timeout_long": 600
            }
        }
    )
    
    @classmethod
    def create_optimized(cls, **overrides) -> 'Settings':
        """Create Settings instance with auto-detected performance optimization."""
        optimal_settings = cls.auto_detect_performance_settings()
        
        # Merge auto-detected settings with any manual overrides
        config_dict = {**optimal_settings, **overrides}
        
        return cls(**config_dict)


def get_settings() -> Settings:
    """Get Settings instance with auto-optimization based on environment."""
    # Check if AUTO_OPTIMIZE environment variable is set
    if os.getenv('AUTO_OPTIMIZE', 'true').lower() in ('true', '1', 'yes'):
        return Settings.create_optimized()
    else:
        return Settings()