"""
Locus report generator for clinical phenotype analysis.

Generates ancestry-stratified clinical phenotype tables for each gene/locus
by joining genotype data with clinical data sources.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.models.locus_report import (
    ClinicalMetrics,
    LocusReport,
    LocusReportSummary,
    LocusReportCollection
)
from app.models.analysis import DataType
from app.utils.probe_selector_loader import ProbeSelectionLoader


# --- CNV integration -------------------------------------------------------
# Per-CNV-type report values, taken from the FINAL_template.csv files.
# `interp` is Variant_interpretation; `moi` drives potential_biallelic.
CNV_TYPE_SPECS = {
    'deletion':       {'moi': 'AR',
                       'interp': 'Causative/pathogenic for PD/parkinsonism (when biallelic)'},
    'duplication':    {'moi': 'AR',
                       'interp': 'Causative/pathogenic for PD/parkinsonism (when biallelic)'},
    'multiplication': {'moi': 'AD',
                       'interp': 'Causative/pathogenic for PD/parkinsonism'},
}
CNV_PATHOGENICITY = 'DM, Pathogenic'
CNV_PATHOGENICITY_SOURCE = 'HGMD, MDSGene'
# Only 'duplication' of a whole gene is reported as a multiplication; PRKN
# duplications are always reported heterozygous (no copy-number resolution).
# --- Report labels ---------------------------------------------------------
# Internal data type -> the name used in the variant report. Clinical exomes
# are reported as CES (clinical exome sequencing); the internal name, the
# parquet filenames and the DataType enum are unchanged.
REPORT_TYPE_LABELS = {'EXOMES': 'CES'}


def report_type_label(data_type: str) -> str:
    """Report-facing name for an internal data type."""
    return REPORT_TYPE_LABELS.get(data_type, data_type)


# --- Confidence comments ---------------------------------------------------
# Short code -> the text written to the report's "comment" column.
VARIANT_COMMENTS = {
    'wgs_only':      "High-confidence WGS variant calls",
    'nba_wgs_valid': "High-confidence variant call, WGS-validated",
    'ces_only':      "High-confidence CES variant calls",
    'nba_ces_valid': "High-confidence variant call, CES-validated",
    'nba_high':      "High-confidence NBA variant call",
    'nba_medium':    "Medium-confidence NBA variant call",
    'nba_low':       "CAUTION Low-confidence NBA variant call",
    'nba_very_low':  "CAUTION Very low-confidence NBA variant call",
    'nba_no_wgs':    "CAUTION NBA call only, no WGS data available",
    'nba_likely_fp': "CAUTION Likely false positive, not validated with CES or WGS",
}

# NBA-only concordance bands: code -> inclusive lower bound, as a fraction.
# 0% and missing are handled separately (nba_likely_fp / nba_no_wgs).
CONCORDANCE_TIERS = [
    ('nba_high',     0.80),   # >= 80%
    ('nba_medium',   0.50),   # 50-79%
    ('nba_low',      0.20),   # 20-49%
    ('nba_very_low', 0.00),   # >0 and <20%
]

# A CNV is an NBA-only call that this pipeline never validates against WGS, so
# it lands in the same bucket as an NBA SNV with no WGS data available.
CNV_COMMENT = VARIANT_COMMENTS['nba_no_wgs']


def assign_variant_comment(
    df: pd.DataFrame,
    concordance=None,
    data_type_col: str = 'Data_type',
    validated_col: str = 'validated_by_ces_or_wgs',
    concordance_col: str = 'wgs_carrier_concordance',
    variant_col: str = 'Variant_Name',
) -> pd.Series:
    """Classify each carrier row into a confidence comment.

    Precedence, highest first:
      1. Called by WGS (with or without CES)  -> wgs_only / nba_wgs_valid
      2. Called by CES only                   -> ces_only
      3. Called by NBA and CES, no WGS        -> nba_ces_valid
      4. NBA only, validated flag is FALSE    -> nba_likely_fp
      5. NBA only, concordance == 0%          -> nba_likely_fp
      6. NBA only, concordance missing        -> nba_no_wgs
      7. NBA only, concordance banded         -> nba_high / medium / low / very_low

    WGS outranks CES throughout: where a row was called by CES and WGS, or by
    all three modalities, the WGS verdict stands because it remains the
    highest-confidence call.

    Rules 4 and 5 outrank the bands deliberately: individual-level evidence
    against a call is stronger than the variant-level concordance rate.

    Rows called only by IMPUTED match none of the rules and are left blank,
    since the bands are defined against WGS concordance.

    Args:
        df: Report rows, using the renamed (output) column names.
        concordance: Optional GP2-wide NBA-WGS concordance per variant, as a dict
            or Series keyed by `variant_col`. Values may be fractions (0-1) or
            percentages (0-100); the scale is detected. When None, `concordance_col`
            is used, which is computed from THIS RUN's samples only - for a cohort
            subset that is not a GP2-wide rate.

    Returns:
        Series of comment text, NA where no rule applies.
    """
    def _bools(series):
        # Plain numpy bools: a nullable NA inside a mask condition counts as True
        return series.fillna(False).to_numpy(dtype=bool)

    # Accept either the report label (CES) or the internal name (EXOMES)
    dt = (df[data_type_col].astype('string').str.upper()
          .str.replace('EXOMES', 'CES', regex=False))
    has_nba = _bools(dt.str.contains('NBA', na=False))
    has_wgs = _bools(dt.str.contains('WGS', na=False))
    has_ces = _bools(dt.str.contains('CES', na=False))
    nba_only = has_nba & ~has_wgs

    # The validated flag is True / False / NA, and may arrive as bool or as text
    validated_false = _bools(
        df[validated_col].astype('string').str.strip().str.lower().isin(['false'])
    )

    if concordance is not None:
        conc = concordance if isinstance(concordance, pd.Series) else pd.Series(dict(concordance))
        c = pd.to_numeric(df[variant_col].map(conc), errors='coerce')
    else:
        c = pd.to_numeric(df[concordance_col], errors='coerce')
    if c.notna().any() and c.max() > 1.0:      # percentages -> fractions
        c = c / 100.0

    conc_known = _bools(c.notna())
    conc_val = c.fillna(-1.0).to_numpy(dtype=float)

    code = pd.Series(np.nan, index=df.index, dtype='object')

    # Bands first (the highest band wins via the isna guard), then the overrides
    for tier_code, lower in CONCORDANCE_TIERS:
        in_band = nba_only & conc_known & (conc_val > 0.0) & (conc_val >= lower)
        code = code.mask(in_band & _bools(code.isna()), tier_code)
    code = code.mask(nba_only & ~conc_known, 'nba_no_wgs')
    code = code.mask(nba_only & conc_known & (conc_val == 0.0), 'nba_likely_fp')
    code = code.mask(nba_only & validated_false, 'nba_likely_fp')
    # CES outranks the NBA bands, and WGS outranks CES
    code = code.mask(has_nba & has_ces & ~has_wgs, 'nba_ces_valid')
    code = code.mask(has_ces & ~has_nba & ~has_wgs, 'ces_only')
    code = code.mask(has_nba & has_wgs, 'nba_wgs_valid')
    code = code.mask(has_wgs & ~has_nba, 'wgs_only')

    return code.map(VARIANT_COMMENTS)


CNV_ALWAYS_HET_TYPES = ('duplication', 'multiplication')


def format_cnv_variant(gene: str, cnv_type: str, exons: List[str]) -> Tuple[str, str]:
    """Build (Variant_Name, AA_change) for one CNV call.

    Every affected exon is listed, so a call spanning exons 2, 3 and 4 becomes
    ``PRKN_exon2_3_4_deletion`` / ``exons 2, 3, 4 deletion``. A whole-gene
    multiplication and an exonic call with no exon list get generic names.
    """
    if cnv_type == 'multiplication':
        return f"{gene}_gene_multiplication", 'entire gene multiplication'
    if exons:
        label = 'exon' if len(exons) == 1 else 'exons'
        return (f"{gene}_exon{'_'.join(exons)}_{cnv_type}",
                f"{label} {', '.join(exons)} {cnv_type}")
    return f"{gene}_exonic_{cnv_type}", f"exonic {cnv_type}"


class LocusReportGenerator:
    """Generates per-locus clinical phenotype reports from extraction results."""

    def __init__(self, settings: Settings, probe_selection_path: Optional[str] = None):
        """Initialize with configuration settings.

        Args:
            settings: Application configuration settings
            probe_selection_path: Optional path to probe selection JSON file
        """
        self.settings = settings
        self.logger = logging.getLogger(__name__)

        # Load reference data
        self.master_key = self._load_master_key()
        # Sample IDs the master key knows about. Used by the variant report to
        # drop carriers that have no clinical metadata at all (see
        # _filter_to_master_key). Empty when the key has no GP2ID column, which
        # disables the filter rather than dropping everything.
        self._master_key_ids = (
            set(self.master_key['GP2ID'].dropna().astype(str))
            if 'GP2ID' in self.master_key.columns else set()
        )
        self.extended_clinical = self._load_extended_clinical()
        self.snp_list = self._load_snp_list()

        # Load probe selection if provided
        self.probe_selector = ProbeSelectionLoader(probe_selection_path)
        if self.probe_selector.has_probe_selection():
            stats = self.probe_selector.get_statistics()
            self.logger.debug(
                f"Probe selection enabled: {stats['mutations_with_selection']} mutations, "
                f"{stats['probes_excluded']} inferior probes will be filtered"
            )
        else:
            self.logger.debug("Probe selection disabled or not available")

    def _load_master_key(self) -> pd.DataFrame:
        """Load master key file with ancestry labels."""
        if self.settings.master_key_path:
            key_path = Path(self.settings.master_key_path)
        else:
            key_path = Path(self.settings.release_path) / "clinical_data" / f"master_key_release{self.settings.release}_final_vwb.csv"
        self.logger.debug(f"Loading master key from: {key_path}")

        sep = '\t' if str(key_path).endswith('.txt') else ','
        df = pd.read_csv(key_path, sep=sep)
        self.logger.debug(f"Loaded {len(df):,} samples from master key")

        # Select relevant columns (including age data for disease duration calculation)
        cols_to_keep = [c for c in ['GP2ID', 'study', 'nba_label', 'nba', 'wgs', 'extended_clinical_data'] if c in df.columns]

        # Add wgs_label for WGS ancestry assignment
        if 'wgs_label' in df.columns:
            cols_to_keep.append('wgs_label')

        # Add clinical_exome flag for EXOMES ancestry assignment
        if 'clinical_exome' in df.columns:
            cols_to_keep.append('clinical_exome')

        # Add age columns if available (for disease duration calculation)
        if 'age_at_sample_collection' in df.columns:
            cols_to_keep.append('age_at_sample_collection')
        if 'age_of_onset' in df.columns:
            cols_to_keep.append('age_of_onset')

        df = df[cols_to_keep].copy()
        return df

    def _load_cnv_carriers(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load exonic CNV calls and shape them as variant-report carrier rows.

        Reads every CSV under ``settings.cnv_path`` (a directory or single file).
        Only exonic calls are reported; non-exonic calls are dropped. Each call
        becomes a carrier row whose ``snp_list_id`` is the generated Variant_Name,
        so CNVs flow through the normal report machinery: they get an ancestry
        from the master key, they are deduplicated per (sample, variant), and a
        heterozygous PRKN CNV counts toward compound heterozygosity alongside
        PRKN SNVs.

        Returns:
            (carriers, metadata) — carriers has one row per sample-CNV; metadata
            has one row per distinct Variant_Name, ready to concat onto the SNP
            list used for the report's metadata merge. Both empty when no CNV
            path is configured.
        """
        empty = (pd.DataFrame(), pd.DataFrame())
        cnv_path = getattr(self.settings, 'cnv_path', None)
        if not cnv_path:
            return empty

        root = Path(cnv_path)
        if not root.exists():
            self.logger.warning(f"CNV path not found, skipping CNVs: {root}")
            return empty
        files = sorted(root.glob('*.csv')) if root.is_dir() else [root]
        if not files:
            self.logger.warning(f"No CSV files under CNV path: {root}")
            return empty

        frames = []
        for path in files:
            df = pd.read_csv(path, dtype=str)
            missing = {'GP2ID', 'Interval', 'Type', 'Exonic'} - set(df.columns)
            if missing:
                self.logger.warning(
                    f"Skipping CNV file {path.name}: missing columns {sorted(missing)}"
                )
                continue

            total = len(df)
            df = df[df['Exonic'].str.strip().str.upper() == 'TRUE'].copy()
            self.logger.debug(
                f"{path.name}: {len(df):,} exonic of {total:,} CNV calls"
            )
            if df.empty:
                continue
            frames.append(df)

        if not frames:
            return empty

        cnv = pd.concat(frames, ignore_index=True)
        cnv['Type'] = cnv['Type'].str.strip().str.lower()

        unknown = set(cnv['Type']) - set(CNV_TYPE_SPECS)
        if unknown:
            self.logger.warning(f"Dropping CNV calls of unknown type: {sorted(unknown)}")
            cnv = cnv[cnv['Type'].isin(CNV_TYPE_SPECS)]
        if cnv.empty:
            return empty

        def _exons(value) -> List[str]:
            if pd.isna(value) or not str(value).strip():
                return []
            parts = [p.strip() for p in str(value).split(';') if p.strip()]
            # Numeric sort so "10" follows "9" rather than "1"
            return sorted(parts, key=lambda p: (not p.isdigit(), int(p) if p.isdigit() else p))

        exons_col = cnv['Exons'] if 'Exons' in cnv.columns else pd.Series([None] * len(cnv))
        names, aa_changes = [], []
        for gene, cnv_type, raw_exons in zip(cnv['Interval'], cnv['Type'], exons_col):
            name, aa = format_cnv_variant(gene, cnv_type, _exons(raw_exons))
            names.append(name)
            aa_changes.append(aa)

        # Zygosity: deletions use the Homozygous flag; duplications and
        # multiplications are always reported heterozygous.
        if 'Homozygous' in cnv.columns:
            is_hom = cnv['Homozygous'].fillna('').str.strip().str.upper() == 'TRUE'
        else:
            is_hom = pd.Series(False, index=cnv.index)
        is_hom = is_hom & ~cnv['Type'].isin(CNV_ALWAYS_HET_TYPES)

        carriers = pd.DataFrame({
            'GP2ID': cnv['GP2ID'].str.strip(),
            'snp_list_id': names,
            'gene': cnv['Interval'].values,
            # Drives Zygosity downstream via the same dosage thresholds as SNVs
            'genotype': np.where(is_hom, 2.0, 1.0),
            # Blank NBA_probe_name: a CNV has no probe
            'variant_id': '',
            '_source': 'NBA',
            '_is_cnv': True,
        })
        if 'study' in cnv.columns:
            carriers['study'] = cnv['study'].values

        # Ancestry from the master key, exactly as NBA SNV rows get it
        key_cols = [c for c in ['GP2ID', 'nba_label', 'wgs_label'] if c in self.master_key.columns]
        carriers = carriers.merge(self.master_key[key_cols], on='GP2ID', how='left')
        carriers = self._assign_ancestry_by_datatype(carriers, 'NBA')

        metadata = pd.DataFrame({
            'snp_list_id': names,
            'gene': cnv['Interval'].values,
            'aa_change': aa_changes,
            'hg38': 'NA',
            'rsid': '',
            'moi': [CNV_TYPE_SPECS[t]['moi'] for t in cnv['Type']],
            'variant_interpretation': [CNV_TYPE_SPECS[t]['interp'] for t in cnv['Type']],
            'pathogenicity': CNV_PATHOGENICITY,
            'pathogenicity_source': CNV_PATHOGENICITY_SOURCE,
        }).drop_duplicates(subset=['snp_list_id']).reset_index(drop=True)

        self.logger.debug(
            f"Prepared {len(carriers):,} exonic CNV carrier rows "
            f"({len(metadata):,} distinct CNV variants) from {len(files)} file(s)"
        )
        return carriers, metadata

    def _load_extended_clinical(self) -> pd.DataFrame:
        """Load extended clinical data file."""
        import glob

        clinical_dir = Path(self.settings.release_path) / "clinical_data"

        # Use glob to find extended clinical file (handles varying naming patterns across releases)
        # Patterns: r8_extended_clinical_data_vwb_2024-09-11.csv, r10_extended_clinical_data_vwb.csv, r11_extended_clinical_data.csv
        # Exclude data dictionary files (*_dictionary.csv)
        pattern = str(clinical_dir / f"r{self.settings.release}_extended_clinical_data*.csv")
        matches = glob.glob(pattern)

        # Filter out dictionary files
        matches = [m for m in matches if 'dictionary' not in m.lower()]

        if not matches:
            self.logger.warning(f"No extended clinical file found matching pattern: {pattern} — clinical metrics (MoCA, H&Y, DAT scan) will be absent from locus reports")
            return pd.DataFrame(columns=['GP2ID'])

        clin_path = Path(matches[0])  # Use first match
        self.logger.debug(f"Loading extended clinical from: {clin_path}")

        df = pd.read_csv(clin_path, low_memory=False)
        self.logger.debug(f"Loaded {len(df):,} clinical records")

        # Filter to baseline visits only (visit_month == 0)
        baseline_df = df[df['visit_month'] == 0].copy()
        self.logger.debug(f"Filtered to {len(baseline_df):,} baseline visits")

        # Select relevant columns (age data comes from master key, not here)
        clinical_cols = [
            'GP2ID',
            'Phenotype',
            'visit_month',
            'moca_total_score',
            'hoehn_and_yahr_stage',
            'dat_sbr_caudate_mean'
        ]

        # Only keep columns that exist
        available_cols = [col for col in clinical_cols if col in baseline_df.columns]
        baseline_df = baseline_df[available_cols].copy()

        return baseline_df

    def _load_snp_list(self) -> pd.DataFrame:
        """Load SNP list with locus annotations and variant metadata."""
        snp_path = Path(self.settings.snp_list_path)
        self.logger.debug(f"Loading SNP list from: {snp_path}")

        df = pd.read_csv(snp_path)
        self.logger.debug(f"Loaded {len(df):,} variants from SNP list")

        # Select relevant columns — include extra metadata for variant report
        base_cols = ['variant_name', 'gene', 'hg38']
        extra_cols = ['aa_change', 'snp_name_alt', 'moi', 'rsid', 'pathogenicity', 'pathogenicity_source', 'variant_interpretation']
        keep_cols = base_cols + [c for c in extra_cols if c in df.columns]
        df = df[keep_cols].copy()
        df = df.rename(columns={'variant_name': 'snp_list_id'})

        return df

    def _filter_to_selected_probes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter DataFrame to include only selected probes for multi-probe mutations.

        For mutations with multiple probes, keeps only the recommended variant.
        For mutations with single probe, keeps that probe (default selected).
        For multi-probe mutations not in probe selection (no WGS comparison), keeps all probes.

        Args:
            df: Genotype DataFrame with variant_id and snp_list_id columns

        Returns:
            Filtered DataFrame with only selected probes
        """
        if df.empty:
            return df

        initial_count = len(df)
        self.logger.debug(f"Applying probe selection filter: {initial_count} variants before filtering")

        # Group by snp_list_id to identify single vs multiple probe mutations
        snp_counts = df.groupby('snp_list_id').size()

        # Track mutations without probe selection
        mutations_without_selection = set()

        # Build filter mask
        keep_mask = pd.Series([False] * len(df), index=df.index)

        for idx, row in df.iterrows():
            snp_list_id = row['snp_list_id']
            variant_id = row['variant_id']
            probe_count = snp_counts.get(snp_list_id, 1)

            # Single probe mutation: keep (default selected)
            if probe_count == 1:
                keep_mask[idx] = True
            else:
                # Multiple probes: check if this is the recommended one
                recommended = self.probe_selector.get_recommended_variant(snp_list_id)
                if recommended:
                    # We have a recommendation, only keep the selected probe
                    if recommended == variant_id:
                        keep_mask[idx] = True
                else:
                    # No recommendation (mutation not in WGS for comparison)
                    # Keep all probes for this mutation (can't determine which is better)
                    keep_mask[idx] = True
                    mutations_without_selection.add(snp_list_id)

        # Apply filter
        filtered_df = df[keep_mask].copy()
        final_count = len(filtered_df)
        removed_count = initial_count - final_count

        # Log summary
        if mutations_without_selection:
            self.logger.debug(
                f"Note: {len(mutations_without_selection)} multi-probe mutations not in probe selection "
                f"(no WGS comparison available), kept all probes for these mutations"
            )

        self.logger.debug(
            f"Probe selection filtering complete: {final_count} variants kept, "
            f"{removed_count} inferior probes removed"
        )

        return filtered_df

    def generate_reports(
        self,
        parquet_files: Dict[str, str],
        output_dir: str,
        job_name: str,
        data_types: Optional[List[str]] = None
    ) -> Dict[str, str]:
        """Generate independent locus reports for each data type.

        Args:
            parquet_files: Dict mapping data type to parquet file path
            output_dir: Output directory for report files
            job_name: Job name for output file naming
            data_types: List of data types to generate reports for (e.g., ["WGS", "NBA", "IMPUTED"])
                       If None, generates for all available data types

        Returns:
            Dictionary mapping output file types to file paths
        """
        if data_types is None:
            # Generate for all available data types
            data_types = list(parquet_files.keys())

        output_files = {}

        for data_type in data_types:
            # Check if data type is available
            if data_type not in parquet_files:
                self.logger.warning(f"Skipping {data_type} - data not available")
                continue

            self.logger.debug(f"\n=== Generating {data_type} Locus Reports ===")

            # Generate report for this data type
            collection = self._generate_datatype_report(
                data_path=parquet_files[data_type],
                data_type=data_type,
                job_name=job_name
            )

            # Save outputs
            json_path = Path(output_dir) / f"{job_name}_locus_reports_{data_type}.json"
            csv_path = Path(output_dir) / f"{job_name}_locus_reports_{data_type}.csv"

            # Save JSON
            with open(json_path, 'w') as f:
                f.write(collection.model_dump_json(indent=2))
            output_files[f"locus_reports_{data_type}_json"] = str(json_path)
            self.logger.debug(f"Saved JSON report: {json_path}")

            # Save CSV (flattened table)
            csv_df = self._flatten_to_csv(collection)
            csv_df.to_csv(csv_path, index=False)
            output_files[f"locus_reports_{data_type}_csv"] = str(csv_path)
            self.logger.debug(f"Saved CSV report: {csv_path}")

            # Log summary
            self.logger.debug(f"Generated reports for {len(collection.locus_reports)} loci")
            self.logger.debug(f"Total carriers identified: {collection.summary.total_carriers_identified:,}")
            self.logger.debug(f"Total variants: {collection.summary.total_variants:,}")

        return output_files

    def generate_variant_report(
        self,
        parquet_files: Dict[str, str],
        output_dir: str,
        job_name: str,
    ) -> Dict[str, str]:
        """Generate per-sample variant report in clinician-friendly format.

        Produces one row per carrier per variant with columns matching the
        standard variant report template.  All available data types (NBA, WGS,
        clinical exomes and IMPUTED) are merged into a single table; a
        ``validated_by_ces_or_wgs`` flag marks NBA calls that CES or WGS
        confirmed for the same sample. Clinical exomes are labelled ``CES``
        throughout the report.

        Args:
            parquet_files: Dict mapping data type string to parquet file path.
            output_dir: Directory where the CSV will be saved.
            job_name: Job name used for output file naming.

        Returns:
            Dict with key ``"variant_report"`` mapping to the saved CSV path,
            or empty dict if no carrier data was found.
        """
        # Preference order. When the same sample carries the same variant in
        # several data types, the first source listed here supplies the row's
        # values (probe name, zygosity, ancestry); the rest are recorded in
        # ``Data_type``. NBA leads so the NBA probe name is retained, then the
        # remaining candidate sources. WGS is last because it acts as the
        # validator: anchoring the row on the candidate source is what makes
        # validated_by_ces_or_wgs and wgs_carrier_concordance meaningful. WGS supplies
        # the row only when it is the sole source that called the carrier.
        REPORT_TYPES = ('NBA', 'EXOMES', 'IMPUTED', 'WGS')
        source_rank = {t: i for i, t in enumerate(REPORT_TYPES)}
        source_bit = {t: 1 << i for i, t in enumerate(REPORT_TYPES)}

        # --- Build per-data-type carrier DataFrames ---
        dfs_by_type: Dict[str, pd.DataFrame] = {}
        wgs_sample_ids: set = set()
        ces_sample_ids: set = set()
        metadata_cols = ['chromosome', 'variant_id', '(C)M', 'position',
                         'counted_allele', 'alt_allele', 'harmonization_action', 'snp_list_id',
                         'pgen_a1', 'pgen_a2', 'data_type', 'source_file', 'ancestry',
                         'maf_corrected', 'original_alt_af']
        for data_type in REPORT_TYPES:
            if data_type not in parquet_files:
                continue
            path = parquet_files[data_type]
            if not Path(path).exists():
                self.logger.warning(f"Parquet not found for {data_type}: {path}")
                continue

            self.logger.debug(f"Loading {data_type} parquet for variant report")
            df = pd.read_parquet(path)
            if df.empty:
                continue

            # Capture all WGS sample IDs before filtering to carriers.
            # Restricted to master-key samples so the validated_by_ces_or_wgs and
            # wgs_carrier_concordance denominators describe the same cohort as
            # the rows the report keeps.
            if data_type in ('WGS', 'EXOMES'):
                cohort = set(c for c in df.columns if c not in metadata_cols)
                if self._master_key_ids:
                    cohort &= self._master_key_ids
                if data_type == 'WGS':
                    wgs_sample_ids = cohort
                else:
                    ces_sample_ids = cohort

            # Apply best-probe filter for NBA
            if data_type == 'NBA' and self.probe_selector.has_probe_selection():
                df = self._filter_to_selected_probes(df)

            # Melt to long format, filter to carriers, join ancestry
            carrier_df = self._join_clinical_data(df, data_type)

            # Drop carriers with no master key entry. Done here, before the
            # cross-data-type merge, so every derived column is computed from
            # the retained samples only.
            carrier_df = self._filter_to_master_key(carrier_df, data_type)

            # IMPUTED may carry dosages rather than hard calls; apply the same
            # het threshold the locus reports use so near-zero dosages are not
            # reported as carriers. No-op for discrete 0/1/2 genotypes.
            if data_type == 'IMPUTED' and not carrier_df.empty:
                carrier_df = carrier_df[
                    carrier_df['genotype'] >= self.settings.dosage_het_min
                ].copy()

            if carrier_df.empty:
                continue

            carrier_df['_source'] = data_type
            dfs_by_type[data_type] = carrier_df

        # --- Fold in CNV calls, if configured ---
        # Injected before the merge so CNVs share the report's ancestry join,
        # per-(sample, variant) dedup and compound-heterozygosity logic.
        cnv_carriers, cnv_metadata = self._load_cnv_carriers()
        if not cnv_carriers.empty:
            cnv_carriers = self._filter_to_master_key(cnv_carriers, 'CNV')

        if not dfs_by_type and cnv_carriers.empty:
            self.logger.warning("No carrier data available for variant report")
            return {}

        # --- Merge all data types into one table ---
        # Sort by preference rank: when deduplicating, the highest-ranked
        # source's row is kept as primary
        all_carriers = pd.concat(
            list(dfs_by_type.values()) + ([cnv_carriers] if not cnv_carriers.empty else []),
            ignore_index=True
        )
        if '_is_cnv' not in all_carriers.columns:
            all_carriers['_is_cnv'] = False
        all_carriers['_is_cnv'] = all_carriers['_is_cnv'].eq(True)
        all_carriers['_rank'] = all_carriers['_source'].map(source_rank)
        all_carriers = all_carriers.sort_values('_rank', kind='stable').reset_index(drop=True)

        # Which sources called each (sample, variant), as a bitmask. Zeroing
        # repeat rows for the same source (multi-probe NBA) turns the group sum
        # into a bit-OR — a vectorized stand-in for a per-group set union. There
        # is one group per carrier record, so a Python-level groupby here costs
        # minutes at release scale where this costs under a second.
        all_carriers['_bit'] = all_carriers['_source'].map(source_bit)
        repeat_source = all_carriers.duplicated(
            subset=['GP2ID', 'snp_list_id', '_source']
        )
        all_carriers.loc[repeat_source, '_bit'] = 0
        source_mask = all_carriers.groupby(['GP2ID', 'snp_list_id'])['_bit'].transform('sum')

        # Data_type lists every source that called this carrier, in preference
        # order — so the first entry is always the row's primary source
        mask_labels = {
            m: ', '.join(report_type_label(t) for t in REPORT_TYPES if m & source_bit[t])
            for m in range(1, 1 << len(REPORT_TYPES))
        }
        all_carriers['Data_type'] = source_mask.map(mask_labels)

        # validated_by_ces_or_wgs: was the NBA call confirmed by CES or WGS?
        #   True  - CES or WGS also called this sample a carrier
        #   False - the sample has CES or WGS data, but neither called it
        #   None  - not an NBA call, or no second modality to check against
        # Only NBA rows are judged: a CES-only or WGS-only row has nothing to
        # validate, which is the "only one data type available" case.
        validator_bits = source_bit['WGS'] | source_bit['EXOMES']
        is_nba_row = (source_mask & source_bit['NBA']) != 0
        has_validator_data = all_carriers['GP2ID'].isin(wgs_sample_ids | ces_sample_ids)

        all_carriers['validated_by_ces_or_wgs'] = None
        all_carriers.loc[is_nba_row & has_validator_data, 'validated_by_ces_or_wgs'] = False
        all_carriers.loc[
            is_nba_row & ((source_mask & validator_bits) != 0), 'validated_by_ces_or_wgs'
        ] = True

        # One row per (GP2ID, snp_list_id); keep the highest-ranked source
        report = all_carriers.drop_duplicates(
            subset=['GP2ID', 'snp_list_id'], keep='first'
        ).copy()

        # --- Add SNP list metadata ---
        meta_cols = ['snp_list_id', 'hg38', 'aa_change', 'moi', 'rsid',
                     'pathogenicity', 'pathogenicity_source', 'variant_interpretation']
        available = [c for c in meta_cols if c in self.snp_list.columns]
        variant_meta = self.snp_list[available]
        if not cnv_metadata.empty:
            # CNV variant names are not in the SNP list, so append their metadata
            variant_meta = pd.concat(
                [variant_meta, cnv_metadata[[c for c in available if c in cnv_metadata.columns]]],
                ignore_index=True
            )
        report = report.merge(variant_meta, on='snp_list_id', how='left')

        # --- Derived columns ---
        # NBA probe name: the PGEN variant_id for NBA-sourced rows
        report['NBA_probe_name'] = report['variant_id'].where(
            report['_source'] == 'NBA', ''
        )

        # Zygosity (supports both discrete and dosage genotypes)
        genotype = pd.to_numeric(report['genotype'], errors='coerce')
        report['Zygosity'] = np.where(
            genotype.isna(), '',
            np.where(genotype >= self.settings.dosage_hom_min, 'hom', 'het')
        )

        # Biallelic: hom in a recessive gene, or ≥2 het variants in the same
        # recessive gene per sample. Left blank (NA) where biallelic status is not
        # a meaningful question - a purely dominant or risk MOI (AD, XLD, risk).
        # A recessive component means AR or XLR, including compound values such as
        # "AD, AR" and "risk, (AR)"; those keep an explicit True/False.
        report['potential_biallelic'] = pd.array([pd.NA] * len(report), dtype='boolean')
        if 'moi' in report.columns:
            recessive_mask = report['moi'].str.upper().str.contains(
                r'\b(?:AR|XLR)\b', na=False, regex=True
            )
            report.loc[recessive_mask, 'potential_biallelic'] = False

            hom_mask = report['Zygosity'] == 'hom'
            het_mask = report['Zygosity'] == 'het'
            # Homozygous recessive variants are biallelic by definition
            report.loc[report.index[recessive_mask & hom_mask], 'potential_biallelic'] = True
            # Compound het: ≥2 het variants in same recessive gene per sample
            rec_het_idx = report.index[recessive_mask & het_mask]
            if len(rec_het_idx) > 0:
                counts = report.loc[rec_het_idx].groupby(
                    ['GP2ID', 'gene']
                )['snp_list_id'].transform('count')
                report.loc[rec_het_idx, 'potential_biallelic'] = counts >= 2

        # --- Per-variant WGS carrier concordance ---
        # For each non-WGS source and snp_list_id: fraction of that source's
        # carriers (restricted to samples that have WGS data) confirmed by WGS.
        # Each row gets the rate for its own primary source; WGS-primary rows
        # get None since WGS is the reference, not a candidate for validation.
        report['wgs_carrier_concordance'] = None
        if wgs_sample_ids and 'WGS' in dfs_by_type and 'snp_list_id' in report.columns:
            wgs_carriers = dfs_by_type['WGS'].groupby('snp_list_id')['GP2ID'].apply(set)

            def _concordance(grp):
                source_set = set(grp['GP2ID'])
                if not source_set:
                    return float('nan')
                wgs_set = wgs_carriers.get(grp.name, set())
                return len(source_set & wgs_set) / len(source_set)

            # EXOMES/CES is excluded: this column reports concordance between
            # a candidate call and WGS, and the report describes it as the
            # NBA-vs-WGS rate, so CES-primary rows are left blank.
            concordance_by_source: Dict[str, pd.Series] = {}
            for source in REPORT_TYPES:
                if source in ('WGS', 'EXOMES') or source not in dfs_by_type:
                    continue
                source_rows = all_carriers[
                    (all_carriers['_source'] == source)
                    & all_carriers['GP2ID'].isin(wgs_sample_ids)
                ]
                if source_rows.empty:
                    continue
                concordance_by_source[source] = source_rows.groupby('snp_list_id').apply(
                    _concordance, include_groups=False
                )

            if concordance_by_source:
                report['wgs_carrier_concordance'] = [
                    concordance_by_source.get(src, pd.Series(dtype=float)).get(snp)
                    for src, snp in zip(report['_source'], report['snp_list_id'])
                ]

        # CNVs come from NBA intensity data and have no WGS equivalent to
        # validate against, so both WGS columns stay blank (per the templates)
        # rather than reporting a misleading False / 0.0.
        is_cnv = report['_is_cnv'] if '_is_cnv' in report.columns else pd.Series(False, index=report.index)
        is_cnv = is_cnv.eq(True)
        if is_cnv.any():
            report.loc[is_cnv, 'validated_by_ces_or_wgs'] = None
            report.loc[is_cnv, 'wgs_carrier_concordance'] = None

        # Capture per-source row counts before _source is dropped
        primary_source_counts = {
            src: int((report['_source'] == src).sum())
            for src in REPORT_TYPES if src in dfs_by_type
        }

        # --- Rename and select final columns ---
        report = report.rename(columns={
            'ancestry': 'Ancestry',
            'gene': 'Gene',
            'hg38': 'Variant_ID',
            'snp_list_id': 'Variant_Name',
            'aa_change': 'AA_change',
            'rsid': 'rsID',
            'moi': 'MOI',
            'pathogenicity': 'Pathogenicity',
            'pathogenicity_source': 'Pathogenicity_source',
            'variant_interpretation': 'Variant_interpretation',
        })

        # --- Confidence comment ---
        # Derived from Data_type / validated_by_ces_or_wgs / wgs_carrier_concordance, so
        # it must run after the rename. CNV rows are pinned explicitly: they are
        # NBA-only calls this pipeline never validates against WGS, which is the
        # same bucket the classifier assigns them, but stating it keeps the intent
        # clear if the bands ever change.
        report['comment'] = assign_variant_comment(report)
        if is_cnv.any():
            report.loc[is_cnv, 'comment'] = CNV_COMMENT
        report['comment'] = report['comment'].fillna('')

        n_uncommented = int((report['comment'] == '').sum())
        if n_uncommented:
            self.logger.warning(
                f"{n_uncommented:,} report rows have no confidence comment "
                f"(called only by IMPUTED, which the comment bands do not cover)"
            )

        output_cols = [
            'study', 'GP2ID', 'Ancestry', 'Gene', 'Variant_ID', 'Variant_Name', 'AA_change', 'rsID',
            'NBA_probe_name', 'Zygosity', 'MOI', 'Data_type', 'Pathogenicity',
            'Pathogenicity_source', 'Variant_interpretation',
            'potential_biallelic', 'validated_by_ces_or_wgs', 'wgs_carrier_concordance', 'comment',
        ]
        report = report[[c for c in output_cols if c in report.columns]]

        # Sort by Ancestry, Gene, GP2ID for readability
        sort_cols = [c for c in ['Ancestry', 'Gene', 'GP2ID'] if c in report.columns]
        if sort_cols:
            report = report.sort_values(sort_cols).reset_index(drop=True)

        # --- Save ---
        out_path = Path(output_dir) / f"{job_name}_variant_report.csv"
        report.to_csv(out_path, index=False)

        n_validated = (
            int(report['validated_by_ces_or_wgs'].eq(True).sum())
            if 'validated_by_ces_or_wgs' in report.columns else 0
        )
        n_biallelic = int(report['potential_biallelic'].eq(True).sum()) if 'potential_biallelic' in report.columns else 0
        by_source = ', '.join(
            f"{src}={count:,}" for src, count in primary_source_counts.items()
        )
        self.logger.debug(
            f"Saved variant report: {out_path} "
            f"({len(report):,} carrier records, "
            f"{n_validated:,} CES/WGS-validated, "
            f"{n_biallelic:,} potential biallelic; "
            f"{int(is_cnv.sum()):,} CNV; "
            f"primary source {by_source})"
        )

        return {'variant_report': str(out_path)}

    def _generate_datatype_report(
        self,
        data_path: str,
        data_type: str,
        job_name: str
    ) -> LocusReportCollection:
        """Generate locus report for a single data type (no merging).

        Args:
            data_path: Path to data type parquet
            data_type: Data type name (WGS, NBA, or IMPUTED)
            job_name: Job identifier

        Returns:
            LocusReportCollection with all locus reports for this data type
        """
        # Load genotype data
        self.logger.debug(f"Loading {data_type} data from: {data_path}")
        df = pd.read_parquet(data_path)

        # Apply probe selection filtering (NBA only)
        if data_type == "NBA" and self.probe_selector.has_probe_selection():
            df = self._filter_to_selected_probes(df)

        # Calculate variant-level carrier counts
        variant_details_by_variant = self._calculate_variant_carrier_counts(df)

        # Join with clinical data (melts to long format)
        clinical_df = self._join_clinical_data(df, data_type=data_type)

        # Group by locus and generate reports
        locus_reports = self._calculate_locus_metrics_with_variants(clinical_df, variant_details_by_variant)

        # Calculate summary statistics
        summary = self._calculate_summary_with_totals(locus_reports, clinical_df, df)

        # Create collection
        collection = LocusReportCollection(
            job_id=job_name,
            analysis_timestamp=datetime.now(),
            data_type=data_type,
            summary=summary,
            locus_reports=locus_reports,
            clinical_data_sources={
                "master_key": str(self.settings.master_key_path or Path(self.settings.release_path) / "clinical_data" / f"master_key_release{self.settings.release}_final_vwb.csv"),
                "extended_clinical": str(Path(self.settings.release_path) / "clinical_data" / f"r{self.settings.release}_extended_clinical_data_vwb.csv")
            }
        )

        return collection

    def _generate_comparison_report(
        self,
        ref_path: str,
        compare_path: str,
        ref_type: str,
        compare_type: str,
        job_name: str
    ) -> LocusReportCollection:
        """Generate locus report for one data type comparison.

        Args:
            ref_path: Path to reference data parquet (e.g., WGS)
            compare_path: Path to comparison data parquet (e.g., NBA or IMPUTED)
            ref_type: Reference data type name
            compare_type: Comparison data type name
            job_name: Job identifier

        Returns:
            LocusReportCollection with all locus reports
        """
        # Load genotype data
        self.logger.debug(f"Loading {ref_type} data from: {ref_path}")
        ref_df = pd.read_parquet(ref_path)

        self.logger.debug(f"Loading {compare_type} data from: {compare_path}")
        compare_df = pd.read_parquet(compare_path)

        # Merge genotype datasets
        merged_genotypes = self._merge_genotype_data(ref_df, compare_df, ref_type, compare_type)

        # Join with clinical data (use ref_type for ancestry since this is a comparison against WGS)
        clinical_df = self._join_clinical_data(merged_genotypes, data_type=ref_type)

        # Group by locus and generate reports
        locus_reports = self._calculate_locus_metrics(clinical_df)

        # Calculate summary statistics
        summary = self._calculate_summary(locus_reports, clinical_df)

        # Create collection (using data_type field with combined name for backward compatibility)
        collection = LocusReportCollection(
            job_id=job_name,
            analysis_timestamp=datetime.now(),
            data_type=f"{ref_type}+{compare_type}",
            summary=summary,
            locus_reports=locus_reports,
            clinical_data_sources={
                "master_key": str(self.settings.master_key_path or Path(self.settings.release_path) / "clinical_data" / f"master_key_release{self.settings.release}_final_vwb.csv"),
                "extended_clinical": str(Path(self.settings.release_path) / "clinical_data" / f"r{self.settings.release}_extended_clinical_data_vwb.csv")
            }
        )

        return collection

    def _merge_genotype_data(
        self,
        ref_df: pd.DataFrame,
        compare_df: pd.DataFrame,
        ref_type: str,
        compare_type: str
    ) -> pd.DataFrame:
        """Merge reference and comparison genotype data."""
        self.logger.debug(f"Merging {ref_type} and {compare_type} genotype data")

        # Get metadata columns and sample columns
        metadata_cols = ['variant_id', 'snp_list_id', 'chromosome', 'position', 'ancestry', 'data_type']
        ref_metadata = ref_df[[col for col in metadata_cols if col in ref_df.columns]].copy()
        compare_metadata = compare_df[[col for col in metadata_cols if col in compare_df.columns]].copy()

        # Get sample columns (all columns except metadata)
        ref_sample_cols = [col for col in ref_df.columns if col not in metadata_cols]
        compare_sample_cols = [col for col in compare_df.columns if col not in metadata_cols]

        # Find common samples (intersection)
        common_samples = sorted(set(ref_sample_cols) & set(compare_sample_cols))
        self.logger.debug(f"Found {len(common_samples):,} common samples between {ref_type} and {compare_type}")

        # Combine metadata with common samples
        # Use reference (WGS) variant_id and snp_list_id as primary keys
        keep_cols = ['variant_id', 'snp_list_id'] + common_samples
        merged = ref_df[[col for col in keep_cols if col in ref_df.columns]].copy()

        return merged

    def _calculate_variant_carrier_counts(self, df: pd.DataFrame) -> Dict[str, 'VariantDetail']:
        """Calculate carrier counts for each variant.

        Args:
            df: Genotype dataframe with samples as columns

        Returns:
            Dict mapping variant_id -> VariantDetail with carrier counts
        """
        from app.models.locus_report import VariantDetail

        self.logger.debug("Calculating per-variant carrier counts")

        # Identify metadata vs sample columns
        metadata_cols = ['chromosome', 'variant_id', '(C)M', 'position',
                        'counted_allele', 'alt_allele', 'harmonization_action', 'snp_list_id',
                        'pgen_a1', 'pgen_a2', 'data_type', 'source_file', 'ancestry',
                        'maf_corrected', 'original_alt_af']
        sample_cols = [col for col in df.columns if col not in metadata_cols]

        variant_details = {}

        for _, row in df.iterrows():
            variant_id = row['variant_id']
            mutation_name = row.get('snp_list_id', '')

            # Parse variant ID to get genomic coordinates
            # Handle different formats: chr1:7965425:G:C or 1:8025485-G-C
            chromosome = str(row.get('chromosome', ''))
            position = int(row.get('position', 0))

            # Try to parse ref/alt from variant_id if not in columns
            ref_allele = row.get('pgen_a2', '')  # Reference allele
            alt_allele = row.get('pgen_a1', '')  # Alternate allele

            # If still empty, try parsing from variant_id
            if not ref_allele or not alt_allele:
                parts = str(variant_id).replace('-', ':').split(':')
                if len(parts) >= 4:
                    ref_allele = parts[2] if not ref_allele else ref_allele
                    alt_allele = parts[3] if not alt_allele else alt_allele

            # Get genotypes and convert to numeric
            genotypes = pd.to_numeric(row[sample_cols], errors='coerce')

            # Count carriers using configurable thresholds
            # For discrete genotypes (0,1,2): defaults work correctly
            # For imputed dosages (0.0-2.0): thresholds categorize appropriately
            het_min = self.settings.dosage_het_min
            het_max = self.settings.dosage_het_max
            hom_min = self.settings.dosage_hom_min

            het_count = ((genotypes >= het_min) & (genotypes < het_max)).sum()
            hom_count = (genotypes >= hom_min).sum()
            carrier_count = het_count + hom_count

            variant_details[variant_id] = VariantDetail(
                variant_id=variant_id,
                mutation_name=mutation_name if pd.notna(mutation_name) else "",
                chromosome=chromosome,
                position=position,
                ref_allele=str(ref_allele) if pd.notna(ref_allele) else "",
                alt_allele=str(alt_allele) if pd.notna(alt_allele) else "",
                carrier_count=int(carrier_count),
                heterozygous_count=int(het_count),
                homozygous_count=int(hom_count)
            )

        self.logger.debug(f"Calculated carrier counts for {len(variant_details)} variants")
        return variant_details

    def _join_clinical_data(self, genotype_df: pd.DataFrame, data_type: str = "NBA") -> pd.DataFrame:
        """Join genotype data with clinical data.

        Args:
            genotype_df: Genotype dataframe with samples as columns
            data_type: Data type for ancestry label selection:
                - "WGS": use wgs_label
                - "NBA", "IMPUTED": use nba_label
                - "EXOMES": use nba_label first, fall back to wgs_label, else "Unknown"

        Returns:
            DataFrame with carriers joined to clinical data
        """
        self.logger.debug(f"Joining genotype data with clinical data (data_type={data_type})")

        # Identify metadata vs sample columns
        metadata_cols = ['chromosome', 'variant_id', '(C)M', 'position',
                        'counted_allele', 'alt_allele', 'harmonization_action', 'snp_list_id',
                        'pgen_a1', 'pgen_a2', 'data_type', 'source_file', 'ancestry',
                        'maf_corrected', 'original_alt_af']

        # Select only ID vars and sample columns (exclude other metadata)
        id_vars = [col for col in ['variant_id', 'snp_list_id'] if col in genotype_df.columns]
        sample_cols = [col for col in genotype_df.columns if col not in metadata_cols]

        # Melt genotypes to long format with only sample columns
        genotype_long = genotype_df[id_vars + sample_cols].melt(
            id_vars=id_vars,
            var_name='GP2ID',
            value_name='genotype'
        )

        # Convert genotype to numeric (handle string values)
        genotype_long['genotype'] = pd.to_numeric(genotype_long['genotype'], errors='coerce')

        # Filter to carriers only (genotype > 0)
        carriers = genotype_long[genotype_long['genotype'] > 0].copy()
        self.logger.debug(f"Identified {len(carriers):,} carrier genotypes")

        # Join with SNP list to get gene
        carriers = carriers.merge(
            self.snp_list[['snp_list_id', 'gene']],
            on='snp_list_id',
            how='left'
        )

        # Join with master key to get ancestry and age data for disease duration
        # Include both ancestry labels for proper assignment based on data type
        master_key_cols = [c for c in ['GP2ID', 'study', 'nba_label', 'extended_clinical_data'] if c in self.master_key.columns]
        if 'wgs_label' in self.master_key.columns:
            master_key_cols.append('wgs_label')
        # Include age columns if available
        if 'age_at_sample_collection' in self.master_key.columns:
            master_key_cols.append('age_at_sample_collection')
        if 'age_of_onset' in self.master_key.columns:
            master_key_cols.append('age_of_onset')

        carriers = carriers.merge(
            self.master_key[master_key_cols],
            on='GP2ID',
            how='left'
        )

        # Assign ancestry based on data type
        carriers = self._assign_ancestry_by_datatype(carriers, data_type)

        # Join with extended clinical data
        carriers = carriers.merge(
            self.extended_clinical,
            on='GP2ID',
            how='left'
        )

        self.logger.debug(f"Joined clinical data for {len(carriers):,} carrier records")

        return carriers

    def _filter_to_master_key(self, carriers: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """Drop carrier rows whose GP2ID is absent from the master key.

        Genotype files can contain samples the master key does not cover — a
        cohort genotyped after the key was cut, or one carried over from an
        earlier release's fileset (e.g. BENHAMIDA samples in the R11 clinical
        exomes under an R13 key). A left join leaves those rows in the report
        with a blank study and no ancestry or clinical metadata, which reads as
        a data error rather than a real carrier call.

        The variant report calls this before merging data types, so the rows are
        gone prior to every derived column being computed: the Data_type source
        mask, validated_by_ces_or_wgs, the potential_biallelic compound-het counts
        the per-variant wgs_carrier_concordance denominators all describe only
        samples the master key knows.

        Locus reports deliberately do not use this: they aggregate by ancestry,
        where an unmatched sample is already excluded by its missing label.

        Args:
            carriers: Carrier rows with a ``GP2ID`` column.
            data_type: Source label, used only for logging.

        Returns:
            ``carriers`` restricted to master-key samples. Returned unchanged
            when no master-key IDs are available, so a malformed key cannot
            silently empty the report.
        """
        if carriers.empty or 'GP2ID' not in carriers.columns:
            return carriers

        if not self._master_key_ids:
            self.logger.warning(
                "Master key has no GP2ID column; keeping all "
                f"{data_type} carriers without clinical metadata"
            )
            return carriers

        known = carriers['GP2ID'].astype(str).isin(self._master_key_ids)
        n_dropped = int((~known).sum())
        if n_dropped:
            dropped_ids = sorted(set(carriers.loc[~known, 'GP2ID'].astype(str)))
            preview = ', '.join(dropped_ids[:5])
            if len(dropped_ids) > 5:
                preview += f", ... (+{len(dropped_ids) - 5} more)"
            self.logger.warning(
                f"{data_type}: excluded {n_dropped:,} carrier rows from "
                f"{len(dropped_ids):,} samples not found in the master key: {preview}"
            )

        return carriers[known].copy()

    def _assign_ancestry_by_datatype(self, df: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """Assign ancestry column based on data type.

        Args:
            df: DataFrame with nba_label and optionally wgs_label columns
            data_type: Data type determining which ancestry label to use

        Returns:
            DataFrame with 'ancestry' column assigned appropriately
        """
        if data_type == "WGS":
            # WGS data uses wgs_label
            if 'wgs_label' in df.columns:
                df['ancestry'] = df['wgs_label']
                missing_count = df['ancestry'].isna().sum()
                if missing_count > 0:
                    self.logger.warning(f"WGS: {missing_count} samples have no wgs_label")
            else:
                self.logger.warning("wgs_label not in master key, falling back to nba_label for WGS")
                df['ancestry'] = df['nba_label']

        elif data_type in ("NBA", "IMPUTED"):
            # NBA and IMPUTED data use nba_label
            df['ancestry'] = df['nba_label']
            missing_count = df['ancestry'].isna().sum()
            if missing_count > 0:
                self.logger.warning(f"{data_type}: {missing_count} samples have no nba_label")

        elif data_type == "EXOMES":
            # EXOMES: prefer nba_label, fall back to wgs_label, else "Unknown"
            if 'wgs_label' in df.columns:
                df['ancestry'] = df['nba_label'].fillna(df['wgs_label'])
            else:
                df['ancestry'] = df['nba_label']
            # Fill remaining NaN with "Unknown"
            unknown_count = df['ancestry'].isna().sum()
            if unknown_count > 0:
                df['ancestry'] = df['ancestry'].fillna('Unknown')
                self.logger.debug(f"EXOMES: {unknown_count} samples assigned 'Unknown' ancestry")

        else:
            # Default fallback to nba_label
            self.logger.warning(f"Unknown data_type '{data_type}', defaulting to nba_label")
            df['ancestry'] = df['nba_label']

        # Clean up temporary columns
        if 'nba_label' in df.columns:
            df = df.drop(columns=['nba_label'])
        if 'wgs_label' in df.columns:
            df = df.drop(columns=['wgs_label'])

        return df

    def _calculate_locus_metrics(self, clinical_df: pd.DataFrame) -> List[LocusReport]:
        """Calculate clinical metrics grouped by locus."""
        self.logger.debug("Calculating per-locus metrics")

        locus_reports = []

        # Group by gene
        for gene, locus_df in clinical_df.groupby('gene'):
            if pd.isna(gene):
                continue

            # Get variant info
            n_variants = locus_df['variant_id'].nunique()
            variant_ids = locus_df['variant_id'].unique().tolist()

            # Calculate metrics by ancestry
            ancestry_metrics = []
            for ancestry, ancestry_df in locus_df.groupby('ancestry'):
                if pd.isna(ancestry):
                    continue

                metrics = self._calculate_ancestry_metrics(ancestry_df, ancestry)
                ancestry_metrics.append(metrics)

            # Calculate total metrics (across all ancestries)
            total_metrics = self._calculate_ancestry_metrics(locus_df, "TOTAL")

            # Create locus report
            report = LocusReport(
                gene=str(gene),
                by_ancestry=ancestry_metrics,
                total_metrics=total_metrics,
                n_variants=n_variants,
                variant_ids=variant_ids
            )

            locus_reports.append(report)

        self.logger.debug(f"Generated reports for {len(locus_reports)} loci")

        return sorted(locus_reports, key=lambda x: x.gene)

    def _calculate_locus_metrics_with_variants(
        self,
        clinical_df: pd.DataFrame,
        variant_details_map: Dict[str, 'VariantDetail']
    ) -> List[LocusReport]:
        """Calculate clinical metrics grouped by locus, including variant details.

        Args:
            clinical_df: Clinical data joined with genotypes (long format)
            variant_details_map: Dict mapping variant_id -> VariantDetail

        Returns:
            List of LocusReport objects with variant details
        """
        self.logger.debug("Calculating per-locus metrics with variant details")

        locus_reports = []

        # Group by gene
        for gene, locus_df in clinical_df.groupby('gene'):
            if pd.isna(gene):
                continue

            # Get variant info
            variant_ids = locus_df['variant_id'].unique().tolist()
            n_variants = len(variant_ids)

            # Get variant details for this gene
            variant_details_list = [variant_details_map[vid] for vid in variant_ids if vid in variant_details_map]

            # Calculate metrics by ancestry
            ancestry_metrics = []
            for ancestry, ancestry_df in locus_df.groupby('ancestry'):
                if pd.isna(ancestry):
                    continue

                metrics = self._calculate_ancestry_metrics(ancestry_df, ancestry)
                ancestry_metrics.append(metrics)

            # Calculate total metrics (across all ancestries)
            total_metrics = self._calculate_ancestry_metrics(locus_df, "TOTAL")

            # Create locus report with variant details
            report = LocusReport(
                gene=str(gene),
                by_ancestry=ancestry_metrics,
                total_metrics=total_metrics,
                variant_details=variant_details_list,
                n_variants=n_variants,
                variant_ids=variant_ids
            )

            locus_reports.append(report)

        self.logger.debug(f"Generated reports for {len(locus_reports)} loci with variant details")

        return sorted(locus_reports, key=lambda x: x.gene)

    def _calculate_ancestry_metrics(self, df: pd.DataFrame, ancestry: str) -> ClinicalMetrics:
        """Calculate clinical metrics for one ancestry group."""
        # Get unique carriers (one row per GP2ID)
        unique_carriers = df.drop_duplicates(subset=['GP2ID'])

        total_carriers = len(unique_carriers)

        # Count carriers with extended clinical data
        carriers_with_clinical = unique_carriers['extended_clinical_data'].sum() if 'extended_clinical_data' in unique_carriers.columns else 0

        # H&Y stage metrics
        hy_available = unique_carriers['hoehn_and_yahr_stage'].notna().sum() if 'hoehn_and_yahr_stage' in unique_carriers.columns else 0
        hy_less_than_2 = 0
        hy_less_than_3 = 0
        if 'hoehn_and_yahr_stage' in unique_carriers.columns:
            hy_values = pd.to_numeric(unique_carriers['hoehn_and_yahr_stage'], errors='coerce')
            hy_less_than_2 = (hy_values < 2).sum()
            hy_less_than_3 = (hy_values < 3).sum()

        # MoCA metrics
        moca_available = unique_carriers['moca_total_score'].notna().sum() if 'moca_total_score' in unique_carriers.columns else 0
        moca_gte_20 = 0
        moca_gte_24 = 0
        if 'moca_total_score' in unique_carriers.columns:
            moca_values = pd.to_numeric(unique_carriers['moca_total_score'], errors='coerce')
            moca_gte_20 = (moca_values >= 20).sum()
            moca_gte_24 = (moca_values >= 24).sum()

        # DAT caudate metrics
        dat_caudate_available = unique_carriers['dat_sbr_caudate_mean'].notna().sum() if 'dat_sbr_caudate_mean' in unique_carriers.columns else 0

        # Disease duration metrics (using age_at_sample_collection - age_of_onset from master key)
        disease_duration_lte_3 = 0
        disease_duration_lte_5 = 0
        disease_duration_lte_7 = 0
        if 'age_at_sample_collection' in unique_carriers.columns and 'age_of_onset' in unique_carriers.columns:
            duration = pd.to_numeric(unique_carriers['age_at_sample_collection'], errors='coerce') - pd.to_numeric(unique_carriers['age_of_onset'], errors='coerce')
            # Only count valid durations (non-negative)
            valid_duration = duration[duration >= 0]
            disease_duration_lte_3 = (valid_duration <= 3).sum()
            disease_duration_lte_5 = (valid_duration <= 5).sum()
            disease_duration_lte_7 = (valid_duration <= 7).sum()

        return ClinicalMetrics(
            ancestry=ancestry,
            total_carriers=int(total_carriers),
            carriers_with_clinical_data=int(carriers_with_clinical),
            hy_available=int(hy_available),
            hy_less_than_2=int(hy_less_than_2),
            hy_less_than_3=int(hy_less_than_3),
            moca_available=int(moca_available),
            moca_gte_20=int(moca_gte_20),
            moca_gte_24=int(moca_gte_24),
            dat_caudate_available=int(dat_caudate_available),
            disease_duration_lte_3_years=int(disease_duration_lte_3),
            disease_duration_lte_5_years=int(disease_duration_lte_5),
            disease_duration_lte_7_years=int(disease_duration_lte_7)
        )

    def _calculate_summary(self, locus_reports: List[LocusReport], clinical_df: pd.DataFrame) -> LocusReportSummary:
        """Calculate summary statistics across all loci."""
        total_carriers = clinical_df['GP2ID'].nunique()
        total_with_clinical = clinical_df[clinical_df['extended_clinical_data'] == 1]['GP2ID'].nunique() if 'extended_clinical_data' in clinical_df.columns else 0

        # Get ancestry representation
        ancestries = clinical_df['ancestry'].dropna().unique().tolist()
        carriers_by_ancestry = clinical_df.groupby('ancestry')['GP2ID'].nunique().to_dict()

        return LocusReportSummary(
            total_loci_analyzed=len(locus_reports),
            total_carriers_identified=int(total_carriers),
            total_samples_with_clinical_data=int(total_with_clinical),
            ancestries_represented=sorted(ancestries),
            carriers_by_ancestry={str(k): int(v) for k, v in carriers_by_ancestry.items()}
        )

    def _calculate_summary_with_totals(
        self,
        locus_reports: List[LocusReport],
        clinical_df: pd.DataFrame,
        full_df: pd.DataFrame
    ) -> LocusReportSummary:
        """Calculate summary statistics including total samples and variants.

        Args:
            locus_reports: List of locus reports
            clinical_df: Clinical dataframe (carriers only, long format)
            full_df: Full genotype dataframe (all variants, wide format)

        Returns:
            LocusReportSummary with complete statistics
        """
        total_carriers = clinical_df['GP2ID'].nunique()
        total_with_clinical = clinical_df[clinical_df['extended_clinical_data'] == 1]['GP2ID'].nunique() if 'extended_clinical_data' in clinical_df.columns else 0

        # Get ancestry representation
        ancestries = clinical_df['ancestry'].dropna().unique().tolist()
        carriers_by_ancestry = clinical_df.groupby('ancestry')['GP2ID'].nunique().to_dict()

        # Calculate total samples and variants from full dataframe
        metadata_cols = ['chromosome', 'variant_id', '(C)M', 'position',
                        'counted_allele', 'alt_allele', 'harmonization_action', 'snp_list_id',
                        'pgen_a1', 'pgen_a2', 'data_type', 'source_file', 'ancestry',
                        'maf_corrected', 'original_alt_af']
        sample_cols = [col for col in full_df.columns if col not in metadata_cols]
        total_samples = len(sample_cols)
        total_variants = len(full_df)

        return LocusReportSummary(
            total_loci_analyzed=len(locus_reports),
            total_carriers_identified=int(total_carriers),
            total_samples_analyzed=int(total_samples),
            total_samples_with_clinical_data=int(total_with_clinical),
            total_variants=int(total_variants),
            ancestries_represented=sorted(ancestries),
            carriers_by_ancestry={str(k): int(v) for k, v in carriers_by_ancestry.items()}
        )

    def _flatten_to_csv(self, collection: LocusReportCollection) -> pd.DataFrame:
        """Flatten report collection to CSV table format."""
        rows = []

        for report in collection.locus_reports:
            # Add rows for each ancestry
            for metrics in report.by_ancestry:
                row = {
                    'gene': report.gene,
                    'data_type': collection.data_type,
                    'ancestry': metrics.ancestry,
                    'total_carriers': metrics.total_carriers,
                    'carriers_with_clinical_data': metrics.carriers_with_clinical_data,
                    'hy_available': metrics.hy_available,
                    'hy_less_than_2': metrics.hy_less_than_2,
                    'hy_less_than_3': metrics.hy_less_than_3,
                    'moca_available': metrics.moca_available,
                    'moca_gte_20': metrics.moca_gte_20,
                    'moca_gte_24': metrics.moca_gte_24,
                    'dat_caudate_available': metrics.dat_caudate_available,
                    'disease_duration_lte_3_years': metrics.disease_duration_lte_3_years,
                    'disease_duration_lte_5_years': metrics.disease_duration_lte_5_years,
                    'disease_duration_lte_7_years': metrics.disease_duration_lte_7_years,
                    'clinical_data_availability_pct': f"{metrics.clinical_data_availability_pct:.1f}%"
                }
                rows.append(row)

            # Add total row
            total = report.total_metrics
            row = {
                'gene': report.gene,
                'data_type': collection.data_type,
                'ancestry': total.ancestry,
                'total_carriers': total.total_carriers,
                'carriers_with_clinical_data': total.carriers_with_clinical_data,
                'hy_available': total.hy_available,
                'hy_less_than_2': total.hy_less_than_2,
                'hy_less_than_3': total.hy_less_than_3,
                'moca_available': total.moca_available,
                'moca_gte_20': total.moca_gte_20,
                'moca_gte_24': total.moca_gte_24,
                'dat_caudate_available': total.dat_caudate_available,
                'disease_duration_lte_3_years': total.disease_duration_lte_3_years,
                'disease_duration_lte_5_years': total.disease_duration_lte_5_years,
                'disease_duration_lte_7_years': total.disease_duration_lte_7_years,
                'clinical_data_availability_pct': f"{total.clinical_data_availability_pct:.1f}%"
            }
            rows.append(row)

        return pd.DataFrame(rows)
