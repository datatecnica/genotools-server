#!/usr/bin/env python3
"""
Run carriers pipeline for harmonization/extraction across the GP2 datatypes.
Defaults to NBA, WGS and clinical EXOMES; IMPUTED is opt-in via --data-types.
Executes the full genomic carrier screening pipeline with separate data type outputs.

NOTE: Keep CLI arguments in sync with run_carriers_pipeline_api.py
"""

import sys
import os
import logging
import argparse
import time
from pathlib import Path
from typing import List

# Add the app directory to Python path
sys.path.append(str(Path(__file__).parent))

from app.core.config import Settings
from app.core.logging_config import setup_logging, get_progress_logger, get_log_file_path
from app.core.progress import PipelineProgress
from app.processing.coordinator import ExtractionCoordinator
from app.processing.extractor import VariantExtractor
from app.processing.transformer import GenotypeTransformer
from app.models.analysis import DataType

def parse_args():
    """Parse command line arguments."""
    # Get default ancestries from settings
    default_settings = Settings()
    all_ancestries = default_settings.ANCESTRIES
    
    parser = argparse.ArgumentParser(description='Run carriers pipeline across all data types')
    parser.add_argument(
        '--output', 
        type=str, 
        default=None,  # Will use config-based path if not specified
        help='Output path prefix (default: config-based results directory)'
    )
    parser.add_argument(
        '--job-name',
        type=str,
        default='carriers_analysis',
        help='Job name for output files (default: carriers_analysis)'
    )
    parser.add_argument(
        '--ancestries',
        type=str,
        nargs='+',
        default=all_ancestries,  # Use all ancestries from config
        help=f'Ancestries to process (default: all {len(all_ancestries)} ancestries from config)'
    )
    parser.add_argument(
        '--data-types',
        type=str,
        nargs='+',
        choices=['NBA', 'WGS', 'IMPUTED', 'EXOMES'],
        default=['NBA', 'WGS', 'EXOMES'],
        help='Data types to process (default: NBA, WGS, EXOMES). IMPUTED is opt-in: pass it explicitly to include imputed genotypes.'
    )
    parser.add_argument(
        '--release',
        type=str,
        required=True,
        help='GP2 release version (required, e.g., 11). EXOMES requires release 8+'
    )
    parser.add_argument(
        '--parallel',
        action='store_true',
        default=True,
        help='Enable parallel processing (default: True)'
    )
    parser.add_argument(
        '--max-workers',
        type=int,
        default=None,  # Use auto-detected settings
        help='Maximum workers (default: auto-detect)'
    )
    parser.add_argument(
        '--optimize',
        action='store_true',
        default=True,
        help='Use performance optimizations (default: True)'
    )
    parser.add_argument(
        '--skip-extraction',
        action='store_true',
        default=False,
        help='Skip extraction phase if results already exist (default: False)'
    )
    parser.add_argument(
        '--skip-probe-selection',
        action='store_true',
        default=False,
        help='Skip probe selection phase if results already exist (default: False)'
    )
    parser.add_argument(
        '--skip-locus-reports',
        action='store_true',
        default=False,
        help='Skip locus report generation (default: False)'
    )
    parser.add_argument(
        '--skip-coverage-profiling',
        action='store_true',
        default=False,
        help='Skip coverage profiling phase (default: False)'
    )
    parser.add_argument(
        '--skip-variant-report',
        action='store_true',
        default=False,
        help='Skip per-sample variant report generation (default: False)'
    )
    parser.add_argument(
        '--nba-path',
        type=str,
        default=None,
        help='Override base path for NBA files, i.e. the directory holding the per-ancestry subdirectories (e.g. ~/gcs_mounts/gp2_release13_staging/raw_genotypes). The fileset basename inside each is detected automatically.'
    )
    parser.add_argument(
        '--wgs-path',
        type=str,
        default=None,
        help='Override base path for WGS files, i.e. the directory holding the per-ancestry subdirectories (e.g. ~/gcs_mounts/gp2_release13/wgs/release/plink). Per-chromosome fileset names are detected automatically.'
    )
    parser.add_argument(
        '--imputed-path',
        type=str,
        default=None,
        help='Override base path for IMPUTED files, i.e. the directory holding per-ancestry subdirectories (e.g. ~/gcs_mounts/gp2_release12/variant_report_files/imputed_genotypes). Per-chromosome fileset names are detected automatically.'
    )
    parser.add_argument(
        '--exomes-path',
        type=str,
        default=None,
        help='Override base path for clinical exome files, i.e. the directory holding the per-chromosome filesets (e.g. ~/gcs_mounts/gp2tier2_vwb/release11/clinical_exomes/plink). Fileset names are detected automatically.'
    )
    parser.add_argument(
        '--cnv-path',
        type=str,
        default=None,
        metavar='PATH',
        help=(
            'Directory of CNV carrier CSVs (or a single CSV) to fold into the variant '
            'report. Only exonic calls are included. Each file needs GP2ID, Interval, '
            'Type and Exonic columns; Exons and Homozygous are used when present.'
        )
    )
    parser.add_argument(
        '--master-key',
        type=str,
        default=None,
        metavar='PATH',
        help='Override path for master key file (.csv or tab-separated .txt)'
    )
    parser.add_argument(
        '--skip-preflight',
        action='store_true',
        default=False,
        help='Skip preflight file existence checks before extraction (default: False)'
    )
    parser.add_argument(
        '--retry-failed',
        type=str,
        default=None,
        metavar='FAILED_FILES_JSON',
        help='Path to a failed_files.json from a previous run. Retries only failed files and merges with existing results.'
    )
    parser.add_argument(
        '--dosage-het-min',
        type=float,
        default=0.5,
        help='Minimum dosage to call heterozygous (default: 0.5 for soft calls, use 0.9 for hard calls)'
    )
    parser.add_argument(
        '--dosage-het-max',
        type=float,
        default=1.5,
        help='Maximum dosage to call heterozygous (default: 1.5 for soft calls, use 1.1 for hard calls)'
    )
    parser.add_argument(
        '--dosage-hom-min',
        type=float,
        default=1.5,
        help='Minimum dosage to call homozygous (default: 1.5 for soft calls, use 1.9 for hard calls)'
    )
    parser.add_argument(
        '--geno',
        type=float,
        default=None,
        metavar='RATE',
        help='Max per-variant missingness rate passed to PLINK --geno (e.g. 0.05 filters variants missing in >5%% of samples). Default: no filter.'
    )
    return parser.parse_args()


def print_system_info():
    """Print system information for performance context (to file log only)."""
    import psutil
    logger = logging.getLogger(__name__)

    cpu_count = os.cpu_count()
    memory_gb = psutil.virtual_memory().total / (1024**3)

    logger.debug("=== System Information ===")
    logger.debug(f"CPU cores: {cpu_count}")
    logger.debug(f"Total RAM: {memory_gb:.1f} GB")
    logger.debug(f"Available RAM: {psutil.virtual_memory().available / (1024**3):.1f} GB")

def preflight_check(settings, data_types: List[str], enable_locus_reports: bool, enable_variant_report: bool) -> bool:
    """Check all required input files exist before starting the pipeline."""
    errors = []

    if not os.path.exists(settings.snp_list_path):
        errors.append(f"SNP list not found: {settings.snp_list_path}")

    if enable_locus_reports or enable_variant_report:
        clinical = settings.get_clinical_paths()
        if not os.path.exists(clinical['master_key']):
            errors.append(f"Master key not found: {clinical['master_key']}")
        if enable_locus_reports and not os.path.exists(clinical['data_dictionary']):
            errors.append(f"Data dictionary not found: {clinical['data_dictionary']}")

    # NBA: the per-ancestry fileset basename varies by release and by
    # directory (data return vs staging), so check for an actual .pgen rather
    # than just the base directory. A directory that exists but holds no
    # readable fileset would otherwise drop NBA from the plan silently.
    if 'NBA' in data_types:
        nba_base = settings.nba_base_path or os.path.join(settings.release_path, "raw_genotypes")
        if not os.path.isdir(nba_base):
            errors.append(f"NBA base path not found: {nba_base}")
        else:
            nba_ancestries = settings.list_available_ancestries("NBA")
            if not nba_ancestries:
                errors.append(
                    f"No NBA ancestry directories found in: {nba_base}"
                )
            else:
                missing = [
                    a for a in nba_ancestries
                    if not os.path.exists(settings.get_nba_path(a) + ".pgen")
                ]
                if len(missing) == len(nba_ancestries):
                    errors.append(
                        f"No NBA .pgen files found under {nba_base} "
                        f"(looked in {len(nba_ancestries)} ancestry directories: "
                        f"{', '.join(nba_ancestries)})"
                    )
                elif missing:
                    errors.append(
                        f"NBA .pgen missing for {len(missing)} of "
                        f"{len(nba_ancestries)} ancestries under {nba_base}: "
                        f"{', '.join(missing)}"
                    )

    if 'WGS' in data_types:
        wgs_base = settings.wgs_base_path or settings.release_path
        if not os.path.exists(wgs_base):
            errors.append(f"WGS base path not found: {wgs_base}")
        else:
            wgs_ancestries = settings.list_available_ancestries("WGS")
            if not wgs_ancestries:
                errors.append(f"No WGS ancestry directories found in: {wgs_base}")
            else:
                missing = [
                    a for a in wgs_ancestries
                    if not settings.list_pgen_basenames(settings.get_wgs_ancestry_dir(a))
                ]
                if len(missing) == len(wgs_ancestries):
                    errors.append(
                        f"No WGS .pgen files found under {wgs_base} "
                        f"(looked in {len(wgs_ancestries)} ancestry directories: "
                        f"{', '.join(wgs_ancestries)})"
                    )
                elif missing:
                    errors.append(
                        f"WGS .pgen missing for {len(missing)} of "
                        f"{len(wgs_ancestries)} ancestries under {wgs_base}: "
                        f"{', '.join(missing)}"
                    )

    # EXOMES and IMPUTED resolve their own base directory (override first, then
    # the release layout) and return an empty file list when nothing is there.
    # Without these checks a wrong --exomes-path/--imputed-path is silent: the
    # data type is dropped from the extraction plan and the failure only shows
    # up an hour later as a missing parquet in the report step.
    if 'EXOMES' in data_types:
        if int(settings.release) < 8:
            errors.append(
                f"EXOMES requested but not available for release {settings.release} "
                f"(release 8+ only) - drop EXOMES from --data-types"
            )
        else:
            exomes_base = settings.get_exomes_base_dir(require_exists=True)
            if exomes_base is None:
                attempted = settings.exomes_base_path or os.path.join(
                    settings.release_path, "clinical_exomes"
                )
                errors.append(
                    f"EXOMES base path not found: {attempted} "
                    f"(pass --exomes-path, or drop EXOMES from --data-types)"
                )
            elif not settings.list_available_exomes_chromosomes():
                n_pgen = len(settings.list_pgen_basenames(exomes_base))
                detail = (
                    f"{n_pgen} .pgen files are there but none match a SNP-list chromosome"
                    if n_pgen else "directory holds no .pgen files"
                )
                errors.append(
                    f"No usable EXOMES filesets in {exomes_base} ({detail})"
                )

    if 'IMPUTED' in data_types:
        imputed_base = settings.get_imputed_base_dir()
        if not os.path.isdir(imputed_base):
            errors.append(
                f"IMPUTED base path not found: {imputed_base} "
                f"(pass --imputed-path, or drop IMPUTED from --data-types)"
            )
        else:
            imputed_ancestries = settings.list_available_ancestries("IMPUTED")
            if not imputed_ancestries:
                errors.append(
                    f"No IMPUTED ancestry directories found in: {imputed_base}"
                )
            else:
                missing = [
                    a for a in imputed_ancestries
                    if not settings.list_pgen_basenames(
                        os.path.join(imputed_base, a)
                    )
                ]
                if len(missing) == len(imputed_ancestries):
                    errors.append(
                        f"No IMPUTED .pgen files found under {imputed_base} "
                        f"(looked in {len(imputed_ancestries)} ancestry directories: "
                        f"{', '.join(imputed_ancestries)})"
                    )
                elif missing:
                    errors.append(
                        f"IMPUTED .pgen missing for {len(missing)} of "
                        f"{len(imputed_ancestries)} ancestries under {imputed_base}: "
                        f"{', '.join(missing)}"
                    )

    if settings.cnv_path and not os.path.exists(settings.cnv_path):
        errors.append(f"CNV path not found: {settings.cnv_path}")

    if errors:
        print("\nPREFLIGHT FAILED — missing required files:")
        for e in errors:
            print(f"  x {e}")
        print("\nFix the above before running the pipeline.\n")
        return False

    return True


def check_extraction_results_exist(output_dir: str, job_name: str, data_types: List[str]) -> bool:
    """Check if extraction results already exist for all requested data types."""
    required_files = []
    for data_type in data_types:
        parquet_file = os.path.join(output_dir, f"{job_name}_{data_type}.parquet")
        required_files.append(parquet_file)

    # Check if all files exist and have non-zero size
    all_exist = all(os.path.exists(f) and os.path.getsize(f) > 0 for f in required_files)
    return all_exist

def analyze_results(results: dict, logger, progress_logger):
    """Analyze and report pipeline results."""
    logger.debug("\n=== Pipeline Results Analysis ===")

    if results['success']:
        # Log detailed info to file
        logger.debug(f"Job ID: {results['job_id']}")
        logger.debug(f"Execution time: {results['execution_time_seconds']:.1f}s")

        # Analyze output files by data type
        output_files = results['output_files']
        data_type_files = {}

        for file_key, file_path in output_files.items():
            if '_' in file_key:
                data_type = file_key.split('_')[0]
                if data_type not in data_type_files:
                    data_type_files[data_type] = []
                data_type_files[data_type].append(file_key)

        logger.debug(f"Generated files for {len(data_type_files)} data types:")
        for data_type, files in data_type_files.items():
            logger.debug(f"   {data_type}: {len(files)} files ({', '.join(files)})")

        # Summary information
        if 'summary' in results and results['summary']:
            summary = results['summary']
            total_variants = summary.get('total_variants', 0)
            total_samples = summary.get('total_samples', 0)

            # Show summary to console
            progress_logger.info(f"  Variants: {total_variants} | Samples: {total_samples}")

            # Data type breakdown to file log
            if 'by_data_type' in summary:
                logger.debug("Variants by data type:")
                for data_type, count in summary['by_data_type'].items():
                    logger.debug(f"   {data_type}: {count} variants")

        return True

    else:
        progress_logger.error("Pipeline failed!")
        for error in results['errors']:
            progress_logger.error(f"  Error: {error}")
        return False

def main():
    # Parse command line arguments
    args = parse_args()

    # Determine output directory early for log file placement
    temp_settings = Settings(release=args.release)
    if args.output is None:
        output_dir = temp_settings.results_path
    else:
        output_dir = os.path.dirname(args.output) or "."

    # Setup centralized logging (console quiet, file detailed)
    log_file = setup_logging(log_dir=output_dir, job_name=args.job_name)
    logger = logging.getLogger(__name__)
    progress = get_progress_logger()

    try:
        print_system_info()

        # Initialize settings with optimization and release
        dosage_overrides = {
            'dosage_het_min': args.dosage_het_min,
            'dosage_het_max': args.dosage_het_max,
            'dosage_hom_min': args.dosage_hom_min,
        }
        if args.geno is not None:
            dosage_overrides['geno_filter'] = args.geno
        path_overrides = {}
        if args.nba_path:
            path_overrides['nba_base_path'] = args.nba_path
        if args.wgs_path:
            path_overrides['wgs_base_path'] = args.wgs_path
        if args.imputed_path:
            path_overrides['imputed_base_path'] = args.imputed_path
        if args.exomes_path:
            path_overrides['exomes_base_path'] = args.exomes_path
        if args.master_key:
            path_overrides['master_key_path'] = os.path.expanduser(args.master_key)
        if args.cnv_path:
            path_overrides['cnv_path'] = os.path.expanduser(args.cnv_path)

        if args.optimize:
            logger.debug("Using auto-optimized performance settings")
            settings = Settings.create_optimized(release=args.release, **dosage_overrides, **path_overrides)
        else:
            logger.debug("Using default settings")
            settings = Settings(release=args.release, **dosage_overrides, **path_overrides)

        logger.debug(f"Performance settings: {settings.max_workers} workers, {settings.chunk_size} chunk_size, {settings.process_cap} process_cap")
        logger.debug(f"Dosage thresholds: het=[{settings.dosage_het_min}, {settings.dosage_het_max}), hom>={settings.dosage_hom_min}")
        if settings.geno_filter is not None:
            logger.debug(f"PLINK QC filter: --geno {settings.geno_filter} (variants missing in >{settings.geno_filter*100:.0f}% of samples will be excluded)")

        # Initialize components
        extractor = VariantExtractor(settings)
        transformer = GenotypeTransformer()
        coordinator = ExtractionCoordinator(extractor, transformer, settings)

        # Handle output path - use config-based results directory if not specified
        if args.output is None:
            # Use config-based results directory
            output_dir = settings.results_path
            custom_name = args.job_name
            full_output_path = os.path.join(output_dir, custom_name)
        else:
            # Use user-specified path
            output_dir = os.path.dirname(args.output)
            custom_name = os.path.basename(args.output)
            full_output_path = args.output
            if not output_dir:
                output_dir = "."

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Use default SNP list
        snp_list_path = settings.snp_list_path

        # Convert data type strings to enum
        data_type_enums = [DataType[dt] for dt in args.data_types]

        # Handle probe selection logic - enabled by default unless skipped
        enable_probe_selection = not args.skip_probe_selection

        # Handle locus reports logic - enabled by default unless skipped
        enable_locus_reports = not args.skip_locus_reports

        # Handle coverage profiling logic - enabled by default unless skipped
        enable_coverage_profiling = not args.skip_coverage_profiling

        # Handle variant report logic - enabled by default unless skipped
        enable_variant_report = not args.skip_variant_report

        # Console: Show minimal config summary
        progress.info(f"Release {args.release} | {', '.join(args.data_types)} | {len(args.ancestries)} ancestries")
        progress.info(f"Output: {output_dir}")

        # File log: Show detailed config
        logger.debug("=== Pipeline Configuration ===")
        logger.debug(f"Release: {args.release}")
        logger.debug(f"Data types: {args.data_types}")
        logger.debug(f"Ancestries ({len(args.ancestries)}): {args.ancestries}")
        logger.debug(f"SNP list: {snp_list_path}")
        logger.debug(f"Output directory: {output_dir}")
        logger.debug(f"Job name: {custom_name}")
        logger.debug(f"Full output path: {full_output_path}")
        logger.debug(f"Parallel: {args.parallel}")
        logger.debug(f"Max workers: {args.max_workers or 'auto-detect'}")
        logger.debug(f"Skip extraction: {args.skip_extraction}")
        logger.debug(f"Probe selection: {enable_probe_selection}")
        logger.debug(f"Locus reports: {enable_locus_reports}")
        logger.debug(f"Coverage profiling: {enable_coverage_profiling}")
        logger.debug(f"Variant report: {enable_variant_report}")
        logger.debug(f"NBA path override: {args.nba_path or 'None (using default)'}")
        logger.debug(f"WGS path override: {args.wgs_path or 'None (using default)'}")
        logger.debug(f"IMPUTED path override: {args.imputed_path or 'None (using default)'}")
        logger.debug(f"EXOMES path override: {args.exomes_path or 'None (using default)'}")
        logger.debug(f"Master key override: {args.master_key or 'None (using default)'}")
        logger.debug(f"Retry failed: {args.retry_failed or 'No'}")

        # Preflight: verify required files exist before starting expensive extraction
        if not args.skip_preflight:
            if not preflight_check(settings, args.data_types, enable_locus_reports, enable_variant_report):
                return 1

        # Check if we should retry failed extractions
        if args.retry_failed:
            if not os.path.exists(args.retry_failed):
                progress.error(f"Failed files JSON not found: {args.retry_failed}")
                return 1

            progress.info(f"\nRetrying failed extractions from {args.retry_failed}")
            start_time = time.time()
            results = coordinator.retry_failed_extraction(
                failed_files_json_path=args.retry_failed,
                snp_list_path=snp_list_path,
                output_dir=output_dir,
                max_workers=args.max_workers,
                enable_probe_selection=enable_probe_selection,
                enable_locus_reports=enable_locus_reports
            )

        # Check if we should skip extraction
        elif args.skip_extraction:
            if check_extraction_results_exist(output_dir, custom_name, args.data_types):
                progress.info("Extraction results found. Skipping extraction phase...")
                logger.debug("Existing files will be used for any postprocessing")

                # Create a minimal results structure for existing files
                output_files = {}
                for data_type in args.data_types:
                    parquet_file = os.path.join(output_dir, f"{custom_name}_{data_type}.parquet")
                    output_files[f"{data_type}_parquet"] = parquet_file

                # Run probe selection on existing results if enabled
                if enable_probe_selection:
                    progress.info("  Running probe selection...")
                    probe_selection_results = coordinator.run_probe_selection_postprocessing(
                        output_dir=output_dir,
                        output_name=custom_name,
                        data_types=data_type_enums
                    )
                    if probe_selection_results:
                        output_files.update(probe_selection_results)

                # Run locus reports on existing results if enabled
                if enable_locus_reports:
                    progress.info("  Running locus reports...")
                    locus_report_results = coordinator.run_locus_report_postprocessing(
                        output_dir=output_dir,
                        output_name=custom_name,
                        data_types=data_type_enums
                    )
                    if locus_report_results:
                        output_files.update(locus_report_results)

                # Run coverage profiling on existing results if enabled
                if enable_coverage_profiling:
                    progress.info("  Running coverage profiling...")
                    coverage_results = coordinator.run_coverage_profiling_postprocessing(
                        output_dir=output_dir,
                        output_name=custom_name,
                        data_types=data_type_enums,
                        max_workers=args.max_workers
                    )
                    if coverage_results:
                        output_files.update(coverage_results)

                # Run variant report on existing results if enabled
                if enable_variant_report:
                    progress.info("  Running variant report...")
                    variant_report_results = coordinator.run_variant_report_postprocessing(
                        output_dir=output_dir,
                        output_name=custom_name,
                        data_types=data_type_enums
                    )
                    if variant_report_results:
                        output_files.update(variant_report_results)

                results = {
                    'success': True,
                    'job_id': custom_name,
                    'execution_time_seconds': 0.0,
                    'output_files': output_files,
                    'summary': {'note': 'Skipped extraction - used existing results'},
                    'skipped_extraction': True
                }
            else:
                progress.warning("Skip extraction requested but no valid results found.")
                progress.info("Running full extraction pipeline...")
                start_time = time.time()
                results = coordinator.run_full_extraction_pipeline(
                    snp_list_path=snp_list_path,
                    data_types=data_type_enums,
                    output_dir=output_dir,
                    ancestries=args.ancestries,
                    parallel=args.parallel,
                    max_workers=args.max_workers,
                    output_name=custom_name,
                    enable_probe_selection=enable_probe_selection,
                    enable_locus_reports=enable_locus_reports,
                    enable_coverage_profiling=enable_coverage_profiling,
                    enable_variant_report=enable_variant_report
                )
        else:
            # Normal pipeline execution (will overwrite existing results)
            progress.info("\nStarting extraction pipeline...")
            start_time = time.time()
            results = coordinator.run_full_extraction_pipeline(
                snp_list_path=snp_list_path,
                data_types=data_type_enums,
                output_dir=output_dir,
                ancestries=args.ancestries,
                parallel=args.parallel,
                max_workers=args.max_workers,
                output_name=custom_name,
                enable_probe_selection=enable_probe_selection,
                enable_locus_reports=enable_locus_reports,
                enable_coverage_profiling=enable_coverage_profiling,
                enable_variant_report=enable_variant_report
            )

        # Calculate timing only if extraction was run
        if not results.get('skipped_extraction', False):
            end_time = time.time()
            elapsed = end_time - start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            if minutes > 0:
                progress.info(f"\nPipeline completed in {minutes}m {seconds}s")
            else:
                progress.info(f"\nPipeline completed in {seconds}s")
        else:
            progress.info("\nPostprocessing completed")

        # Analyze and report results
        success = analyze_results(results, logger, progress)

        # Show log file location
        log_path = get_log_file_path()
        if log_path:
            progress.info(f"Detailed logs: {log_path}")

        return 0 if success else 1

    except Exception as e:
        progress.error(f"Pipeline failed: {e}")
        import traceback
        logger.error("Full traceback:")
        logger.error(traceback.format_exc())
        return 1

if __name__ == "__main__":
    sys.exit(main())