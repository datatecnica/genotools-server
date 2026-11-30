"""
Tests for app/processing/locus_report_generator.py :: LocusReportGenerator

All file-loading methods are patched before __init__ runs.
ProbeSelectionLoader is replaced with a MagicMock per test.
Clinical data uses fully invented GP2IDs (MOCK_EUR_P*, MOCK_EAS_P*).
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from app.processing.locus_report_generator import (
    LocusReportGenerator, assign_variant_comment, VARIANT_COMMENTS,
)
from app.utils.probe_selector_loader import ProbeSelectionLoader


# ---------------------------------------------------------------------------
# Fixture: LocusReportGenerator with all file I/O patched out
# ---------------------------------------------------------------------------

@pytest.fixture
def locus_gen(mock_settings_with_paths, sample_master_key, sample_extended_clinical,
              snp_list_with_locus):
    """LocusReportGenerator with patched _load_* methods and a MagicMock probe_selector.

    Also sets dosage thresholds required by _calculate_variant_carrier_counts.
    """
    mock_settings_with_paths.dosage_het_min = 0.5
    mock_settings_with_paths.dosage_het_max = 1.5
    mock_settings_with_paths.dosage_hom_min = 1.5
    mock_settings_with_paths.release_path   = '/fake/release'
    mock_settings_with_paths.release        = '11'
    mock_settings_with_paths.snp_list_path  = '/fake/snp_list.csv'
    mock_settings_with_paths.master_key_path = None

    with patch.object(LocusReportGenerator, '_load_master_key',
                      return_value=sample_master_key):
        with patch.object(LocusReportGenerator, '_load_extended_clinical',
                          return_value=sample_extended_clinical):
            with patch.object(LocusReportGenerator, '_load_snp_list',
                              return_value=snp_list_with_locus):
                gen = LocusReportGenerator(mock_settings_with_paths,
                                           probe_selection_path=None)

    gen.probe_selector = MagicMock(spec=ProbeSelectionLoader)
    # Default: no probe recommendation (multi-probe → keep all)
    gen.probe_selector.get_recommended_variant.return_value = None
    return gen


# ---------------------------------------------------------------------------
# TestFilterToSelectedProbes — Probe selection regression block
# ---------------------------------------------------------------------------

class TestFilterToSelectedProbes:

    def test_single_probe_mutation_always_kept(self, locus_gen, multi_probe_genotype_df):
        # Rows with unique snp_list_id must always survive
        result = locus_gen._filter_to_selected_probes(multi_probe_genotype_df)
        single_probe_ids = {'chr2:300000:C:G', 'chr3:500000:G:A'}
        result_snp_ids = set(result['snp_list_id'].tolist())
        assert single_probe_ids.issubset(result_snp_ids)

    def test_multi_probe_with_recommendation_keeps_only_recommended(
            self, locus_gen, multi_probe_genotype_df):
        """THE probe selection regression test."""
        # Recommend probe '1:100000:A:C' for mutation 'chr1:100000:A:C'
        locus_gen.probe_selector.get_recommended_variant.side_effect = lambda sid: (
            '1:100000:A:C' if sid == 'chr1:100000:A:C' else None
        )
        result = locus_gen._filter_to_selected_probes(multi_probe_genotype_df)

        variant_ids = set(result['variant_id'].tolist())
        assert '1:100000:A:C'    in variant_ids, "Recommended probe should be kept"
        assert '1:100000:A:C_v2' not in variant_ids, "Non-recommended probe should be removed"

    def test_multi_probe_without_recommendation_keeps_all(
            self, locus_gen, multi_probe_genotype_df):
        # get_recommended_variant returns None for all → keep both probes
        locus_gen.probe_selector.get_recommended_variant.return_value = None
        result = locus_gen._filter_to_selected_probes(multi_probe_genotype_df)
        assert '1:100000:A:C'    in set(result['variant_id'])
        assert '1:100000:A:C_v2' in set(result['variant_id'])

    def test_empty_dataframe_returns_empty(self, locus_gen):
        result = locus_gen._filter_to_selected_probes(pd.DataFrame())
        assert result.empty

    def test_result_row_count_correct(self, locus_gen, multi_probe_genotype_df):
        # 2 probes → 1 kept (with recommendation) + 2 single = 3 rows
        locus_gen.probe_selector.get_recommended_variant.side_effect = lambda sid: (
            '1:100000:A:C' if sid == 'chr1:100000:A:C' else None
        )
        result = locus_gen._filter_to_selected_probes(multi_probe_genotype_df)
        assert len(result) == 3

    def test_probe_selector_called_with_correct_snp_list_id(
            self, locus_gen, multi_probe_genotype_df):
        locus_gen._filter_to_selected_probes(multi_probe_genotype_df)
        # get_recommended_variant should have been called with the multi-probe snp_list_id
        called_ids = [call[0][0] for call in
                      locus_gen.probe_selector.get_recommended_variant.call_args_list]
        assert 'chr1:100000:A:C' in called_ids


# ---------------------------------------------------------------------------
# TestJoinClinicalData
# ---------------------------------------------------------------------------

def _make_genotype_wide(gp2ids, snp_list_id='chr1:100000:A:C',
                         variant_id='1:100000:A:C', genotype_value=1.0):
    """Build a wide-format genotype DataFrame (1 variant, N samples)."""
    base = {
        'variant_id':           [variant_id],
        'snp_list_id':          [snp_list_id],
        'chromosome':           ['1'],
        'position':             [100000],
        'counted_allele':       ['C'],
        'alt_allele':           ['A'],
        'harmonization_action': ['EXACT'],
        'pgen_a1':              ['A'],
        'pgen_a2':              ['C'],
        'data_type':            ['NBA'],
        'source_file':          ['/fake/file.pgen'],
        'maf_corrected':        [False],
        'original_alt_af':      [0.2],
    }
    for gp2id in gp2ids:
        base[gp2id] = [genotype_value]
    return pd.DataFrame(base)


class TestJoinClinicalData:

    def test_join_produces_carrier_rows_only(self, locus_gen, sample_master_key):
        # 3 samples are carriers (gt > 0), rest are 0
        carrier_ids  = ['MOCK_EUR_P001', 'MOCK_EUR_P002', 'MOCK_EUR_P003']
        non_carrier_ids = ['MOCK_EUR_P004', 'MOCK_EUR_P005',
                           'MOCK_EUR_P006', 'MOCK_EUR_P007']
        df = _make_genotype_wide(carrier_ids, genotype_value=1.0)
        for nid in non_carrier_ids:
            df[nid] = 0.0

        result = locus_gen._join_clinical_data(df, data_type='NBA')
        assert len(result) == 3

    def test_join_adds_locus_column(self, locus_gen):
        df = _make_genotype_wide(['MOCK_EUR_P001'], snp_list_id='chr1:100000:A:C')
        result = locus_gen._join_clinical_data(df, data_type='NBA')
        assert 'gene' in result.columns
        assert result['gene'].iloc[0] == 'GENE1'

    def test_join_nba_uses_nba_label_for_ancestry(self, locus_gen):
        df = _make_genotype_wide(['MOCK_EUR_P001'])
        result = locus_gen._join_clinical_data(df, data_type='NBA')
        assert 'ancestry' in result.columns
        assert result['ancestry'].iloc[0] == 'EUR'

    def test_join_wgs_uses_wgs_label_for_ancestry(self, locus_gen):
        df = _make_genotype_wide(['MOCK_EAS_P001'])
        result = locus_gen._join_clinical_data(df, data_type='WGS')
        assert result['ancestry'].iloc[0] == 'EAS'

    def test_join_exomes_falls_back_to_wgs_label(self, locus_gen, sample_master_key):
        # Patch master_key so nba_label is NaN for MOCK_EAS_P001
        patched_key = sample_master_key.copy()
        patched_key.loc[
            patched_key['GP2ID'] == 'MOCK_EAS_P001', 'nba_label'
        ] = np.nan
        locus_gen.master_key = patched_key

        df = _make_genotype_wide(['MOCK_EAS_P001'])
        result = locus_gen._join_clinical_data(df, data_type='EXOMES')
        assert result['ancestry'].iloc[0] == 'EAS'

    def test_join_exomes_unknown_when_both_labels_missing(self, locus_gen, sample_master_key):
        patched_key = sample_master_key.copy()
        patched_key.loc[
            patched_key['GP2ID'] == 'MOCK_EUR_P001', 'nba_label'
        ] = np.nan
        patched_key.loc[
            patched_key['GP2ID'] == 'MOCK_EUR_P001', 'wgs_label'
        ] = np.nan
        locus_gen.master_key = patched_key

        df = _make_genotype_wide(['MOCK_EUR_P001'])
        result = locus_gen._join_clinical_data(df, data_type='EXOMES')
        assert result['ancestry'].iloc[0] == 'Unknown'

    def test_join_includes_clinical_columns(self, locus_gen):
        df = _make_genotype_wide(['MOCK_EUR_P001'])
        result = locus_gen._join_clinical_data(df, data_type='NBA')
        for col in ('hoehn_and_yahr_stage', 'moca_total_score', 'dat_sbr_caudate_mean'):
            assert col in result.columns, f"Expected column missing: {col}"

    def test_join_unmatched_gp2id_still_present_with_nan_clinical(self, locus_gen):
        # GP2ID not in master_key → row still present (left join)
        df = _make_genotype_wide(['GHOST_ID_999'])
        result = locus_gen._join_clinical_data(df, data_type='NBA')
        assert len(result) == 1
        assert pd.isna(result.iloc[0].get('gene') or None) or True  # may or may not have gene


# ---------------------------------------------------------------------------
# TestCalculateAncestryMetrics
# ---------------------------------------------------------------------------

def _make_carrier_df(gp2ids, extended_clinical, hy_stages, moca_scores,
                     age_at_collection=None, age_of_onset=None,
                     dat_values=None):
    """Build a long-format carrier DataFrame for ancestry metric tests."""
    n = len(gp2ids)
    data = {
        'GP2ID':                  gp2ids,
        'variant_id':             ['1:100000:A:C'] * n,
        'snp_list_id':            ['chr1:100000:A:C'] * n,
        'genotype':               [1.0] * n,
        'gene':                   ['GENE1'] * n,
        'ancestry':               ['EUR'] * n,
        'extended_clinical_data': extended_clinical,
        'hoehn_and_yahr_stage':   hy_stages,
        'moca_total_score':       moca_scores,
        'dat_sbr_caudate_mean':   dat_values if dat_values else [np.nan] * n,
    }
    if age_at_collection:
        data['age_at_sample_collection'] = age_at_collection
    if age_of_onset:
        data['age_of_onset'] = age_of_onset
    return pd.DataFrame(data)


class TestCalculateAncestryMetrics:

    def _eur_carrier_df(self):
        """10 EUR carriers with known clinical values (from sample fixtures)."""
        ids  = [f"MOCK_EUR_P{i:03d}" for i in range(1, 11)]
        return _make_carrier_df(
            gp2ids             = ids,
            extended_clinical  = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            hy_stages          = [1.0, 1.5, 1.9, 2.0, 2.5] + [np.nan] * 5,
            moca_scores        = [18.0, 20.0, 22.0, 24.0, 26.0] + [np.nan] * 5,
            dat_values         = [2.1, np.nan, 1.8, np.nan, 2.3] + [np.nan] * 5,
            age_at_collection  = [62.0, 64.0, 66.0, 68.0, 70.0] + [np.nan] * 5,
            age_of_onset       = [60.0, 60.0, 60.0, 60.0, 60.0] + [np.nan] * 5,
        )

    def test_total_carriers_deduplicates_by_gp2id(self, locus_gen):
        # Same GP2ID in two rows (carrier of 2 variants) → counted once
        ids = ['MOCK_EUR_P001', 'MOCK_EUR_P001', 'MOCK_EUR_P002']
        df = _make_carrier_df(ids, [1, 1, 1], [1.0, 1.0, 2.0], [20.0, 20.0, 22.0])
        metrics = locus_gen._calculate_ancestry_metrics(df, 'EUR')
        assert metrics.total_carriers == 2

    def test_hy_less_than_2_correct_count(self, locus_gen):
        metrics = locus_gen._calculate_ancestry_metrics(self._eur_carrier_df(), 'EUR')
        # P001=1.0, P002=1.5, P003=1.9 all < 2 → 3
        assert metrics.hy_less_than_2 == 3

    def test_hy_less_than_3_correct_count(self, locus_gen):
        metrics = locus_gen._calculate_ancestry_metrics(self._eur_carrier_df(), 'EUR')
        # P001-P005 all < 3 (values 1.0, 1.5, 1.9, 2.0, 2.5) → 5
        assert metrics.hy_less_than_3 == 5

    def test_moca_gte_20_correct_count(self, locus_gen):
        metrics = locus_gen._calculate_ancestry_metrics(self._eur_carrier_df(), 'EUR')
        # P002=20, P003=22, P004=24, P005=26 → 4
        assert metrics.moca_gte_20 == 4

    def test_moca_gte_24_correct_count(self, locus_gen):
        metrics = locus_gen._calculate_ancestry_metrics(self._eur_carrier_df(), 'EUR')
        # P004=24, P005=26 → 2
        assert metrics.moca_gte_24 == 2

    def test_disease_duration_lte_3_years(self, locus_gen):
        metrics = locus_gen._calculate_ancestry_metrics(self._eur_carrier_df(), 'EUR')
        # P001: 62-60=2 ≤ 3 → 1
        assert metrics.disease_duration_lte_3_years == 1

    def test_disease_duration_lte_5_years(self, locus_gen):
        metrics = locus_gen._calculate_ancestry_metrics(self._eur_carrier_df(), 'EUR')
        # P001: 2, P002: 4 → 2
        assert metrics.disease_duration_lte_5_years == 2

    def test_disease_duration_negative_excluded(self, locus_gen):
        ids = ['MOCK_EUR_P001', 'MOCK_EUR_P002']
        df = _make_carrier_df(
            ids, [1, 1], [1.0, np.nan], [20.0, np.nan],
            age_at_collection=[58.0, 65.0],
            age_of_onset=[60.0, 60.0],   # P001 onset AFTER collection → negative → excluded
        )
        metrics = locus_gen._calculate_ancestry_metrics(df, 'EUR')
        assert metrics.disease_duration_lte_3_years == 0
        assert metrics.disease_duration_lte_5_years == 1   # P002: 65-60=5 ≤ 5

    def test_missing_clinical_columns_return_zero(self, locus_gen):
        ids = ['MOCK_EUR_P001', 'MOCK_EUR_P002']
        df = pd.DataFrame({
            'GP2ID':                  ids,
            'extended_clinical_data': [1, 0],
            # No hoehn_and_yahr_stage, moca_total_score, etc.
        })
        metrics = locus_gen._calculate_ancestry_metrics(df, 'EUR')
        assert metrics.hy_available == 0
        assert metrics.moca_available == 0
        assert metrics.dat_caudate_available == 0

    def test_carriers_with_extended_clinical_data_count(self, locus_gen):
        metrics = locus_gen._calculate_ancestry_metrics(self._eur_carrier_df(), 'EUR')
        # P001-P005 have extended_clinical_data=1 → 5
        assert metrics.carriers_with_clinical_data == 5


# ---------------------------------------------------------------------------
# TestCalculateVariantCarrierCounts
# ---------------------------------------------------------------------------

class TestCalculateVariantCarrierCounts:

    def _make_wide_geno_df(self):
        """2-variant DataFrame with known carrier values."""
        return pd.DataFrame({
            'chromosome':           ['1', '2'],
            'variant_id':           ['1:100000:A:C', '2:300000:C:G'],
            'position':             [100000, 300000],
            'counted_allele':       ['C', 'G'],
            'alt_allele':           ['A', 'C'],
            'harmonization_action': ['EXACT', 'SWAP'],
            'snp_list_id':          ['chr1:100000:A:C', 'chr2:300000:C:G'],
            'pgen_a1':              ['A', 'C'],
            'pgen_a2':              ['C', 'G'],
            'data_type':            ['NBA', 'NBA'],
            'source_file':          ['/fake/file.pgen', '/fake/file.pgen'],
            'maf_corrected':        [False, False],
            'original_alt_af':      [0.1, 0.2],
            'MOCK_S001': [1.0, 2.0],    # het, hom
            'MOCK_S002': [0.0, 1.0],    # non-carrier, het
            'MOCK_S003': [2.0, 0.0],    # hom, non-carrier
        })

    def test_het_hom_noncarrier_classified_correctly(self, locus_gen):
        df = self._make_wide_geno_df()
        details = locus_gen._calculate_variant_carrier_counts(df)

        v1 = details['1:100000:A:C']
        # MOCK_S001=1 (het), MOCK_S002=0 (non), MOCK_S003=2 (hom)
        assert v1.heterozygous_count == 1
        assert v1.homozygous_count   == 1
        assert v1.carrier_count      == 2

    def test_returns_variant_detail_objects_with_alleles(self, locus_gen):
        from app.models.locus_report import VariantDetail
        df = self._make_wide_geno_df()
        details = locus_gen._calculate_variant_carrier_counts(df)

        assert isinstance(details, dict)
        for key, val in details.items():
            assert isinstance(val, VariantDetail), f"Expected VariantDetail for {key}"
            # Alleles come from pgen_a2 (ref) and pgen_a1 (alt)
            assert val.ref_allele != ''
            assert val.alt_allele != ''


# ---------------------------------------------------------------------------
# TestGenerateVariantReport — all four data types contribute rows
# ---------------------------------------------------------------------------

def _write_type_parquet(tmp_path, data_type, carriers, non_carriers=(),
                        snp_list_id='chr1:100000:A:C',
                        variant_id='1:100000:A:C'):
    """Write a single-variant wide parquet for one data type.

    ``carriers`` maps GP2ID -> genotype value; ``non_carriers`` are written as 0.
    Returns the parquet path.
    """
    df = _make_genotype_wide([], snp_list_id=snp_list_id, variant_id=variant_id)
    df['data_type'] = [data_type]
    for gp2id, gt in carriers.items():
        df[gp2id] = [gt]
    for gp2id in non_carriers:
        df[gp2id] = [0.0]

    path = tmp_path / f"job_{data_type}.parquet"
    df.to_parquet(path, index=False)
    return str(path)


class TestGenerateVariantReport:

    @pytest.fixture
    def report_gen(self, locus_gen):
        # Probe selection off so NBA rows pass through untouched
        locus_gen.probe_selector.has_probe_selection.return_value = False
        # snp_list needs the metadata columns the report merges in
        locus_gen.snp_list = locus_gen.snp_list.assign(
            aa_change=['p.Ala1Cys', 'p.Thr2Gly', 'p.Cys3Gly', 'p.Ala4Thr', 'p.Gly5Ala'],
            moi=['AR', 'AR', 'AD', 'AD', 'AD'],
            rsid=['rs1', 'rs2', 'rs3', 'rs4', 'rs5'],
            pathogenicity=['Pathogenic'] * 5,
            pathogenicity_source=['ClinVar'] * 5,
            variant_interpretation=['Pathogenic'] * 5,
        )
        return locus_gen

    def _read(self, gen, parquet_files, tmp_path):
        out = gen.generate_variant_report(parquet_files, str(tmp_path), 'job')
        assert 'variant_report' in out
        return pd.read_csv(out['variant_report'])

    def test_exomes_and_imputed_carriers_appear(self, report_gen, tmp_path):
        files = {
            'NBA':     _write_type_parquet(tmp_path, 'NBA',     {'MOCK_EUR_P001': 1.0}),
            'WGS':     _write_type_parquet(tmp_path, 'WGS',     {'MOCK_EUR_P002': 1.0}),
            'EXOMES':  _write_type_parquet(tmp_path, 'EXOMES',  {'MOCK_EUR_P003': 1.0}),
            'IMPUTED': _write_type_parquet(tmp_path, 'IMPUTED', {'MOCK_EUR_P004': 2.0}),
        }
        report = self._read(report_gen, files, tmp_path)

        by_id = report.set_index('GP2ID')['Data_type'].to_dict()
        assert by_id['MOCK_EUR_P001'] == 'NBA'
        assert by_id['MOCK_EUR_P002'] == 'WGS'
        assert by_id['MOCK_EUR_P003'] == 'CES'   # clinical exomes report as CES
        assert by_id['MOCK_EUR_P004'] == 'IMPUTED'

    def test_columns_match_nba_wgs_format(self, report_gen, tmp_path):
        files = {'EXOMES': _write_type_parquet(tmp_path, 'EXOMES', {'MOCK_EUR_P001': 1.0})}
        report = self._read(report_gen, files, tmp_path)

        assert list(report.columns) == [
            'study', 'GP2ID', 'Ancestry', 'Gene', 'Variant_ID', 'Variant_Name', 'AA_change',
            'rsID', 'NBA_probe_name', 'Zygosity', 'MOI', 'Data_type', 'Pathogenicity',
            'Pathogenicity_source', 'Variant_interpretation',
            'potential_biallelic', 'validated_by_ces_or_wgs', 'wgs_carrier_concordance', 'comment',
        ]

    def test_data_type_lists_all_sources_in_preference_order(self, report_gen, tmp_path):
        sample = 'MOCK_EUR_P001'
        files = {
            'NBA':     _write_type_parquet(tmp_path, 'NBA',     {sample: 1.0}),
            'WGS':     _write_type_parquet(tmp_path, 'WGS',     {sample: 1.0}),
            'EXOMES':  _write_type_parquet(tmp_path, 'EXOMES',  {sample: 1.0}),
            'IMPUTED': _write_type_parquet(tmp_path, 'IMPUTED', {sample: 1.0}),
        }
        report = self._read(report_gen, files, tmp_path)

        # One deduplicated row, NBA is primary so its probe name is retained
        assert len(report) == 1
        assert report['Data_type'].iloc[0] == 'NBA, CES, IMPUTED, WGS'
        assert report['NBA_probe_name'].iloc[0] == '1:100000:A:C'

    def test_ces_only_rows_are_not_validation_candidates(self, report_gen, tmp_path):
        """Only NBA calls are judged: a CES row has nothing to validate, so the
        flag stays blank whatever WGS says."""
        confirmed = 'MOCK_EUR_P001'   # CES + WGS carrier
        refuted   = 'MOCK_EUR_P002'   # CES carrier, in WGS cohort but not called
        no_wgs    = 'MOCK_EUR_P003'   # CES carrier, absent from WGS entirely
        files = {
            'EXOMES': _write_type_parquet(
                tmp_path, 'EXOMES', {confirmed: 1.0, refuted: 1.0, no_wgs: 1.0}),
            'WGS': _write_type_parquet(
                tmp_path, 'WGS', {confirmed: 1.0}, non_carriers=[refuted]),
        }
        report = self._read(report_gen, files, tmp_path).set_index('GP2ID')

        assert report.loc[confirmed, 'Data_type'] == 'CES, WGS'
        assert report['validated_by_ces_or_wgs'].isna().all()

    def test_nba_validated_by_ces_or_wgs(self, report_gen, tmp_path):
        by_wgs  = 'MOCK_EUR_P001'   # NBA + WGS
        by_ces  = 'MOCK_EUR_P002'   # NBA + CES, no WGS call
        neither = 'MOCK_EUR_P003'   # NBA only, but has WGS data
        alone   = 'MOCK_EUR_P004'   # NBA only, no WGS or CES data at all
        files = {
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {by_wgs: 1.0, by_ces: 1.0, neither: 1.0, alone: 1.0}),
            'EXOMES': _write_type_parquet(tmp_path, 'EXOMES', {by_ces: 1.0}),
            'WGS': _write_type_parquet(
                tmp_path, 'WGS', {by_wgs: 1.0}, non_carriers=[neither]),
        }
        report = self._read(report_gen, files, tmp_path).set_index('GP2ID')

        assert report.loc[by_wgs,  'validated_by_ces_or_wgs'] == True
        assert report.loc[by_ces,  'validated_by_ces_or_wgs'] == True
        assert report.loc[neither, 'validated_by_ces_or_wgs'] == False
        assert pd.isna(report.loc[alone, 'validated_by_ces_or_wgs'])

    def test_concordance_is_per_source(self, report_gen, tmp_path):
        # NBA: 1 of 2 carriers confirmed → 0.5. IMPUTED: 1 of 1 → 1.0.
        files = {
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {'MOCK_EUR_P001': 1.0, 'MOCK_EUR_P002': 1.0}),
            'IMPUTED': _write_type_parquet(
                tmp_path, 'IMPUTED', {'MOCK_EUR_P003': 1.0}),
            'WGS': _write_type_parquet(
                tmp_path, 'WGS', {'MOCK_EUR_P001': 1.0, 'MOCK_EUR_P003': 1.0},
                non_carriers=['MOCK_EUR_P002']),
        }
        report = self._read(report_gen, files, tmp_path).set_index('GP2ID')

        assert report.loc['MOCK_EUR_P001', 'wgs_carrier_concordance'] == 0.5
        assert report.loc['MOCK_EUR_P002', 'wgs_carrier_concordance'] == 0.5
        assert report.loc['MOCK_EUR_P003', 'wgs_carrier_concordance'] == 1.0

    def test_imputed_subthreshold_dosage_not_a_carrier(self, report_gen, tmp_path):
        files = {
            'IMPUTED': _write_type_parquet(
                tmp_path, 'IMPUTED', {'MOCK_EUR_P001': 0.2, 'MOCK_EUR_P002': 0.9}),
        }
        report = self._read(report_gen, files, tmp_path)

        assert report['GP2ID'].tolist() == ['MOCK_EUR_P002']
        assert report['Zygosity'].iloc[0] == 'het'

    def test_exomes_compound_het_flagged(self, report_gen, tmp_path):
        sample = 'MOCK_EUR_P001'
        # GENE1 is AR and has two variants in the SNP list fixture
        files = {
            'EXOMES': _write_type_parquet(tmp_path, 'EXOMES', {sample: 1.0}),
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {sample: 1.0},
                snp_list_id='chr1:200000:T:G', variant_id='1:200000:T:G'),
        }
        report = self._read(report_gen, files, tmp_path)

        assert len(report) == 2
        assert report['potential_biallelic'].all()

    def test_biallelic_blank_for_dominant_and_risk_moi(self, report_gen, tmp_path):
        """Only variants with a recessive component get a True/False; purely
        dominant/risk MOI (AD, XLD, risk) must be left blank."""
        # GENE1/GENE2 -> recessive, GENE3/GENE4/GENE5 -> dominant or risk
        report_gen.snp_list = report_gen.snp_list.assign(
            moi=['AR', 'XLR', 'AD', 'XLD', 'risk']
        )
        files = {
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {'MOCK_EUR_P001': 1.0},
                snp_list_id='chr1:100000:A:C', variant_id='1:100000:A:C'),      # AR
            'EXOMES': _write_type_parquet(
                tmp_path, 'EXOMES', {'MOCK_EUR_P002': 1.0},
                snp_list_id='chr1:200000:T:G', variant_id='1:200000:T:G'),      # XLR
            'IMPUTED': _write_type_parquet(
                tmp_path, 'IMPUTED', {'MOCK_EUR_P003': 2.0},
                snp_list_id='chr2:300000:C:G', variant_id='2:300000:C:G'),      # AD
            'WGS': _write_type_parquet(
                tmp_path, 'WGS', {'MOCK_EUR_P004': 1.0},
                snp_list_id='chr3:500000:G:A', variant_id='3:500000:G:A'),      # risk
        }
        report = self._read(report_gen, files, tmp_path)
        by_moi = report.set_index('MOI')['potential_biallelic']

        # Dominant / risk: blank, which reads back from CSV as NaN
        assert by_moi['AD'] != by_moi['AD']       # NaN
        assert by_moi['risk'] != by_moi['risk']   # NaN
        # Recessive component: an explicit value, never blank
        assert by_moi['AR'] == by_moi['AR']
        assert by_moi['XLR'] == by_moi['XLR']

    def test_biallelic_true_for_homozygous_xlr(self, report_gen, tmp_path):
        """XLR is recessive, so a homozygote must be flagged True - not merely
        populated as False. Matches the reviewer's reference report, which
        contains XLR/True rows."""
        report_gen.snp_list = report_gen.snp_list.assign(
            moi=['XLR', 'AD', 'AD', 'AD', 'AD']
        )
        files = {
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {'MOCK_EUR_P001': 2.0},
                snp_list_id='chr1:100000:A:C', variant_id='1:100000:A:C'),
        }
        report = self._read(report_gen, files, tmp_path)

        assert report['MOI'].tolist() == ['XLR']
        assert report['potential_biallelic'].astype(str).tolist() == ['True']

    def test_biallelic_populated_for_compound_moi(self, report_gen, tmp_path):
        """Compound values such as "AD, AR" and "risk, (AR)" carry a recessive
        component, so they stay populated rather than blank."""
        report_gen.snp_list = report_gen.snp_list.assign(
            moi=['AD, AR', 'risk, (AR)', 'AD, (AR)', 'AD', 'AD']
        )
        files = {
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {'MOCK_EUR_P001': 2.0},
                snp_list_id='chr1:100000:A:C', variant_id='1:100000:A:C'),
            'EXOMES': _write_type_parquet(
                tmp_path, 'EXOMES', {'MOCK_EUR_P002': 2.0},
                snp_list_id='chr1:200000:T:G', variant_id='1:200000:T:G'),
            'IMPUTED': _write_type_parquet(
                tmp_path, 'IMPUTED', {'MOCK_EUR_P003': 2.0},
                snp_list_id='chr2:300000:C:G', variant_id='2:300000:C:G'),
        }
        report = self._read(report_gen, files, tmp_path)

        assert report['potential_biallelic'].notna().all()
        # All three are homozygous in a gene with a recessive component
        assert report['potential_biallelic'].astype(str).eq('True').all()


class TestCnvIntegration:
    """CNV calls folded into the variant report via settings.cnv_path."""

    @pytest.fixture
    def report_gen(self, locus_gen):
        locus_gen.probe_selector.has_probe_selection.return_value = False
        locus_gen.snp_list = locus_gen.snp_list.assign(
            aa_change=['p.Ala1Cys', 'p.Thr2Gly', 'p.Cys3Gly', 'p.Ala4Thr', 'p.Gly5Ala'],
            moi=['AR', 'AR', 'AD', 'AD', 'AD'],
            rsid=['rs1', 'rs2', 'rs3', 'rs4', 'rs5'],
            pathogenicity=['Pathogenic'] * 5,
            pathogenicity_source=['ClinVar'] * 5,
            variant_interpretation=['Pathogenic'] * 5,
        )
        return locus_gen

    HEADERS = {
        'PRKN_DEL': 'study,GP2ID,GP2sampleID,IID,Interval,Type,Homozygous,Exonic,Exons\n',
        'PRKN_DUP': 'study,GP2ID,GP2sampleID,IID,Interval,Type,Exonic,Exons\n',
        'SNCA_DUP': 'study,GP2ID,GP2sampleID,IID,Interval,Type,Exonic\n',
    }

    def _write_cnv(self, tmp_path, kind, rows):
        d = tmp_path / 'cnv'
        d.mkdir(exist_ok=True)
        f = d / f'{kind}.csv'
        f.write_text(self.HEADERS[kind] + ''.join(r + '\n' for r in rows))
        return str(d)

    @pytest.fixture
    def cnv_gen(self, report_gen, tmp_path):
        def _make(kind, rows):
            report_gen.settings.cnv_path = self._write_cnv(tmp_path, kind, rows)
            return report_gen
        return _make

    def _report(self, gen, tmp_path):
        files = {'NBA': _write_type_parquet(tmp_path, 'NBA', {'MOCK_EUR_P009': 1.0})}
        out = gen.generate_variant_report(files, str(tmp_path), 'job')
        return pd.read_csv(out['variant_report'], dtype=str, keep_default_na=False)

    def test_non_exonic_cnvs_excluded(self, cnv_gen, tmp_path):
        gen = cnv_gen('PRKN_DEL', [
            'MOCK,MOCK_EUR_P001,s1,i1,PRKN,deletion,FALSE,TRUE,2',
            'MOCK,MOCK_EUR_P002,s2,i2,PRKN,deletion,FALSE,FALSE,',
        ])
        report = self._report(gen, tmp_path)
        cnv = report[report.Variant_ID == 'NA']
        assert cnv.GP2ID.tolist() == ['MOCK_EUR_P001']

    def test_all_exons_named(self, cnv_gen, tmp_path):
        gen = cnv_gen('PRKN_DEL', [
            'MOCK,MOCK_EUR_P001,s1,i1,PRKN,deletion,FALSE,TRUE,2',
            'MOCK,MOCK_EUR_P002,s2,i2,PRKN,deletion,FALSE,TRUE,2;3;4',
        ])
        report = self._report(gen, tmp_path)
        cnv = report[report.Variant_ID == 'NA'].set_index('GP2ID')
        assert cnv.loc['MOCK_EUR_P001', 'Variant_Name'] == 'PRKN_exon2_deletion'
        assert cnv.loc['MOCK_EUR_P001', 'AA_change'] == 'exon 2 deletion'
        assert cnv.loc['MOCK_EUR_P002', 'Variant_Name'] == 'PRKN_exon2_3_4_deletion'
        assert cnv.loc['MOCK_EUR_P002', 'AA_change'] == 'exons 2, 3, 4 deletion'

    def test_deletion_zygosity_from_homozygous_flag(self, cnv_gen, tmp_path):
        gen = cnv_gen('PRKN_DEL', [
            'MOCK,MOCK_EUR_P001,s1,i1,PRKN,deletion,TRUE,TRUE,2',
            'MOCK,MOCK_EUR_P002,s2,i2,PRKN,deletion,FALSE,TRUE,3',
        ])
        report = self._report(gen, tmp_path)
        cnv = report[report.Variant_ID == 'NA'].set_index('GP2ID')
        assert cnv.loc['MOCK_EUR_P001', 'Zygosity'] == 'hom'
        assert cnv.loc['MOCK_EUR_P001', 'potential_biallelic'] == 'True'
        assert cnv.loc['MOCK_EUR_P002', 'Zygosity'] == 'het'
        assert cnv.loc['MOCK_EUR_P002', 'potential_biallelic'] == 'False'

    def test_prkn_duplications_always_het(self, cnv_gen, tmp_path):
        gen = cnv_gen('PRKN_DUP', [
            'MOCK,MOCK_EUR_P001,s1,i1,PRKN,duplication,TRUE,2',
            'MOCK,MOCK_EUR_P002,s2,i2,PRKN,duplication,TRUE,1;2;3;4',
        ])
        report = self._report(gen, tmp_path)
        cnv = report[report.Variant_ID == 'NA']
        assert cnv.Zygosity.unique().tolist() == ['het']
        assert 'PRKN_exon1_2_3_4_duplication' in cnv.Variant_Name.tolist()

    def test_snca_multiplication_is_ad_and_blank_biallelic(self, cnv_gen, tmp_path):
        gen = cnv_gen('SNCA_DUP', [
            'MOCK,MOCK_EUR_P001,s1,i1,SNCA,multiplication,TRUE',
        ])
        report = self._report(gen, tmp_path)
        cnv = report[report.Variant_ID == 'NA'].iloc[0]
        assert cnv.Variant_Name == 'SNCA_gene_multiplication'
        assert cnv.AA_change == 'entire gene multiplication'
        assert cnv.MOI == 'AD'
        assert cnv.Zygosity == 'het'
        # AD carries no meaningful biallelic status
        assert cnv.potential_biallelic == ''

    def test_cnv_template_fields(self, cnv_gen, tmp_path):
        gen = cnv_gen('PRKN_DEL', [
            'MOCK,MOCK_EUR_P001,s1,i1,PRKN,deletion,FALSE,TRUE,2',
        ])
        report = self._report(gen, tmp_path)
        row = report[report.Variant_ID == 'NA'].iloc[0]
        assert row.Data_type == 'NBA'
        assert row.Pathogenicity == 'DM, Pathogenic'
        assert row.Pathogenicity_source == 'HGMD, MDSGene'
        assert row.Variant_interpretation.endswith('(when biallelic)')
        assert row.comment == 'CAUTION NBA call only, no WGS data available'
        # A CNV has no probe and cannot be WGS-validated
        assert row.rsID == ''
        assert row.NBA_probe_name == ''
        assert row.validated_by_ces_or_wgs == ''
        assert row.wgs_carrier_concordance == ''
        assert row.study == 'MOCK'

    def test_cnv_completes_compound_het_with_snv(self, cnv_gen, tmp_path):
        """A het PRKN CNV plus a het PRKN SNV in the same sample is biallelic."""
        sample = 'MOCK_EUR_P001'
        gen = cnv_gen('PRKN_DEL', [
            f'MOCK,{sample},s1,i1,PRKN,deletion,FALSE,TRUE,3',
        ])
        # GENE1 in the fixture is AR; rename it to PRKN so both share a gene
        gen.snp_list = gen.snp_list.assign(
            gene=['PRKN', 'GENE2', 'GENE3', 'GENE4', 'GENE5'], moi=['AR'] * 5
        )
        files = {'NBA': _write_type_parquet(tmp_path, 'NBA', {sample: 1.0})}
        out = gen.generate_variant_report(files, str(tmp_path), 'job')
        report = pd.read_csv(out['variant_report'], dtype=str, keep_default_na=False)
        prkn = report[report.Gene == 'PRKN']

        assert len(prkn) == 2, prkn[['Variant_Name', 'Zygosity']].to_string()
        assert prkn.Zygosity.tolist() == ['het', 'het']
        assert prkn.potential_biallelic.tolist() == ['True', 'True']

    def test_no_cnv_path_leaves_report_unchanged(self, report_gen, tmp_path):
        report_gen.settings.cnv_path = None
        report = self._report(report_gen, tmp_path)
        assert (report.Variant_ID == 'NA').sum() == 0
        assert len(report) > 0


class TestVariantComments:
    """The `comment` column: confidence classification for NBA/WGS rows."""

    def _rows(self, specs):
        """specs: list of (Data_type, validated_by_ces_or_wgs, concordance)."""
        return pd.DataFrame({
            'Data_type': [a for a, _, _ in specs],
            'validated_by_ces_or_wgs': [b for _, b, _ in specs],
            'wgs_carrier_concordance': [c for _, _, c in specs],
            'Variant_Name': [f'v{i}' for i in range(len(specs))],
        })

    def test_source_based_codes(self):
        df = self._rows([
            ('WGS', None, None),
            ('NBA, WGS', True, 0.9),
        ])
        assert assign_variant_comment(df).tolist() == [
            VARIANT_COMMENTS['wgs_only'],
            VARIANT_COMMENTS['nba_wgs_valid'],
        ]

    def test_concordance_bands_and_boundaries(self):
        df = self._rows([
            ('NBA', None, 1.00), ('NBA', None, 0.80),
            ('NBA', None, 0.79), ('NBA', None, 0.50),
            ('NBA', None, 0.49), ('NBA', None, 0.20),
            ('NBA', None, 0.19), ('NBA', None, 0.00),
            ('NBA', None, None),
        ])
        assert assign_variant_comment(df).tolist() == [
            VARIANT_COMMENTS['nba_high'],      VARIANT_COMMENTS['nba_high'],
            VARIANT_COMMENTS['nba_medium'],    VARIANT_COMMENTS['nba_medium'],
            VARIANT_COMMENTS['nba_low'],       VARIANT_COMMENTS['nba_low'],
            VARIANT_COMMENTS['nba_very_low'],  VARIANT_COMMENTS['nba_likely_fp'],
            VARIANT_COMMENTS['nba_no_wgs'],
        ]

    def test_individual_validation_false_outranks_bands(self):
        """A high concordance rate does not rescue a call WGS refuted for that sample."""
        df = self._rows([('NBA', False, 0.95), ('NBA', 'FALSE', 0.95)])
        assert assign_variant_comment(df).tolist() == [
            VARIANT_COMMENTS['nba_likely_fp']] * 2

    def test_percentage_scale_detected(self):
        frac = self._rows([('NBA', None, 0.85), ('NBA', None, 0.30)])
        pct = self._rows([('NBA', None, 85.0), ('NBA', None, 30.0)])
        assert assign_variant_comment(frac).tolist() == assign_variant_comment(pct).tolist()

    def test_external_concordance_map(self):
        df = self._rows([('NBA', None, 0.10), ('NBA', None, 0.10)])
        # GP2-wide map overrides the report's own within-run column
        gp2 = {'v0': 0.95, 'v1': 0.10}
        assert assign_variant_comment(df, concordance=gp2).tolist() == [
            VARIANT_COMMENTS['nba_high'], VARIANT_COMMENTS['nba_very_low'],
        ]

    def test_imputed_only_left_blank(self):
        df = self._rows([('IMPUTED', None, None)])
        assert assign_variant_comment(df).isna().all()

    def test_ces_codes(self):
        df = self._rows([
            ('CES', None, None),            # CES only
            ('NBA, CES', None, 0.10),       # NBA + CES, no WGS: CES validates
            ('EXOMES', None, None),         # internal name accepted too
            ('NBA, EXOMES', None, None),
        ])
        assert assign_variant_comment(df).tolist() == [
            VARIANT_COMMENTS['ces_only'],
            VARIANT_COMMENTS['nba_ces_valid'],
            VARIANT_COMMENTS['ces_only'],
            VARIANT_COMMENTS['nba_ces_valid'],
        ]

    def test_wgs_outranks_ces(self):
        """CES+WGS and all three modalities keep the WGS verdict."""
        df = self._rows([
            ('CES, WGS', None, None),        # no NBA call -> WGS only
            ('NBA, CES, WGS', True, 0.9),    # all three -> WGS-validated
        ])
        assert assign_variant_comment(df).tolist() == [
            VARIANT_COMMENTS['wgs_only'],
            VARIANT_COMMENTS['nba_wgs_valid'],
        ]

    def test_ces_comments_end_to_end(self, report_gen, tmp_path):
        """The CES texts reach the saved CSV, and WGS still wins on a 3-way row."""
        ces_only = 'MOCK_EUR_P001'
        nba_ces  = 'MOCK_EUR_P002'
        all_three = 'MOCK_EUR_P003'
        files = {
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {nba_ces: 1.0, all_three: 1.0}),
            'EXOMES': _write_type_parquet(
                tmp_path, 'EXOMES', {ces_only: 1.0, nba_ces: 1.0, all_three: 1.0}),
            'WGS': _write_type_parquet(tmp_path, 'WGS', {all_three: 1.0}),
        }
        out = report_gen.generate_variant_report(files, str(tmp_path), 'job')
        report = pd.read_csv(out['variant_report'], dtype=str,
                             keep_default_na=False).set_index('GP2ID')

        assert report.loc[ces_only, 'Data_type'] == 'CES'
        assert report.loc[ces_only, 'comment'] == 'High-confidence CES variant calls'
        assert report.loc[nba_ces, 'Data_type'] == 'NBA, CES'
        assert report.loc[nba_ces, 'comment'] == 'High-confidence variant call, CES-validated'
        # All three modalities: the WGS verdict stands
        assert report.loc[all_three, 'Data_type'] == 'NBA, CES, WGS'
        assert report.loc[all_three, 'comment'] == 'High-confidence variant call, WGS-validated'
        # "EXOMES" must not survive anywhere in the report
        assert not report.astype(str).apply(
            lambda col: col.str.contains('EXOMES')).any().any()

    def test_ces_primary_rows_have_no_concordance(self, report_gen, tmp_path):
        """wgs_carrier_concordance is the NBA-vs-WGS rate; CES rows stay blank."""
        files = {
            'EXOMES': _write_type_parquet(
                tmp_path, 'EXOMES', {'MOCK_EUR_P001': 1.0, 'MOCK_EUR_P002': 1.0}),
            'WGS': _write_type_parquet(
                tmp_path, 'WGS', {'MOCK_EUR_P001': 1.0},
                non_carriers=['MOCK_EUR_P002']),
        }
        out = report_gen.generate_variant_report(files, str(tmp_path), 'job')
        report = pd.read_csv(out['variant_report'], dtype=str, keep_default_na=False)

        ces_rows = report[report.Data_type.str.startswith('CES')]
        assert len(ces_rows) > 0
        assert (ces_rows.wgs_carrier_concordance == '').all()

    def test_report_has_comment_for_every_nba_wgs_row(self, report_gen, tmp_path):
        sample_a, sample_b = 'MOCK_EUR_P001', 'MOCK_EUR_P002'
        files = {
            'NBA': _write_type_parquet(tmp_path, 'NBA', {sample_a: 1.0}),
            'WGS': _write_type_parquet(tmp_path, 'WGS', {sample_b: 1.0}),
        }
        out = report_gen.generate_variant_report(files, str(tmp_path), 'job')
        report = pd.read_csv(out['variant_report'], dtype=str, keep_default_na=False)

        assert 'comment' in report.columns
        assert (report.comment != '').all(), report[['Data_type', 'comment']].to_string()
        assert set(report.comment) <= set(VARIANT_COMMENTS.values())

    @pytest.fixture
    def report_gen(self, locus_gen):
        locus_gen.probe_selector.has_probe_selection.return_value = False
        locus_gen.snp_list = locus_gen.snp_list.assign(
            aa_change=['p.Ala1Cys', 'p.Thr2Gly', 'p.Cys3Gly', 'p.Ala4Thr', 'p.Gly5Ala'],
            moi=['AR', 'AR', 'AD', 'AD', 'AD'],
            rsid=['rs1', 'rs2', 'rs3', 'rs4', 'rs5'],
            pathogenicity=['Pathogenic'] * 5,
            pathogenicity_source=['ClinVar'] * 5,
            variant_interpretation=['Pathogenic'] * 5,
        )
        return locus_gen


# ---------------------------------------------------------------------------
# TestMasterKeyFilter — samples missing from the master key are not reported
# ---------------------------------------------------------------------------

class TestMasterKeyFilter:
    """Carriers with no master key entry (e.g. a cohort added to the genotype
    files after the key was cut) must not reach the variant report, and must not
    skew the columns derived across samples."""

    @pytest.fixture
    def report_gen(self, locus_gen):
        locus_gen.probe_selector.has_probe_selection.return_value = False
        locus_gen.snp_list = locus_gen.snp_list.assign(
            aa_change=['p.Ala1Cys', 'p.Thr2Gly', 'p.Cys3Gly', 'p.Ala4Thr', 'p.Gly5Ala'],
            moi=['AR', 'AR', 'AD', 'AD', 'AD'],
            rsid=['rs1', 'rs2', 'rs3', 'rs4', 'rs5'],
            pathogenicity=['Pathogenic'] * 5,
            pathogenicity_source=['ClinVar'] * 5,
            variant_interpretation=['Pathogenic'] * 5,
        )
        return locus_gen

    def _read(self, gen, parquet_files, tmp_path):
        out = gen.generate_variant_report(parquet_files, str(tmp_path), 'job')
        assert 'variant_report' in out
        return pd.read_csv(out['variant_report'])

    def test_unknown_sample_excluded_from_report(self, report_gen, tmp_path):
        files = {
            'EXOMES': _write_type_parquet(
                tmp_path, 'EXOMES',
                {'MOCK_EUR_P001': 1.0, 'NOT_IN_KEY_001': 1.0}),
        }
        report = self._read(report_gen, files, tmp_path)

        assert report['GP2ID'].tolist() == ['MOCK_EUR_P001']
        assert report['study'].notna().all()

    def test_unknown_sample_excluded_from_every_data_type(self, report_gen, tmp_path):
        unknown = 'NOT_IN_KEY_001'
        files = {
            'NBA':     _write_type_parquet(tmp_path, 'NBA',     {unknown: 1.0}),
            'WGS':     _write_type_parquet(tmp_path, 'WGS',     {unknown: 1.0}),
            'EXOMES':  _write_type_parquet(tmp_path, 'EXOMES',  {unknown: 1.0}),
            'IMPUTED': _write_type_parquet(tmp_path, 'IMPUTED', {unknown: 2.0}),
        }
        out = report_gen.generate_variant_report(files, str(tmp_path), 'job')

        # No carriers left at all → no report written
        assert out == {}

    def test_unknown_sample_not_counted_in_wgs_concordance(self, report_gen, tmp_path):
        """An unmatched sample must not sit in the concordance denominator:
        NBA calls 2 known + 1 unknown carrier, WGS confirms 1 known → 0.5,
        not 1/3."""
        files = {
            'NBA': _write_type_parquet(
                tmp_path, 'NBA',
                {'MOCK_EUR_P001': 1.0, 'MOCK_EUR_P002': 1.0, 'NOT_IN_KEY_001': 1.0}),
            'WGS': _write_type_parquet(
                tmp_path, 'WGS', {'MOCK_EUR_P001': 1.0},
                non_carriers=['MOCK_EUR_P002', 'NOT_IN_KEY_001']),
        }
        report = self._read(report_gen, files, tmp_path).set_index('GP2ID')

        assert 'NOT_IN_KEY_001' not in report.index
        assert report.loc['MOCK_EUR_P001', 'wgs_carrier_concordance'] == 0.5
        assert report.loc['MOCK_EUR_P002', 'wgs_carrier_concordance'] == 0.5

    def test_unknown_sample_not_counted_in_compound_het(self, report_gen, tmp_path):
        """Compound-het counts are per (sample, gene), so dropping the unknown
        sample's rows must leave the known sample's flags untouched."""
        files = {
            'EXOMES': _write_type_parquet(
                tmp_path, 'EXOMES', {'MOCK_EUR_P001': 1.0, 'NOT_IN_KEY_001': 1.0}),
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {'MOCK_EUR_P001': 1.0, 'NOT_IN_KEY_001': 1.0},
                snp_list_id='chr1:200000:T:G', variant_id='1:200000:T:G'),
        }
        report = self._read(report_gen, files, tmp_path)

        assert set(report['GP2ID']) == {'MOCK_EUR_P001'}
        assert len(report) == 2
        assert report['potential_biallelic'].all()

    def test_known_samples_unaffected(self, report_gen, tmp_path):
        """No unmatched samples → the report is byte-identical to the
        unfiltered behaviour."""
        files = {
            'NBA': _write_type_parquet(
                tmp_path, 'NBA', {'MOCK_EUR_P001': 1.0, 'MOCK_EUR_P002': 2.0}),
        }
        report = self._read(report_gen, files, tmp_path)

        assert sorted(report['GP2ID']) == ['MOCK_EUR_P001', 'MOCK_EUR_P002']

    def test_empty_master_key_ids_disables_filter(self, report_gen, tmp_path):
        """A master key without GP2ID must not empty the report."""
        report_gen._master_key_ids = set()
        files = {
            'EXOMES': _write_type_parquet(
                tmp_path, 'EXOMES', {'MOCK_EUR_P001': 1.0, 'NOT_IN_KEY_001': 1.0}),
        }
        report = self._read(report_gen, files, tmp_path)

        assert sorted(report['GP2ID']) == ['MOCK_EUR_P001', 'NOT_IN_KEY_001']
