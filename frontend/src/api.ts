/// <reference types="vite/client" />

export const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')

export const LIVE_MODELS = [
  { id: 'ecmwf_ifs025', name: 'ECMWF IFS', kind: 'Global NWP', color: '#c9b99a' },
  { id: 'ecmwf_aifs025_single', name: 'ECMWF AIFS', kind: 'AI / ML', color: '#78d0c3' },
  { id: 'gfs_seamless', name: 'GFS', kind: 'Global NWP', color: '#8b95a1' },
  { id: 'icon_seamless', name: 'ICON', kind: 'Global NWP', color: '#9fb4d9' },
  { id: 'ukmo_seamless', name: 'UKMO · NCUM', kind: 'Unified Model', color: '#b69fd1' },
  { id: 'jma_seamless', name: 'JMA', kind: 'Global NWP', color: '#7fbf6a' },
] as const

export type LiveModelId = (typeof LIVE_MODELS)[number]['id']

export const VARS = {
  rain: { key: 'precipitation_sum', label: 'Rainfall', unit: 'mm' },
  temp: { key: 'temperature_2m_max', label: 'Max temp', unit: '°C' },
  wind: { key: 'wind_speed_10m_max', label: 'Max wind', unit: 'km/h' },
} as const

export type VarKey = keyof typeof VARS

export type ForecastBlendingMethod =
  | 'consensus_mad_baseline'
  | 'adaptive_simplex_ml'
  | 'hist_gbr_ml'

export type TerrainRegime = 'plains' | 'coastal' | 'hilly'
export type AdvisoryLevel = 'Watch' | 'Orange' | 'Red'
export type DisagreementLevel = 'low' | 'moderate' | 'high'

export type BenchmarkMethodId =
  | 'equal_weight_ensemble'
  | 'consensus_mad_baseline'
  | 'adaptive_simplex_ml'
  | 'hist_gbr_ml'

export const FORECAST_METHOD_OPTIONS: {
  id: ForecastBlendingMethod
  shortLabel: string
  label: string
  shortDesc: string
}[] = [
  {
    id: 'adaptive_simplex_ml',
    shortLabel: 'Smart ML',
    label: 'Smart ML',
    shortDesc:
      'Best accuracy — uses weights learned from 2026 Indian weather by region and lead day (Adaptive Simplex ML).',
  },
  {
    id: 'consensus_mad_baseline',
    shortLabel: 'Consensus',
    label: 'Consensus',
    shortDesc:
      'Middle-ground baseline — blends models that agree closely today and down-weights outliers (MAD Consensus).',
  },
  {
    id: 'hist_gbr_ml',
    shortLabel: 'Tree AI',
    label: 'Tree AI',
    shortDesc:
      'Experimental decision-tree model — predicts directly from all 6 forecasts without fixed percentage weights (HistGBR).',
  },
]

export const METHOD_LABELS: Record<BenchmarkMethodId, { short: string; full: string }> = {
  equal_weight_ensemble: { short: 'Equal-weight', full: 'Equal-Weight Mean' },
  consensus_mad_baseline: { short: 'Consensus MAD', full: 'Consensus MAD Baseline' },
  adaptive_simplex_ml: { short: 'Adaptive ML', full: 'Adaptive Simplex ML' },
  hist_gbr_ml: { short: 'Hist GBR', full: 'Hist GBR ML' },
}

export type Place = {
  name: string
  admin1?: string | null
  country?: string | null
  country_code?: string | null
  timezone?: string | null
  latitude: number
  longitude: number
}

export type BenchmarkStation = Place & {
  id: 'GAU' | 'BOM' | 'MAA' | 'DEL' | 'BBI'
  city: string
  region: string
  macroRegion: string
}

export const BENCHMARK_STATIONS: readonly BenchmarkStation[] = [
  {
    id: 'GAU',
    city: 'Guwahati',
    name: 'Guwahati',
    admin1: 'Assam',
    country: 'India',
    region: 'Brahmaputra valley',
    macroRegion: 'North-East',
    latitude: 26.18,
    longitude: 91.75,
  },
  {
    id: 'BOM',
    city: 'Mumbai',
    name: 'Mumbai',
    admin1: 'Maharashtra',
    country: 'India',
    region: 'Konkan coast',
    macroRegion: 'West coast',
    latitude: 19.07,
    longitude: 72.88,
  },
  {
    id: 'MAA',
    city: 'Chennai',
    name: 'Chennai',
    admin1: 'Tamil Nadu',
    country: 'India',
    region: 'Coromandel',
    macroRegion: 'Peninsula',
    latitude: 13.08,
    longitude: 80.27,
  },
  {
    id: 'DEL',
    city: 'New Delhi',
    name: 'New Delhi',
    admin1: 'Delhi',
    country: 'India',
    region: 'Indo-Gangetic plain',
    macroRegion: 'Indo-Gangetic',
    latitude: 28.61,
    longitude: 77.21,
  },
  {
    id: 'BBI',
    city: 'Bhubaneswar',
    name: 'Bhubaneswar',
    admin1: 'Odisha',
    country: 'India',
    region: 'Odisha coast',
    macroRegion: 'East coast',
    latitude: 20.3,
    longitude: 85.82,
  },
] as const

export type GeocodeApiResponse = {
  query: string
  count: number
  results: Place[]
}

export type UncertaintyInterval = {
  method: string
  p10: number
  p90: number
  p025: number
  p975: number
  width_80: number
  width_95: number
}

export type DailyBlendedPoint = {
  date: string
  blended: number | null
  lower: number | null
  upper: number | null
  spread: number | null
  available_models: number
  uncertainty?: UncertaintyInterval | null
}

export type VariableForecastApi = {
  variable: { id: string; api_key: string; label: string; unit: string }
  weights: Record<string, number>
  models: Record<string, (number | null)[]>
  blended: DailyBlendedPoint[]
}

export type WeatherAdvisory = {
  date: string
  variable_id: VarKey
  level: AdvisoryLevel
  category: string
  terrain_regime: TerrainRegime
  forecast_value: number
  unit: string
  threshold_value: number
  baseline_value?: number | null
  departure?: number | null
  trigger_basis: string
  models_exceeding?: number | null
  total_available_models?: number | null
  summary: string
  methodology_note: string
}

export type DailyDisagreementPoint = {
  date: string
  available_models: number
  spread: number | null
  ai_nwp_divergence: number | null
  outlier_models: string[]
  disagreement_level: DisagreementLevel | null
}

export type VariableDisagreementSummary = {
  variable_id: string
  peak_disagreement_date: string | null
  peak_spread: number | null
  mean_spread: number | null
  overall_level: DisagreementLevel | null
  most_frequent_outliers: string[]
  outlier_counts: Record<string, number>
  mean_ai_nwp_divergence: number | null
  daily: DailyDisagreementPoint[]
}

export type ClimatologyAnomalySummary = {
  variable_id: string
  station_code: string
  station_name: string
  station_distance_km: number
  season: string
  source: string
  sample_count: number
  mean: number
  std: number
  p90: number
  forecast_mean: number | null
  forecast_peak: number | null
  anomaly_vs_mean: number | null
  peak_anomaly_vs_mean: number | null
  z_score: number | null
  exceeds_p90_days: number
  reference_note: string
}

export type VariableExplanation = {
  variable_id: string
  blending_method: ForecastBlendingMethod
  top_model_id: string | null
  top_model_name: string | null
  top_model_weight: number
  weight_concentration_hhi: number
  bias_correction_applied?: number | null
  mean_uncertainty_width_80?: number | null
  headline: string
}

export type ForecastIntelligence = {
  terrain_regime: TerrainRegime
  nearest_macro_region?: string | null
  advisories: WeatherAdvisory[]
  disagreement: Record<string, VariableDisagreementSummary>
  anomalies?: Record<string, ClimatologyAnomalySummary> | null
  explanations: Record<string, VariableExplanation>
}

export type ForecastApiResponse = {
  latitude: number
  longitude: number
  elevation: number | null
  timezone: string | null
  retrieved_at: string
  forecast_days: number
  dates: string[]
  blending_method: ForecastBlendingMethod
  variables: Record<VarKey, VariableForecastApi>
  intelligence?: ForecastIntelligence | null
}

export type ForecasterVerificationRow = {
  forecaster_id: string
  forecaster_name: string
  kind: 'model' | 'ensemble_baseline' | 'blended'
  sample_count: number
  rmse: number | null
  mae: number | null
  mbe: number | null
  correlation: number | null
}

export type VerificationSummaryResponse = {
  variable: { id: string; api_key: string; label: string; unit: string }
  observation_source: string
  forecast_provider: string | null
  forecast_providers: string[]
  matched_date_min: string | null
  matched_date_max: string | null
  sample_count: number
  filters: Record<string, unknown>
  forecasters: ForecasterVerificationRow[]
}

export type MLMethodMetricsRow = {
  method: BenchmarkMethodId
  sample_count: number
  rmse: number | null
  mae: number | null
  mbe: number | null
  correlation: number | null
}

export type MLStratifiedMetrics = {
  key: string
  sample_count: number
  methods: MLMethodMetricsRow[]
}

export type SimplexWeightEntry = {
  scope: 'global' | 'region_lead_bucket'
  macro_region: string | null
  lead_bucket: string | null
  sample_count: number
  bias: number
  weights: Record<string, number>
}

export type VariableMLBenchmark = {
  variable: { id: string; api_key: string; label: string; unit: string }
  full_train_samples: number
  out_of_sample_samples: number
  overall: MLMethodMetricsRow[]
  by_season: MLStratifiedMetrics[]
  by_lead_time: MLStratifiedMetrics[]
  learned_simplex_weights: SimplexWeightEntry[]
}

export type MLBenchmarkResponse = {
  model_version: string
  trained_at_utc: string
  forecast_provider: string
  observation_source: string
  dataset_date_min: string
  dataset_date_max: string
  evaluation_date_min: string
  evaluation_date_max: string
  min_train_days: number
  purge_gap_days: number
  test_window_days: number
  fold_count: number
  variables: Record<VarKey, VariableMLBenchmark>
}

export type UncertaintySliceMetrics = {
  lead_bucket: string
  sample_count: number
  raw_spread_coverage: number | null
  coverage_80: number | null
  mean_width_80: number | null
  coverage_95: number | null
  mean_width_95: number | null
  pinball_loss_80: number | null
}

export type MethodUncertaintyCalibration = {
  method: ForecastBlendingMethod
  selected_variant: 'conformal_residual_quantiles' | 'conformal_spread_scaled'
  overall: UncertaintySliceMetrics
  by_lead_bucket: UncertaintySliceMetrics[]
}

export type VariableUncertaintyCalibration = {
  variable: { id: string; api_key: string; label: string; unit: string }
  methods: Record<string, MethodUncertaintyCalibration>
}

export type UncertaintyCalibrationResponse = {
  model_version: string
  calibrated_at_utc: string
  forecast_provider: string
  observation_source: string
  evaluation_date_min: string
  evaluation_date_max: string
  purge_gap_days: number
  variables: Record<VarKey, VariableUncertaintyCalibration>
}

export class ApiHttpError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ApiHttpError'
  }
}

export async function extractErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown }
    if (typeof body?.detail === 'string' && body.detail.trim()) return body.detail
    if (Array.isArray(body?.detail) && body.detail.length > 0) {
      const messages = body.detail
        .map((item) =>
          typeof item === 'object' && item !== null && 'msg' in item && typeof item.msg === 'string'
            ? item.msg
            : null
        )
        .filter((msg): msg is string => Boolean(msg))
      if (messages.length > 0) return messages.join('; ')
    }
  } catch {
    // Fall back to HTTP status text when body is non-JSON.
  }
  return `Meridian API returned HTTP ${response.status}.`
}

export async function apiFetchJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, { signal })
  if (!response.ok) {
    throw new ApiHttpError(await extractErrorDetail(response))
  }
  return (await response.json()) as T
}

export function fetchGeocode(query: string, signal?: AbortSignal): Promise<GeocodeApiResponse> {
  return apiFetchJson<GeocodeApiResponse>(
    `/api/v1/weather/geocode?name=${encodeURIComponent(query)}&count=6&language=en`,
    signal
  )
}

export function fetchLiveForecast(
  latitude: number,
  longitude: number,
  blendingMethod: ForecastBlendingMethod = 'consensus_mad_baseline',
  forecastDays = 7,
  signal?: AbortSignal
): Promise<ForecastApiResponse> {
  return apiFetchJson<ForecastApiResponse>(
    `/api/v1/weather/forecast?latitude=${latitude}&longitude=${longitude}&forecast_days=${forecastDays}&blending_method=${blendingMethod}`,
    signal
  )
}

export function fetchVerificationSummary(
  variable: VarKey,
  season?: string | null,
  signal?: AbortSignal
): Promise<VerificationSummaryResponse> {
  const seasonParam = season && season !== 'All' ? `&season=${encodeURIComponent(season)}` : ''
  return apiFetchJson<VerificationSummaryResponse>(
    `/api/v1/verification/summary?variable=${variable}&provider=open_meteo_previous_runs${seasonParam}`,
    signal
  )
}

export function fetchMLBenchmark(signal?: AbortSignal): Promise<MLBenchmarkResponse> {
  return apiFetchJson<MLBenchmarkResponse>('/api/v1/verification/ml-benchmark', signal)
}

export function fetchUncertaintyCalibration(
  signal?: AbortSignal
): Promise<UncertaintyCalibrationResponse> {
  return apiFetchJson<UncertaintyCalibrationResponse>(
    '/api/v1/verification/uncertainty-calibration',
    signal
  )
}
