import { useEffect, useId, useMemo, useState } from 'react'
import { Analysis } from './Analysis'
import { Contact, NotFound, PagerFooter, Team } from './Pages'
import { Sidebar, useRoute } from './Sidebar'
import {
  ApiHttpError,
  BENCHMARK_STATIONS,
  LIVE_MODELS,
  METHOD_LABELS,
  VARS,
  fetchGeocode,
  fetchLiveForecast,
  fetchMLBenchmark,
  fetchUncertaintyCalibration,
  fetchVerificationSummary,
  type ForecastApiResponse,
  type LiveModelId,
  type MLBenchmarkResponse,
  type Place,
  type UncertaintyCalibrationResponse,
  type VarKey,
  type VerificationSummaryResponse,
} from './api'
import { APPS, BENEFITS, FEAS, FLOW, HERO_IMG } from './data'

type AsyncState<T> = {
  data: T | null
  status: 'loading' | 'ok' | 'error'
  error: string | null
}

function useAsyncQuery<T>(loader: (signal: AbortSignal) => Promise<T>, depsKey: string): AsyncState<T> {
  const [state, setState] = useState<AsyncState<T>>({ data: null, status: 'loading', error: null })
  useEffect(() => {
    const controller = new AbortController()
    setState((prev) => ({ data: prev.data, status: 'loading', error: null }))
    loader(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setState({ data, status: 'ok', error: null })
        }
      })
      .catch((err: unknown) => {
        if (err instanceof Error && err.name === 'AbortError') return
        const message =
          err instanceof ApiHttpError
            ? err.message
            : 'Backend API is unreachable. Ensure Uvicorn is running on port 8000.'
        setState({ data: null, status: 'error', error: message })
      })
    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [depsKey])
  return state
}

function Pill({
  opts,
  v,
  set,
  disabled = false,
}: {
  opts: { id: string; label: string }[]
  v: string
  set: (s: string) => void
  disabled?: boolean
}) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {opts.map((o) => (
        <button
          type="button"
          key={o.id}
          aria-pressed={o.id === v}
          aria-disabled={disabled}
          onClick={() => !disabled && set(o.id)}
          className={`rounded-full border px-3.5 py-1.5 text-sm transition ${
            disabled
              ? 'cursor-not-allowed border-line text-faint opacity-50'
              : o.id === v
                ? 'border-paper bg-paper text-ink'
                : 'border-line text-dim hover:border-paper/30 hover:text-paper'
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

function Section({
  id,
  index,
  kicker,
  title,
  children,
  className = '',
}: {
  id: string
  index: string
  kicker: string
  title: React.ReactNode
  children: React.ReactNode
  className?: string
}) {
  return (
    <section id={id} className={`px-5 py-24 md:px-10 lg:py-32 ${className}`}>
      <div className="mx-auto max-w-[1320px]">
        <div className="mb-14 grid gap-6 lg:grid-cols-[220px_1fr]">
          <div className="label flex gap-3 pt-3">
            <span className="text-saffron">{index}</span>
            <span>{kicker}</span>
          </div>
          <h2 className="font-display text-[clamp(2.4rem,5vw,4.6rem)] leading-[0.95] tracking-[-0.01em]">
            {title}
          </h2>
        </div>
        {children}
      </div>
    </section>
  )
}

type ConsoleCity = {
  id: string
  name: string
  subtitle: string
  latitude: number
  longitude: number
}

const CONSOLE_CITIES_KEY = 'meridian.overview.cities.v1'
const CONSOLE_ACTIVE_CITY_KEY = 'meridian.overview.activeCityId.v1'
const MAX_CONSOLE_CITIES = 6

const DEFAULT_CONSOLE_CITIES: ConsoleCity[] = BENCHMARK_STATIONS.map((s) => ({
  id: s.id,
  name: s.city,
  subtitle: s.region,
  latitude: s.latitude,
  longitude: s.longitude,
}))

function isValidConsoleCity(item: unknown): item is ConsoleCity {
  if (typeof item !== 'object' || item === null) return false
  const c = item as Record<string, unknown>
  return (
    typeof c.id === 'string' &&
    c.id.trim().length > 0 &&
    typeof c.name === 'string' &&
    c.name.trim().length > 0 &&
    typeof c.subtitle === 'string' &&
    typeof c.latitude === 'number' &&
    Number.isFinite(c.latitude) &&
    c.latitude >= -90 &&
    c.latitude <= 90 &&
    typeof c.longitude === 'number' &&
    Number.isFinite(c.longitude) &&
    c.longitude >= -180 &&
    c.longitude <= 180
  )
}

function loadStoredConsoleCities(): ConsoleCity[] {
  try {
    const raw = window.localStorage.getItem(CONSOLE_CITIES_KEY)
    if (!raw) return DEFAULT_CONSOLE_CITIES
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return DEFAULT_CONSOLE_CITIES
    const valid = parsed.filter(isValidConsoleCity).slice(0, MAX_CONSOLE_CITIES)
    return valid.length > 0 ? valid : DEFAULT_CONSOLE_CITIES
  } catch {
    return DEFAULT_CONSOLE_CITIES
  }
}

function loadStoredActiveCityId(cities: ConsoleCity[]): string {
  try {
    const saved = window.localStorage.getItem(CONSOLE_ACTIVE_CITY_KEY)
    if (saved && cities.some((c) => c.id === saved)) return saved
  } catch {
    // Ignore storage read errors in restricted contexts.
  }
  return cities[0].id
}

function formatPlaceSubtitle(place: Place): string {
  const parts = [place.admin1, place.country].filter((p): p is string => Boolean(p && p.trim()))
  return parts.join(', ') || `${place.latitude.toFixed(2)}°, ${place.longitude.toFixed(2)}°`
}

function isDuplicateCity(existing: ConsoleCity[], candidate: Place): boolean {
  const normName = candidate.name.trim().toLowerCase()
  const latKey = candidate.latitude.toFixed(2)
  const lonKey = candidate.longitude.toFixed(2)
  return existing.some(
    (c) =>
      c.name.trim().toLowerCase() === normName ||
      (c.latitude.toFixed(2) === latKey && c.longitude.toFixed(2) === lonKey)
  )
}

function Console() {
  const [cities, setCities] = useState<ConsoleCity[]>(() => loadStoredConsoleCities())
  const [activeCityId, setActiveCityId] = useState<string>(() =>
    loadStoredActiveCityId(loadStoredConsoleCities())
  )
  const [varKey, setVarKey] = useState<'temp' | 'rain'>('temp')
  const [editing, setEditing] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [hits, setHits] = useState<Place[]>([])
  const [searchNotice, setSearchNotice] = useState<string | null>(null)
  const searchInputId = useId()

  const activeCity = cities.find((c) => c.id === activeCityId) ?? cities[0]

  useEffect(() => {
    try {
      window.localStorage.setItem(CONSOLE_CITIES_KEY, JSON.stringify(cities))
    } catch {
      // Ignore storage write errors in restricted contexts.
    }
  }, [cities])

  useEffect(() => {
    try {
      window.localStorage.setItem(CONSOLE_ACTIVE_CITY_KEY, activeCity.id)
    } catch {
      // Ignore storage write errors in restricted contexts.
    }
  }, [activeCity.id])

  useEffect(() => {
    if (!editing || searchQuery.trim().length < 2) {
      setHits([])
      return
    }
    const controller = new AbortController()
    const timer = setTimeout(() => {
      fetchGeocode(searchQuery, controller.signal)
        .then((res) => setHits((res.results ?? []).slice(0, 6)))
        .catch(() => {
          if (!controller.signal.aborted) setHits([])
        })
    }, 250)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [editing, searchQuery])

  const { data, status, error } = useAsyncQuery<ForecastApiResponse>(
    (signal) =>
      fetchLiveForecast(activeCity.latitude, activeCity.longitude, 'adaptive_simplex_ml', 7, signal),
    `${activeCity.id}:${activeCity.latitude.toFixed(3)},${activeCity.longitude.toFixed(3)}`
  )

  const addPlace = (place: Place) => {
    if (cities.length >= MAX_CONSOLE_CITIES) {
      setSearchNotice(`Maximum ${MAX_CONSOLE_CITIES} cities saved. Remove one to add another.`)
      return
    }
    if (isDuplicateCity(cities, place)) {
      setSearchNotice(`${place.name} is already in your city list.`)
      return
    }
    const baseId = `custom:${place.latitude.toFixed(2)},${place.longitude.toFixed(2)}`
    const uniqueId = cities.some((c) => c.id === baseId) ? `${baseId}:${Date.now()}` : baseId
    const nextCity: ConsoleCity = {
      id: uniqueId,
      name: place.name.trim(),
      subtitle: formatPlaceSubtitle(place),
      latitude: place.latitude,
      longitude: place.longitude,
    }
    setCities((prev) => [...prev, nextCity])
    setActiveCityId(nextCity.id)
    setSearchQuery('')
    setHits([])
    setSearchNotice(null)
  }

  const setHomeCity = (cityId: string) => {
    setCities((prev) => {
      const target = prev.find((c) => c.id === cityId)
      if (!target) return prev
      return [target, ...prev.filter((c) => c.id !== cityId)]
    })
    setActiveCityId(cityId)
  }

  const removeCity = (cityId: string) => {
    if (cities.length <= 1) return
    const next = cities.filter((c) => c.id !== cityId)
    setCities(next)
    if (activeCityId === cityId) {
      setActiveCityId(next[0].id)
    }
    setSearchNotice(null)
  }

  const resetDefaultCities = () => {
    setCities(DEFAULT_CONSOLE_CITIES)
    setActiveCityId(DEFAULT_CONSOLE_CITIES[0].id)
    setSearchQuery('')
    setHits([])
    setSearchNotice(null)
  }

  const varForecast = data?.variables[varKey]
  const day0 = varForecast?.blended[0]
  const day0Models = LIVE_MODELS.map((m) => varForecast?.models[m.id]?.[0] ?? null)
  const day0Weights = LIVE_MODELS.map((m) => varForecast?.weights[m.id] ?? 0)
  const numericVals = day0Models.filter((x): x is number => x != null)
  const scaleMax = Math.max(...numericVals, day0?.blended ?? 0, varKey === 'rain' ? 1 : 5)

  const day0Alerts = useMemo(() => {
    if (!data) return null
    const r0 = data.variables.rain.blended[0]?.blended
    const t0 = data.variables.temp.blended[0]?.blended
    const w0 = data.variables.wind.blended[0]?.blended
    if (r0 != null && r0 >= 115.6) return { color: 'var(--color-storm)', label: 'Very heavy rainfall' }
    if (r0 != null && r0 >= 64.5) return { color: 'var(--color-saffron)', label: 'Heavy rainfall' }
    if (t0 != null && t0 >= 40) return { color: 'var(--color-saffron)', label: `Heat wave · ${t0.toFixed(1)}°C` }
    if (w0 != null && w0 >= 62) return { color: 'var(--color-saffron)', label: `Gale winds · ${w0.toFixed(0)} km/h` }
    return { color: 'var(--color-leaf)', label: 'Below IMD threshold' }
  }, [data])

  const decimals = 1
  const unit = VARS[varKey].unit
  const atLimit = cities.length >= MAX_CONSOLE_CITIES

  return (
    <div className="animate-rise relative overflow-hidden rounded-[22px] border border-line bg-ink-2/85 backdrop-blur-xl [animation-delay:250ms]">
      <div className="flex items-center justify-between border-b border-line px-5 py-3">
        <span className="label flex items-center gap-2">
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-tide" />
          Adaptive ML · live Open-Meteo
        </span>
        <div className="flex items-center gap-2">
          <div className="flex rounded-full border border-line p-0.5" role="group" aria-label="Preview variable">
            {(['temp', 'rain'] as const).map((k) => (
              <button
                type="button"
                key={k}
                aria-pressed={varKey === k}
                onClick={() => setVarKey(k)}
                className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] transition ${
                  varKey === k ? 'bg-paper text-ink' : 'text-dim hover:text-paper'
                }`}
              >
                {k === 'temp' ? 'Temp' : 'Rain'}
              </button>
            ))}
          </div>
          <span className="font-mono text-[11px] text-faint">Day 0</span>
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5 px-4 pt-3">
        {cities.map((c) => (
          <button
            type="button"
            key={c.id}
            aria-pressed={c.id === activeCity.id}
            onClick={() => setActiveCityId(c.id)}
            className={`rounded-full px-3 py-1 font-mono text-[11px] tracking-wide transition ${
              c.id === activeCity.id ? 'bg-paper text-ink' : 'text-dim hover:text-paper'
            }`}
          >
            {c.name}
          </button>
        ))}
      </div>

      {editing ? (
        <div className="px-5 pt-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="label">
              Personal cities · {cities.length}/{MAX_CONSOLE_CITIES}
            </span>
            <div className="flex items-center gap-3 font-mono text-[11px]">
              <button
                type="button"
                onClick={resetDefaultCities}
                className="text-dim underline decoration-line underline-offset-4 transition hover:text-paper"
              >
                Reset defaults
              </button>
              <button
                type="button"
                onClick={() => {
                  setEditing(false)
                  setSearchQuery('')
                  setHits([])
                  setSearchNotice(null)
                }}
                className="rounded-full border border-line px-3 py-1 text-paper transition hover:border-paper/40"
              >
                Done
              </button>
            </div>
          </div>

          <div className="relative mt-4">
            <label htmlFor={searchInputId} className="sr-only">
              Search and add a city
            </label>
            <input
              id={searchInputId}
              value={searchQuery}
              disabled={atLimit}
              onChange={(e) => {
                setSearchQuery(e.target.value)
                setSearchNotice(null)
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.nativeEvent.isComposing && e.keyCode !== 229) {
                  e.preventDefault()
                  const firstValid = hits.find((h) => !isDuplicateCity(cities, h))
                  if (firstValid) addPlace(firstValid)
                }
              }}
              placeholder={
                atLimit
                  ? 'Maximum 6 saved cities reached'
                  : 'Search and add a city (e.g. Kottayam, Tirupati)…'
              }
              autoComplete="off"
              className="w-full rounded-full border border-paper/20 bg-transparent px-4 py-2 text-xs text-paper outline-none transition placeholder:text-faint focus:border-saffron disabled:cursor-not-allowed disabled:opacity-50"
            />
            {hits.length > 0 && !atLimit && (
              <ul className="mt-2 max-h-44 overflow-y-auto rounded-2xl border border-line bg-ink-3 shadow-xl">
                {hits.map((h, idx) => {
                  const dup = isDuplicateCity(cities, h)
                  return (
                    <li key={`${h.latitude}-${h.longitude}-${idx}`} className="border-b border-line last:border-b-0">
                      <button
                        type="button"
                        disabled={dup}
                        onClick={() => addPlace(h)}
                        className="flex w-full items-center justify-between gap-3 px-4 py-2 text-left text-xs transition hover:bg-paper/5 disabled:cursor-not-allowed disabled:opacity-45"
                      >
                        <span className="truncate text-paper">
                          {h.name}
                          <span className="text-dim">{h.admin1 ? `, ${h.admin1}` : ''}</span>
                        </span>
                        <span className="shrink-0 font-mono text-[10px] text-faint">
                          {dup ? 'Added' : h.country ?? ''}
                        </span>
                      </button>
                    </li>
                  )
                })}
              </ul>
            )}
            {searchNotice && <p className="mt-2 text-xs text-saffron">{searchNotice}</p>}
          </div>

          <ul className="mt-4 divide-y divide-line rounded-xl border border-line bg-ink/35">
            {cities.map((c, idx) => (
              <li key={c.id} className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-xs">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="truncate font-medium text-paper">{c.name}</span>
                    {idx === 0 && (
                      <span className="rounded-full border border-line px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-tide">
                        Home
                      </span>
                    )}
                  </div>
                  <div className="truncate text-[11px] text-faint">{c.subtitle}</div>
                </div>
                <div className="flex shrink-0 items-center gap-2 font-mono text-[11px]">
                  {idx > 0 && (
                    <button
                      type="button"
                      onClick={() => setHomeCity(c.id)}
                      className="text-dim underline decoration-line underline-offset-4 transition hover:text-paper"
                    >
                      Set home
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={cities.length <= 1}
                    aria-label={`Remove ${c.name}`}
                    onClick={() => removeCity(c.id)}
                    className="rounded-full border border-line px-2 py-0.5 text-dim transition hover:border-paper/40 hover:text-paper disabled:cursor-not-allowed disabled:opacity-35"
                  >
                    ×
                  </button>
                </div>
              </li>
            ))}
          </ul>
        </div>
      ) : status === 'error' ? (
        <div className="px-5 py-16 text-center text-sm text-dim">{error}</div>
      ) : (
        <div className={status === 'loading' && !data ? 'opacity-50' : ''}>
          <div className="grid grid-cols-[1fr_auto] items-end gap-4 px-5 pt-6">
            <div>
              <div className="text-sm text-dim">
                {activeCity.name} · {activeCity.subtitle}
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="font-display text-7xl leading-none tabular-nums">
                  {day0?.blended != null ? day0.blended.toFixed(decimals) : '—'}
                </span>
                <span className="font-mono text-sm text-dim">{unit}</span>
              </div>
            </div>
            <div className="text-right">
              <div className="label">80% Conformal CI</div>
              <div className="font-mono text-lg text-tide tabular-nums">
                {day0?.uncertainty
                  ? `${day0.uncertainty.p10.toFixed(decimals)}–${day0.uncertainty.p90.toFixed(decimals)} ${unit}`
                  : '—'}
              </div>
            </div>
          </div>

          <div className="mt-6 space-y-2.5 px-5">
            {LIVE_MODELS.map((m, i) => {
              const val = day0Models[i]
              const weight = day0Weights[i]
              const barPct = val != null && scaleMax > 0 ? Math.max(0, Math.min(100, (val / scaleMax) * 100)) : 0
              const blendPct =
                day0?.blended != null && scaleMax > 0
                  ? Math.max(0, Math.min(100, (day0.blended / scaleMax) * 100))
                  : null
              return (
                <div
                  key={m.id}
                  className="grid grid-cols-[88px_1fr_44px_38px] items-center gap-3 font-mono text-[11px]"
                >
                  <span className="truncate text-dim">{m.name}</span>
                  <div className="relative h-[6px] rounded-full bg-paper/5">
                    <div
                      className="absolute inset-y-0 left-0 rounded-full transition-all duration-700"
                      style={{ width: `${barPct}%`, background: m.color, opacity: 0.85 }}
                    />
                    {blendPct != null && (
                      <div
                        className="absolute -top-1 h-[14px] w-px bg-saffron transition-all duration-700"
                        style={{ left: `${blendPct}%` }}
                      />
                    )}
                  </div>
                  <span className="text-right tabular-nums">{val != null ? val.toFixed(decimals) : '—'}</span>
                  <span className="text-right text-faint">
                    {data ? `${Math.round(weight * 100)}%` : '—'}
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      )}

      <div className="mt-6 flex items-center justify-between gap-3 border-t border-line px-5 py-4">
        <div className="flex items-center gap-2.5 text-sm">
          <span
            className="h-2.5 w-2.5 rounded-sm"
            style={{ background: day0Alerts?.color ?? 'var(--faint)' }}
          />
          {day0Alerts?.label ?? (status === 'error' ? 'Forecast unavailable' : 'Fetching forecast…')}
        </div>
        <div className="flex items-center gap-3 font-mono text-[11px] text-faint">
          <span>{data?.dates[0] ?? activeCity.subtitle}</span>
          <button
            type="button"
            aria-expanded={editing}
            onClick={() => {
              setEditing((prev) => !prev)
              setSearchQuery('')
              setHits([])
              setSearchNotice(null)
            }}
            className={`rounded-full border px-3 py-1 font-mono text-[11px] transition ${
              editing
                ? 'border-paper bg-paper text-ink'
                : 'border-saffron/45 bg-saffron/10 text-saffron hover:border-saffron hover:bg-saffron/15'
            }`}
          >
            {editing ? 'Done' : 'Edit list'}
          </button>
        </div>
      </div>
    </div>
  )
}

function Hero() {
  const { data: mlBench } = useAsyncQuery<MLBenchmarkResponse>((signal) => fetchMLBenchmark(signal), 'hero-bench')

  const bestGainPct = useMemo(() => {
    if (!mlBench) return null
    const gains = (['rain', 'temp', 'wind'] as VarKey[])
      .map((vk) => {
        const rows = mlBench.variables[vk]?.overall
        const mad = rows?.find((r) => r.method === 'consensus_mad_baseline')?.rmse
        const ml = rows?.find((r) => r.method === 'adaptive_simplex_ml')?.rmse
        if (mad == null || ml == null || mad <= 0) return null
        return ((ml - mad) / mad) * 100
      })
      .filter((x): x is number => x != null)
    if (!gains.length) return null
    return Math.min(...gains)
  }, [mlBench])

  const oosSamples = mlBench?.variables.rain?.out_of_sample_samples

  const kpis = [
    [
      bestGainPct != null ? `${bestGainPct.toFixed(1)}%` : '—',
      'Peak OOS wind RMSE gain vs. MAD',
    ],
    ['6', 'Physical, ensemble & AI sources'],
    ['0–144 h', '7-day horizon · 5 Indian cities'],
    [
      oosSamples != null ? oosSamples.toLocaleString() : '—',
      'OOS rows/var · 2026 ERA5',
    ],
  ]

  return (
    <section id="top" className="relative isolate min-h-[100svh] overflow-hidden px-5 pb-16 pt-28 md:px-10 lg:pt-20">
      <img
        src={HERO_IMG}
        alt="Monsoon cloud bank lit by low golden sunlight"
        className="absolute inset-0 -z-20 h-full w-full object-cover"
        style={{ opacity: 'var(--hero-img)' }}
      />
      <div className="absolute inset-0 -z-10 bg-[linear-gradient(180deg,color-mix(in_srgb,var(--ink)_55%,transparent),color-mix(in_srgb,var(--ink)_35%,transparent)_40%,var(--ink))]" />
      <div className="isobars absolute inset-0 -z-10 opacity-70" />
      <div className="mx-auto grid max-w-[1320px] items-end gap-14 lg:grid-cols-[1.25fr_1fr] lg:gap-20">
        <div className="animate-rise">
          <div className="label mb-8 flex flex-wrap gap-x-5 gap-y-2">
            <span className="text-saffron">Forecast intelligence</span>
            <span>Disaster management</span>
            <span>India</span>
          </div>
          <h1 className="font-display text-[clamp(3.2rem,8.4vw,8rem)] leading-[0.88] tracking-[-0.02em]">
            Six forecasts
            <br />
            disagree. <em className="text-saffron">One</em>
            <br />
            tells you why.
          </h1>
          <p className="mt-10 max-w-[34rem] text-lg leading-relaxed text-paper/75">
            Meridian is a hybrid AI–NWP blending system. It learns where and at which forecast horizon
            each model is trustworthy — then fuses them into a calibrated forecast for India.
          </p>
          <div className="mt-10 flex flex-wrap items-center gap-4">
            <a
              href="#/weighting"
              className="group rounded-full bg-paper px-6 py-3 text-sm font-medium text-ink transition hover:bg-saffron"
            >
              Open the weighting engine{' '}
              <span className="inline-block transition group-hover:translate-x-1">→</span>
            </a>
            <a
              href="#/system"
              className="px-2 py-3 text-sm text-paper/70 underline decoration-paper/20 underline-offset-8 transition hover:text-paper hover:decoration-saffron"
            >
              How the blend works
            </a>
          </div>
        </div>
        <Console />
      </div>
      <div className="mx-auto mt-20 grid max-w-[1320px] grid-cols-2 gap-px overflow-hidden rounded-2xl border border-line bg-line md:grid-cols-4">
        {kpis.map(([v, l]) => (
          <div key={l} className="bg-ink/90 px-6 py-6">
            <div className="font-display text-4xl">{v}</div>
            <div className="mt-1 text-sm text-dim">{l}</div>
          </div>
        ))}
      </div>
    </section>
  )
}

function Gap() {
  const items = [
    'Single models perform well in some regions, but not all',
    'Static averaging ignores context',
    'Regional & lead-time skill varies significantly',
    'Operations need adaptive, explainable, calibrated blending',
  ]
  return (
    <div className="border-y border-line bg-ink-2 py-5">
      <div className="mx-auto flex max-w-[1320px] flex-col gap-4 px-5 md:flex-row md:items-center md:gap-10 md:px-10">
        <span className="label shrink-0 text-storm">The existing gap</span>
        <div className="grid flex-1 gap-3 text-sm text-paper/80 sm:grid-cols-2 lg:grid-cols-4">
          {items.map((t, i) => (
            <div key={t} className="flex gap-3">
              <span className="font-mono text-faint">{String(i + 1).padStart(2, '0')}</span>
              {t}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

function Problem() {
  const rows = [
    [
      'Different models show varying skill',
      'Adaptive multi-model blending instead of single-model reliance',
    ],
    ['Skill varies by region', 'Region-specific simplex weighting across Indian climates'],
    [
      'Skill varies by lead horizon',
      'Dynamic weights conditioned on 0–1 d, 2–3 d and 4–6 d lead buckets',
    ],
    [
      'Raw model min/max spread undercovers extremes',
      'Split-conformal 80% and 95% intervals calibrated out-of-sample',
    ],
    [
      'Lack of confidence in any single model',
      'Explainable forecasts with model contribution and ERA5 verification',
    ],
  ]
  return (
    <Section
      id="problem"
      index="§ 01"
      kicker="Problem → Solution"
      title={
        <>
          No model is right everywhere.
          <br />
          <span className="text-dim">So stop picking one.</span>
        </>
      }
    >
      <div className="lg:ml-[244px]">
        {rows.map(([p, s], i) => (
          <div
            key={p}
            className="group grid items-baseline gap-2 border-t border-line py-6 transition-colors hover:bg-paper/[0.02] md:grid-cols-[48px_1fr_40px_1.2fr] md:gap-6"
          >
            <span className="font-mono text-xs text-faint">{String(i + 1).padStart(2, '0')}</span>
            <span className="text-lg text-dim line-through decoration-storm/50 decoration-1">
              {p}
            </span>
            <span className="hidden text-saffron transition group-hover:translate-x-1 md:block">
              →
            </span>
            <span className="font-display text-2xl leading-tight md:text-[1.7rem]">{s}</span>
          </div>
        ))}
      </div>
    </Section>
  )
}

type ModelExplainerEntry = {
  typeLabel: 'Physics' | 'AI / ML'
  origin: string
  whatItDoes: string
  whyHere: string
}

const SIX_MODEL_EXPLAINERS: Record<LiveModelId, ModelExplainerEntry> = {
  ecmwf_ifs025: {
    typeLabel: 'Physics',
    origin: 'Europe · ECMWF',
    whatItDoes:
      "The world's benchmark physics simulator—solves real equations of air, heat, and moisture across the atmosphere.",
    whyHere:
      "Acts as Meridian's reliable anchor, especially for short-range (Days 0–1) temperature and wind.",
  },
  ecmwf_aifs025_single: {
    typeLabel: 'AI / ML',
    origin: 'Europe · ECMWF',
    whatItDoes:
      'Trained on decades of past global weather instead of running slow physics equations step by step.',
    whyHere:
      "Strongest at 4–6 day outlooks and heavy monsoon rainfall—outperforming classical physics models during India's 2026 monsoon.",
  },
  gfs_seamless: {
    typeLabel: 'Physics',
    origin: 'United States · NOAA',
    whatItDoes: "America's flagship open global physics model, refreshed four times every day.",
    whyHere:
      'Prevents Europe-only bias by adding an independent US atmospheric setup and data-assimilation system.',
  },
  icon_seamless: {
    typeLabel: 'Physics',
    origin: 'Germany · DWD',
    whatItDoes:
      'Uses a triangular mesh across the globe instead of a standard square grid, capturing sharp vertical air motion cleanly.',
    whyHere: 'Adds strong day-to-day temperature and post-monsoon stability.',
  },
  ukmo_seamless: {
    typeLabel: 'Physics',
    origin: 'United Kingdom · Met Office',
    whatItDoes:
      "Uses the Unified Model physics core—the same modeling family adapted by India's NCMRWF (NCUM).",
    whyHere:
      "Brings sharp coastal wind and tropical dynamics; Meridian's weighting reins in its occasional heavy-rain spikes.",
  },
  jma_seamless: {
    typeLabel: 'Physics',
    origin: 'Japan · JMA',
    whatItDoes:
      'Built with decades of focus on Asian monsoons, humid maritime air, and tropical cyclones.',
    whyHere: 'Adds an Asian-basin perspective alongside European and American models.',
  },
}

function Flow() {
  const [a, setA] = useState(2)
  const f = FLOW[a]
  return (
    <Section
      id="flow"
      index="§ 02"
      kicker="Proposed solution"
      title={
        <>
          From six sources
          <br />
          to one <em>consensus.</em>
        </>
      }
    >
      <div className="grid grid-cols-5 gap-1.5">
        {FLOW.map((x, i) => (
          <button
            type="button"
            key={x.n}
            aria-pressed={i === a}
            onClick={() => setA(i)}
            className={`group relative overflow-hidden rounded-xl border px-3 py-4 text-left transition md:px-5 md:py-6 ${
              i === a ? 'border-saffron/60 bg-saffron/[0.07]' : 'border-line hover:border-paper/25'
            }`}
          >
            <div className={`font-mono text-xs ${i === a ? 'text-saffron' : 'text-faint'}`}>
              {x.n}
            </div>
            <div className="mt-6 hidden text-base font-medium md:block">{x.title}</div>
            <div className="label mt-1 hidden md:block">{x.sub}</div>
            <div
              className={`absolute bottom-0 left-0 h-[2px] bg-saffron transition-all duration-500 ${
                i <= a ? 'w-full' : 'w-0'
              }`}
            />
          </button>
        ))}
      </div>
      <div
        key={a}
        className="animate-rise mt-4 grid gap-10 rounded-2xl border border-line bg-ink-2 p-8 md:p-12 lg:grid-cols-[1fr_1.3fr]"
      >
        <div>
          <div className="label">Stage {f.n} / 05</div>
          <h3 className="mt-4 font-display text-5xl">{f.title}</h3>
          <p className="mt-6 max-w-sm text-dim">{f.note}</p>
        </div>
        <ul className="grid gap-px self-start overflow-hidden rounded-xl bg-line sm:grid-cols-2">
          {f.items.map((it) => (
            <li key={it} className="bg-ink-2 p-5 text-[15px] leading-snug">
              <span className="mb-3 block h-1 w-4 bg-saffron" />
              {it}
            </li>
          ))}
        </ul>
      </div>

      <div className="mt-16 border-t border-line pt-14 md:mt-20 md:pt-16">
        <div className="label">The six sources</div>
        <h3 className="mt-4 font-display text-[clamp(2rem,3.8vw,3.1rem)] leading-[1.02] tracking-[-0.01em]">
          Meet the six weather models.
        </h3>
        <p className="mt-4 max-w-2xl text-[15px] leading-relaxed text-dim">
          Meridian combines five physics models—which simulate Earth&apos;s atmosphere using real
          physics equations—with one AI model that learns patterns from decades of past weather,
          because agencies in Europe, the United States, Germany, the United Kingdom, and Japan
          each see India&apos;s weather differently.
        </p>

        <div className="mt-10 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {LIVE_MODELS.map((model) => {
            const info = SIX_MODEL_EXPLAINERS[model.id]
            const isAI = info.typeLabel === 'AI / ML'
            return (
              <article
                key={model.id}
                className="flex flex-col justify-between gap-5 rounded-2xl border border-line bg-ink-2 p-6"
              >
                <div>
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-center gap-2.5">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ background: model.color }}
                      />
                      <h4 className="text-base font-medium tracking-tight text-paper">
                        {model.name}
                      </h4>
                    </div>
                    <span
                      className={`shrink-0 rounded-full border px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider ${
                        isAI
                          ? 'border-tide/40 bg-tide/10 text-tide'
                          : 'border-line text-dim'
                      }`}
                    >
                      {info.typeLabel}
                    </span>
                  </div>
                  <div className="mt-1.5 font-mono text-xs text-faint">{info.origin}</div>

                  <div className="mt-5 space-y-3.5 text-sm leading-relaxed">
                    <div>
                      <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-faint">
                        What it does
                      </div>
                      <p className="mt-1 text-paper/90">{info.whatItDoes}</p>
                    </div>
                    <div>
                      <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-faint">
                        Why it&apos;s here
                      </div>
                      <p className="mt-1 text-dim">{info.whyHere}</p>
                    </div>
                  </div>
                </div>

                <div className="border-t border-line pt-3 font-mono text-[11px] text-faint">
                  {model.id}
                </div>
              </article>
            )
          })}
        </div>
      </div>
    </Section>
  )
}

const WEIGHT_VAR_OPTS = (Object.keys(VARS) as VarKey[]).map((k) => ({ id: k, label: VARS[k].label }))
const REGION_OPTS = [
  { id: 'Global', label: 'Global' },
  { id: 'North-East', label: 'North-East' },
  { id: 'West coast', label: 'West coast' },
  { id: 'East coast', label: 'East coast' },
  { id: 'Indo-Gangetic', label: 'Indo-Gangetic' },
  { id: 'Peninsula', label: 'Peninsula' },
]
const LEAD_BUCKET_OPTS = [
  { id: '0-1', label: '0–1 d (0–24 h)' },
  { id: '2-3', label: '2–3 d (48–72 h)' },
  { id: '4-6', label: '4–6 d (96–144 h)' },
]

const LEAD_PLAIN_LABELS: Record<string, string> = {
  '0-1': 'today & tomorrow',
  '2-3': '2–3 days ahead',
  '4-6': '4–6 days ahead',
}

const BIAS_ADJECTIVES: Record<VarKey, { tooLow: string; tooHigh: string }> = {
  rain: { tooLow: 'dry', tooHigh: 'wet' },
  temp: { tooLow: 'cool', tooHigh: 'warm' },
  wind: { tooLow: 'calm', tooHigh: 'windy' },
}

function buildPlainEnglishReadout(
  varKey: VarKey,
  region: string,
  leadBucket: string,
  entry: { weights: Record<string, number>; bias: number; sample_count: number }
): string {
  const unit = VARS[varKey].unit
  const varName = VARS[varKey].label.toLowerCase()
  const horizonPhrase = region === 'Global' ? 'across all forecast days' : LEAD_PLAIN_LABELS[leadBucket] ?? `${leadBucket} d`
  const regionPhrase =
    region === 'Global' ? 'across all five Indian benchmark cities' : `in ${region}`

  const ranked = LIVE_MODELS.map((m) => ({
    name: m.name,
    pct: (entry.weights[m.id] ?? 0) * 100,
  })).sort((a, b) => b.pct - a.pct)

  const top1 = ranked[0]
  const top2 = ranked[1]
  const pct1 = top1.pct.toFixed(1)
  const pct2 = top2.pct.toFixed(1)
  const sumPct = (top1.pct + top2.pct).toFixed(1)

  const weightPhrase =
    top1.pct >= 75
      ? `relies almost entirely on ${top1.name} (${pct1}%)`
      : `relies mostly on ${top1.name} (${pct1}%) and ${top2.name} (${pct2}%), giving them ${sumPct}% of the final vote`

  let biasPhrase: string
  if (Math.abs(entry.bias) < 0.05) {
    biasPhrase =
      'with virtually no bias adjustment because the blended models were already well-centered here'
  } else {
    const absBias = Math.abs(entry.bias).toFixed(2)
    const { tooLow, tooHigh } = BIAS_ADJECTIVES[varKey]
    if (entry.bias > 0) {
      biasPhrase = `then nudges the result up by +${absBias} ${unit} because the combined models historically ran slightly too ${tooLow} here`
    } else {
      biasPhrase = `then nudges the result down by -${absBias} ${unit} because the combined models historically ran slightly too ${tooHigh} here`
    }
  }

  return `For ${varName} forecasts ${horizonPhrase} ${regionPhrase}, Meridian ${weightPhrase}, ${biasPhrase} (learned from ${entry.sample_count.toLocaleString()} past forecast checks in 2026).`
}

function Engine() {
  const [varKey, setVarKey] = useState<VarKey>('temp')
  const [region, setRegion] = useState('North-East')
  const [leadBucket, setLeadBucket] = useState('0-1')
  const { data, status, error } = useAsyncQuery<MLBenchmarkResponse>(
    (signal) => fetchMLBenchmark(signal),
    'engine-bench'
  )

  const entry = useMemo(() => {
    const entries = data?.variables[varKey]?.learned_simplex_weights
    if (!entries?.length) return null
    if (region === 'Global') {
      return entries.find((e) => e.scope === 'global') ?? entries[0]
    }
    return (
      entries.find(
        (e) =>
          e.scope === 'region_lead_bucket' &&
          e.macro_region === region &&
          e.lead_bucket === leadBucket
      ) ?? entries.find((e) => e.scope === 'global') ?? entries[0]
    )
  }, [data, varKey, region, leadBucket])

  const weights = LIVE_MODELS.map((m) => (entry ? (entry.weights[m.id] ?? 0) : 0))
  const maxW = Math.max(...weights, 0)
  const topIdx = maxW > 0 ? weights.indexOf(maxW) : 0
  const top = LIVE_MODELS[topIdx]
  const unit = VARS[varKey].unit
  const plainEnglishSummary = entry
    ? buildPlainEnglishReadout(varKey, region, leadBucket, entry)
    : null
  const activeSliceTag =
    region === 'Global'
      ? `${VARS[varKey].label} · Global · All leads`
      : `${VARS[varKey].label} · ${region} · ${leadBucket.replace('-', '–')} d`

  return (
    <Section
      id="engine"
      index="§ 03"
      kicker="Adaptive ML weighting"
      title={
        <>
          Weights learned from
          <br />
          <em className="text-tide">2026 verification.</em>
        </>
      }
      className="bg-ink-2 grain"
    >
      <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
        <div className="space-y-7 rounded-2xl border border-line bg-ink p-7">
          <div>
            <div className="label mb-3">Variable</div>
            <Pill opts={WEIGHT_VAR_OPTS} v={varKey} set={(s) => setVarKey(s as VarKey)} />
          </div>
          <div>
            <div className="label mb-3">Region</div>
            <Pill opts={REGION_OPTS} v={region} set={setRegion} />
          </div>
          <div>
            <div className="label mb-3 flex justify-between">
              <span>Lead horizon</span>
              <span className="text-paper">
                {region === 'Global' ? 'All leads' : `${leadBucket} d`}
              </span>
            </div>
            <Pill
              opts={LEAD_BUCKET_OPTS}
              v={leadBucket}
              set={setLeadBucket}
              disabled={region === 'Global'}
            />
            {region === 'Global' && (
              <p className="mt-2 font-mono text-[10px] text-faint">
                Global slice pools all regions & leads; pick a region to inspect per-horizon weights.
              </p>
            )}
          </div>
          <div className="border-t border-line pt-6 font-display text-3xl">
            F<sub className="font-mono text-xs">ml</sub> ={' '}
            <span className="text-tide">
              {entry ? `${entry.bias >= 0 ? '+' : ''}${entry.bias.toFixed(2)} ${unit}` : 'b'}
            </span>{' '}
            + <span className="text-saffron">Σ</span> w<sub className="font-mono text-xs">i</sub> · F
            <sub className="font-mono text-xs">i</sub>
            <p className="mt-3 font-sans text-sm text-dim">
              L2-regularized simplex weights conditioned on variable, Indian macro-region and lead
              bucket ({entry ? `n = ${entry.sample_count.toLocaleString()}` : 'loading…'}).
            </p>
            <p className="mt-2 font-mono text-[10px] text-faint">
              Trained on 2026 ERA5 reanalysis across 5 Indian benchmark stations (8-fold CV, 7-day
              purge gap).
            </p>
          </div>
        </div>

        <div className="flex flex-col rounded-2xl border border-line bg-ink p-7 md:p-10">
          {status === 'error' ? (
            <div className="flex flex-1 items-center justify-center py-20 text-center text-dim">
              {error}
            </div>
          ) : status === 'loading' && !entry ? (
            <div className="flex flex-1 items-center justify-center py-20">
              <span className="label animate-pulse">Loading M11 simplex weights…</span>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div>
                  <div className="label">Dominant contributor</div>
                  <div className="mt-2 font-display text-6xl" style={{ color: top.color }}>
                    {top.name}
                  </div>
                </div>
                <p className="max-w-xs text-sm text-dim">
                  Highest simplex weight for{' '}
                  <span className="text-paper">{VARS[varKey].label.toLowerCase()}</span> in{' '}
                  <span className="text-paper">{region}</span>
                  {region !== 'Global' && (
                    <>
                      {' '}
                      at <span className="text-paper">{leadBucket} d</span>
                    </>
                  )}{' '}
                  with learned bias offset{' '}
                  <span className="font-mono text-paper">
                    {entry ? `${entry.bias >= 0 ? '+' : ''}${entry.bias.toFixed(2)} ${unit}` : '—'}
                  </span>
                  .
                </p>
              </div>
              <div className="mt-10 flex h-14 overflow-hidden rounded-lg">
                {LIVE_MODELS.map((m, i) => (
                  <div
                    key={m.id}
                    className="transition-all duration-700 ease-out"
                    style={{ width: `${weights[i] * 100}%`, background: m.color }}
                    title={`${m.name} ${(weights[i] * 100).toFixed(1)}%`}
                  />
                ))}
              </div>
              <div className="mt-8 grid flex-1 gap-x-10 sm:grid-cols-2">
                {LIVE_MODELS.map((m, i) => (
                  <div
                    key={m.id}
                    className="flex items-center justify-between border-t border-line py-4"
                  >
                    <div className="flex items-center gap-3">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ background: m.color }}
                      />
                      <div>
                        <div className="text-[15px]">{m.name}</div>
                        <div className="label !text-[10px]">{m.kind}</div>
                      </div>
                    </div>
                    <span className="font-mono text-lg tabular-nums">
                      {(weights[i] * 100).toFixed(1)}
                      <span className="text-faint">%</span>
                    </span>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>

      <div className="mt-6 rounded-2xl border border-line bg-ink p-7 md:p-8">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="label text-saffron">In plain English</span>
          <span className="rounded-full border border-line px-3 py-0.5 font-mono text-[11px] text-dim">
            {activeSliceTag}
          </span>
        </div>
        {plainEnglishSummary ? (
          <p className="mt-4 max-w-4xl text-[15px] leading-relaxed text-paper/90 md:text-base">
            {plainEnglishSummary}
          </p>
        ) : status === 'error' ? (
          <p className="mt-4 text-sm text-dim">
            Live explanation unavailable until the weighting benchmark loads cleanly.
          </p>
        ) : (
          <p className="mt-4 font-mono text-xs text-faint">Translating learned weights…</p>
        )}
      </div>

      <div className="mt-6 grid gap-px overflow-hidden rounded-2xl border border-line bg-line md:grid-cols-3">
        {[
          [
            '01',
            'What the percentages mean',
            'All six models always split 100% of the final vote. Models that matched real 2026 Indian weather more closely earn a larger slice of the bar; less accurate ones automatically get less say.',
          ],
          [
            '02',
            'What the + / − adjustment does',
            'Even strong weather models can consistently run a bit too cool, too dry, or too windy in certain Indian regions. That small offset gently corrects the systematic drift.',
          ],
          [
            '03',
            'Why days ahead change the mix',
            'Short-range forecasts (today & tomorrow) often favor traditional physics models like ECMWF IFS, while 4–6 day outlooks often lean more on AI (ECMWF AIFS) as fine-scale physics becomes harder to predict.',
          ],
        ].map(([num, heading, body]) => (
          <div key={num} className="bg-ink p-7">
            <div className="label">
              <span className="mr-2 text-tide">{num}</span>
              <span>{heading}</span>
            </div>
            <p className="mt-3 text-sm leading-relaxed text-dim">{body}</p>
          </div>
        ))}
      </div>
    </Section>
  )
}

const SEASON_FILTERS = ['All', 'Winter', 'Pre-monsoon', 'Monsoon', 'Post-monsoon'] as const
type VerifyMetric = 'RMSE' | 'MAE' | 'Bias'

const SHORT_FORECASTER_LABELS: Record<string, string> = {
  ecmwf_ifs025: 'IFS',
  ecmwf_aifs025_single: 'AIFS',
  gfs_seamless: 'GFS',
  icon_seamless: 'ICON',
  ukmo_seamless: 'UKMO',
  jma_seamless: 'JMA',
  equal_weight_ensemble: 'Equal',
  consensus_mad_baseline: 'MAD',
}

function buildVerificationPlainEnglish(
  varKey: VarKey,
  metric: VerifyMetric,
  season: string,
  summary: VerificationSummaryResponse | null,
  activeMLVar: MLBenchmarkResponse['variables'][VarKey] | undefined,
  activeUncVar: UncertaintyCalibrationResponse['variables'][VarKey] | undefined
): string | null {
  if (!summary) return null

  const unit = VARS[varKey].unit
  const varLabel = VARS[varKey].label.toLowerCase()
  const seasonPhrase = season === 'All' ? 'across all seasons' : `during the ${season} season`

  const pickVal = (row: VerificationSummaryResponse['forecasters'][number]) =>
    metric === 'RMSE' ? row.rmse : metric === 'MAE' ? row.mae : row.mbe
  const distScore = (v: number) => (metric === 'Bias' ? Math.abs(v) : v)

  const validModels = summary.forecasters.filter(
    (f) => f.kind === 'model' && pickVal(f) != null
  )
  const ensembles = summary.forecasters.filter(
    (f) => f.kind !== 'model' && pickVal(f) != null
  )

  if (summary.sample_count === 0 || validModels.length === 0 || ensembles.length === 0) {
    return `No matched 2026 ${varLabel} forecasts are available ${seasonPhrase} yet (${summary.sample_count.toLocaleString()} rows in archive).`
  }

  const bestModel = [...validModels].sort(
    (a, b) => distScore(pickVal(a)!) - distScore(pickVal(b)!)
  )[0]
  const madRow = ensembles.find((f) => f.forecaster_id === 'consensus_mad_baseline')
  const eqRow = ensembles.find((f) => f.forecaster_id === 'equal_weight_ensemble')
  const bestEnsemble =
    madRow && eqRow
      ? distScore(pickVal(eqRow)!) < distScore(pickVal(madRow)!)
        ? eqRow
        : madRow
      : madRow ?? eqRow ?? ensembles[0]

  const bestModelVal = pickVal(bestModel)!
  const bestEnsVal = pickVal(bestEnsemble)!
  const scope = `${summary.sample_count.toLocaleString()} past 2026 ${varLabel} forecasts ${seasonPhrase}`

  let sentence1: string
  if (metric === 'Bias') {
    const { tooLow, tooHigh } = BIAS_ADJECTIVES[varKey]
    const describeLean = (val: number) => {
      if (Math.abs(val) < 0.005) return `almost centered (0.00 ${unit})`
      const sign = val >= 0 ? '+' : ''
      const dir = val > 0 ? `too ${tooHigh}` : `too ${tooLow}`
      return `${sign}${val.toFixed(2)} ${unit} (${dir})`
    }
    sentence1 = `Across ${scope}, measuring average lean (Bias — how much forecasts ran too high or too low), ${bestEnsemble.forecaster_name} leans ${describeLean(bestEnsVal)} versus ${describeLean(bestModelVal)} for ${bestModel.forecaster_name}.`
  } else {
    const metricPhrase =
      metric === 'RMSE'
        ? 'typical error score (RMSE, where big misses count extra)'
        : 'average miss (MAE)'
    sentence1 = `Across ${scope}, the ${metricPhrase} for ${bestEnsemble.forecaster_name} is ${bestEnsVal.toFixed(2)} ${unit} compared with ${bestModelVal.toFixed(2)} ${unit} for the top individual model (${bestModel.forecaster_name}).`
  }

  const simOOS = activeMLVar?.overall.find((r) => r.method === 'adaptive_simplex_ml')
  const madOOS = activeMLVar?.overall.find((r) => r.method === 'consensus_mad_baseline')
  const useMae = metric === 'MAE'
  const oosMetricLabel = useMae ? 'MAE' : 'RMSE'
  const simScore = useMae ? simOOS?.mae : simOOS?.rmse
  const madScore = useMae ? madOOS?.mae : madOOS?.rmse
  const simUnc = activeUncVar?.methods?.adaptive_simplex_ml?.overall

  if (
    activeMLVar &&
    simScore != null &&
    madScore != null &&
    madScore > 0 &&
    simUnc?.coverage_80 != null &&
    simUnc?.mean_width_80 != null
  ) {
    const improvementPct = ((madScore - simScore) / madScore) * 100
    const mlComparison =
      improvementPct > 0.05
        ? `cuts out-of-sample ${oosMetricLabel} by ${improvementPct.toFixed(1)}% vs Consensus MAD (${simScore.toFixed(2)} vs ${madScore.toFixed(2)} ${unit})`
        : improvementPct < -0.05
          ? `scores ${simScore.toFixed(2)} vs ${madScore.toFixed(2)} ${unit} for Consensus MAD on ${oosMetricLabel}`
          : `matches Consensus MAD out-of-sample ${oosMetricLabel} (${simScore.toFixed(2)} ${unit})`
    const cov80 = (simUnc.coverage_80 * 100).toFixed(1)
    const width80 = simUnc.mean_width_80.toFixed(1)
    const sentence2 = `On ${activeMLVar.out_of_sample_samples.toLocaleString()} unseen out-of-sample rows, Adaptive ML (Smart ML) ${mlComparison}, while its calibrated "Likely range" catches real weather ${cov80}% of the time within an average width of ${width80} ${unit}.`
    return `${sentence1} ${sentence2}`
  }

  return sentence1
}

function Verify() {
  const [varKey, setVarKey] = useState<VarKey>('rain')
  const [season, setSeason] = useState<string>('All')
  const [metric, setMetric] = useState<VerifyMetric>('RMSE')

  const summaryState = useAsyncQuery<VerificationSummaryResponse>(
    (signal) => fetchVerificationSummary(varKey, season, signal),
    `summary:${varKey}:${season}`
  )
  const mlBenchState = useAsyncQuery<MLBenchmarkResponse>(
    (signal) => fetchMLBenchmark(signal),
    'verify-ml-bench'
  )
  const uncState = useAsyncQuery<UncertaintyCalibrationResponse>(
    (signal) => fetchUncertaintyCalibration(signal),
    'verify-unc-cal'
  )

  const summary = summaryState.data
  const isBias = metric === 'Bias'
  const chartDecimals = varKey === 'rain' ? 2 : 2

  const orderedBars = useMemo(() => {
    if (!summary) return []
    const canonicalOrder = [
      'ecmwf_ifs025',
      'ecmwf_aifs025_single',
      'gfs_seamless',
      'icon_seamless',
      'ukmo_seamless',
      'jma_seamless',
      'equal_weight_ensemble',
      'consensus_mad_baseline',
    ]
    const byId = new Map(summary.forecasters.map((f) => [f.forecaster_id, f]))
    return canonicalOrder.map((id) => byId.get(id)).filter((x): x is NonNullable<typeof x> => Boolean(x))
  }, [summary])

  const barValues = orderedBars.map((row) =>
    metric === 'RMSE' ? row.rmse : metric === 'MAE' ? row.mae : row.mbe
  )
  const absMax = Math.max(
    ...barValues.map((v) => (v != null ? Math.abs(v) : 0)),
    isBias ? 0.4 : 1
  )
  const chartMax = absMax * 1.18
  const gridTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => frac * chartMax)

  // Real measured M11 OOS comparison for right-hand callout card.
  const activeMLVar = mlBenchState.data?.variables[varKey]
  const activeUncVar = uncState.data?.variables[varKey]

  const calloutStats = useMemo(() => {
    const mlRows = activeMLVar?.overall
    const madOOS = mlRows?.find((r) => r.method === 'consensus_mad_baseline')
    const simOOS = mlRows?.find((r) => r.method === 'adaptive_simplex_ml')
    const eqOOS = mlRows?.find((r) => r.method === 'equal_weight_ensemble')
    const bestRaw = summary?.forecasters
      .filter((f) => f.kind === 'model' && f.rmse != null)
      .sort((a, b) => (a.rmse ?? Infinity) - (b.rmse ?? Infinity))[0]

    if (isBias) {
      return {
        headline:
          simOOS?.mbe != null
            ? `${simOOS.mbe >= 0 ? '+' : ''}${simOOS.mbe.toFixed(2)}`
            : '—',
        text:
          simOOS?.mbe != null && madOOS?.mbe != null
            ? `Adaptive ML out-of-sample MBE (${VARS[varKey].unit}) vs ${madOOS.mbe >= 0 ? '+' : ''}${madOOS.mbe.toFixed(2)} for Consensus MAD across 8,365 verified points.`
            : 'Loading out-of-sample bias metrics…',
      }
    }

    const madVal = metric === 'RMSE' ? madOOS?.rmse : madOOS?.mae
    const simVal = metric === 'RMSE' ? simOOS?.rmse : simOOS?.mae
    const eqVal = metric === 'RMSE' ? eqOOS?.rmse : eqOOS?.mae
    if (madVal != null && simVal != null && madVal > 0) {
      const vsMadPct = ((simVal - madVal) / madVal) * 100
      const vsEqPct = eqVal != null && eqVal > 0 ? ((simVal - eqVal) / eqVal) * 100 : null
      return {
        headline: `${vsMadPct > 0 ? '+' : ''}${vsMadPct.toFixed(1)}%`,
        text: `Adaptive ML OOS ${metric} vs Consensus MAD (${simVal.toFixed(2)} vs ${madVal.toFixed(2)} ${VARS[varKey].unit})${
          vsEqPct != null ? `, and ${vsEqPct.toFixed(1)}% vs Equal-Weight` : ''
        }${
          bestRaw
            ? `. Strongest raw model in filtered summary: ${bestRaw.forecaster_name} (${(metric === 'RMSE' ? bestRaw.rmse : bestRaw.mae)?.toFixed(2)} ${VARS[varKey].unit}).`
            : '.'
        }`,
      }
    }
    return { headline: '—', text: 'Loading out-of-sample benchmark comparison…' }
  }, [activeMLVar, summary, metric, isBias, varKey])

  const H = 260
  const matchingSummary =
    summary &&
    summary.variable.id === varKey &&
    (season === 'All' ? summary.filters.season == null : summary.filters.season === season)
      ? summary
      : null
  const verifyPlainEnglish = useMemo(
    () =>
      buildVerificationPlainEnglish(
        varKey,
        metric,
        season,
        matchingSummary,
        activeMLVar,
        activeUncVar
      ),
    [varKey, metric, season, matchingSummary, activeMLVar, activeUncVar]
  )
  const verifySliceTag = `${VARS[varKey].label} · ${metric} · ${
    season === 'All' ? 'All seasons' : season
  }`

  return (
    <Section
      id="verify"
      index="§ 04"
      kicker="Model skill & verification"
      title={
        <>
          Measured, not <em>claimed.</em>
        </>
      }
    >
      <div className="grid gap-12 lg:grid-cols-[1fr_320px]">
        <div className="rounded-2xl border border-line p-6 md:p-10">
          <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <div
                className="flex rounded-full border border-line p-1"
                role="group"
                aria-label="Verification variable"
              >
                {(Object.keys(VARS) as VarKey[]).map((k) => (
                  <button
                    type="button"
                    key={k}
                    aria-pressed={k === varKey}
                    onClick={() => setVarKey(k)}
                    className={`rounded-full px-3.5 py-1 text-xs transition ${
                      k === varKey ? 'bg-paper text-ink' : 'text-dim hover:text-paper'
                    }`}
                  >
                    {VARS[k].label}
                  </button>
                ))}
              </div>
              <div
                className="flex rounded-full border border-line p-1"
                role="group"
                aria-label="Verification metric"
              >
                {(['RMSE', 'MAE', 'Bias'] as VerifyMetric[]).map((k) => (
                  <button
                    type="button"
                    key={k}
                    aria-pressed={k === metric}
                    onClick={() => setMetric(k)}
                    className={`rounded-full px-3.5 py-1 font-mono text-xs transition ${
                      k === metric ? 'bg-paper text-ink' : 'text-dim hover:text-paper'
                    }`}
                  >
                    {k}
                  </button>
                ))}
              </div>
            </div>
            <span className="label">
              {isBias ? 'closer to 0 is better' : 'lower is better'} · {VARS[varKey].unit}
            </span>
          </div>

          <div className="mb-8 flex flex-wrap items-center justify-between gap-3">
            <div
              className="flex flex-wrap gap-1.5"
              role="group"
              aria-label="IMD season filter"
            >
              {SEASON_FILTERS.map((s) => (
                <button
                  type="button"
                  key={s}
                  aria-pressed={s === season}
                  onClick={() => setSeason(s)}
                  className={`rounded-full border px-3 py-1 font-mono text-[11px] transition ${
                    s === season
                      ? 'border-paper bg-paper text-ink'
                      : 'border-line text-dim hover:text-paper'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>
            {summary && (
              <span className="font-mono text-[11px] text-faint">
                n={summary.sample_count.toLocaleString()} · {summary.matched_date_min ?? '—'} →{' '}
                {summary.matched_date_max ?? '—'} · ERA5 reanalysis
              </span>
            )}
          </div>

          {summaryState.status === 'error' ? (
            <div className="py-20 text-center text-dim">{summaryState.error}</div>
          ) : summaryState.status === 'loading' && !summary ? (
            <div className="py-20 text-center">
              <span className="label animate-pulse">Loading ERA5 verification…</span>
            </div>
          ) : (
            <>
              <div className="relative pl-6" style={{ height: H }}>
                {isBias && (
                  <div className="absolute inset-x-0 top-1/2 border-t border-dashed border-paper/25" />
                )}
                {!isBias &&
                  gridTicks.slice(0, 4).map((g, gi) => (
                    <div
                      key={gi}
                      className="absolute inset-x-0 border-t border-line"
                      style={{ bottom: `${(g / chartMax) * 100}%` }}
                    >
                      <span className="absolute -top-2 -left-2 -translate-x-full font-mono text-[10px] text-faint">
                        {g >= 10 ? g.toFixed(0) : g.toFixed(1)}
                      </span>
                    </div>
                  ))}
                <div className="relative grid h-full grid-cols-8 gap-1.5 pl-4 md:gap-4">
                  {orderedBars.map((row, idx) => {
                    const v = barValues[idx]
                    const isMad = row.forecaster_id === 'consensus_mad_baseline'
                    const isEq = row.forecaster_id === 'equal_weight_ensemble'
                    const modelMeta = LIVE_MODELS.find((m) => m.id === row.forecaster_id)
                    const color = isMad
                      ? 'var(--color-saffron)'
                      : isEq
                        ? 'var(--color-tide)'
                        : modelMeta?.color ?? '#8b95a1'
                    const h =
                      v != null && chartMax > 0
                        ? Math.min(isBias ? 48 : 96, (Math.abs(v) / chartMax) * (isBias ? 50 : 100))
                        : 0
                    return (
                      <div key={row.forecaster_id} className="relative h-full">
                        {v != null && (
                          <>
                            <div
                              className="absolute inset-x-0 rounded-[3px] transition-all duration-700 ease-out"
                              style={{
                                height: `${h}%`,
                                background: color,
                                opacity: isMad ? 1 : isEq ? 0.85 : 0.55,
                                ...(isBias ? (v >= 0 ? { bottom: '50%' } : { top: '50%' }) : { bottom: 0 }),
                              }}
                            />
                            <div
                              className="absolute inset-x-0 text-center font-mono text-[10px] transition-all duration-700 md:text-[11px]"
                              style={
                                isBias
                                  ? v >= 0
                                    ? { bottom: `calc(50% + ${h}% + 6px)` }
                                    : { top: `calc(50% + ${h}% + 6px)` }
                                  : { bottom: `calc(${h}% + 6px)` }
                              }
                            >
                              {v > 0 && isBias ? '+' : ''}
                              {v.toFixed(chartDecimals)}
                            </div>
                          </>
                        )}
                      </div>
                    )
                  })}
                </div>
              </div>
              <div className="mt-4 grid grid-cols-8 gap-1.5 pl-10 md:gap-4">
                {orderedBars.map((row) => (
                  <div
                    key={row.forecaster_id}
                    className={`text-center font-mono text-[10px] md:text-[11px] ${
                      row.forecaster_id === 'consensus_mad_baseline'
                        ? 'text-saffron'
                        : row.forecaster_id === 'equal_weight_ensemble'
                          ? 'text-tide'
                          : 'text-dim'
                    }`}
                  >
                    {SHORT_FORECASTER_LABELS[row.forecaster_id] ?? row.forecaster_name}
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        <div className="flex flex-col justify-between gap-10">
          <div>
            <div className="font-display text-[6rem] leading-none text-saffron md:text-[7rem]">
              {calloutStats.headline}
            </div>
            <p className="mt-4 text-dim">{calloutStats.text}</p>
          </div>
          <div className="border-t border-line pt-6">
            <div className="label mb-3">Evaluation framework</div>
            <p className="text-sm leading-relaxed text-paper/75">
              Previous model runs from Open-Meteo are verified strictly by valid date against ERA5
              reanalysis across Guwahati, Mumbai, Chennai, New Delhi and Bhubaneswar using RMSE, MAE,
              MBE and Pearson correlation.
            </p>
          </div>
        </div>
      </div>

      {/* M11 Out-of-Sample Walk-Forward Benchmark + M12 Uncertainty Calibration */}
      <div className="mt-14 grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-line bg-ink-2/60 p-6 md:p-8">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div className="label text-saffron">Walk-forward OOS ML benchmark</div>
            <span className="font-mono text-[11px] text-faint">
              {mlBenchState.data
                ? `${mlBenchState.data.evaluation_date_min} → ${mlBenchState.data.evaluation_date_max} · ${mlBenchState.data.fold_count} folds · ${mlBenchState.data.purge_gap_days}d purge`
                : 'Loading…'}
            </span>
          </div>
          <p className="mt-2 text-xs text-dim">
            Comparing {VARS[varKey].label} ({VARS[varKey].unit}) on identical out-of-sample rows (n=
            {activeMLVar?.out_of_sample_samples.toLocaleString() ?? '—'}).
          </p>

          {mlBenchState.status === 'error' ? (
            <div className="py-10 text-sm text-dim">{mlBenchState.error}</div>
          ) : activeMLVar ? (
            <div
              className="mt-5 overflow-x-auto"
              tabIndex={0}
              role="region"
              aria-label={`Walk-forward out-of-sample benchmark for ${VARS[varKey].label}`}
            >
              <table className="w-full min-w-[520px] font-mono text-[11px]">
                <thead>
                  <tr className="border-b border-line text-faint">
                    <th scope="col" className="py-2 text-left font-normal">
                      Method
                    </th>
                    <th scope="col" className="py-2 text-right font-normal">
                      Overall RMSE
                    </th>
                    <th scope="col" className="py-2 text-right font-normal">
                      MAE
                    </th>
                    <th scope="col" className="py-2 text-right font-normal">
                      r
                    </th>
                    {activeMLVar.by_season.map((st) => (
                      <th key={st.key} scope="col" className="py-2 text-right font-normal">
                        {st.key.replace('-monsoon', '')}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {activeMLVar.overall.map((row) => {
                    const bestOverall = Math.min(
                      ...activeMLVar.overall.map((r) => r.rmse ?? Infinity)
                    )
                    const isBestOverall = row.rmse != null && row.rmse <= bestOverall + 1e-9
                    return (
                      <tr key={row.method} className="border-t border-line/70 text-dim">
                        <th scope="row" className="py-2.5 text-left font-normal text-paper">
                          {METHOD_LABELS[row.method].short}
                        </th>
                        <td
                          className={`py-2.5 text-right tabular-nums ${
                            isBestOverall ? 'font-medium text-saffron' : ''
                          }`}
                        >
                          {row.rmse?.toFixed(2) ?? '—'}
                        </td>
                        <td className="py-2.5 text-right tabular-nums">
                          {row.mae?.toFixed(2) ?? '—'}
                        </td>
                        <td className="py-2.5 text-right tabular-nums">
                          {row.correlation?.toFixed(3) ?? '—'}
                        </td>
                        {activeMLVar.by_season.map((st) => {
                          const sRow = st.methods.find((m) => m.method === row.method)
                          const bestS = Math.min(...st.methods.map((m) => m.rmse ?? Infinity))
                          const isBestS = sRow?.rmse != null && sRow.rmse <= bestS + 1e-9
                          return (
                            <td
                              key={st.key}
                              className={`py-2.5 text-right tabular-nums ${
                                isBestS ? 'text-saffron' : ''
                              }`}
                            >
                              {sRow?.rmse?.toFixed(2) ?? '—'}
                            </td>
                          )
                        })}
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="py-10 text-sm text-dim">Loading benchmark table…</div>
          )}
        </div>

        <div className="rounded-2xl border border-line bg-ink-2/60 p-6 md:p-8">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div className="label text-tide">Conformal uncertainty calibration</div>
            <span className="font-mono text-[11px] text-faint">
              {uncState.data
                ? `${uncState.data.evaluation_date_min} → ${uncState.data.evaluation_date_max} · ${uncState.data.purge_gap_days}d purge`
                : 'Loading…'}
            </span>
          </div>
          <p className="mt-2 text-xs text-dim">
            Out-of-sample coverage vs target 80% / 95% intervals for {VARS[varKey].label} (
            {VARS[varKey].unit}).
          </p>

          {uncState.status === 'error' ? (
            <div className="py-10 text-sm text-dim">{uncState.error}</div>
          ) : activeUncVar ? (
            <div
              className="mt-5 overflow-x-auto"
              tabIndex={0}
              role="region"
              aria-label={`Conformal uncertainty calibration for ${VARS[varKey].label}`}
            >
              <table className="w-full min-w-[520px] font-mono text-[11px]">
                <thead>
                  <tr className="border-b border-line text-faint">
                    <th scope="col" className="py-2 text-left font-normal">
                      Method
                    </th>
                    <th scope="col" className="py-2 text-left font-normal">
                      Variant
                    </th>
                    <th scope="col" className="py-2 text-right font-normal">
                      Raw Cov
                    </th>
                    <th scope="col" className="py-2 text-right font-normal">
                      80% Cov (W)
                    </th>
                    <th scope="col" className="py-2 text-right font-normal">
                      95% Cov (W)
                    </th>
                    <th scope="col" className="py-2 text-right font-normal">
                      Pinball80
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {Object.values(activeUncVar.methods).map((mc) => {
                    const ov = mc.overall
                    return (
                      <tr key={mc.method} className="border-t border-line/70 text-dim">
                        <th scope="row" className="py-2.5 text-left font-normal text-paper">
                          {METHOD_LABELS[mc.method].short}
                        </th>
                        <td className="py-2.5 text-left text-[10px]">
                          {mc.selected_variant === 'conformal_spread_scaled'
                            ? 'Spread-scaled'
                            : 'Residual quantiles'}
                        </td>
                        <td className="py-2.5 text-right tabular-nums">
                          {ov.raw_spread_coverage != null
                            ? `${(ov.raw_spread_coverage * 100).toFixed(1)}%`
                            : '—'}
                        </td>
                        <td className="py-2.5 text-right text-tide tabular-nums">
                          {ov.coverage_80 != null
                            ? `${(ov.coverage_80 * 100).toFixed(1)}% (${ov.mean_width_80?.toFixed(1) ?? '—'})`
                            : '—'}
                        </td>
                        <td className="py-2.5 text-right text-tide tabular-nums">
                          {ov.coverage_95 != null
                            ? `${(ov.coverage_95 * 100).toFixed(1)}% (${ov.mean_width_95?.toFixed(1) ?? '—'})`
                            : '—'}
                        </td>
                        <td className="py-2.5 text-right tabular-nums">
                          {ov.pinball_loss_80?.toFixed(3) ?? '—'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="py-10 text-sm text-dim">Loading calibration metrics…</div>
          )}
        </div>
      </div>

      <div className="mt-6 rounded-2xl border border-line bg-ink-2/60 p-7 md:p-8">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="label text-saffron">In plain English</span>
          <span className="rounded-full border border-line px-3 py-0.5 font-mono text-[11px] text-dim">
            {verifySliceTag}
          </span>
        </div>
        {verifyPlainEnglish ? (
          <p className="mt-4 max-w-4xl text-[15px] leading-relaxed text-paper/90 md:text-base">
            {verifyPlainEnglish}
          </p>
        ) : summaryState.status === 'error' ? (
          <p className="mt-4 text-sm text-dim">
            Plain-English summary unavailable until verification metrics load cleanly.
          </p>
        ) : (
          <p className="mt-4 font-mono text-xs text-faint">Translating verification scores…</p>
        )}
      </div>

      <div className="mt-6 grid grid-cols-1 gap-px overflow-hidden rounded-2xl border border-line bg-line md:grid-cols-2 lg:grid-cols-4">
        {[
          [
            '01',
            'RMSE, MAE & Bias',
            'MAE is the average miss across all days. RMSE weights large misses extra so big errors stand out. Bias shows whether forecasts lean consistently too high (+) or too low (−), where 0 is best.',
          ],
          [
            '02',
            'Checked against reality (ERA5)',
            'Every past forecast is graded against ERA5, a verified weather record of what actually occurred across five Indian cities; shorter bars mean more accurate predictions.',
          ],
          [
            '03',
            'Walk-forward OOS & 7-day purge',
            'The AI trains only on past dates, skips a 7-day buffer so no future weather can leak in across the split, and is scored strictly on unseen days.',
          ],
          [
            '04',
            'Coverage, Width & Pinball80',
            '80% and 95% coverage check whether Meridian\'s "Likely range" actually catches real weather 80% or 95% of the time. W shows how narrow the range stays, and Pinball80 grades that balance (lower is better).',
          ],
        ].map(([num, heading, body]) => (
          <div key={num} className="bg-ink-2 p-6 md:p-7">
            <div className="label">
              <span className="mr-2 text-tide">{num}</span>
              <span>{heading}</span>
            </div>
            <p className="mt-3 text-sm leading-relaxed text-dim">{body}</p>
          </div>
        ))}
      </div>
    </Section>
  )
}

function Apply() {
  return (
    <Section
      id="apply"
      index="§ 05"
      kicker="Practical applications"
      title={
        <>
          Where a better forecast
          <br />
          <em>changes the outcome.</em>
        </>
      }
    >
      <div className="grid auto-rows-[260px] gap-3 md:grid-cols-6">
        {APPS.map((a, i) => (
          <figure
            key={a.t}
            className={`group relative overflow-hidden rounded-2xl bg-ink-3 ${
              i < 2 ? 'md:col-span-3 md:row-span-1' : 'md:col-span-2'
            } ${i === 0 ? 'md:row-span-2' : ''}`}
          >
            <img
              src={a.img}
              alt={a.t}
              loading="lazy"
              className="absolute inset-0 h-full w-full object-cover opacity-70 grayscale-[35%] transition duration-700 group-hover:scale-[1.04] group-hover:opacity-90 group-hover:grayscale-0"
            />
            <div className="absolute inset-0 bg-gradient-to-t from-ink via-ink/20 to-transparent" />
            <figcaption className="absolute inset-x-0 bottom-0 flex items-end justify-between gap-4 p-6">
              <span className={`font-display leading-tight ${i === 0 ? 'text-4xl' : 'text-2xl'}`}>
                {a.t}
              </span>
              <span className="label shrink-0 !text-paper/70">{a.tag}</span>
            </figcaption>
          </figure>
        ))}
      </div>
    </Section>
  )
}

function Viability() {
  const tabs = Object.keys(FEAS) as (keyof typeof FEAS)[]
  const [t, setT] = useState<keyof typeof FEAS>('Feasibility')
  const [open, setOpen] = useState(0)
  const tone =
    t === 'Risks' ? 'text-storm' : t === 'Strategies' ? 'text-leaf' : 'text-tide'
  return (
    <Section
      id="viability"
      index="§ 06"
      kicker="Feasibility & viability"
      title={
        <>
          Built on what India
          <br />
          already <em>operates.</em>
        </>
      }
      className="bg-ink-2"
    >
      <div className="grid gap-10 lg:grid-cols-[220px_1fr] lg:gap-6">
        <div className="flex gap-2 lg:flex-col">
          {tabs.map((k, i) => (
            <button
              type="button"
              key={k}
              onClick={() => {
                setT(k)
                setOpen(0)
              }}
              className={`flex items-baseline gap-3 text-left transition ${
                k === t ? 'text-paper' : 'text-faint hover:text-dim'
              }`}
            >
              <span className="font-mono text-xs">{i + 1}.</span>
              <span className="font-display text-2xl lg:text-3xl">
                {k === 'Feasibility' ? 'Feasibility' : k === 'Risks' ? 'Challenges' : 'Strategies'}
              </span>
            </button>
          ))}
        </div>
        <div>
          {FEAS[t].map(([h, b], i) => (
            <button
              type="button"
              key={h}
              aria-expanded={open === i}
              onClick={() => setOpen(i)}
              className="block w-full border-t border-line py-6 text-left last:border-b"
            >
              <div className="flex items-center justify-between gap-6">
                <span className="flex items-baseline gap-5">
                  <span className={`font-mono text-xs ${tone}`}>
                    {String(i + 1).padStart(2, '0')}
                  </span>
                  <span className="text-xl">{h}</span>
                </span>
                <span
                  className={`font-mono text-lg text-faint transition-transform ${
                    open === i ? 'rotate-45' : ''
                  }`}
                >
                  +
                </span>
              </div>
              <div
                className={`grid transition-all duration-500 ${
                  open === i ? 'mt-4 grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'
                }`}
              >
                <p className="max-w-2xl overflow-hidden pl-9 leading-relaxed text-dim">{b}</p>
              </div>
            </button>
          ))}
        </div>
      </div>
    </Section>
  )
}

function Impact() {
  return (
    <Section
      id="impact"
      index="§ 07"
      kicker="Impact & benefits"
      title={
        <>
          For a safer, more resilient
          <br />
          <em className="text-saffron">India.</em>
        </>
      }
    >
      <p className="mb-16 max-w-3xl text-xl leading-relaxed text-paper/80 lg:ml-[244px]">
        Empowers government agencies, disaster-management authorities, researchers, planners and
        citizens with accurate, location-specific and timely forecasts — for disaster response,
        agriculture, infrastructure and environmental conservation.
      </p>
      <div className="grid gap-px overflow-hidden rounded-2xl border border-line bg-line sm:grid-cols-2 lg:grid-cols-4">
        {BENEFITS.map((b) => (
          <div key={b.k} className="bg-ink p-8 transition-colors hover:bg-ink-2">
            <div className="h-px w-10" style={{ background: b.c }} />
            <h3 className="mt-6 font-display text-3xl">{b.k}</h3>
            <ul className="mt-6 space-y-3 text-sm leading-relaxed text-dim">
              {b.pts.map((p) => (
                <li key={p} className="flex gap-3">
                  <span style={{ color: b.c }}>—</span>
                  {p}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </Section>
  )
}

function Overview() {
  return (
    <>
      <Hero />
      <Gap />
      <Problem />
      <section className="border-t border-line px-5 py-24 md:px-10">
        <div className="mx-auto grid max-w-[1320px] gap-px overflow-hidden rounded-2xl border border-line bg-line md:grid-cols-3">
          {[
            ['live', 'Live analysis', 'Search any location and inspect ML weights + conformal CIs.'],
            [
              'weighting',
              'Weighting engine',
              'Inspect learned simplex weights across regions and lead horizons.',
            ],
            [
              'verification',
              'Verification',
              '2026 ERA5 skill, walk-forward benchmark and conformal coverage.',
            ],
          ].map(([id, t, d]) => (
            <a
              key={id}
              href={`#/${id}`}
              className="group bg-ink p-8 transition hover:bg-ink-2"
            >
              <div className="label text-saffron">Explore</div>
              <div className="mt-6 font-display text-4xl">{t}</div>
              <p className="mt-3 text-sm text-dim">{d}</p>
              <div className="mt-10 text-2xl transition group-hover:translate-x-2 group-hover:text-saffron">
                →
              </div>
            </a>
          ))}
        </div>
      </section>
    </>
  )
}

const ROUTES: Record<string, () => React.ReactNode> = {
  overview: Overview,
  live: Analysis,
  system: Flow,
  weighting: Engine,
  verification: Verify,
  applications: Apply,
  viability: Viability,
  impact: Impact,
  team: Team,
  contact: Contact,
}

export default function App() {
  const route = useRoute()
  const Page = ROUTES[route] ?? NotFound
  const [collapsed, setCollapsed] = useState(
    () => localStorage.getItem('meridian-nav') === 'collapsed'
  )
  useEffect(
    () => localStorage.setItem('meridian-nav', collapsed ? 'collapsed' : 'open'),
    [collapsed]
  )
  return (
    <div className="min-h-screen overflow-x-hidden">
      <Sidebar route={route} collapsed={collapsed} setCollapsed={setCollapsed} />
      <main
        className={`pt-16 transition-[padding] duration-300 lg:pt-0 ${
          collapsed ? 'lg:pl-[76px]' : 'lg:pl-[264px]'
        }`}
      >
        <div key={route} className="animate-rise">
          <Page />
        </div>
        <PagerFooter route={route} />
      </main>
    </div>
  )
}
