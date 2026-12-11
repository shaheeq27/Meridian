import { useEffect, useId, useMemo, useState } from 'react'
import {
  ApiHttpError,
  BENCHMARK_STATIONS,
  FORECAST_METHOD_OPTIONS,
  LIVE_MODELS,
  VARS,
  fetchGeocode,
  fetchLiveForecast,
  type AdvisoryLevel,
  type DailyBlendedPoint,
  type DisagreementLevel,
  type ForecastApiResponse,
  type ForecastBlendingMethod,
  type Place,
  type VarKey,
} from './api'

const PRESETS: Place[] = [...BENCHMARK_STATIONS]

const MODEL_NAME_BY_ID: Record<string, string> = Object.fromEntries(
  LIVE_MODELS.map((m) => [m.id, m.name])
)

const ADVISORY_COLORS: Record<AdvisoryLevel, string> = {
  Red: 'var(--color-storm)',
  Orange: 'var(--saffron)',
  Watch: '#d8c35a',
}

const DISAGREEMENT_COLORS: Record<DisagreementLevel, string> = {
  low: 'var(--tide)',
  moderate: 'var(--saffron)',
  high: 'var(--color-storm)',
}

function formatShortDate(isoDate: string): string {
  const d = isoDate.includes('T') ? new Date(isoDate) : new Date(`${isoDate}T00:00:00`)
  return d.toLocaleDateString('en-IN', { weekday: 'short', day: 'numeric', month: 'short' })
}

function formatSigned(val: number, digits = 1): string {
  const roundedZero = Math.abs(val) < 0.5 * 10 ** -digits ? 0 : val
  return `${roundedZero >= 0 ? '+' : ''}${roundedZero.toFixed(digits)}`
}

function buildBandPath(
  bounds: { lo: number | null; hi: number | null }[],
  x: (d: number) => number,
  y: (v: number) => number
): string {
  const segments: string[] = []
  let segment: { d: number; lo: number; hi: number }[] = []

  const flush = () => {
    if (segment.length === 0) return
    if (segment.length === 1) {
      const p = segment[0]
      segments.push(`M${x(p.d)},${y(p.hi)}L${x(p.d)},${y(p.lo)}Z`)
    } else {
      const top = segment.map((p, idx) => `${idx ? 'L' : 'M'}${x(p.d)},${y(p.hi)}`).join('')
      const bot = [...segment].reverse().map((p) => `L${x(p.d)},${y(p.lo)}`).join('')
      segments.push(`${top}${bot}Z`)
    }
    segment = []
  }

  bounds.forEach((b, d) => {
    if (b.lo != null && b.hi != null) {
      segment.push({ d, lo: b.lo, hi: b.hi })
    } else {
      flush()
    }
  })
  flush()
  return segments.join(' ')
}

function Chart({
  rows,
  series,
  unit,
  labels,
}: {
  rows: (number | null)[][]
  series: DailyBlendedPoint[]
  unit: string
  labels: string[]
}) {
  const W = 720,
    H = 280,
    P = { l: 40, r: 16, t: 16, b: 32 }
  const all = [
    ...rows.flat(),
    ...series.map((s) => s.blended),
    ...series.map((s) => s.lower),
    ...series.map((s) => s.upper),
    ...series.map((s) => s.uncertainty?.p025 ?? null),
    ...series.map((s) => s.uncertainty?.p975 ?? null),
  ].filter((v): v is number => v != null)
  const lo = all.length ? Math.min(0, ...all) : 0
  const hi = Math.max(all.length ? Math.max(...all) : 1, 1) * 1.1
  const x = (d: number) => P.l + (d / Math.max(series.length - 1, 1)) * (W - P.l - P.r)
  const y = (v: number) => P.t + (1 - (v - lo) / (hi - lo)) * (H - P.t - P.b)
  const path = (pts: (number | null)[]) =>
    pts
      .map((v, d) => (v == null ? '' : `${d && pts[d - 1] != null ? 'L' : 'M'}${x(d)},${y(v)}`))
      .join('')

  const rawBand = buildBandPath(
    series.map((s) => ({ lo: s.lower, hi: s.upper })),
    x,
    y
  )
  const conf95Band = buildBandPath(
    series.map((s) => ({ lo: s.uncertainty?.p025 ?? null, hi: s.uncertainty?.p975 ?? null })),
    x,
    y
  )
  const conf80Band = buildBandPath(
    series.map((s) => ({ lo: s.uncertainty?.p10 ?? null, hi: s.uncertainty?.p90 ?? null })),
    x,
    y
  )

  const ticks = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4)
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-auto w-full"
      role="img"
      aria-label={`7-day multi-model forecast in ${unit}`}
    >
      {ticks.map((t) => (
        <g key={t}>
          <line x1={P.l} x2={W - P.r} y1={y(t)} y2={y(t)} stroke="var(--line)" />
          <text
            x={P.l - 8}
            y={y(t) + 3}
            textAnchor="end"
            className="fill-faint font-mono text-[10px]"
          >
            {Math.round(t)}
          </text>
        </g>
      ))}
      {conf95Band && <path d={conf95Band} fill="var(--tide)" opacity="0.09" />}
      {conf80Band && <path d={conf80Band} fill="var(--tide)" opacity="0.18" />}
      {rawBand && <path d={rawBand} fill="var(--saffron)" opacity="0.1" />}
      {rows.map((r, i) => (
        <path
          key={i}
          d={path(r)}
          fill="none"
          stroke={LIVE_MODELS[i].color}
          strokeWidth="1.25"
          opacity="0.6"
        />
      ))}
      <path
        d={path(series.map((s) => s.blended))}
        fill="none"
        stroke="var(--saffron)"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {series.map((s, d) => (
        <g key={d}>
          {s.blended != null && (
            <circle
              cx={x(d)}
              cy={y(s.blended)}
              r="4"
              fill="var(--ink)"
              stroke="var(--saffron)"
              strokeWidth="2"
            />
          )}
          <text x={x(d)} y={H - 10} textAnchor="middle" className="fill-dim font-mono text-[10px]">
            {labels[d]}
          </text>
        </g>
      ))}
    </svg>
  )
}

export function Analysis() {
  const [place, setPlace] = useState<Place>(PRESETS[0])
  const [q, setQ] = useState('')
  const [hits, setHits] = useState<Place[]>([])
  const [method, setMethod] = useState<ForecastBlendingMethod>('adaptive_simplex_ml')
  const [modesOpen, setModesOpen] = useState(false)
  const modesPanelId = useId()
  const [data, setData] = useState<ForecastApiResponse | null>(null)
  const [state, setState] = useState<'loading' | 'ok' | 'error'>('loading')
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [v, setV] = useState<VarKey>('rain')

  useEffect(() => {
    if (q.trim().length < 2) return setHits([])
    const c = new AbortController()
    const t = setTimeout(() => {
      fetchGeocode(q, c.signal)
        .then((j) => setHits(j.results ?? []))
        .catch(() => {
          if (!c.signal.aborted) setHits([])
        })
    }, 250)
    return () => {
      clearTimeout(t)
      c.abort()
    }
  }, [q])

  useEffect(() => {
    const c = new AbortController()
    setState('loading')
    setErrorMessage(null)
    fetchLiveForecast(place.latitude, place.longitude, method, 7, c.signal)
      .then((j) => {
        setData(j)
        setState('ok')
      })
      .catch((e: unknown) => {
        if (e instanceof Error && e.name === 'AbortError') return
        setData(null)
        setErrorMessage(
          e instanceof ApiHttpError
            ? e.message
            : "Couldn't reach the forecast service. Check your connection and try another location."
        )
        setState('error')
      })
    return () => c.abort()
  }, [place, method])

  const labels = useMemo(
    () =>
      data?.dates.map((t) =>
        (t.includes('T') ? new Date(t) : new Date(`${t}T00:00:00`)).toLocaleDateString('en-IN', {
          weekday: 'short',
          day: 'numeric',
        })
      ) ?? [],
    [data]
  )

  const insights = useMemo(() => {
    if (!data) return null
    const rain = data.variables.rain.blended
    const temp = data.variables.temp.blended
    const wind = data.variables.wind.blended

    const validRain = rain.map((s, i) => ({ s, i })).filter(({ s }) => s.blended != null)
    const total = validRain.length ? validRain.reduce((a, { s }) => a + s.blended!, 0) : null
    const peak = validRain.length
      ? validRain.reduce(
          (best, entry) => (entry.s.blended! > rain[best].blended! ? entry.i : best),
          validRain[0].i
        )
      : null

    const validTemps = temp.map((s) => s.blended).filter((x): x is number => x != null)
    const tmax = validTemps.length ? Math.max(...validTemps) : null

    const validWinds = wind.map((s) => s.blended).filter((x): x is number => x != null)
    const wmax = validWinds.length ? Math.max(...validWinds) : null

    const cur = data.variables[v].blended
    const validCur = cur.filter((s) => s.blended != null && s.lower != null && s.upper != null)
    let agree: number | null = null
    if (validCur.length > 0) {
      const spread =
        validCur.reduce((a, s) => a + (s.spread ?? s.upper! - s.lower!), 0) / validCur.length
      const ref = Math.max(
        validCur.reduce((a, s) => a + Math.abs(s.blended!), 0) / validCur.length,
        v === 'rain' ? 5 : 1
      )
      agree = Math.max(
        5,
        Math.min(99, Math.round(100 - (spread / ref) * (v === 'rain' ? 25 : 60)))
      )
    }

    const wetDays = validRain.filter(({ s }) => s.blended! >= 2.5).length
    let summary: string
    if (total == null) {
      summary =
        'Forecast values are unavailable for the selected location because all upstream models returned missing data.'
    } else if (total < 5) {
      summary =
        tmax != null
          ? `A largely dry week, with ${total.toFixed(1)} mm expected in total. Highs peak near ${tmax.toFixed(0)}°C.`
          : `A largely dry week, with ${total.toFixed(1)} mm expected in total.`
    } else {
      const tempWindParts: string[] = []
      if (tmax != null) tempWindParts.push(`Highs up to ${tmax.toFixed(0)}°C`)
      if (wmax != null) tempWindParts.push(`gusty winds to ${wmax.toFixed(0)} km/h`)
      const tail = tempWindParts.length ? ` ${tempWindParts.join(', ')}.` : ''
      summary = `${wetDays} rainy day${wetDays === 1 ? '' : 's'} ahead (IMD ≥ 2.5 mm), ${total.toFixed(0)} mm in total, heaviest on ${labels[peak!]} at ${rain[peak!].blended!.toFixed(0)} mm.${tail}`
    }
    return { total, peak, tmax, wmax, agree, summary }
  }, [data, labels, v])

  const pick = (p: Place) => {
    setPlace(p)
    setQ('')
    setHits([])
  }
  const cur = data?.variables[v]
  const curRows = useMemo(
    () => (data && cur ? LIVE_MODELS.map((m) => cur.models[m.id] ?? data.dates.map(() => null)) : []),
    [data, cur]
  )
  const curWeights = useMemo(() => (cur ? LIVE_MODELS.map((m) => cur.weights[m.id] ?? 0) : []), [cur])
  const maxWeight = curWeights.length ? Math.max(...curWeights, 0) : 0
  const top = maxWeight > 0 ? curWeights.indexOf(maxWeight) : 0
  const hasConformal = Boolean(cur?.blended.some((pt) => pt.uncertainty != null))
  const decimals = v === 'rain' ? 1 : 0
  const intelligence = data?.intelligence ?? null
  const advisories = intelligence?.advisories ?? []
  const activeExplanation = intelligence?.explanations[v] ?? null
  const activeDisagreement = intelligence?.disagreement[v] ?? null
  const activeAnomaly = intelligence?.anomalies?.[v] ?? null
  const outlierLabels = activeDisagreement?.most_frequent_outliers.length
    ? activeDisagreement.most_frequent_outliers
        .map((id) => {
          const count = activeDisagreement.outlier_counts[id]
          const name = MODEL_NAME_BY_ID[id] ?? id
          return count != null ? `${name} (${count}d)` : name
        })
        .join(', ')
    : 'None'

  const activeModeOption =
    FORECAST_METHOD_OPTIONS.find((opt) => opt.id === (data?.blending_method ?? method)) ??
    FORECAST_METHOD_OPTIONS[0]

  const weightPanelTitle =
    data?.blending_method === 'adaptive_simplex_ml'
      ? 'Smart ML · Learned weights'
      : data?.blending_method === 'hist_gbr_ml'
        ? 'Tree AI · Model sensitivity'
        : 'Consensus · Weights'

  const weightPanelNote =
    maxWeight <= 0
      ? 'Weights unavailable: fewer than two models reported overlapping days.'
      : data?.blending_method === 'adaptive_simplex_ml'
        ? `${LIVE_MODELS[top].name} leads for ${VARS[v].label.toLowerCase()} in this region and forecast horizon.`
        : data?.blending_method === 'hist_gbr_ml'
          ? 'Bars estimate marginal permutation sensitivity across the active input models.'
          : `${LIVE_MODELS[top].name} leads this week based on agreement with the ensemble median.`

  return (
    <section id="live" className="border-t border-line px-5 py-24 md:px-10 lg:py-32">
      <div className="mx-auto max-w-[1320px]">
        <div className="mb-12 grid gap-6 lg:grid-cols-[220px_1fr]">
          <div className="label flex gap-3 pt-3">
            <span className="text-saffron">Live</span>
            <span>Location analysis</span>
          </div>
          <div className="flex flex-wrap items-end justify-between gap-8">
            <h2 className="font-display text-[clamp(2.4rem,5vw,4.6rem)] leading-[0.95] tracking-[-0.01em]">
              Any place. Six models.
              <br />
              <em>One blended answer.</em>
            </h2>
            <div className="relative w-full max-w-sm">
              <label className="label mb-2 block" htmlFor="loc">
                Enter a location
              </label>
              <input
                id="loc"
                value={q}
                onChange={(e) => setQ(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && hits[0] && pick(hits[0])}
                placeholder="Search a city, town or district…"
                autoComplete="off"
                className="w-full rounded-full border border-paper/20 bg-transparent px-5 py-3 text-[15px] outline-none transition placeholder:text-faint focus:border-saffron"
              />
              {hits.length > 0 && (
                <ul className="absolute inset-x-0 top-full z-20 mt-2 overflow-hidden rounded-2xl border border-line bg-ink-2 shadow-2xl">
                  {hits.map((h, i) => (
                    <li key={i}>
                      <button
                        type="button"
                        onClick={() => pick(h)}
                        className="flex w-full justify-between gap-4 px-5 py-3 text-left text-sm transition hover:bg-paper/5"
                      >
                        <span>
                          {h.name}
                          <span className="text-dim">{h.admin1 ? `, ${h.admin1}` : ''}</span>
                        </span>
                        <span className="font-mono text-[11px] text-faint">{h.country}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>

        <div className="mb-6 flex flex-wrap items-center gap-2 lg:ml-[244px]">
          {PRESETS.map((p) => (
            <button
              type="button"
              key={p.name}
              onClick={() => pick(p)}
              aria-pressed={p.name === place.name}
              className={`rounded-full border px-3.5 py-1.5 text-sm transition ${p.name === place.name ? 'border-paper bg-paper text-ink' : 'border-line text-dim hover:text-paper'}`}
            >
              {p.name}
            </button>
          ))}
        </div>

        <div className="overflow-hidden rounded-2xl border border-line bg-ink-2">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-line px-6 py-5 md:px-8">
            <div>
              <div className="font-display text-3xl md:text-4xl">
                {place.name}
                <span className="text-dim">{place.admin1 ? `, ${place.admin1}` : ''}</span>
              </div>
              <div className="mt-1 font-mono text-[11px] text-faint">
                {place.latitude.toFixed(2)}°, {place.longitude.toFixed(2)}°{' '}
                {data?.elevation != null ? `· ${data.elevation.toFixed(0)} m elev.` : ''} · 7-day ·
                Open-Meteo
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-1.5">
                <div
                  className="flex rounded-full border border-line p-1"
                  role="group"
                  aria-label="Forecast mode"
                >
                  {FORECAST_METHOD_OPTIONS.map((opt) => (
                    <button
                      type="button"
                      key={opt.id}
                      onClick={() => setMethod(opt.id)}
                      aria-pressed={opt.id === method}
                      title={opt.shortDesc}
                      className={`rounded-full px-3.5 py-1.5 text-xs transition ${opt.id === method ? 'bg-paper text-ink' : 'text-dim hover:text-paper'}`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => setModesOpen((open) => !open)}
                  aria-expanded={modesOpen}
                  aria-controls={modesPanelId}
                  aria-label="About forecast modes"
                  title="About forecast modes"
                  className={`flex h-7 items-center gap-1.5 rounded-full border px-2.5 font-mono text-[11px] transition ${
                    modesOpen
                      ? 'border-saffron/60 bg-saffron/10 text-saffron'
                      : 'border-line text-dim hover:border-paper/30 hover:text-paper'
                  }`}
                >
                  <span aria-hidden="true">?</span>
                  <span className="hidden sm:inline">About modes</span>
                </button>
              </div>
              <div
                className="flex rounded-full border border-line p-1"
                role="group"
                aria-label="Forecast variable"
              >
                {(Object.keys(VARS) as VarKey[]).map((k) => (
                  <button
                    type="button"
                    key={k}
                    onClick={() => setV(k)}
                    aria-pressed={k === v}
                    className={`rounded-full px-4 py-1.5 text-xs transition ${k === v ? 'bg-paper text-ink' : 'text-dim hover:text-paper'}`}
                  >
                    {VARS[k].label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {modesOpen && (
            <div
              id={modesPanelId}
              className="grid gap-4 border-b border-line bg-ink/40 px-6 py-4 md:grid-cols-3 md:px-8"
            >
              {FORECAST_METHOD_OPTIONS.map((opt) => (
                <div key={opt.id} className="text-xs leading-relaxed">
                  <div className="flex items-center gap-2">
                    <span
                      className={`font-medium ${
                        opt.id === method ? 'text-saffron' : 'text-paper'
                      }`}
                    >
                      {opt.label}
                    </span>
                    <span className="font-mono text-[10px] text-faint">{opt.id}</span>
                  </div>
                  <p className="mt-1 text-dim">{opt.shortDesc}</p>
                </div>
              ))}
            </div>
          )}

          {state === 'error' && (
            <div className="px-8 py-24 text-center text-dim">
              {errorMessage ??
                "Couldn't reach the forecast service. Check your connection and try another location."}
            </div>
          )}
          {state === 'loading' && !data && (
            <div className="px-8 py-24 text-center">
              <span className="label animate-pulse">Fetching six model runs…</span>
            </div>
          )}

          {state !== 'error' && data && cur && insights && (
            <div className={`transition-opacity duration-300 ${state === 'loading' ? 'opacity-40' : ''}`}>
              <div className="grid grid-cols-2 gap-px bg-line md:grid-cols-4">
                {[
                  [
                    '7-day rainfall',
                    insights.total != null ? `${insights.total.toFixed(1)}` : '—',
                    'mm blended',
                  ],
                  [
                    'Peak rain day',
                    insights.peak != null ? labels[insights.peak] : '—',
                    insights.peak != null &&
                    data.variables.rain.blended[insights.peak]?.blended != null
                      ? `${data.variables.rain.blended[insights.peak].blended!.toFixed(1)} mm`
                      : '—',
                  ],
                  ['Hottest', insights.tmax != null ? insights.tmax.toFixed(1) : '—', '°C max'],
                  [
                    'Model agreement',
                    insights.agree != null ? `${insights.agree}%` : '—',
                    VARS[v].label.toLowerCase(),
                  ],
                ].map(([k, val, s]) => (
                  <div key={k} className="bg-ink-2 px-6 py-6 md:px-8">
                    <div className="label">{k}</div>
                    <div className="mt-2 font-display text-4xl md:text-5xl">{val}</div>
                    <div className="mt-1 text-sm text-dim">{s}</div>
                  </div>
                ))}
              </div>

              <div className="grid gap-px bg-line lg:grid-cols-[1.6fr_1fr]">
                <div className="bg-ink-2 p-6 md:p-8">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                    <span className="label">
                      {VARS[v].label} · {VARS[v].unit}
                    </span>
                    <span className="flex flex-wrap items-center gap-4 text-xs text-dim">
                      <span className="flex items-center gap-2">
                        <span className="h-[3px] w-5 rounded bg-saffron" />
                        Blended
                      </span>
                      <span className="flex items-center gap-2">
                        <span className="h-3 w-5 rounded-sm bg-saffron/15" />
                        Model spread
                      </span>
                      {hasConformal && (
                        <span
                          className="flex items-center gap-2"
                          title="Calibrated via split-conformal quantiles"
                        >
                          <span className="h-3 w-5 rounded-sm bg-tide/25" />
                          Likely range (80% / 95%)
                        </span>
                      )}
                    </span>
                  </div>
                  <Chart rows={curRows} series={cur.blended} unit={VARS[v].unit} labels={labels} />
                  <div
                    className="mt-6 overflow-x-auto"
                    tabIndex={0}
                    role="region"
                    aria-label={`Daily ${VARS[v].label} forecast breakdown`}
                  >
                    <table className="w-full min-w-[560px] font-mono text-[11px]">
                      <thead>
                        <tr className="text-faint">
                          <th scope="col" className="py-2 text-left font-normal">
                            Model
                          </th>
                          {labels.map((l) => (
                            <th key={l} scope="col" className="py-2 text-right font-normal">
                              {l.split(' ')[0]}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {LIVE_MODELS.map((m, i) => (
                          <tr key={m.id} className="border-t border-line text-dim">
                            <th scope="row" className="py-2 text-left font-normal">
                              <span
                                className="mr-2 inline-block h-2 w-2 rounded-full"
                                style={{ background: m.color }}
                              />
                              {m.name}
                            </th>
                            {curRows[i].map((x, d) => (
                              <td key={d} className="py-2 text-right tabular-nums">
                                {x == null ? '—' : x.toFixed(decimals)}
                              </td>
                            ))}
                          </tr>
                        ))}
                        <tr className="border-t border-saffron/40 text-saffron">
                          <th scope="row" className="py-2 text-left font-normal">
                            Blended
                          </th>
                          {cur.blended.map((s, d) => (
                            <td key={d} className="py-2 text-right tabular-nums">
                              {s.blended == null ? '—' : s.blended.toFixed(decimals)}
                            </td>
                          ))}
                        </tr>
                        <tr
                          className="border-t border-line/60 text-tide"
                          title="Calibrated via split-conformal quantiles"
                        >
                          <th scope="row" className="py-2 text-left font-normal">
                            <div>Likely range (80%)</div>
                            <div className="text-[10px] text-tide/70">95% range</div>
                          </th>
                          {cur.blended.map((s, d) => (
                            <td key={d} className="py-2 text-right tabular-nums">
                              {s.uncertainty ? (
                                <>
                                  <div>
                                    {s.uncertainty.p10.toFixed(decimals)}–
                                    {s.uncertainty.p90.toFixed(decimals)}
                                  </div>
                                  <div className="text-[10px] text-tide/70">
                                    {s.uncertainty.p025.toFixed(decimals)}–
                                    {s.uncertainty.p975.toFixed(decimals)}
                                  </div>
                                </>
                              ) : (
                                '—'
                              )}
                            </td>
                          ))}
                        </tr>
                      </tbody>
                    </table>
                    {hasConformal && (
                      <p className="mt-2.5 text-[11px] text-faint">
                        Shaded &ldquo;Likely range&rdquo; bands are calibrated via split-conformal quantiles (80% and 95% out-of-sample coverage).
                      </p>
                    )}
                  </div>
                </div>

                <div className="flex flex-col bg-ink-2">
                  <div className="border-b border-line p-6 md:p-8">
                    <div className="label mb-3">Analyst summary</div>
                    <p className="text-[15px] leading-relaxed text-paper/85">{insights.summary}</p>
                  </div>
                  <div className="border-b border-line p-6 md:p-8">
                    <div className="label mb-1.5 flex justify-between">
                      <span>{weightPanelTitle}</span>
                      <span>{VARS[v].label}</span>
                    </div>
                    <p className="mb-4 text-xs leading-relaxed text-dim">
                      {activeModeOption.shortDesc}
                    </p>
                    <div className="space-y-3">
                      {LIVE_MODELS.map((m, i) => (
                        <div key={m.id} className="grid grid-cols-[96px_1fr_44px] items-center gap-3 text-xs">
                          <span className={maxWeight > 0 && i === top ? 'text-paper' : 'text-dim'}>
                            {m.name}
                          </span>
                          <div className="h-1.5 rounded-full bg-paper/5">
                            <div
                              className="h-full rounded-full transition-all duration-700"
                              style={{
                                width: `${maxWeight > 0 ? (curWeights[i] / maxWeight) * 100 : 0}%`,
                                background: m.color,
                              }}
                            />
                          </div>
                          <span className="text-right font-mono tabular-nums">
                            {(curWeights[i] * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                    <p className="mt-4 text-xs leading-relaxed text-faint">{weightPanelNote}</p>
                  </div>
                  <div className="flex-1 p-6 md:p-8">
                    <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                      <span className="label">Risk &amp; alerts · IMD thresholds</span>
                      {intelligence && (
                        <span className="font-mono text-[11px] capitalize text-faint">
                          {intelligence.terrain_regime}
                          {intelligence.nearest_macro_region
                            ? ` · ${intelligence.nearest_macro_region}`
                            : ''}
                        </span>
                      )}
                    </div>
                    {advisories.length ? (
                      <>
                        <ul className="space-y-3">
                          {advisories.slice(0, 5).map((a, i) => (
                            <li key={`${a.date}-${a.variable_id}-${i}`} className="flex gap-3 text-sm">
                              <span
                                className="mt-1.5 h-2 w-2 shrink-0 rounded-sm"
                                style={{ background: ADVISORY_COLORS[a.level] }}
                              />
                              <div>
                                <div className="font-mono text-[11px] uppercase tracking-wider text-dim">
                                  <span>{a.level}</span> · <span>{a.category}</span> ·{' '}
                                  <span>{formatShortDate(a.date)}</span>
                                </div>
                                <div className="mt-0.5 text-paper/85">{a.summary}</div>
                              </div>
                            </li>
                          ))}
                        </ul>
                        <p
                          className="mt-4 text-[11px] leading-relaxed text-faint"
                          title={advisories[0].methodology_note}
                        >
                          {advisories[0].methodology_note}
                        </p>
                      </>
                    ) : (
                      <>
                        <p className="text-sm text-dim">
                          No IMD advisory thresholds exceeded
                          {intelligence
                            ? ` (${intelligence.terrain_regime}${intelligence.nearest_macro_region ? ` · ${intelligence.nearest_macro_region}` : ''}).`
                            : '.'}
                        </p>
                        <p className="mt-3 text-[11px] leading-relaxed text-faint">
                          Single-point model-derived advisories (not official IMD warnings); rainfall uses 00:00–24:00 local time rather than 08:30 IST.
                        </p>
                      </>
                    )}
                  </div>
                </div>
              </div>

              {intelligence && (
                <div
                  className="grid gap-px border-t border-line bg-line lg:grid-cols-3"
                  role="region"
                  aria-label={`${VARS[v].label} forecast intelligence`}
                >
                  <div className="bg-ink-2 p-6 md:p-7">
                    <div className="label mb-3">Method explanation · {VARS[v].label}</div>
                    {activeExplanation ? (
                      <>
                        <p className="text-sm leading-relaxed text-paper/90">
                          {activeExplanation.headline}
                        </p>
                        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-dim">
                          <span>HHI {activeExplanation.weight_concentration_hhi.toFixed(2)}</span>
                          {activeExplanation.bias_correction_applied != null && (
                            <span>
                              Bias{' '}
                              {formatSigned(activeExplanation.bias_correction_applied, 2)}{' '}
                              {VARS[v].unit}
                            </span>
                          )}
                          {activeExplanation.mean_uncertainty_width_80 != null && (
                            <span>
                              80% CI avg {activeExplanation.mean_uncertainty_width_80.toFixed(1)}{' '}
                              {VARS[v].unit}
                            </span>
                          )}
                        </div>
                      </>
                    ) : (
                      <p className="text-xs text-dim">Explanation unavailable.</p>
                    )}
                  </div>

                  <div className="bg-ink-2 p-6 md:p-7">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <span className="label">Ensemble disagreement</span>
                      {activeDisagreement?.overall_level && (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-line px-2.5 py-0.5 font-mono text-[11px] uppercase tracking-wider text-paper">
                          <span
                            className="h-1.5 w-1.5 rounded-full"
                            style={{
                              background: DISAGREEMENT_COLORS[activeDisagreement.overall_level],
                            }}
                          />
                          {activeDisagreement.overall_level}
                        </span>
                      )}
                    </div>
                    {activeDisagreement ? (
                      <dl className="space-y-2 text-xs">
                        <div className="flex justify-between gap-3">
                          <dt className="text-dim">Mean / peak spread</dt>
                          <dd className="font-mono tabular-nums text-paper">
                            {activeDisagreement.mean_spread != null
                              ? `${activeDisagreement.mean_spread.toFixed(1)} ${VARS[v].unit}`
                              : '—'}
                            {activeDisagreement.peak_spread != null &&
                            activeDisagreement.peak_disagreement_date
                              ? ` · peak ${activeDisagreement.peak_spread.toFixed(1)}`
                              : ''}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-3">
                          <dt className="text-dim">AIFS vs 5 NWP mean</dt>
                          <dd className="font-mono tabular-nums text-paper">
                            {activeDisagreement.mean_ai_nwp_divergence != null
                              ? `${formatSigned(activeDisagreement.mean_ai_nwp_divergence, 2)} ${VARS[v].unit}`
                              : '—'}
                          </dd>
                        </div>
                        <div className="flex justify-between gap-3">
                          <dt className="text-dim">Outlier models</dt>
                          <dd className="text-right font-mono text-paper">{outlierLabels}</dd>
                        </div>
                      </dl>
                    ) : (
                      <p className="text-xs text-dim">Disagreement metrics unavailable.</p>
                    )}
                  </div>

                  <div className="bg-ink-2 p-6 md:p-7">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <span className="label">2026 ERA5 reference</span>
                      {activeAnomaly && (
                        <span className="font-mono text-[11px] text-faint">
                          {activeAnomaly.station_code} ·{' '}
                          {activeAnomaly.station_distance_km.toFixed(0)} km ·{' '}
                          {activeAnomaly.season} ({activeAnomaly.sample_count}d)
                        </span>
                      )}
                    </div>
                    {activeAnomaly ? (
                      <>
                        <dl className="space-y-2 text-xs">
                          <div className="flex justify-between gap-3">
                            <dt className="text-dim">7-day mean vs baseline</dt>
                            <dd className="font-mono tabular-nums text-paper">
                              {activeAnomaly.forecast_mean != null
                                ? `${activeAnomaly.forecast_mean.toFixed(1)}`
                                : '—'}{' '}
                              vs {activeAnomaly.mean.toFixed(1)} {VARS[v].unit}
                            </dd>
                          </div>
                          <div className="flex justify-between gap-3">
                            <dt className="text-dim">Anomaly / z-score</dt>
                            <dd className="font-mono tabular-nums text-paper">
                              {activeAnomaly.anomaly_vs_mean != null
                                ? `${formatSigned(activeAnomaly.anomaly_vs_mean, 1)} ${VARS[v].unit}`
                                : '—'}
                              {activeAnomaly.z_score != null
                                ? ` (${formatSigned(activeAnomaly.z_score, 2)}σ)`
                                : ''}
                            </dd>
                          </div>
                        </dl>
                        <p
                          className="mt-3 text-[11px] leading-relaxed text-faint"
                          title={activeAnomaly.reference_note}
                        >
                          2026 ERA5 seasonal reference (not a 30-year WMO climatological normal).
                        </p>
                      </>
                    ) : (
                      <p className="text-xs leading-relaxed text-dim">
                        Outside 100 km benchmark reference radius (or 2026 ERA5 seasonal archive unavailable).
                      </p>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
